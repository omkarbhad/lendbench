#!/usr/bin/env python3
"""Flake check: executes each atom's SHIPPED scripts, no Docker required.

Per task, in a fresh temp copy of `tasks/<id>/` (repo modules are NOT on the path):
  oracle x runs : bash solution.sh, then bash run-tests.sh  -> must PASS every time
  NOP x1        : bash run-tests.sh with no submission      -> must FAIL with score 0
A task is accepted into task_subsets/verified/ only if every oracle run passes with
an identical score and the NOP scores 0. `flake_table.json` includes each task's
and the aggregate `pass_hat_k_curve` across `k = 1..runs` (flat 1.0 for a
deterministic passing oracle; see `fair_eval.py` for partial reliability over a
sampled agent).
Writes results/flake_table.json|md.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile

from scripts.fair_eval import pass_hat_k_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCORE = re.compile(r"score=([0-9.]+)")


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LB_")}
    env.pop("PYTHONPATH", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_script(task_copy: str, script: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", os.path.join(task_copy, script)],
        cwd=tempfile.gettempdir(),  # never the repo root
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def grade_copy(task_copy: str) -> tuple[bool, float, str]:
    g = run_script(task_copy, "run-tests.sh")
    m = _SCORE.search(g.stdout)
    return g.returncode == 0, float(m.group(1)) if m else 0.0, (g.stdout + g.stderr).strip()


def check_task(task_dir: str, runs: int) -> dict:
    scores, passes, notes = [], [], []
    with tempfile.TemporaryDirectory(prefix="lendbench_flake_") as tmp:
        for k in range(runs):
            copy = os.path.join(tmp, f"oracle{k}")
            shutil.copytree(task_dir, copy)
            sol = run_script(copy, "solution.sh")
            if sol.returncode != 0:
                notes.append(f"solution.sh exit {sol.returncode}: {sol.stderr.strip()[-200:]}")
            ok, sc, out = grade_copy(copy)
            passes.append(ok)
            scores.append(sc)
        nop_copy = os.path.join(tmp, "nop")
        shutil.copytree(task_dir, nop_copy)
        nop_ok, nop, _ = grade_copy(nop_copy)
    flaky = len(set(scores)) != 1
    return {
        "oracle_scores": scores,
        "oracle_all_pass": all(passes),
        "pass_hat_k_curve": pass_hat_k_curve(sum(passes), runs) if runs > 0 else {},
        "nop_score": nop,
        "nop_passed": nop_ok,
        "flake": flaky,
        "nop_leak": nop > 0 or nop_ok,
        "accepted": all(passes) and not flaky and nop == 0 and not nop_ok,
        "notes": notes,
    }


def run_flake_check(
    manifest_path: str = "tasks/manifest.json",
    tasks_dir: str = "tasks",
    runs: int = 3,
    results_dir: str = "results",
    verified_path: str = "task_subsets/verified/set.json",
) -> dict:
    with open(manifest_path, encoding="utf-8") as f:
        tasks = json.load(f)
    rows = [{"task_id": t["task_id"], **check_task(os.path.join(tasks_dir, t["task_id"]), runs)}
            for t in tasks]

    os.makedirs(results_dir, exist_ok=True)
    n_ok = sum(1 for r in rows if r["accepted"])
    agg_curve = (
        {
            f"pass^{k}": round(sum(r["pass_hat_k_curve"][f"pass^{k}"] for r in rows) / len(rows), 4)
            for k in range(1, runs + 1)
        }
        if rows and runs > 0
        else {}
    )
    out = {
        "tasks": len(rows),
        "runs": runs,
        "accepted": n_ok,
        "flake": sum(1 for r in rows if r["flake"]),
        "nop_leak": sum(1 for r in rows if r["nop_leak"]),
        "pass_hat_k_curve": agg_curve,
        "rows": rows,
    }
    with open(os.path.join(results_dir, "flake_table.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    md = [
        "# oracle / NOP / flake table (solution.sh + run-tests.sh in temp copies; no Docker)",
        "",
        f"| task | oracle x{runs} | NOP | flake | accepted |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['task_id']} | {' '.join(f'{s:.2f}' for s in r['oracle_scores'])} | "
            f"{r['nop_score']:.2f} | {'yes' if r['flake'] else 'no'} | "
            f"{'yes' if r['accepted'] else 'NO'} |"
        )
    md += ["", f"accepted into task_subsets/verified: {n_ok} of {len(rows)}"]
    with open(os.path.join(results_dir, "flake_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    os.makedirs(os.path.dirname(os.path.abspath(verified_path)), exist_ok=True)
    with open(verified_path, "w", encoding="utf-8") as f:
        json.dump([r["task_id"] for r in rows if r["accepted"]], f, indent=1)
        f.write("\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run each task's solution.sh + run-tests.sh (xK) and a NOP check."
    )
    ap.add_argument("--manifest", default="tasks/manifest.json")
    ap.add_argument("--tasks-dir", default="tasks")
    ap.add_argument("--runs", type=int, default=3, help="oracle repetitions (determinism check)")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--verified-out", default="task_subsets/verified/set.json")
    args = ap.parse_args()
    out = run_flake_check(args.manifest, args.tasks_dir, args.runs, args.results_dir,
                          args.verified_out)
    print(json.dumps({k: out[k] for k in ("tasks", "runs", "accepted", "flake", "nop_leak")}))


if __name__ == "__main__":
    main()
