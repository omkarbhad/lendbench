#!/usr/bin/env python3
"""fair_eval — pass rates of NON-oracle agents across ALL tasks, sliced by
difficulty and planted-anomaly class, plus pass^k for a sampled agent.

Agents (scripts/agents.py), each run as real CreditEnv episodes:
  heuristic  baseline that can be wrong (stated ratios, approve-or-decline only)
  sampled    oracle reasoning with a seeded eps chance of a resampled decision;
             n trials per task -> tau2-bench pass^k for k < n
  oracle     reference ceiling (should pass everything; not the headline)

"Fair" here means slicing by task difficulty and anomaly class. Protected-attribute
slices do not exist: generated profiles carry no protected attributes (by design,
see data/adapters/hmda.py), so there is nothing to slice on.
Writes results/fair_eval.json. Deterministic (fixed seeds).
"""
from __future__ import annotations

import argparse
import json
import math
import os

from env.reward import PASS_THRESHOLD
from scripts import agents as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pass_hat_k_curve(successes: int, n_trials: int) -> dict[str, float]:
    """tau2-bench pass^k consistency curve across k = 1..n_trials.

    For n_trials independent attempts with `successes` passes,
    pass^k = C(successes, k) / C(n_trials, k).
    """
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive (got {n_trials})")
    if successes < 0 or successes > n_trials:
        raise ValueError(f"successes must be in [0, n_trials] (got {successes} of {n_trials})")
    return {
        f"pass^{k}": round(math.comb(successes, k) / math.comb(n_trials, k), 4)
        if successes >= k else 0.0
        for k in range(1, n_trials + 1)
    }


def pass_hat_k(scores: list[float], k: int, threshold: float = PASS_THRESHOLD) -> float:
    """tau2-bench pass^k = C(c, k) / C(n, k) for n trials with c passes (needs k <= n)."""
    n = len(scores)
    if k <= 0 or n < k:
        raise ValueError(f"pass^k needs 0 < k <= n (k={k}, n={n})")
    c = sum(1 for s in scores if s >= threshold)
    return pass_hat_k_curve(c, n)[f"pass^{k}"]


def _slices(t: dict) -> list[str]:
    return [f"difficulty:{t['difficulty']}",
            "anomaly:" + (t["expected_anomalies"][0] if t["expected_anomalies"] else "none"),
            "all"]


def evaluate(manifest: list[dict], db_path: str, trials: int = 8, ks: tuple[int, ...] = (1, 2, 4),
             seed: int = 7, eps: float = 0.25) -> dict:
    if not all(0 < k < trials for k in ks):
        raise ValueError("every k must satisfy 0 < k < trials")
    out: dict = {"db": os.path.relpath(db_path, ROOT), "tasks": len(manifest), "agents": {}}
    for name in ("heuristic", "oracle"):
        buckets: dict[str, dict] = {}
        per_task = {}
        for t in manifest:
            sc = A.run_episode(A.AGENTS[name], t["file_id"], db_path)["score"]["total"]
            per_task[t["task_id"]] = sc
            for key in _slices(t):
                b = buckets.setdefault(key, {"n": 0, "passed": 0, "score_sum": 0.0})
                b["n"] += 1
                b["passed"] += int(sc >= PASS_THRESHOLD)
                b["score_sum"] += sc
        out["agents"][name] = {
            "per_task": per_task,
            "slices": {k: {"n": b["n"], "passed": b["passed"],
                           "pass_rate": round(b["passed"] / b["n"], 3),
                           "mean_score": round(b["score_sum"] / b["n"], 3)}
                       for k, b in sorted(buckets.items())},
        }
    sampled = {}
    for i, t in enumerate(manifest):
        scores = [A.run_episode(A.make_sampled(seed * 1000 + i * trials + j, eps), t["file_id"],
                                db_path)["score"]["total"] for j in range(trials)]
        n_pass = sum(1 for s in scores if s >= PASS_THRESHOLD)
        curve = pass_hat_k_curve(n_pass, trials)
        sampled[t["task_id"]] = {"scores": scores,
                                 **{f"pass^{k}": curve[f"pass^{k}"] for k in ks},
                                 "pass_hat_k_curve": curve}
    mean_curve = {
        f"pass^{k}": round(sum(v["pass_hat_k_curve"][f"pass^{k}"] for v in sampled.values()) / len(sampled), 4)
        for k in range(1, trials + 1)
    }
    out["agents"]["sampled"] = {
        "trials": trials, "eps": eps, "seed": seed, "per_task": sampled,
        "mean": {f"pass^{k}": mean_curve[f"pass^{k}"] for k in ks},
        "pass_hat_k_curve": mean_curve,
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", default=os.path.join(ROOT, "tasks", "manifest.json"))
    ap.add_argument("--db", default=os.path.join(ROOT, "data", "batches", "batch-001", "files.db"))
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fair_eval.json"))
    a = ap.parse_args(argv)
    with open(a.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    out = evaluate(manifest, os.path.abspath(a.db), trials=a.trials)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({n: v.get("slices", {}).get("all", v.get("mean"))
                      for n, v in out["agents"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
