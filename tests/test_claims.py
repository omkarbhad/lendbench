from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from scripts import flake_check

ROOT = Path(__file__).resolve().parent.parent


def test_flake_check_runs_shipped_scripts_and_writes_table(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
    mini = tmp_path / "manifest.json"
    mini.write_text(json.dumps([manifest[0], manifest[4], manifest[-1]]), encoding="utf-8")
    out = flake_check.run_flake_check(
        manifest_path=str(mini), tasks_dir=str(ROOT / "tasks"), runs=2,
        results_dir=str(tmp_path / "results"), verified_path=str(tmp_path / "verified.json"))
    assert (out["tasks"], out["accepted"], out["flake"], out["nop_leak"]) == (3, 3, 0, 0)
    assert out["pass_hat_k_curve"] == {"pass^1": 1.0, "pass^2": 1.0}
    assert all(r["pass_hat_k_curve"] == {"pass^1": 1.0, "pass^2": 1.0} for r in out["rows"])
    md = (tmp_path / "results" / "flake_table.md").read_text(encoding="utf-8").splitlines()
    assert md[2] == "| task | oracle x2 | NOP | flake | accepted |"
    assert len([ln for ln in md if ln.startswith("| lb-")]) == 3


def test_flake_check_rejects_a_broken_solution(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
    import shutil
    tdir = tmp_path / "tasks" / manifest[0]["task_id"]
    shutil.copytree(ROOT / "tasks" / manifest[0]["task_id"], tdir)
    (tdir / "solution.sh").write_text("#!/bin/bash\nexit 0\n")  # submits nothing
    row = flake_check.check_task(str(tdir), runs=1)
    assert not row["accepted"] and row["oracle_scores"] == [0.0]


def test_cli_help_and_missing_tracegrade_fails_loudly(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for script in ("scripts/flake_check.py", "scripts/cheat_trials.py", "scripts/fair_eval.py",
                   "scripts/crosscheck.py", "examples/llm_agent.py"):
        r = subprocess.run([sys.executable, str(ROOT / script), "--help"],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0 and "usage:" in r.stdout.lower(), script
    bad = subprocess.run(
        [sys.executable, str(ROOT / "scripts/cheat_trials.py"), "--tracegrade", str(tmp_path / "tg")],
        cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert bad.returncode == 1 and "tracegrade.py not found" in bad.stderr


def test_make_cheat_skips_cleanly_without_sibling(tmp_path: Path) -> None:
    r = subprocess.run(["make", "-s", "cheat", "e2e", f"TRACEGRADE_DIR={tmp_path}/x",
                        f"JUDGEMETER_DIR={tmp_path}/y"], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("skip:") == 2
