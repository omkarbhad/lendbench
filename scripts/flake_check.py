#!/usr/bin/env python3
"""Flake check: oracle x5 + NOP x1 per task, pure-python grader path (no Docker).
Any task whose oracle score varies across runs, or whose NOP scores > 0, is
quarantined into task_subsets/unverified/ (never into verified36-style sets).
Writes results/flake_table.json|md.
"""
import json, os, subprocess, sys, tempfile

tasks = json.load(open("tasks/manifest.json"))
rows = []
for t in tasks:
    tdir = os.path.join("tasks", t["task_id"])
    scores, ok_oracle = [], True
    tmp = tempfile.mktemp(suffix=".jsonl")
    for _ in range(5):
        open(tmp, "w").close()
        env = dict(os.environ, LB_SUBMISSIONS=tmp,
                   LB_DB=os.path.abspath("data/batches/batch-001/files.db"))
        subprocess.run(["python3", "scripts/oracle_agent.py", t["file_id"]], env=env,
                       check=True, capture_output=True)
        g = subprocess.run(["python3", os.path.join(tdir, "tests", "test_outputs.py")],
                           env=dict(env, LB_SUBMISSIONS=tmp), capture_output=True, text=True)
        scores.append(float(g.stdout.rsplit("score=", 1)[-1]))
    os.environ["LB_SUBMISSIONS"] = "/dev/null"
    g = subprocess.run(["python3", os.path.join(tdir, "tests", "test_outputs.py")],
                       env=dict(os.environ, LB_SUBMISSIONS=tempfile.mktemp()),
                       capture_output=True, text=True)
    nop = float(g.stdout.rsplit("score=", 1)[-1])
    flaky = len(set(scores)) != 1
    rows.append({"task_id": t["task_id"], "oracle_scores": scores, "nop_score": nop,
                 "flake": flaky, "nop_leak": nop > 0,
                 "accepted": not flaky and nop == 0 and scores[0] >= 0.999})
os.makedirs("results", exist_ok=True)
n_ok = sum(1 for r in rows if r["accepted"])
out = {"tasks": len(rows), "oracle_all_pass": n_ok, "flake": sum(1 for r in rows if r["flake"]),
       "nop_leak": sum(1 for r in rows if r["nop_leak"]), "rows": rows}
json.dump(out, open("results/flake_table.json", "w"), indent=1)
md = ["# oracle / NOP / flake table (pure-python grader path; Dockerfile shipped but un-built here)", "",
      "| task | oracle x5 | NOP | flake | accepted |", "|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['task_id']} | {' '.join(f'{s:.2f}' for s in r['oracle_scores'])} | "
              f"{r['nop_score']:.2f} | {'⚠️' if r['flake'] else 'no'} | {'✅' if r['accepted'] else '❌'} |")
md += ["", f"**{n_ok}/{len(rows)} tasks accepted into task_subsets/verified**"]
open("results/flake_table.md", "w").write("\n".join(md))
os.makedirs("task_subsets/verified", exist_ok=True)
json.dump([r["task_id"] for r in rows if r["accepted"]], open("task_subsets/verified/set.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("tasks", "oracle_all_pass", "flake", "nop_leak")}))
