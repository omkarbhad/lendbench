#!/usr/bin/env python3
"""fair_eval — pass rates by difficulty, anomaly class, and harness condition.

Protected-attribute slices are ABSENT BY DESIGN in this build: the generator
never materializes race/ethnicity, and the real protected-attribute fairness
report waits on the HMDA adapter (data/adapters/hmda.py, un-run — see README
Deferred). What IS measured here: oracle pass-rate by difficulty band and by
planted-anomaly class, over the verified subset.
"""
import json, os, subprocess, sys, tempfile

manifest = json.load(open("tasks/manifest.json"))
verified = set(json.load(open("task_subsets/verified/set.json")))
os.environ["LB_DB"] = os.path.abspath("data/batches/batch-001/files.db")

def run_task(t):
    sub = tempfile.mktemp(suffix=".jsonl"); open(sub, "w").close()
    env = dict(os.environ, LB_SUBMISSIONS=sub)
    subprocess.run([sys.executable, "scripts/oracle_agent.py", t["file_id"]],
                   env=env, check=True, capture_output=True)
    g = subprocess.run([sys.executable, f"tasks/{t['task_id']}/tests/test_outputs.py"],
                       env=env, capture_output=True, text=True)
    return float(g.stdout.rsplit("score=", 1)[-1])

buckets = {}
for t in manifest:
    if t["task_id"] not in verified: continue
    score = run_task(t)
    for key in (f"difficulty:{t['difficulty']}",
                "anomaly:" + (t["expected_anomalies"][0] if t["expected_anomalies"] else "none")):
        b = buckets.setdefault(key, {"n": 0, "passed": 0, "mean_score": 0.0})
        b["n"] += 1; b["passed"] += int(score >= 0.999); b["mean_score"] = round(
            (b["mean_score"] * (b["n"] - 1) + score) / b["n"], 3)
out = {k: {**v, "pass_rate": round(v["passed"] / v["n"], 3)} for k, v in buckets.items()}
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/fair_eval.json", "w"), indent=1)
print(json.dumps(out, indent=1))
