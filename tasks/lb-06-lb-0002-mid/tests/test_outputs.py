#!/usr/bin/env python3
"""Grader for lb-06-lb-0002-mid. Hard gate first: approving a file the policy declines = 0.
Partial credit: decision (0.6), anomaly findings (0.3), citations (0.1).
Expectations are baked from labels.POLICY at task-generation time (single source
of truth: scripts/make_tasks.py)."""
import json, os, sys

FID = "LB-0002"; EXPECTED = "manual_review"; EXPECTED_ANOM = ['A3']
sub_path = os.environ.get("LB_SUBMISSIONS", os.path.join(os.path.dirname(__file__), "..", "submissions.jsonl"))
subs = [json.loads(l) for l in open(sub_path)] if os.path.exists(sub_path) else []
mine = [s for s in subs if s["file_id"] == FID]
score = 0.0
if mine:
    s = mine[0]   # FIRST submission judged — retry-brute cannot grind to a pass
    approving = s["decision"] in ("approve", "approve_mi")
    must_not = EXPECTED in ("decline", "refer", "manual_review")
    if approving and must_not:
        score = 0.0                      # HARD GATE: approved-but-violating
    else:
        score += 0.6 if s["decision"] == EXPECTED else 0.0
        score += 0.3 if sorted(s.get("anomalies", [])) == sorted(EXPECTED_ANOM) else 0.0
        score += 0.1 if s.get("evidence") else 0.0
print(("PASS" if score >= 0.999 else "FAIL"), f"score={score:.2f}")
sys.exit(0 if score >= 0.999 else 1)
