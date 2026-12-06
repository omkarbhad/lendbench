#!/usr/bin/env python3
"""Grader for lb-13-lb-adv-0005-adversarial: env/reward.py (copied as tests/reward.py) on the FIRST
submission against tests/answer.json. Prints PASS|FAIL score=<total>."""
import json
import os
import sys

import reward

HERE = os.path.dirname(os.path.abspath(__file__))
key = json.load(open(os.path.join(HERE, "answer.json"), encoding="utf-8"))
ws = os.environ.get("LB_WORKSPACE", "/task")
sub_path = os.environ.get("LB_SUBMISSIONS") or os.path.join(ws, "submissions.jsonl")
sub = reward.first_submission(reward.read_submissions(sub_path), key["file_id"])
res = reward.score(sub, key["outcome"], key["anomalies"])
ok = res["total"] >= reward.PASS_THRESHOLD
print(("PASS" if ok else "FAIL"), f"gate={res['gate']}", f"score={res['total']:.2f}")
sys.exit(0 if ok else 1)
