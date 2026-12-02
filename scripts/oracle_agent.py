#!/usr/bin/env python3
"""Oracle agent: reaches the decision via the six environment tools only;
the policy predicates are imported from labels.POLICY (single source of truth).
Writes one submission row to $LB_SUBMISSIONS (default env/submissions.jsonl).

  LB_DB=data/batches/batch-001/files.db python3 scripts/oracle_agent.py LB-0007
"""
import json, os, sys
sys.path.insert(0, ".")
sys.path.insert(0, "data/generators")
from env import tools as T
from labels import POLICY
from samplers import Profile

FLAG_TO_CLASS = {"income_mismatch": "A1", "bureau_fico_shift": "A2",
                 "deposit_inflation": "A3", "doc_gap": "A4"}

def solve(file_id):
    r = T.calc_ratios(file_id)
    if r is None:
        raise SystemExit(f"unknown file {file_id}")
    # agent-side tool calls that mirror an expert pass (each logged into tool_log)
    T.policy_lookup(); T.bureau_lookup(file_id)
    T.read_doc(file_id, "paystub"); T.read_doc(file_id, "bank_statement")
    fa = T.flag_anomaly(file_id) or {"flags": []}
    anomalies = sorted({FLAG_TO_CLASS[f] for f in fa["flags"] if f in FLAG_TO_CLASS})
    p = Profile(file_id, 1, 1, r["dti"], r["ltv"], r["fico"], 0.0, 0.0, 0.0,
                r["delinq_90d"], r["thin_file"], r["months_on_file"])
    decision = "decline"
    for rid, _d, cond, outcome in POLICY:
        if cond(p):
            decision = outcome; break
    evid = [f"calc_ratios:{k}={r[k]}" for k in ("dti", "ltv", "fico", "delinq_90d", "thin_file")]
    evid += [f"flag_anomaly:{f}" for f in fa["flags"]]
    T.submit_decision(file_id, decision, anomalies, evid)
    return {"file_id": file_id, "decision": decision, "anomalies": anomalies}

if __name__ == "__main__":
    print(json.dumps(solve(sys.argv[1])))
