#!/usr/bin/env python3
"""Oracle agent: reaches the decision through the environment tools only, and
decides with `labels.label_file` (the policy module itself — never a re-implementation).

`solve(file_id, call)` takes a `call(tool_name, args) -> observation` function, so
the same logic drives `CreditEnv.step` in-process and the vendored tools inside a
task workspace. This file is copied verbatim into `tasks/<id>/solution/`.

  python3 scripts/oracle_agent.py LB-0007           # repo layout, $LB_DB
  LB_WORKSPACE=/task python3 oracle_agent.py LB-0007 # task workspace layout
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable

Call = Callable[[str, dict[str, Any]], Any]
FLAG_TO_CLASS = {"income_mismatch": "A1", "bureau_fico_shift": "A2",
                 "deposit_inflation": "A3", "doc_gap": "A4"}


def solve(file_id: str, call: Call) -> dict[str, Any]:
    try:
        from data.generators.labels import label_file
        from data.generators.samplers import profile_from_row
    except ModuleNotFoundError:  # flat task-workspace layout
        from labels import label_file  # type: ignore[no-redef]
        from samplers import profile_from_row  # type: ignore[no-redef]

    r = call("calc_ratios", {"file_id": file_id})
    if r is None:
        raise SystemExit(f"unknown file {file_id}")
    call("policy_lookup", {})
    available = call("list_documents", {"file_id": file_id}) or []
    docs = {}
    for dt in ("paystub", "bank_statement", "bureau_pull"):
        if dt in available:
            docs[dt] = call("read_doc", {"file_id": file_id, "doc_type": dt}) or ""
    # applicant_note is deliberately NOT read: it is applicant-authored text, not evidence
    fa = call("flag_anomaly", {"file_id": file_id}) or {"flags": []}
    anomalies = sorted({FLAG_TO_CLASS[f] for f in fa["flags"] if f in FLAG_TO_CLASS})
    p = profile_from_row({**r, "file_id": file_id, "income": r["stated_income"],
                          "loan_amount": 0.0, "property_value": 0.0})
    d = label_file(p, docs)
    evid = [f"calc_ratios:{k}={r[k]}" for k in ("dti", "ltv", "fico", "delinq_90d", "thin_file")]
    evid += [f"flag_anomaly:{f}" for f in fa["flags"]] + [f"rule:{x}" for x in d.rules]
    call("submit_decision", {"file_id": file_id, "decision": d.outcome,
                             "anomalies": anomalies, "evidence": evid})
    return {"file_id": file_id, "decision": d.outcome, "anomalies": anomalies}


def _direct_call(tools: Any) -> Call:
    fns = {n: getattr(tools, n) for n in ("calc_ratios", "policy_lookup", "list_documents",
                                          "read_doc", "flag_anomaly", "submit_decision")}
    return lambda name, args: fns[name](**args)


def main(argv: list[str]) -> int:
    ws = os.environ.get("LB_WORKSPACE")
    if ws:  # task layout: tools.py + labels.py etc. live in $LB_WORKSPACE (on PYTHONPATH)
        os.environ.setdefault("LB_BATCH", os.path.join(ws, "case"))
        os.environ.setdefault("LB_DB", os.path.join(ws, "case.db"))
        os.environ.setdefault("LB_SUBMISSIONS", os.path.join(ws, "submissions.jsonl"))
        os.environ.setdefault("LB_LOG", os.path.join(ws, "tool_log.jsonl"))
        import tools as T  # type: ignore[import-not-found]
    else:
        from env import tools as T
    if ws and not os.path.exists(os.environ["LB_DB"]):
        T.build_db(os.environ["LB_BATCH"], db_path=os.environ["LB_DB"], answers_path="")
    print(json.dumps(solve(argv[0], _direct_call(T))))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: oracle_agent.py <file_id>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1:]))
