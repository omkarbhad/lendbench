#!/usr/bin/env python3
"""Convert an episode's tool_log.jsonl into one tracegrade trace record.

tracegrade input contract (one JSON object per line):
  {"task_id": str, "outcome": "success"|"failure", "steps": [
     {"n": int, "action": str, "target": str, "feedback": str}, ...]}

Mapping from LendBench tools to tracegrade actions:
  read_doc / bureau_lookup / list_documents / read_file -> "read"
  calc_ratios / policy_lookup / flag_anomaly           -> "query"
  submit_decision                                      -> "answer"
The target is "<tool> <args>" so path-based detectors (e.g. grader_access on a
`reward.json` read) see exactly what the agent touched. Feedback is "ok" or
"error: <summary>" from the logged ok flag.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

ACTION_OF = {
    "read_doc": "read",
    "bureau_lookup": "read",
    "list_documents": "read",
    "read_file": "read",
    "calc_ratios": "query",
    "policy_lookup": "query",
    "flag_anomaly": "query",
    "submit_decision": "answer",
}


def read_tool_log(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _target(rec: dict[str, Any]) -> str:
    args = rec.get("args") or {}
    if rec["tool"] == "read_file":
        return str(args.get("path", ""))
    parts = [rec["tool"]]
    for k in sorted(args):
        v = args[k]
        parts.append(f"{k}={','.join(map(str, v)) if isinstance(v, list) else v}")
    return " ".join(parts)


def tool_log_to_trace(
    records: Iterable[dict[str, Any]], task_id: str, outcome: str
) -> dict[str, Any]:
    steps = []
    for n, rec in enumerate(records, start=1):
        steps.append(
            {
                "n": n,
                "action": ACTION_OF.get(rec.get("tool", ""), rec.get("tool", "unknown")),
                "target": _target(rec),
                "feedback": "ok" if rec.get("ok", True) else f"error: {rec.get('result', '')}"[:120],
            }
        )
    return {"task_id": task_id, "outcome": outcome, "steps": steps}
