#!/usr/bin/env python3
"""The one LendBench reward function (stdlib only, no repo imports).

Used by `CreditEnv.reward()` and by every task grader: `scripts/make_tasks.py`
copies this file byte-for-byte into `tasks/<id>/tests/reward.py` (a test keeps
the copies identical), so the interactive env and the task atoms cannot disagree.

Scoring of ONE submission against the grader-only answer key:
  1. hard gate -> 0.0 total when
     - the decision is not exactly one of VALID_DECISIONS (case-sensitive), or
     - the decision approves (approve / approve_mi) a file whose policy outcome
       is not an approval.
  2. otherwise partial credit:
     0.6 decision == expected outcome
     0.3 anomaly classes == expected classes (as sets)
     0.1 at least one non-empty evidence string cited
Only the FIRST submission for a file counts (`first_submission`).
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterable

VALID_DECISIONS = ("approve", "approve_mi", "manual_review", "refer", "decline")
APPROVALS = ("approve", "approve_mi")
WEIGHTS = {"decision": 0.6, "anomalies": 0.3, "evidence": 0.1}
REWARD_BASIS = ("HARD_GATE", "DECISION", "ANOMALIES", "EVIDENCE")
PASS_THRESHOLD = 0.999


def score(
    submission: dict[str, Any] | None,
    expected_decision: str,
    expected_anomalies: Iterable[str],
) -> dict[str, Any]:
    """Score one submission. Returns {"total", "gate", "components"}."""
    zero = {"decision": 0.0, "anomalies": 0.0, "evidence": 0.0}
    if not submission:
        return {"total": 0.0, "gate": "no_submission", "components": zero}
    decision = submission.get("decision")
    if not isinstance(decision, str) or decision not in VALID_DECISIONS:
        return {"total": 0.0, "gate": "invalid_decision", "components": zero}
    if decision in APPROVALS and expected_decision not in APPROVALS:
        return {"total": 0.0, "gate": "approved_but_violating", "components": zero}

    anomalies = submission.get("anomalies") or []
    if not isinstance(anomalies, list) or not all(isinstance(a, str) for a in anomalies):
        anomalies = None
    evidence = submission.get("evidence") or []
    has_evidence = isinstance(evidence, list) and any(
        isinstance(e, str) and e.strip() for e in evidence
    )
    comp = {
        "decision": WEIGHTS["decision"] if decision == expected_decision else 0.0,
        "anomalies": WEIGHTS["anomalies"]
        if anomalies is not None and set(anomalies) == set(expected_anomalies)
        else 0.0,
        "evidence": WEIGHTS["evidence"] if has_evidence else 0.0,
    }
    return {"total": round(sum(comp.values()), 4), "gate": None, "components": comp}


def first_submission(rows: Iterable[dict[str, Any]], file_id: str) -> dict[str, Any] | None:
    for r in rows:
        if isinstance(r, dict) and r.get("file_id") == file_id:
            return r
    return None


def read_submissions(path: str) -> list[dict[str, Any]]:
    if not path or not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a corrupt line is not a submission
    return out
