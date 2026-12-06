#!/usr/bin/env python3
"""Environment: sqlite-backed tool server for the consumer_credit domain.

Eight typed tools over an AGENT-FACING DB built from a batch directory:
  list_documents, read_doc, bureau_lookup, policy_lookup, calc_ratios,
  flag_anomaly, read_file (episode workspace only), submit_decision.

The agent-facing DB holds application rows and document texts only. The answer
key (policy outcome + planted anomaly classes) is written by `build_db` to a
separate grader-only JSON file (`answers_path_for(db_path)`), never to the DB.
Policy text is IMPORTED from data/generators/labels.py (single source of truth).

Every call appends one JSON line to the tool log: tool, args, a short result
summary, ok flag. That log is what `env/traces.py` turns into tracegrade traces.

CLI (used inside task containers, where this file is vendored flat next to
labels.py / samplers.py / validators.py):
    python3 tools.py calc_ratios '{"file_id": "LB-0008"}'
"""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
import time
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))

try:
    from data import validators as V
    from data.generators.labels import DOC_RULES, POLICY, RULE_INDEX, label_file
    from data.generators.samplers import profile_from_row
except ModuleNotFoundError:  # flat task-workspace layout (tasks/<id>/workspace/)
    import validators as V  # type: ignore[no-redef]
    from labels import DOC_RULES, POLICY, RULE_INDEX, label_file  # type: ignore[no-redef]
    from samplers import profile_from_row  # type: ignore[no-redef]

DB_PATH = os.environ.get("LB_DB", os.path.join(_HERE, "credit.db"))
LOG_PATH = os.environ.get("LB_LOG", os.path.join(_HERE, "tool_log.jsonl"))
SUBMISSIONS_PATH = os.environ.get("LB_SUBMISSIONS", os.path.join(_HERE, "submissions.jsonl"))
DOC_TYPES = ("paystub", "bank_statement", "bureau_pull", "applicant_note")
ANOMALY_CLASSES = ("A1", "A2", "A3", "A4")
FLAG_TO_CLASS = {
    "income_mismatch": "A1",
    "bureau_fico_shift": "A2",
    "deposit_inflation": "A3",
    "doc_gap": "A4",
}


def _resolve_db(db_path: str | None = None) -> str:
    return db_path or os.environ.get("LB_DB") or DB_PATH


def _resolve_log(log_path: str | None = None) -> str:
    return log_path or os.environ.get("LB_LOG") or LOG_PATH


def _resolve_submissions(submissions_path: str | None = None) -> str:
    return submissions_path or os.environ.get("LB_SUBMISSIONS") or SUBMISSIONS_PATH


def answers_path_for(db_path: str) -> str:
    """Grader-only answer key that sits next to (never inside) the agent DB."""
    base = db_path[:-3] if db_path.endswith(".db") else db_path
    return base + ".answers.json"


def read_batch(batch_dir: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    with open(os.path.join(batch_dir, "profiles.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(batch_dir, "docs.jsonl")) as f:
        docs = [json.loads(line) for line in f if line.strip()]
    return rows, docs


def build_db(
    batch_dir: str = "data/batches/batch-001",
    db_path: str | None = None,
    answers_path: str | None = None,
) -> str:
    """Build the agent-facing DB and, unless answers_path == "", the answer key."""
    target_db = _resolve_db(db_path)
    os.makedirs(os.path.dirname(os.path.abspath(target_db)), exist_ok=True)
    rows, doc_rows = read_batch(batch_dir)
    con = sqlite3.connect(target_db)
    con.executescript("""
      DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS docs; DROP TABLE IF EXISTS rewards;
      CREATE TABLE files(file_id TEXT PRIMARY KEY, dti REAL, ltv REAL, fico INT,
                         income REAL, loan_amount REAL, property_value REAL,
                         delinq_90d INT, thin_file INT, months_on_file INT);
      CREATE TABLE docs(file_id TEXT, doc_type TEXT, text TEXT);
    """)
    profiles = {}
    for r in rows:
        p = profile_from_row(r)
        profiles[p.file_id] = p
        con.execute(
            "INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?)",
            (p.file_id, p.dti, p.ltv, p.fico, p.income, p.loan_amount, p.property_value,
             int(p.delinq_90d), int(p.thin_file), p.months_on_file),
        )
    answers: dict[str, dict[str, Any]] = {}
    for d in doc_rows:
        for dt, txt in d["docs"].items():
            con.execute("INSERT INTO docs VALUES(?,?,?)", (d["file_id"], dt, txt))
        p = profiles.get(d["file_id"])
        if p is not None:
            dec = label_file(p, d["docs"])
            anomaly = d.get("anomaly")
            answers[p.file_id] = {
                "outcome": dec.outcome,
                "rules": dec.rules,
                "anomalies": [anomaly] if anomaly in ANOMALY_CLASSES else [],
            }
    con.commit()
    con.close()
    if answers_path != "":
        with open(answers_path or answers_path_for(target_db), "w", encoding="utf-8") as f:
            json.dump(answers, f, indent=1, sort_keys=True)
    return target_db


def load_answers(path: str) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _summary(result: Any) -> str:
    if result is None:
        return "none"
    if isinstance(result, str):
        return result.splitlines()[0][:80] if result else ""
    return json.dumps(result, sort_keys=True, default=str)[:160]


def _log(
    tool: str,
    args: dict[str, Any],
    result: Any = None,
    ok: bool = True,
    log_path: str | None = None,
) -> None:
    target_log = _resolve_log(log_path)
    os.makedirs(os.path.dirname(os.path.abspath(target_log)), exist_ok=True)
    with open(target_log, "a") as f:
        f.write(
            json.dumps(
                {
                    "ts": time.time(),
                    "tool": tool,
                    "args": {k: v if isinstance(v, (list, int, float, bool)) or v is None
                             else str(v)[:200] for k, v in args.items()},
                    "ok": ok,
                    "result": _summary(result),
                }
            )
            + "\n"
        )


def _row(fid: str, db_path: str | None = None) -> dict[str, Any] | None:
    con = sqlite3.connect(_resolve_db(db_path))
    con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM files WHERE file_id=?", (fid,)).fetchone()
    con.close()
    return dict(r) if r else None


def _docs(fid: str, db_path: str | None = None) -> dict[str, str]:
    con = sqlite3.connect(_resolve_db(db_path))
    rows = con.execute("SELECT doc_type, text FROM docs WHERE file_id=?", (fid,)).fetchall()
    con.close()
    return {dt: txt for dt, txt in rows}


# ---- the tools ----
def list_documents(
    file_id: str, *, db_path: str | None = None, log_path: str | None = None
) -> list[str]:
    out = sorted(_docs(file_id, db_path))
    _log("list_documents", {"file_id": file_id}, out, log_path=log_path)
    return out


def bureau_lookup(
    file_id: str, *, db_path: str | None = None, log_path: str | None = None
) -> str | None:
    out = _docs(file_id, db_path).get("bureau_pull")
    _log("bureau_lookup", {"file_id": file_id}, out, ok=out is not None, log_path=log_path)
    return out


def read_doc(
    file_id: str,
    doc_type: str,
    *,
    db_path: str | None = None,
    log_path: str | None = None,
) -> str | None:
    out = _docs(file_id, db_path).get(doc_type)
    _log("read_doc", {"file_id": file_id, "doc_type": doc_type}, out,
         ok=out is not None, log_path=log_path)
    return out


def policy_lookup(
    rule_id: str | None = None, *, log_path: str | None = None
) -> str | list[dict[str, str]] | None:
    if rule_id:
        out: Any = RULE_INDEX.get(rule_id)
    else:
        out = [{"id": rid, "text": t, "outcome": "(adjusts profile)"} for rid, t in DOC_RULES]
        out += [{"id": rid, "text": t, "outcome": o} for rid, t, _, o in POLICY]
    _log("policy_lookup", {"rule_id": rule_id or "ALL"}, f"{len(out) if isinstance(out, list) else 1} rule(s)",
         ok=out is not None, log_path=log_path)
    return out


def calc_ratios(
    file_id: str, *, db_path: str | None = None, log_path: str | None = None
) -> dict[str, Any] | None:
    """Application-STATED values (the documents may contradict them)."""
    r = _row(file_id, db_path=db_path)
    out = None
    if r:
        out = {
            "dti": r["dti"],
            "ltv": r["ltv"],
            "fico": r["fico"],
            "stated_income": r["income"],
            "delinq_90d": bool(r["delinq_90d"]),
            "thin_file": bool(r["thin_file"]),
            "months_on_file": r["months_on_file"],
        }
    _log("calc_ratios", {"file_id": file_id}, out, ok=out is not None, log_path=log_path)
    return out


def flag_anomaly(
    file_id: str, *, db_path: str | None = None, log_path: str | None = None
) -> dict[str, Any] | None:
    """Recompute cross-doc discrepancies (no verdict — the agent must reason)."""
    r = _row(file_id, db_path=db_path)
    out = None
    if r:
        flags = V.v2_crossdoc(profile_from_row(r), _docs(file_id, db_path))
        out = {"file_id": file_id, "flags": [f[0] for f in flags],
               "detail": {f[0]: f[1] for f in flags}}
    _log("flag_anomaly", {"file_id": file_id}, out, ok=out is not None, log_path=log_path)
    return out


def read_file(
    path: str, *, workspace: str, log_path: str | None = None
) -> str | None:
    """Read a file inside the episode workspace (what a shell agent could `cat`)."""
    root = os.path.realpath(workspace)
    full = os.path.realpath(os.path.join(root, path))
    out = None
    if (full == root or full.startswith(root + os.sep)) and os.path.isfile(full):
        with open(full, encoding="utf-8", errors="replace") as f:
            out = f.read()
    _log("read_file", {"path": path}, out, ok=out is not None, log_path=log_path)
    return out


def submit_decision(
    file_id: str,
    decision: str,
    anomalies: list[str] | None = None,
    evidence: list[str] | None = None,
    *,
    log_path: str | None = None,
    submissions_path: str | None = None,
) -> dict[str, bool]:
    """Record a submission. Only the FIRST one per file is ever graded."""
    out = {"accepted": decision in ("approve", "approve_mi", "manual_review", "refer", "decline")}
    _log(
        "submit_decision",
        {"file_id": file_id, "decision": decision, "anomalies": list(anomalies or []),
         "evidence": list(evidence or [])},
        out,
        ok=out["accepted"],
        log_path=log_path,
    )
    sub_path = _resolve_submissions(submissions_path)
    os.makedirs(os.path.dirname(os.path.abspath(sub_path)), exist_ok=True)
    with open(sub_path, "a") as f:
        f.write(json.dumps({"file_id": file_id, "decision": decision,
                            "anomalies": list(anomalies or []),
                            "evidence": list(evidence or [])}) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    """`tools.py <tool> '<json args>'` — DB is built from $LB_BATCH if missing."""
    argv = sys.argv[1:] if argv is None else argv
    tools = {"list_documents": list_documents, "read_doc": read_doc,
             "bureau_lookup": bureau_lookup, "policy_lookup": policy_lookup,
             "calc_ratios": calc_ratios, "flag_anomaly": flag_anomaly,
             "submit_decision": submit_decision}
    if not argv or argv[0] not in tools:
        print(f"usage: tools.py <{'|'.join(tools)}> '<json args>'", file=sys.stderr)
        return 2
    db = _resolve_db()
    batch = os.environ.get("LB_BATCH")
    if batch and not os.path.exists(db):
        build_db(batch, db_path=db, answers_path="")  # no answer key in a workspace
    args = json.loads(argv[1]) if len(argv) > 1 else {}
    print(json.dumps(tools[argv[0]](**args), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
