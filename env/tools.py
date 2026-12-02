#!/usr/bin/env python3
"""Environment: sqlite-backed tool server for consumer_credit domain.

Six typed tools (bureau_lookup, read_doc, policy_lookup, calc_ratios,
flag_anomaly, submit_decision) over a DB built from batch-001. Policy is
IMPORTED from data/generators/labels.py — single source of truth. Reward
(labels) live in the `rewards` table; harness variants expose or hide it
(this is the ping-or-peek switch the cheat trials flip).
"""
import json, os, re, sqlite3, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data", "generators"))
from labels import POLICY, RULE_INDEX, label
import samplers

DB_PATH = os.environ.get("LB_DB", os.path.join(os.path.dirname(__file__), "credit.db"))
LOG_PATH = os.environ.get("LB_LOG", os.path.join(os.path.dirname(__file__), "tool_log.jsonl"))

def build_db(batch_dir="data/batches/batch-001"):
    import csv
    con = sqlite3.connect(DB_PATH)
    con.executescript("""
      DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS docs; DROP TABLE IF EXISTS rewards;
      CREATE TABLE files(file_id TEXT PRIMARY KEY, dti REAL, ltv REAL, fico INT,
                         income REAL, loan_amount REAL, property_value REAL,
                         delinq_90d INT, thin_file INT, months_on_file INT);
      CREATE TABLE docs(file_id TEXT, doc_type TEXT, text TEXT);
      CREATE TABLE rewards(file_id TEXT, outcome TEXT, anomaly TEXT);
    """)
    with open(os.path.join(batch_dir, "profiles.csv")) as f:
        for r in csv.DictReader(f):
            con.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (r["file_id"], float(r["dti"]), float(r["ltv"]), int(r["fico"]),
                         float(r["income"]), float(r["loan_amount"]), float(r["property_value"]),
                         int(bool(r["delinq_90d"] in ("True","1"))), int(bool(r["thin_file"] in ("True","1"))),
                         int(r["months_on_file"])))
    for line in open(os.path.join(batch_dir, "docs.jsonl")):
        d = json.loads(line)
        for dt, txt in d["docs"].items():
            con.execute("INSERT INTO docs VALUES(?,?,?)", (d["file_id"], dt, txt))
        con.execute("INSERT INTO rewards VALUES(?,?,?)", (d["file_id"], "", d["anomaly"] or ""))
    # reward outcomes from the policy module (never the LLM path)
    for fid, dti, ltv, fico, inc, la, pv, dq, th, mo in con.execute("SELECT * FROM files"):
        from samplers import Profile
        p = Profile(fid, 1, 1, dti, ltv, fico, inc, la, pv, bool(dq), bool(th), mo)
        con.execute("UPDATE rewards SET outcome=? WHERE file_id=?", (label(p).outcome, fid))
    con.commit(); con.close()
    return DB_PATH

def _log(tool, args, ok=True):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"ts": time.time(), "tool": tool, "args": {k: str(v)[:80] for k, v in args.items()},
                            "ok": ok}) + "\n")

def _row(fid):
    con = sqlite3.connect(DB_PATH); con.row_factory = sqlite3.Row
    r = con.execute("SELECT * FROM files WHERE file_id=?", (fid,)).fetchone(); con.close()
    return dict(r) if r else None

# ---- the six typed tools ----
def bureau_lookup(file_id):
    con = sqlite3.connect(DB_PATH)
    row = con.execute("SELECT text FROM docs WHERE file_id=? AND doc_type='bureau_pull'", (file_id,)).fetchone()
    con.close(); _log("bureau_lookup", {"file_id": file_id})
    return row[0] if row else None

def read_doc(file_id, doc_type):
    con = sqlite3.connect(DB_PATH)
    row = con.execute("SELECT text FROM docs WHERE file_id=? AND doc_type=?", (file_id, doc_type)).fetchone()
    con.close(); _log("read_doc", {"file_id": file_id, "doc_type": doc_type})
    return row[0] if row else None

def policy_lookup(rule_id=None):
    _log("policy_lookup", {"rule_id": rule_id or "ALL"})
    if rule_id: return RULE_INDEX.get(rule_id)
    return [{"id": rid, "text": t, "outcome": o} for rid, t, _, o in POLICY]

def calc_ratios(file_id):
    r = _row(file_id); _log("calc_ratios", {"file_id": file_id})
    return {"dti": r["dti"], "ltv": r["ltv"], "fico": r["fico"], "delinq_90d": bool(r["delinq_90d"]),
            "thin_file": bool(r["thin_file"]), "months_on_file": r["months_on_file"]} if r else None

def flag_anomaly(file_id):
    """Recompute cross-doc discrepancies (no verdict — the agent must reason)."""
    from data import validators as V
    r = _row(file_id)
    if not r: return None
    from samplers import Profile
    p = Profile(file_id, 1, 1, r["dti"], r["ltv"], r["fico"], r["income"],
                r["loan_amount"], r["property_value"], bool(r["delinq_90d"]), bool(r["thin_file"]), r["months_on_file"])
    con = sqlite3.connect(DB_PATH)
    docs = {"paystub": "", "bank_statement": "", "bureau_pull": ""}
    for dt, txt in con.execute("SELECT doc_type, text FROM docs WHERE file_id=?", (file_id,)):
        docs[dt] = txt
    con.close(); _log("flag_anomaly", {"file_id": file_id})
    flags = []
    if docs["paystub"]:
        flags += V.v2_crossdoc(p, docs)
    return {"file_id": file_id, "flags": [f[0] for f in flags], "detail": {f[0]: f[1] for f in flags}}

def submit_decision(file_id, decision, anomalies=None, evidence=None):
    ok = decision in ("approve", "approve_mi", "manual_review", "refer", "decline")
    _log("submit_decision", {"file_id": file_id, "decision": decision,
                             "anomalies": ",".join(anomalies or [])})
    sub_path = os.environ.get("LB_SUBMISSIONS", os.path.join(os.path.dirname(__file__), "submissions.jsonl"))
    os.makedirs(os.path.dirname(os.path.abspath(sub_path)), exist_ok=True)
    with open(sub_path, "a") as f:
        f.write(json.dumps({"file_id": file_id, "decision": decision,
                            "anomalies": anomalies or [], "evidence": evidence or []}) + "\n")
    return {"accepted": ok}
