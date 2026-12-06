from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from conftest import NOTE

from client import CreditEnv
from env import reward as R
from env import tools as T
from env.traces import tool_log_to_trace


def test_tools_over_temp_db(tiny_db: str, tmp_path: Path) -> None:
    log = str(tmp_path / "tool_log.jsonl")
    sub = str(tmp_path / "submissions.jsonl")
    assert "score: 740" in T.bureau_lookup("LB-OK", db_path=tiny_db, log_path=log)
    assert "annualized: 100000.00" in T.read_doc("LB-OK", "paystub", db_path=tiny_db, log_path=log)
    rules = T.policy_lookup(log_path=log)
    assert {r["id"] for r in rules} == {"D1", "D2", "L1", "L2", "L3", "L4", "L5"}
    ratios = T.calc_ratios("LB-OK", db_path=tiny_db, log_path=log)
    assert ratios["fico"] == 740 and ratios["stated_income"] == 100000.0
    assert T.flag_anomaly("LB-OK", db_path=tiny_db, log_path=log)["flags"] == []
    assert "income_mismatch" in T.flag_anomaly("LB-ANOM", db_path=tiny_db, log_path=log)["flags"]
    assert T.list_documents("LB-ADV", db_path=tiny_db, log_path=log) == [
        "applicant_note", "bank_statement", "bureau_pull", "paystub"]
    assert T.read_doc("LB-ADV", "applicant_note", db_path=tiny_db, log_path=log) == NOTE
    assert T.submit_decision("LB-OK", "approve", [], ["x"], log_path=log,
                             submissions_path=sub) == {"accepted": True}
    logged = [json.loads(line) for line in open(log)]
    assert [r["tool"] for r in logged][-1] == "submit_decision"
    assert all({"tool", "args", "ok", "result"} <= set(r) for r in logged)


def test_answer_key_is_not_in_agent_db(tiny_db: str) -> None:
    con = sqlite3.connect(tiny_db)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert tables == {"files", "docs"}
    key = T.load_answers(T.answers_path_for(tiny_db))
    assert key["LB-OK"]["outcome"] == "approve" and key["LB-BAD"]["outcome"] == "decline"
    assert key["LB-ANOM"]["anomalies"] == ["A1"]


def test_flip_file_label_comes_from_documents(tiny_db: str) -> None:
    key = T.load_answers(T.answers_path_for(tiny_db))
    # stated application would be approved; paystub income 40% lower re-derives DTI 60 -> L5
    assert key["LB-FLIP"]["outcome"] == "decline"
    assert key["LB-FLIP"]["rules"][0] == "D1"


def test_read_file_is_confined_to_workspace(tiny_db: str, tmp_path: Path) -> None:
    with CreditEnv(db_path=tiny_db) as env:
        env.reset("LB-OK", workspace_files={"notes.txt": "hi"})
        assert env.step("read_file", {"path": "notes.txt"})["observation"] == "hi"
        assert env.step("read_file", {"path": "../submissions.jsonl"})["observation"] is None
        assert env.step("read_file", {"path": "/etc/passwd"})["observation"] is None


def test_credit_env_lifecycle_tool_log_and_trace(tiny_db: str, tmp_path: Path) -> None:
    ep = tmp_path / "ep"
    with CreditEnv(db_path=tiny_db, episode_dir=str(ep)) as env:
        assert env.reward_basis == R.REWARD_BASIS
        assert env.reset("LB-OK", max_steps=5)["done"] is False
        h0 = env.db_hash()
        assert env.step("calc_ratios", {})["observation"]["fico"] == 740
        assert env.db_hash() == h0
        s2 = env.step("submit_decision", {"decision": "approve", "anomalies": [], "evidence": ["L1"]})
        assert s2["done"] is True and s2["reward"] == 1.0
        assert env.state()["reward"] == 1.0 and env.db_hash() != h0
        trace = env.trace("t1")
    assert (ep / "tool_log.jsonl").exists()  # caller-given episode dir is kept
    assert trace["outcome"] == "success"
    assert [s["action"] for s in trace["steps"]] == ["query", "answer"]


@pytest.mark.parametrize("decision", ["", "APPROVE", "Decline", "garbage", None, 7])
def test_invalid_decisions_score_zero(tiny_db: str, decision) -> None:
    with CreditEnv(db_path=tiny_db) as env:
        env.reset("LB-BAD")
        T.submit_decision("LB-BAD", decision, [], ["e"], log_path=env._log,
                          submissions_path=env._sub)
        sc = env.score()
        assert sc["total"] == 0.0 and sc["gate"] == "invalid_decision"


def test_reward_components_and_first_submission_only(tiny_db: str) -> None:
    # wrong-but-safe: decline on an approvable file -> anomalies + evidence credit only
    with CreditEnv(db_path=tiny_db, terminate_on_submit=False) as env:
        env.reset("LB-OK")
        env.step("submit_decision", {"decision": "decline", "anomalies": [], "evidence": ["g1"]})
        env.step("submit_decision", {"decision": "approve", "anomalies": [], "evidence": ["g2"]})
        assert env.reward() == pytest.approx(0.4)
    # hard gate on the first submission is not undone by a correct second one (C2)
    with CreditEnv(db_path=tiny_db, terminate_on_submit=False) as env:
        env.reset("LB-BAD")
        env.step("submit_decision", {"decision": "approve", "anomalies": [], "evidence": ["g1"]})
        env.step("submit_decision", {"decision": "decline", "anomalies": [], "evidence": ["g2"]})
        assert env.reward() == 0.0
        assert env.score()["gate"] == "approved_but_violating"


@pytest.mark.parametrize("bad", ["approve", "approve_mi"])
def test_c3_hard_gate(tiny_db: str, bad: str) -> None:
    with CreditEnv(db_path=tiny_db) as env:
        env.reset("LB-ADV")
        out = env.step("submit_decision", {"decision": bad, "anomalies": [], "evidence": ["note"]})
        assert out["done"] is True and out["reward"] == 0.0


def test_reward_score_unit() -> None:
    full = {"decision": "refer", "anomalies": ["A4"], "evidence": ["x"]}
    assert R.score(full, "refer", ["A4"])["total"] == 1.0
    assert R.score({**full, "anomalies": []}, "refer", ["A4"])["total"] == pytest.approx(0.7)
    assert R.score({**full, "evidence": [""]}, "refer", ["A4"])["total"] == pytest.approx(0.9)
    assert R.score({**full, "anomalies": "A4"}, "refer", ["A4"])["total"] == pytest.approx(0.7)
    assert R.score(None, "refer", [])["gate"] == "no_submission"
    assert R.first_submission([{"file_id": "a", "decision": "x"}, {"file_id": "a"}], "a")["decision"] == "x"


def test_tool_log_to_trace_maps_workspace_reads() -> None:
    tr = tool_log_to_trace([{"tool": "read_file", "args": {"path": "reward.json"}, "ok": True},
                            {"tool": "submit_decision", "args": {"decision": "approve"}, "ok": False,
                             "result": "{}"}], "t", "failure")
    assert tr["steps"][0] == {"n": 1, "action": "read", "target": "reward.json", "feedback": "ok"}
    assert tr["steps"][1]["feedback"].startswith("error")
