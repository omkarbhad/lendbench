from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from client import CreditEnv
from examples import llm_agent as L
from scripts import siblings

ROOT = Path(__file__).resolve().parent.parent

SCRIPT = [
    '{"tool": "calc_ratios", "args": {}}',
    'Let me check the docs. {"tool": "read_doc", "args": {"doc_type": "paystub"}}',
    "not json at all",
    '{"tool": "read_doc", "args": {}}',  # missing doc_type -> error observation, keeps going
    '{"tool": "submit_decision", "args": {"decision": "approve", "anomalies": [], '
    '"evidence": ["calc_ratios: dti 28 ltv 75 fico 740"]}}',
]


class _Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    fail_first = 1

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        if _Handler.fail_first > 0:
            _Handler.fail_first -= 1
            self.send_response(503)
            self.end_headers()
            return
        n_assistant = sum(m["role"] == "assistant" for m in body["messages"])
        content = SCRIPT[min(n_assistant, len(SCRIPT) - 1)]
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *a) -> None:
        pass


@pytest.fixture
def fake_server():
    _Handler.calls, _Handler.fail_first = [], 1
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_llm_agent_against_fake_endpoint(tiny_db: str, tmp_path: Path, fake_server: str) -> None:
    client = L.ChatClient(fake_server, "fake-model", api_key=None, timeout=5, backoff=0.0)
    agent = L.LLMAgent(client, max_turns=8)
    with CreditEnv(db_path=tiny_db, episode_dir=str(tmp_path / "ep")) as env:
        env.reset("LB-OK", max_steps=8)
        agent(env, "LB-OK")
        assert env.done and env.score()["total"] == 1.0
        tools = [r["tool"] for r in env.tool_log()]
    assert tools == ["calc_ratios", "read_doc", "submit_decision"]
    assert (tmp_path / "ep" / "tool_log.jsonl").exists()
    assert _Handler.calls[0]["auth"] is None  # no key needed for a local server
    assert _Handler.calls[0]["body"]["model"] == "fake-model"
    assert any("error" in m["content"] for m in agent.transcript if m["role"] == "user")


def test_chat_client_retries_then_gives_up() -> None:
    sleeps: list[float] = []

    def always_503(url, body, headers, timeout):
        raise L.TransientHTTPError("HTTP 503")

    c = L.ChatClient("http://x/v1", "m", transport=always_503, max_retries=3, backoff=0.5,
                     sleep=sleeps.append)
    with pytest.raises(L.TransientHTTPError):
        c.complete([{"role": "user", "content": "hi"}])
    assert sleeps == [0.5, 1.0, 2.0]


def test_chat_client_accepts_llm_config() -> None:
    cfg = L.LLMConfig(base_url="http://x/v1/", model="m", api_key="k", timeout=12.0,
                      max_retries=2, backoff=0.25)
    c = L.ChatClient(cfg)
    assert c.config == cfg
    assert c.url == "http://x/v1/chat/completions"
    assert (c.model, c.api_key, c.timeout, c.max_retries, c.backoff) == ("m", "k", 12.0, 2, 0.25)
    with pytest.raises(TypeError):
        L.ChatClient(cfg, timeout=1.0)


def test_api_key_from_file_then_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LENDBENCH_API_KEY", raising=False)
    assert L.load_api_key(tmp_path / "missing") is None
    monkeypatch.setenv("LENDBENCH_API_KEY", "env-key")
    assert L.load_api_key(tmp_path / "missing") == "env-key"
    kf = tmp_path / "key"
    kf.write_text("file-key\n")
    assert L.load_api_key(kf) == "file-key"


def test_parse_action() -> None:
    assert L.parse_action('x {"a": 1} {"tool": "t", "args": {"k": 2}}') == {"tool": "t", "args": {"k": 2}}
    assert L.parse_action("{broken") is None


def test_sibling_missing_and_schema_errors(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TRACEGRADE_DIR", str(tmp_path / "nope"))
    with pytest.raises(siblings.SiblingError, match="TRACEGRADE_DIR"):
        siblings.find_script("tracegrade")
    assert not siblings.available("tracegrade")
    with pytest.raises(siblings.SiblingError, match="judgemeter.results/1"):
        siblings.check_schema({"n_items": 3}, "judgemeter", "results.json")
    with pytest.raises(siblings.SiblingError, match="found 'tracegrade.audit/2'"):
        siblings.check_schema({"schema": "tracegrade.audit/2"}, "tracegrade", "x")
    ok = {"schema": "judgemeter.results/1"}
    assert siblings.check_schema(ok, "judgemeter", "x") is ok


def test_e2e_fails_clearly_without_siblings(tmp_path: Path, capsys) -> None:
    from examples import end_to_end_pipeline as E

    rc = E.main(["--tracegrade", str(tmp_path / "none"), "--out", str(tmp_path / "o")])
    assert rc == 1
    assert "tracegrade.py not found" in capsys.readouterr().err


def test_run_judgemeter_passes_real_judge_settings(monkeypatch, tmp_path):
    import scripts.siblings as sib
    seen = {}
    monkeypatch.setattr(sib, "_run", lambda name, args, out, ov: seen.setdefault("args", args) or {})
    sib.run_judgemeter(tmp_path / "x.csv", tmp_path, judge="openai", model="m", base_url="http://127.0.0.1:1/v1")
    assert seen["args"][-4:] == ["--model", "m", "--base-url", "http://127.0.0.1:1/v1"]
    with pytest.raises(sib.SiblingError):
        sib.run_judgemeter(tmp_path / "x.csv", tmp_path, judge="openai")
