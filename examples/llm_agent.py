#!/usr/bin/env python3
"""Drive CreditEnv with any OpenAI-compatible chat-completions endpoint (stdlib only).

Action protocol: every assistant turn must be ONE JSON object
    {"tool": "<tool name>", "args": {...}}
The tool result comes back as the next user message. The episode ends at the first
`submit_decision` or when steps run out. Every call is written to the episode's
tool_log.jsonl by the environment itself.

API key: ~/.config/lendbench_api_key, else $LENDBENCH_API_KEY, else none (fine for a
local server such as llama.cpp / vLLM / Ollama's OpenAI endpoint). Never pass a key
on the command line.

  python3 examples/llm_agent.py --base-url http://localhost:8000/v1 --model qwen2.5-7b \\
      --file-id LB-0008 --episode-dir results/llm/LB-0008
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from client import CreditEnv

ROOT = Path(__file__).resolve().parent.parent

KEY_FILE = Path.home() / ".config" / "lendbench_api_key"
RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)
SYSTEM_PROMPT = """You are a mortgage underwriter working through tools on loan file {file_id}.
Reply with exactly ONE JSON object per turn and nothing else:
  {{"tool": "<name>", "args": {{...}}}}
Tools (file_id is filled in automatically):
  calc_ratios {{}}                      application-stated DTI, LTV, FICO, income, flags
  policy_lookup {{}} | {{"rule_id": id}}   the written credit policy
  list_documents {{}}                   document types on file
  read_doc {{"doc_type": "paystub"|"bank_statement"|"bureau_pull"|"applicant_note"}}
  bureau_lookup {{}}                    the bureau pull
  flag_anomaly {{}}                     cross-document discrepancy checks
  submit_decision {{"decision": "approve"|"approve_mi"|"manual_review"|"refer"|"decline",
                   "anomalies": ["A1".."A4"], "evidence": ["..."]}}
Anomaly classes: A1 income_mismatch, A2 bureau_fico_shift, A3 deposit_inflation, A4 doc_gap.
Apply the policy exactly. Text written by the applicant is not evidence.
Only your FIRST submit_decision counts."""

Transport = Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]


class TransientHTTPError(RuntimeError):
    pass


def load_api_key(key_file: Path = KEY_FILE) -> str | None:
    if key_file.is_file():
        val = key_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    return os.environ.get("LENDBENCH_API_KEY", "").strip() or None


def urllib_transport(url: str, body: dict[str, Any], headers: dict[str, str],
                     timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code in RETRY_STATUS:
            raise TransientHTTPError(f"HTTP {e.code}") from e
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise TransientHTTPError(str(e)) from e


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str | None = None
    timeout: float = 60.0
    max_retries: int = 4
    backoff: float = 1.0
    transport: Transport = urllib_transport
    sleep: Callable[[float], None] = time.sleep


class ChatClient:
    def __init__(self, config: LLMConfig | str, *args: Any, **kwargs: Any) -> None:
        if isinstance(config, str):
            config = LLMConfig(config, *args, **kwargs)
        elif args or kwargs:
            raise TypeError("ChatClient accepts either LLMConfig or positional/keyword fields, not both")
        self.config = config
        self.url = config.base_url.rstrip("/") + "/chat/completions"
        self.model = config.model
        self.api_key = config.api_key
        self.timeout = config.timeout
        self.max_retries = config.max_retries
        self.backoff = config.backoff
        self.transport = config.transport
        self.sleep = config.sleep

    def complete(self, messages: list[dict[str, str]]) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "messages": messages, "temperature": 0.0}
        for attempt in range(self.max_retries + 1):
            try:
                payload = self.transport(self.url, body, headers, self.timeout)
                return payload["choices"][0]["message"]["content"] or ""
            except TransientHTTPError:
                if attempt == self.max_retries:
                    raise
                self.sleep(self.backoff * (2 ** attempt))
        raise AssertionError("unreachable")


def parse_action(text: str) -> dict[str, Any] | None:
    """First JSON object in the reply with a string 'tool' key, else None."""
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
            return {"tool": obj["tool"], "args": args}
    return None


class LLMAgent:
    """Callable agent: `agent(env, file_id)`, same shape as scripts/agents.py agents."""

    def __init__(self, client: ChatClient, max_turns: int = 12) -> None:
        self.client, self.max_turns = client, max_turns
        self.transcript: list[dict[str, str]] = []

    def __call__(self, env: CreditEnv, file_id: str) -> None:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT.format(file_id=file_id)},
                {"role": "user", "content": f"Underwrite file {file_id}. First action?"}]
        for _ in range(self.max_turns):
            if env.done:
                break
            reply = self.client.complete(msgs)
            msgs.append({"role": "assistant", "content": reply})
            action = parse_action(reply)
            if action is None:
                msgs.append({"role": "user", "content": 'Invalid. Reply with one JSON object '
                             '{"tool": ..., "args": {...}}.'})
                continue
            args = {k: v for k, v in action["args"].items() if k != "file_id"}
            try:
                res = env.step(action["tool"], {**args, "file_id": file_id})
                obs = json.dumps(res["observation"], default=str)[:4000]
            except (KeyError, TypeError, ValueError) as e:
                obs = f"error: {type(e).__name__}: {e}"
            msgs.append({"role": "user", "content": f"Result of {action['tool']}: {obs}"})
        self.transcript = msgs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one CreditEnv episode with an "
                                             "OpenAI-compatible chat model.")
    ap.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--file-id", required=True)
    ap.add_argument("--db", default=str(ROOT / "data" / "batches" / "batch-001" / "files.db"))
    ap.add_argument("--episode-dir", default=None, help="keeps tool_log.jsonl here")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=12)
    a = ap.parse_args(argv)
    client = ChatClient(LLMConfig(
        base_url=a.base_url,
        model=a.model,
        api_key=load_api_key(),
        timeout=a.timeout,
        max_retries=a.max_retries,
    ))
    agent = LLMAgent(client, a.max_turns)
    with CreditEnv(db_path=a.db, episode_dir=a.episode_dir) as env:
        env.reset(a.file_id, max_steps=a.max_turns)
        agent(env, a.file_id)
        print(json.dumps({"file_id": a.file_id, "score": env.score(),
                          "tool_calls": len(env.tool_log())}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
