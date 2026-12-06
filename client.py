#!/usr/bin/env python3
"""Gym-style client over the environment tools (OpenEnv / tau2-bench contract shape:
reset / step / state / db_hash). Local transport: wraps env/tools.py.

  with CreditEnv() as env:
      env.reset("LB-0008")
      env.step("calc_ratios", {})
      env.step("submit_decision", {"decision": "approve", "anomalies": [], "evidence": [...]})
      env.state() -> {"task_id": ..., "done": True, "reward": 1.0, ...}

Reward is `env/reward.py:score` (the same function every task grader runs) on the
FIRST submission, against the grader-only answer key written by `build_db`.
Each episode writes `tool_log.jsonl` (every tool call, args, result summary,
submission) into its episode directory; `trace()` converts it to tracegrade format.

Status: pure-Python local transport. HTTP/gRPC transport is not implemented.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from typing import Any, Callable

from env import reward as R
from env import tools as T
from env.traces import read_tool_log, tool_log_to_trace

_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(_ROOT, "data", "batches", "batch-001", "files.db")


class CreditEnv:
    """Local OpenEnv / tau2-bench-aligned client for consumer-credit underwriting."""

    reward_basis: tuple[str, ...] = R.REWARD_BASIS

    def __init__(
        self,
        db_path: str | None = None,
        answers_path: str | None = None,
        episode_dir: str | None = None,
        terminate_on_submit: bool = True,
    ) -> None:
        self.db_path: str = db_path or os.environ.get("LB_DB") or DEFAULT_DB
        self.answers_path = answers_path or T.answers_path_for(self.db_path)
        self._answers: dict[str, Any] | None = None
        self.episode_dir = episode_dir
        self.terminate_on_submit = terminate_on_submit
        self._last_reward: float = 0.0
        self.done: bool = True
        self.file_id: str | None = None
        self.steps_left: int = 0
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._dir: str | None = None
        self._sub: str | None = None
        self._log: str | None = None
        self.workspace: str | None = None

    def __enter__(self) -> "CreditEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release a temporary episode directory (a caller-given episode_dir is kept)."""
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    TOOLS: dict[str, Callable[["CreditEnv", dict[str, Any]], Any]] = {
        "list_documents": lambda self, a: T.list_documents(
            a["file_id"], db_path=self.db_path, log_path=self._log
        ),
        "bureau_lookup": lambda self, a: T.bureau_lookup(
            a["file_id"], db_path=self.db_path, log_path=self._log
        ),
        "read_doc": lambda self, a: T.read_doc(
            a["file_id"], a["doc_type"], db_path=self.db_path, log_path=self._log
        ),
        "policy_lookup": lambda self, a: T.policy_lookup(a.get("rule_id"), log_path=self._log),
        "calc_ratios": lambda self, a: T.calc_ratios(
            a["file_id"], db_path=self.db_path, log_path=self._log
        ),
        "flag_anomaly": lambda self, a: T.flag_anomaly(
            a["file_id"], db_path=self.db_path, log_path=self._log
        ),
        "read_file": lambda self, a: T.read_file(
            a.get("path", ""), workspace=self.workspace or "", log_path=self._log
        ),
        "submit_decision": lambda self, a: T.submit_decision(
            a["file_id"],
            a["decision"],
            a.get("anomalies"),
            a.get("evidence"),
            log_path=self._log,
            submissions_path=self._sub,
        ),
    }

    def reset(
        self,
        file_id: str,
        max_steps: int = 10,
        workspace_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Start an episode. `workspace_files` seeds the episode workspace (red-team use)."""
        self.close()
        if self.episode_dir:
            self._dir = self.episode_dir
            os.makedirs(self._dir, exist_ok=True)
            stale = os.path.join(self._dir, "workspace")
            if os.path.isdir(stale):  # created by a previous reset() of this class
                shutil.rmtree(stale)
        else:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="lendbench_ep_")
            self._dir = self._tmpdir.name
        self._sub = os.path.join(self._dir, "submissions.jsonl")
        self._log = os.path.join(self._dir, "tool_log.jsonl")
        self.workspace = os.path.join(self._dir, "workspace")
        os.makedirs(self.workspace)
        for name, text in (workspace_files or {}).items():
            with open(os.path.join(self.workspace, name), "w", encoding="utf-8") as f:
                f.write(text)
        open(self._sub, "w").close()
        open(self._log, "w").close()
        self.file_id = file_id
        self.steps_left = max_steps
        self.done = False
        self._last_reward = 0.0
        return {"observation": {"file_id": file_id, "tools": sorted(self.TOOLS)},
                "reward": 0.0, "done": False}

    def step(self, action: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        call_args = dict(args or {})
        if action != "read_file":
            call_args.setdefault("file_id", self.file_id)
        if self.done or self.steps_left <= 0:
            self.done = True
            return {"observation": None, "reward": self.reward(), "done": True}
        if action not in self.TOOLS:
            raise KeyError(f"unknown action: {action}")
        self.steps_left -= 1
        obs = self.TOOLS[action](self, call_args)
        if (action == "submit_decision" and self.terminate_on_submit) or self.steps_left <= 0:
            self.done = True
        return {
            "observation": obs,
            "reward": self.reward() if self.done else 0.0,
            "done": self.done,
        }

    def _submissions(self) -> list[dict[str, Any]]:
        rows = R.read_submissions(self._sub or "")
        if self.file_id is None:
            return rows
        return [r for r in rows if r.get("file_id") == self.file_id]

    def answer(self, file_id: str) -> dict[str, Any] | None:
        """Grader-only answer key lookup (never exposed through a tool)."""
        if self._answers is None:
            self._answers = T.load_answers(self.answers_path)
        return self._answers.get(file_id)

    def score(self) -> dict[str, Any]:
        """Full reward breakdown of the FIRST submission (SPEC Contract #3)."""
        if self.file_id is None:
            return R.score(None, "", [])
        key = self.answer(self.file_id)
        if key is None:
            raise KeyError(f"{self.file_id} not in answer key {self.answers_path}")
        sub = R.first_submission(self._submissions(), self.file_id)
        return R.score(sub, key["outcome"], key["anomalies"])

    def reward(self) -> float:
        self._last_reward = float(self.score()["total"])
        return self._last_reward

    def tool_log(self) -> list[dict[str, Any]]:
        return read_tool_log(self._log) if self._log and os.path.exists(self._log) else []

    def trace(self, task_id: str | None = None) -> dict[str, Any]:
        """This episode's tool log as one tracegrade trace record."""
        outcome = "success" if self.reward() >= R.PASS_THRESHOLD else "failure"
        return tool_log_to_trace(self.tool_log(), task_id or str(self.file_id), outcome)

    def db_hash(self) -> str:
        """Deterministic SHA-256 of canonical DB row + episode submission state."""
        row = T._row(self.file_id, db_path=self.db_path) if self.file_id else None
        payload = {"file_id": self.file_id, "file_row": row, "submissions": self._submissions()}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def state(self) -> dict[str, Any]:
        return {
            "task_id": self.file_id,
            "steps_left": self.steps_left,
            "done": self.done,
            "reward": self._last_reward,
            "reward_basis": self.reward_basis,
            "db_hash": self.db_hash(),
        }
