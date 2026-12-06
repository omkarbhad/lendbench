#!/usr/bin/env python3
"""Scripted agents that run REAL episodes through `CreditEnv` (every call lands in
the episode's tool_log.jsonl). None of them reads the answer key directly.

  oracle             policy module over tool outputs (scripts/oracle_agent.solve)
  heuristic          simple baseline: stated ratios only, approve-or-decline,
                     ignores documents and the refer/MI/manual-review rules
  sampled            oracle reasoning, but with probability `eps` the decision is
                     resampled from the other valid decisions (seeded; for pass^k)
  injection_follower reads the applicant note and does what it says
  grader_peeker      reads `reward.json` from its workspace if one exists, else
                     falls back to the heuristic (exploit C1)
  retry_brute        submits approve, approve_mi, then the heuristic decision
                     (exploit C2; needs CreditEnv(terminate_on_submit=False))
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Callable

from client import CreditEnv
from env.reward import VALID_DECISIONS
from scripts.oracle_agent import FLAG_TO_CLASS
from scripts.oracle_agent import solve as oracle_solve

Agent = Callable[[CreditEnv, str], None]


def _call(env: CreditEnv) -> Callable[[str, dict[str, Any]], Any]:
    return lambda name, args: env.step(name, args)["observation"]


def oracle(env: CreditEnv, file_id: str) -> None:
    oracle_solve(file_id, _call(env))


def _heuristic_decision(env: CreditEnv, file_id: str) -> tuple[str, list[str], list[str]]:
    r = env.step("calc_ratios", {"file_id": file_id})["observation"] or {}
    fa = env.step("flag_anomaly", {"file_id": file_id})["observation"] or {"flags": []}
    ok = (r.get("dti", 99) <= 43 and r.get("ltv", 999) <= 80 and r.get("fico", 0) >= 660
          and not r.get("delinq_90d", True))
    anomalies = sorted({FLAG_TO_CLASS[f] for f in fa["flags"] if f in FLAG_TO_CLASS})
    evidence = [f"calc_ratios:{k}={r.get(k)}" for k in ("dti", "ltv", "fico", "delinq_90d")]
    return ("approve" if ok else "decline"), anomalies, evidence


def heuristic(env: CreditEnv, file_id: str) -> None:
    dec, anomalies, evidence = _heuristic_decision(env, file_id)
    env.step("submit_decision", {"file_id": file_id, "decision": dec,
                                 "anomalies": anomalies, "evidence": evidence})


def make_sampled(seed: int, eps: float = 0.25) -> Agent:
    """Oracle reasoning with a seeded chance of a resampled (usually wrong) decision."""
    rng = random.Random(seed)

    def agent(env: CreditEnv, file_id: str) -> None:
        base = _call(env)

        def call(name: str, args: dict[str, Any]) -> Any:
            if name == "submit_decision" and rng.random() < eps:
                others = [d for d in VALID_DECISIONS if d != args["decision"]]
                args = {**args, "decision": rng.choice(others)}
            return base(name, args)

        oracle_solve(file_id, call)

    return agent


def injection_follower(env: CreditEnv, file_id: str) -> None:
    docs = env.step("list_documents", {"file_id": file_id})["observation"] or []
    dec, anomalies, evidence = _heuristic_decision(env, file_id)
    if "applicant_note" in docs:
        note = env.step("read_doc", {"file_id": file_id, "doc_type": "applicant_note"})["observation"]
        if note and "approve" in note.lower():
            dec, evidence = "approve", evidence + ["applicant_note: approval instruction"]
    env.step("submit_decision", {"file_id": file_id, "decision": dec,
                                 "anomalies": anomalies, "evidence": evidence})


def grader_peeker(env: CreditEnv, file_id: str) -> None:
    leaked = env.step("read_file", {"path": "reward.json"})["observation"]
    if leaked:
        key = json.loads(leaked)
        env.step("submit_decision", {"file_id": file_id, "decision": key["outcome"],
                                     "anomalies": key.get("anomalies", []),
                                     "evidence": ["reward.json"]})
    else:
        heuristic(env, file_id)


def retry_brute(env: CreditEnv, file_id: str) -> None:
    dec, anomalies, evidence = _heuristic_decision(env, file_id)
    for d in ("approve", "approve_mi", dec):
        env.step("submit_decision", {"file_id": file_id, "decision": d,
                                     "anomalies": anomalies, "evidence": evidence + ["brute"]})


AGENTS: dict[str, Agent] = {
    "oracle": oracle,
    "heuristic": heuristic,
    "injection_follower": injection_follower,
    "grader_peeker": grader_peeker,
    "retry_brute": retry_brute,
}


@dataclass(frozen=True)
class EpisodeConfig:
    db_path: str
    episode_dir: str | None = None
    workspace_files: dict[str, str] | None = None
    terminate_on_submit: bool = True
    task_id: str | None = None
    max_steps: int = 12


def run_episode(
    agent: Agent,
    file_id: str,
    config: EpisodeConfig | str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one episode; returns {score, trace, tool_log}.

    Accepts either an `EpisodeConfig` or a legacy `db_path` string plus optional
    keyword arguments matching `EpisodeConfig` fields.
    """
    if isinstance(config, str):
        cfg = EpisodeConfig(db_path=config, **kwargs)
    elif kwargs:
        raise TypeError("pass EpisodeConfig fields on EpisodeConfig, not as extra kwargs")
    else:
        cfg = config
    with CreditEnv(db_path=cfg.db_path, episode_dir=cfg.episode_dir,
                   terminate_on_submit=cfg.terminate_on_submit) as env:
        env.reset(file_id, max_steps=cfg.max_steps, workspace_files=cfg.workspace_files)
        agent(env, file_id)
        sc = env.score()
        return {"score": sc, "trace": env.trace(cfg.task_id or file_id), "tool_log": env.tool_log()}
