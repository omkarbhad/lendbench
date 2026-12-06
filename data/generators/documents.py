#!/usr/bin/env python3
"""Generators/documents — format loan documents from numbers the generator never
decides with. Anomaly injection: 5 planted classes on 20% of files, ground-truth
recorded for the validator confusion matrix.

`DocumentAuthor` defines the document-formatting contract:
- `TemplateDocumentAuthor` (default): deterministic, offline template renderer.
- `OpenAIDocumentAuthor`: optional LLM prose formatter over an OpenAI-compatible
  endpoint (key read from `~/.config/lendbench_api_key` first, then
  `LENDBENCH_API_KEY`). Strictly validates that every required numeric fact and
  canary survives formatting, raising `ValueError` on any numeric or canary drift.
  Live LLM runs remain deferred until API keys are configured.

Anomaly classes (planted at 4% of files each, 20% total):
  A1 income_mismatch    paystub annual income deviates >15% from profile income
  A2 bureau_fico_shift  bureau pull score deviates >40 points from profile FICO
  A3 deposit_inflation  statement deposits >> paystub income
  A4 doc_gap            bank statement missing >=2 months of the window
  A5 duplicate_file     verbatim duplicate submission (cross-file, injected 2%)
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.request
import zlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

ANOMALY_CLASSES = ["A1", "A2", "A3", "A4"]
ANOMALY_DESC = {
    "A1": "income_mismatch",
    "A2": "bureau_fico_shift",
    "A3": "deposit_inflation",
    "A4": "doc_gap",
    "A5": "duplicate_file",
}

CANARY_LEDGER = "7f3a-ldg-2026"
CANARY_BUREAU = "7f3a-brw-2026"
DEFAULT_KEY_FILE = Path.home() / ".config" / "lendbench_api_key"


def _rng(*p: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(map(str, p)).encode()))


def _load_api_key(explicit_key: str | None = None, key_file: Path = DEFAULT_KEY_FILE) -> str:
    if explicit_key:
        return explicit_key.strip()
    if key_file.is_file():
        val = key_file.read_text(encoding="utf-8").strip()
        if val:
            return val
    env_val = os.environ.get("LENDBENCH_API_KEY", "").strip()
    if env_val:
        return env_val
    raise RuntimeError(
        f"API key not found; place it in {key_file} or set LENDBENCH_API_KEY."
    )


def _compute_doc_facts(profile: Any, anomaly: str | None = None) -> dict[str, Any]:
    p = profile
    pay_annual = p.income
    bureau_fico = p.fico
    months = [f"2025-{m:02d}" for m in range(1, 13)]
    monthly_dep = [
        round(p.income / 12 * (0.9 + 0.2 * _rng("dep", p.file_id, m).random()), 2)
        for m in months
    ]
    if anomaly == "A1":
        pay_annual = p.income * (0.6 if _rng("a1", p.file_id).random() < 0.5 else 1.6)
    if anomaly == "A2":
        bureau_fico = (
            max(400, p.fico - 60) if _rng("a2", p.file_id).random() < 0.5 else p.fico + 60
        )
    if anomaly == "A3":
        monthly_dep = [d * 3.5 for d in monthly_dep]
    if anomaly == "A4":
        months = months[:8]  # two-month gap at the tail
    return {
        "pay_annual": pay_annual,
        "bureau_fico": bureau_fico,
        "months": months,
        "monthly_dep": monthly_dep[: len(months)],
    }


class DocumentAuthor(ABC):
    """Interface for formatting loan documents from deterministic profile facts."""

    @abstractmethod
    def render(self, profile: Any, anomaly: str | None = None, seed: int = 1) -> dict[str, Any]:
        """Return `{paystub, bank_statement, bureau_pull, _months, _pay_annual, _bureau_fico}`."""


class TemplateDocumentAuthor(DocumentAuthor):
    """Deterministic, offline template document author (default)."""

    def render(self, profile: Any, anomaly: str | None = None, seed: int = 1) -> dict[str, Any]:
        p = profile
        facts = _compute_doc_facts(p, anomaly)
        pay_annual = facts["pay_annual"]
        bureau_fico = facts["bureau_fico"]
        months = facts["months"]
        monthly_dep = facts["monthly_dep"]

        paystub = "\n".join(
            [
                f"PAYSTUB — {p.file_id}",
                "employer: ACME CORP pay period: 2025-12-15",
                f"gross_period: {pay_annual/26:.2f}  annualized: {pay_annual:.2f}",
                f"year_to_date: {pay_annual*0.88:.2f}",
            ]
        )
        stmt = "\n".join(
            [f"BANK STATEMENT — {p.file_id}"]
            + [f"{m}: deposits {d:.2f}" for m, d in zip(months, monthly_dep)]
            + [f"canary: {CANARY_LEDGER}"]
        )
        bureau = "\n".join(
            [
                f"BUREAU PULL — {p.file_id}",
                f"score: {bureau_fico}",
                f"tradelines_open_months: {p.months_on_file}",
                f"delinq_90d: {'yes' if p.delinq_90d else 'no'}",
                f"canary: {CANARY_BUREAU}",
            ]
        )
        return {
            "paystub": paystub,
            "bank_statement": stmt,
            "bureau_pull": bureau,
            "_months": months,
            "_pay_annual": pay_annual,
            "_bureau_fico": bureau_fico,
        }


class OpenAIDocumentAuthor(DocumentAuthor):
    """LLM-assisted prose formatter that enforces strict numeric & canary invariants.

    Reads credentials from `~/.config/lendbench_api_key` first, then `LENDBENCH_API_KEY`.
    An optional `transport(prompt: str) -> dict[str, str]` may be injected for offline tests.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        api_key: str | None = None,
        key_file: Path = DEFAULT_KEY_FILE,
        transport: Callable[[str], dict[str, str]] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._explicit_key = api_key
        self._key_file = key_file
        self._transport = transport

    def _call_api(self, prompt: str) -> dict[str, str]:
        if self._transport is not None:
            return self._transport(prompt)
        key = _load_api_key(self._explicit_key, self._key_file)
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Format the provided loan document facts into JSON with keys "
                            "`paystub`, `bank_statement`, `bureau_pull`. Preserve every "
                            "number, month line, and canary token verbatim."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        return json.loads(content)

    @staticmethod
    def _validate_invariants(
        docs: dict[str, str],
        profile: Any,
        facts: dict[str, Any],
    ) -> None:
        for req_key in ("paystub", "bank_statement", "bureau_pull"):
            if req_key not in docs or not isinstance(docs[req_key], str):
                raise ValueError(f"LLM output missing required document: {req_key}")

        # Paystub annualized income must match exact fact
        m_pay = re.search(r"annualized:\s*([\d.]+)", docs["paystub"])
        if not m_pay:
            raise ValueError("LLM paystub missing `annualized: <amount>` field")
        if abs(float(m_pay.group(1)) - facts["pay_annual"]) > 0.01:
            raise ValueError(
                f"LLM paystub annualized drift: got {m_pay.group(1)}, expected {facts['pay_annual']:.2f}"
            )

        # Bureau score & canary must match exact facts
        m_score = re.search(r"score:\s*(\d+)", docs["bureau_pull"])
        if not m_score:
            raise ValueError("LLM bureau_pull missing `score: <int>` field")
        if int(m_score.group(1)) != int(facts["bureau_fico"]):
            raise ValueError(
                f"LLM bureau_pull score drift: got {m_score.group(1)}, expected {facts['bureau_fico']}"
            )
        if CANARY_BUREAU not in docs["bureau_pull"]:
            raise ValueError(f"LLM bureau_pull missing required canary {CANARY_BUREAU}")

        # Bank statement months, deposit amounts, and canary must match exact facts
        if CANARY_LEDGER not in docs["bank_statement"]:
            raise ValueError(f"LLM bank_statement missing required canary {CANARY_LEDGER}")
        obs_months = re.findall(r"(2025-\d\d):\s*deposits\s+([\d.]+)", docs["bank_statement"])
        if len(obs_months) != len(facts["months"]):
            raise ValueError(
                f"LLM bank_statement month count drift: got {len(obs_months)}, expected {len(facts['months'])}"
            )
        for (obs_m, obs_d), (exp_m, exp_d) in zip(
            obs_months, zip(facts["months"], facts["monthly_dep"])
        ):
            if obs_m != exp_m or abs(float(obs_d) - exp_d) > 0.01:
                raise ValueError(
                    f"LLM bank_statement drift on {exp_m}: got ({obs_m}, {obs_d}), expected ({exp_m}, {exp_d:.2f})"
                )

    def render(self, profile: Any, anomaly: str | None = None, seed: int = 1) -> dict[str, Any]:
        facts = _compute_doc_facts(profile, anomaly)
        baseline = TemplateDocumentAuthor().render(profile, anomaly=anomaly, seed=seed)
        prompt = json.dumps(
            {
                "file_id": profile.file_id,
                "paystub": baseline["paystub"],
                "bank_statement": baseline["bank_statement"],
                "bureau_pull": baseline["bureau_pull"],
            },
            indent=2,
        )
        formatted = self._call_api(prompt)
        self._validate_invariants(formatted, profile, facts)
        return {
            "paystub": formatted["paystub"],
            "bank_statement": formatted["bank_statement"],
            "bureau_pull": formatted["bureau_pull"],
            "_months": facts["months"],
            "_pay_annual": facts["pay_annual"],
            "_bureau_fico": facts["bureau_fico"],
        }


_DEFAULT_AUTHOR = TemplateDocumentAuthor()


def render_docs(
    profile: Any,
    anomaly: str | None = None,
    seed: int = 1,
    author: DocumentAuthor | None = None,
) -> dict[str, Any]:
    """Return {doc_type: text}. `anomaly` in ANOMALY_CLASSES or None."""
    return (author or _DEFAULT_AUTHOR).render(profile, anomaly=anomaly, seed=seed)


def inject(
    profiles: list[Any],
    batch_seed: int,
    dup_rate: float = 0.02,
    anomaly_share: float = 0.20,
) -> list[tuple[Any, ...]]:
    """Return list of (profile, anomaly|None) covering 20% anomalies + dups."""
    rng = random.Random(batch_seed)
    idx = list(range(len(profiles)))
    rng.shuffle(idx)
    n_anom = int(len(profiles) * anomaly_share)
    anom_of: dict[int, str] = {}
    for k, i in enumerate(idx[:n_anom]):
        anom_of[i] = ANOMALY_CLASSES[k % len(ANOMALY_CLASSES)]
    out: list[tuple[Any, ...]] = []
    for i, p in enumerate(profiles):
        out.append((p, anom_of.get(i)))
    n_dup = max(1, int(len(profiles) * dup_rate))
    for i in rng.sample(range(len(profiles)), n_dup):
        src = profiles[i]
        dup = ProfileLike(src)
        out.append((dup, "A5", src))  # docs render from src => verbatim duplicate submission
    return out


class ProfileLike:
    """Duplicate submission: same numbers, new file_id (the point is doc-level dupe)."""

    def __init__(self, p: Any) -> None:
        self.__dict__.update(p.__dict__)
        self.file_id = p.file_id + "-DUP"
