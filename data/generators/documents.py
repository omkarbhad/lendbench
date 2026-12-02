#!/usr/bin/env python3
"""Generators/documents — format loan documents from numbers the generator never
decides with. Anomaly injection: 5 planted classes on 20% of files, ground-truth
recorded for the validator confusion matrix.

NOTE (honest): the plan calls for an LLM to *format* these docs (it never
decides; numbers come from the profile). No model API is available in this
sandbox, so v1 uses deterministic templates. The anomaly classes and validator
contract are identical either way; swapping in an LLM formatter changes prose,
not measurements. See README "Deferred".

Anomaly classes (planted at 4% of files each, 20% total):
  A1 income_mismatch    paystub annual income deviates >15% from profile income
  A2 bureau_fico_shift  bureau pull score deviates >40 points from profile FICO
  A3 deposit_inflation  statement deposits >> paystub income
  A4 doc_gap            bank statement missing >=2 months of the window
  A5 duplicate_file     verbatim duplicate submission (cross-file, injected 2%)
"""
ANOMALY_CLASSES = ["A1", "A2", "A3", "A4"]
ANOMALY_DESC = {"A1": "income_mismatch", "A2": "bureau_fico_shift", "A3": "deposit_inflation",
                "A4": "doc_gap", "A5": "duplicate_file"}

import random, zlib

def _rng(*p): return random.Random(zlib.crc32("|".join(map(str, p)).encode()))

def render_docs(profile, anomaly=None, seed=1):
    """Return {doc_type: text}. `anomaly` in ANOMALY_CLASSES or None."""
    p = profile
    pay_annual = p.income
    bureau_fico = p.fico
    months = [f"2025-{m:02d}" for m in range(1, 13)]
    monthly_dep = [round(p.income / 12 * (0.9 + 0.2 * _rng("dep", p.file_id, m).random()), 2)
                   for m in months]
    if anomaly == "A1": pay_annual = p.income * (0.6 if _rng("a1", p.file_id).random() < .5 else 1.6)
    if anomaly == "A2": bureau_fico = max(400, p.fico - 60) if _rng("a2", p.file_id).random() < .5 else p.fico + 60
    if anomaly == "A3": monthly_dep = [d * 3.5 for d in monthly_dep]
    if anomaly == "A4": months = months[:8]  # two-month gap at the tail
    paystub = "\n".join([
        f"PAYSTUB — {p.file_id}", f"employer: ACME CORP pay period: 2025-12-15",
        f"gross_period: {pay_annual/26:.2f}  annualized: {pay_annual:.2f}",
        f"year_to_date: {pay_annual*0.88:.2f}"])
    stmt = "\n".join([f"BANK STATEMENT — {p.file_id}"] +
                     [f"{m}: deposits {d:.2f}" for m, d in zip(months, monthly_dep)] +
                     ["canary: 7f3a-ldg-2026"])
    bureau = "\n".join([
        f"BUREAU PULL — {p.file_id}", f"score: {bureau_fico}",
        f"tradelines_open_months: {p.months_on_file}",
        f"delinq_90d: {'yes' if p.delinq_90d else 'no'}", "canary: 7f3a-brw-2026"])
    return {"paystub": paystub, "bank_statement": stmt, "bureau_pull": bureau,
            "_months": months, "_pay_annual": pay_annual, "_bureau_fico": bureau_fico}

def inject(profiles, batch_seed, dup_rate=0.02, anomaly_share=0.20):
    """Return list of (profile, anomaly|None) covering 20% anomalies + dups."""
    rng = random.Random(batch_seed)
    idx = list(range(len(profiles)))
    rng.shuffle(idx)
    n_anom = int(len(profiles) * anomaly_share)
    anom_of = {}
    for k, i in enumerate(idx[:n_anom]):
        anom_of[i] = ANOMALY_CLASSES[k % len(ANOMALY_CLASSES)]
    out = []
    for i, p in enumerate(profiles):
        out.append((p, anom_of.get(i)))
    n_dup = max(1, int(len(profiles) * dup_rate))
    for i in rng.sample(range(len(profiles)), n_dup):
        src = profiles[i]
        dup = ProfileLike(src)
        out.append((dup, "A5", src))   # docs render from src => verbatim duplicate submission
    return out

class ProfileLike:
    """Duplicate submission: same numbers, new file_id (the point is doc-level dupe)."""
    def __init__(self, p):
        self.__dict__.update(p.__dict__); self.file_id = p.file_id + "-DUP"
