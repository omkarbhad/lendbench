#!/usr/bin/env python3
"""Validators — deterministic cross-document checks over a batch.

V1 schema: required fields, sane ranges.
V2 cross-doc recompute: paystub-vs-profile income (±10%), bureau-vs-profile
   score (±25), deposit/income ratio, statement month coverage.
V3 duplicate detection: token-shingle Jaccard >= 0.97 across file doc-texts
   (embedding dedup >=0.97 from the plan is DEFERRED: no embedding API here;
   shingles catch planted verbatim dupes exactly as intended).
Every flag records (file_id, check, observed) so the batch report can build a
catch-rate confusion matrix against the planted anomaly classes.
"""
import re

INCOME_TOLERANCE = 0.10   # paystub vs stated income, relative
FICO_TOLERANCE = 25       # bureau vs stated score, points


def doc_facts(docs):
    """Parse the numeric facts the policy and checks use out of the document texts.

    Returns {"pay_annual": float|None, "bureau_fico": int|None,
    "deposits": [float], "statement_months": int}. Missing docs parse as None/empty.
    """
    pay = re.search(r"annualized: ([\d.]+)", docs.get("paystub") or "")
    bureau = re.search(r"score: (\d+)", docs.get("bureau_pull") or "")
    stmt = docs.get("bank_statement") or ""
    return {
        "pay_annual": float(pay.group(1)) if pay else None,
        "bureau_fico": int(bureau.group(1)) if bureau else None,
        "deposits": [float(m) for m in re.findall(r"deposits ([\d.]+)", stmt)],
        "statement_months": len(re.findall(r"2025-\d\d: deposits", stmt)),
    }


def documented_overrides(p, docs):
    """Profile fields the documents contradict beyond tolerance, with the value
    the policy must underwrite on (the more conservative of stated vs documented).

    Income below the stated figure re-derives DTI from the same monthly debt;
    a bureau score below the stated FICO replaces it. Documents that show MORE
    income or a HIGHER score never improve the file.
    """
    f = doc_facts(docs)
    out = {}
    pay = f["pay_annual"]
    if pay and p.income > 0 and (p.income - pay) / p.income > INCOME_TOLERANCE:
        out["income"] = round(pay, 2)
        out["dti"] = round(p.dti * p.income / pay, 1)
    bureau = f["bureau_fico"]
    if bureau is not None and p.fico - bureau > FICO_TOLERANCE:
        out["fico"] = bureau
    return out


def shingles(text, k=8):
    toks = re.findall(r"[a-z0-9$%.]+", text.lower())
    return set(tuple(toks[i:i+k]) for i in range(max(1, len(toks)-k+1)))

def v1_schema(p):
    flags = []
    if not (0 < p.dti < 100): flags.append(("dti_range", p.dti))
    if not (0 < p.ltv < 120): flags.append(("ltv_range", p.ltv))
    if not (300 <= p.fico <= 850): flags.append(("fico_range", p.fico))
    if p.income <= 0 or p.loan_amount <= 0 or p.property_value <= 0:
        flags.append(("nonpositive_amounts", None))
    return flags

def v2_crossdoc(p, docs):
    flags = []
    f = doc_facts(docs)
    pay, bureau, deps = f["pay_annual"], f["bureau_fico"], f["deposits"]
    if pay is None or bureau is None:
        return [("missing_document", None)]
    if abs(pay - p.income) / p.income > INCOME_TOLERANCE:
        flags.append(("income_mismatch", round(abs(pay - p.income) / p.income, 3)))
    if abs(bureau - p.fico) > FICO_TOLERANCE:
        flags.append(("bureau_fico_shift", bureau - p.fico))
    if deps and sum(deps)/12 > pay/12 * 1.8:
        flags.append(("deposit_inflation", round(sum(deps)/pay, 2)))
    n_months = f["statement_months"]
    if n_months <= 10:
        flags.append(("doc_gap", n_months))
    return flags

def v3_duplicates(entries):
    """entries: list of (file_id, combined_doc_text). Returns dupe pairs found."""
    sh = [(fid, shingles(t)) for fid, t in entries]
    pairs = []
    for i in range(len(sh)):
        for j in range(i+1, len(sh)):
            a, b = sh[i][1], sh[j][1]
            if not a or not b: continue
            jac = len(a & b) / len(a | b)
            if jac >= 0.97: pairs.append((sh[i][0], sh[j][0], round(jac, 3)))
    return pairs
