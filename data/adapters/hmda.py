#!/usr/bin/env python3
"""HMDA adapter — reads the FFIEC public loan-level LAR CSV (Snapshot National
Loan-Level Dataset / Data Browser CSV), keeps generation-eligible fields only,
and holds protected attributes OUT of the generation path.

Field names follow the public LAR data-field spec
(ffiec.cfpb.gov/documentation/publications/loan-level-datasets/lar-data-fields):
  debt_to_income_ratio         BINNED string: "<20%", "20%-<30%", "30%-<36%",
                               "36".."49" (exact), "50%-60%", ">60%", NA, Exempt
  combined_loan_to_value_ratio numeric percent
  income                       gross annual income in THOUSANDS of dollars
  loan_amount, property_value  dollars (binned to $10k midpoints in the public file)
There is NO credit score in the public LAR (only `applicant_credit_score_type`, the
scoring model), so `estimate_marginals` never returns a `fico` target and the
sampler keeps its documented FICO assumption.

Status: `estimate_marginals` is exercised offline on the SYNTHETIC fixture
`data/fixtures/hmda_sample.csv` (same column names/encodings, made-up rows). It
has not been run on a real FFIEC download in this repo; `stream` needs a URL you
take from the FFIEC snapshot page (multi-GB file).

    python3 data/adapters/hmda.py --url <snapshot csv.zip url> --out data/hmda/
    python3 data/adapters/hmda.py --estimate data/hmda/lar.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.request
import zipfile
from typing import Iterable

DOWNLOAD_TIMEOUT_S = 60  # per socket operation (connect / each read)
KEEP_FIELDS: list[str] = [  # generation-eligible public LAR fields (unique)
    "activity_year", "loan_type", "loan_purpose", "occupancy_type", "lien_status",
    "loan_amount", "property_value", "action_taken", "state_code", "county_code",
    "census_tract", "combined_loan_to_value_ratio", "debt_to_income_ratio", "income",
    "interest_rate", "rate_spread", "hoepa_status", "total_loan_costs",
    "origination_charges", "loan_term", "intro_rate_period", "prepayment_penalty_term",
    "negative_amortization", "interest_only_payment", "balloon_payment",
    "construction_method", "total_units", "applicant_credit_score_type",
]
PROTECTED: list[str] = [  # fairness-report-only; never fed to samplers
    "derived_race", "derived_ethnicity", "derived_sex",
    *[f"applicant_race-{i}" for i in range(1, 6)],
    *[f"co-applicant_race-{i}" for i in range(1, 6)],
    *[f"applicant_ethnicity-{i}" for i in range(1, 6)],
    *[f"co-applicant_ethnicity-{i}" for i in range(1, 6)],
    "applicant_race_observed", "co-applicant_race_observed",
    "applicant_ethnicity_observed", "co-applicant_ethnicity_observed",
    "applicant_sex", "co-applicant_sex", "applicant_sex_observed", "co-applicant_sex_observed",
    "applicant_age", "co-applicant_age", "applicant_age_above_62", "co-applicant_age_above_62",
    "tract_minority_population_percent", "tract_population", "ffiec_msa_md_median_family_income",
    "tract_to_msa_income_percentage", "tract_owner_occupied_units",
    "tract_one_to_four_family_homes", "tract_median_age_of_housing_units",
]

_PROTECTED_SET = frozenset(PROTECTED)
_KEEP_SET = frozenset(KEEP_FIELDS)


class ProtectedAttributeError(ValueError):
    """A protected attribute reached a generation target."""


def _dti(raw: str | None) -> float | None:
    """Binned public-LAR DTI -> representative percent (bin midpoint)."""
    if raw is None:
        return None
    s = raw.strip().replace(" ", "")
    bins = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}
    if s in bins:
        return bins[s]
    return _parse_float(s)


def _income(raw: str | None) -> float | None:
    v = _parse_float(raw)
    return v * 1000.0 if v is not None and v > 0 else None  # thousands -> dollars


_DEFAULT_QUANTILES: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 0.95, 1.0)


def _empirical_quantiles(
    values: list[float],
    qs: Iterable[float] = _DEFAULT_QUANTILES,
) -> list[tuple[float, float]]:
    if not values:
        raise ValueError("cannot compute quantiles on empty series")
    xs = sorted(values)
    n = len(xs)
    pts: list[tuple[float, float]] = []
    for q in qs:
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        val = xs[lo] + frac * (xs[hi] - xs[lo])
        pts.append((float(q), round(val, 2)))
    return pts


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in ("na", "exempt", "null", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


_MARGINAL_COLUMN_MAP = {  # public LAR column -> (generator feature, parser)
    "debt_to_income_ratio": ("dti", _dti),
    "combined_loan_to_value_ratio": ("ltv", _parse_float),
    "income": ("income", _income),
    "loan_amount": ("loan_amount", _parse_float),
    "property_value": ("property_value", _parse_float),
}


def estimate_marginals(csv_path: str) -> dict[str, list[tuple[float, float]]]:
    """Read a public-LAR-schema CSV, enforce the PROTECTED drop-list, and compute
    empirical quantile anchors for dti, ltv, income, loan_amount and
    property_value (no fico: the public LAR has no credit score).
    """
    collected: dict[str, list[float]] = {feat: [] for feat, _ in _MARGINAL_COLUMN_MAP.values()}
    with open(csv_path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if not rd.fieldnames:
            raise ValueError(f"empty or headerless CSV: {csv_path}")
        # Explicitly filter out protected columns before reading values.
        allowed_cols = [
            c for c in rd.fieldnames if c in _KEEP_SET and c not in _PROTECTED_SET
        ]
        active_map = {
            col: spec for col, spec in _MARGINAL_COLUMN_MAP.items() if col in allowed_cols
        }
        for row in rd:
            for col, (feat, parse) in active_map.items():
                val = parse(row.get(col))
                if val is not None:
                    collected[feat].append(val)

    out: dict[str, list[tuple[float, float]]] = {}
    for feat, vals in collected.items():
        if vals:
            out[feat] = _empirical_quantiles(vals)
    # Invariant (not an assert: it must hold under python -O too).
    leaked = _PROTECTED_SET & set(out.keys())
    if leaked:
        raise ProtectedAttributeError(f"protected attribute(s) in marginals: {sorted(leaked)}")
    return out


def stream(url: str, out_dir: str, max_rows: int | None = None,
           timeout: float = DOWNLOAD_TIMEOUT_S) -> int:
    """Download a public LAR csv.zip from `url`, keep KEEP_FIELDS minus PROTECTED."""
    os.makedirs(out_dir, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "lendbench-hmda-adapter"})
    tmp = os.path.join(out_dir, "lar.csv")
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp + ".zip", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(tmp + ".zip") as zf:
        name = zf.namelist()[0]
        with zf.open(name) as raw, open(tmp, "w", newline="", encoding="utf-8") as out:
            rd = csv.DictReader(io.TextIOWrapper(raw, "utf-8"))
            cols = [
                c for c in (rd.fieldnames or [])
                if c in _KEEP_SET and c not in _PROTECTED_SET
            ]
            w = csv.DictWriter(out, fieldnames=cols)
            w.writeheader()
            for row in rd:
                if max_rows and n >= max_rows:
                    break
                w.writerow({c: row.get(c, "") for c in cols})
                n += 1
                if n % 100_000 == 0:
                    print(f"streamed {n}", flush=True)
    with open(tmp + ".manifest.json", "w", encoding="utf-8") as mf:
        json.dump(
            {"source_url": url, "rows": n, "fields": cols, "protected_dropped": PROTECTED},
            mf,
            indent=1,
        )
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HMDA public LAR adapter and marginal estimator.")
    ap.add_argument("--url", default=None,
                    help="csv.zip URL from ffiec.cfpb.gov/data-publication/snapshot-national-loan-level-dataset")
    ap.add_argument("--out", default="data/hmda")
    ap.add_argument("--timeout", type=float, default=DOWNLOAD_TIMEOUT_S)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--estimate", default=None, help="Path to local HMDA-schema CSV to estimate marginals")
    a = ap.parse_args()
    if a.estimate:
        print(json.dumps(estimate_marginals(a.estimate), indent=2))
    elif a.url:
        print(stream(a.url, a.out, a.max_rows, a.timeout))
    else:
        ap.error("pass --estimate <csv> or --url <snapshot csv.zip url>")
