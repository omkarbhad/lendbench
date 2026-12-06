#!/usr/bin/env python3
"""Generators/samplers — borrower profiles via a Gaussian copula, stdlib only.

Each profile first draws a (loan_type x occupancy) cell from a fixed mixture
(`CELL_WEIGHTS`). The cell is NOT a stratification of the credit features: the
DTI/LTV/FICO/income marginals are shared across cells (documented ASSUMED
targets by default, or empirical marginals estimated from an HMDA-schema CSV via
`data/adapters/hmda.estimate_marginals`). The cell only scales property value
(occupancy) and caps the loan amount for open lines (loan_type); neither field
is a policy input, so the cell never reaches a label. Correlated latent normals
come from a Cholesky factor of the target correlation matrix and are pushed
through the quantile specs. Deterministic: the seed is logged in the batch
metrics.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

# latent order for the copula: [dti, ltv, fico, income, debt_stress]
TARGET_RHO = [
    [1.00, 0.35, -0.45, -0.10, 0.55],
    [0.35, 1.00, -0.30,  0.05, 0.25],
    [-0.45, -0.30, 1.00, 0.30, -0.50],
    [-0.10, 0.05, 0.30, 1.00, -0.15],
    [0.55, 0.25, -0.50, -0.15, 1.00],
]
LOAN_TYPES = {1: "purchase", 2: "rate_term_refi", 3: "cashout_refi", 4: "open_line"}
OCCUPANCIES = {1: "primary", 2: "second", 3: "investment"}
CELL_WEIGHTS = {  # origination-share mix per (loan_type, occupancy)
    (1, 1): 0.34, (1, 2): 0.04, (1, 3): 0.02,
    (2, 1): 0.30, (2, 2): 0.03, (2, 3): 0.02,
    (3, 1): 0.08, (3, 2): 0.01, (3, 3): 0.03,
    (4, 1): 0.06, (4, 2): 0.02, (4, 3): 0.05,
}


@dataclass
class Profile:
    file_id: str
    loan_type: int
    occupancy: int
    dti: float
    ltv: float
    fico: int
    income: float          # annual USD
    loan_amount: float
    property_value: float
    delinq_90d: bool       # any 90+ delinquency in past 24 months
    thin_file: bool        # < 4 tradelines / < 6 months history
    months_on_file: int


_BOOL_TRUE = ("true", "1", "yes")


def _as_bool(v: object) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in _BOOL_TRUE
    return bool(v)


def profile_from_row(row: Mapping[str, object]) -> Profile:
    """Build a Profile by field name from a CSV row or DB row (strings or numbers).

    The one place profiles are constructed from stored data; `loan_type` and
    `occupancy` default to 1 when the source does not carry them (the SQLite
    `files` table), since neither field is a policy input.
    """
    return Profile(
        file_id=str(row["file_id"]),
        loan_type=int(row.get("loan_type", 1) or 1),  # type: ignore[arg-type]
        occupancy=int(row.get("occupancy", 1) or 1),  # type: ignore[arg-type]
        dti=float(row["dti"]),  # type: ignore[arg-type]
        ltv=float(row["ltv"]),  # type: ignore[arg-type]
        fico=int(float(row["fico"])),  # type: ignore[arg-type]
        income=float(row["income"]),  # type: ignore[arg-type]
        loan_amount=float(row["loan_amount"]),  # type: ignore[arg-type]
        property_value=float(row["property_value"]),  # type: ignore[arg-type]
        delinq_90d=_as_bool(row["delinq_90d"]),
        thin_file=_as_bool(row["thin_file"]),
        months_on_file=int(row["months_on_file"]),  # type: ignore[arg-type]
    )


def cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(a)
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(l[i][k] * l[j][k] for k in range(j))
            if i == j:
                l[i][j] = math.sqrt(a[i][i] - s)
            else:
                l[i][j] = (a[i][j] - s) / l[j][j]
    return l


def _rank_gauss(z: float) -> float:  # standard normal cdf
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _quantile(u: float, pts: Sequence[tuple[float, float]]) -> float:
    """piecewise-linear quantile: pts = [(q,p),...] with q in 0..1."""
    if u <= pts[0][0]:
        return pts[0][1]
    if u >= pts[-1][0]:
        return pts[-1][1]
    for (q0, p0), (q1, p1) in zip(pts, pts[1:]):
        if q0 <= u <= q1:
            return p0 + (p1 - p0) * (u - q0) / (q1 - q0)
    return pts[-1][1]


MARGINALS: dict[str, list[tuple[float, float]]] = {
    # per-feature quantile anchors (documented assumptions, not HMDA-estimates)
    "dti":    [(0.00, 5.0), (0.25, 18.0), (0.50, 29.0), (0.75, 41.0), (0.95, 50.0)],
    "ltv":    [(0.00, 30.0), (0.25, 60.0), (0.50, 75.0), (0.75, 88.0), (0.95, 96.0)],
    "fico":   [(0.00, 520.0), (0.10, 580.0), (0.50, 700.0), (0.90, 790.0), (1.0, 850.0)],
    "income": [(0.00, 28000.0), (0.25, 52000.0), (0.50, 82000.0), (0.75, 140000.0), (1.0, 400000.0)],
    "stress": [(0.00, 0.0), (0.85, 0.0), (0.94, 1.0), (1.0, 1.0)],  # delinq_90d via cut
}


def sample_batch(
    n: int = 500,
    seed: int = 20261202,
    marginals: Mapping[str, Sequence[tuple[float, float]]] | None = None,
) -> list[Profile]:
    """Sample `n` borrower profiles deterministically.

    When `marginals` is None, uses the exact default `MARGINALS` table (preserving
    bit-for-bit `batch-001` reproducibility for seed 20261202). When `marginals` is
    supplied (e.g. from `data.adapters.hmda.estimate_marginals()`), any provided
    keys (`dti`, `ltv`, `fico`, `income`, `stress`) override the defaults.
    """
    active = dict(MARGINALS)
    if marginals:
        for k in ("dti", "ltv", "fico", "income", "stress"):
            if k in marginals and marginals[k]:
                active[k] = list(marginals[k])

    rng = random.Random(seed)
    L = cholesky(TARGET_RHO)
    cells = list(CELL_WEIGHTS)
    cums, acc = [], 0.0
    for c in cells:
        acc += CELL_WEIGHTS[c]
        cums.append(acc)
    out: list[Profile] = []
    for i in range(n):
        u = rng.random()
        cell = cells[next(k for k, cu in enumerate(cums) if u <= cu)]
        z = [rng.gauss(0, 1) for _ in range(5)]
        x = [sum(L[r][k] * z[k] for k in range(r + 1)) for r in range(5)]
        u5 = [_rank_gauss(v) for v in x]
        dti = _quantile(u5[0], active["dti"])
        ltv = _quantile(u5[1], active["ltv"])
        fico = int(_quantile(u5[2], active["fico"]))
        income = _quantile(u5[3], active["income"])
        delinq = _quantile(u5[4], active["stress"]) > 0.5
        lt, occ = cell
        # property value & loan size scaled to loan type; investment second homes pricier
        base_pv = income * (3.2 + 1.6 * occ) * (0.7 + 1.1 * rng.random())
        pv = max(60000.0, round(base_pv, -3))
        amt = pv * ltv / 100.0 if lt != 4 else pv * min(ltv, 80) / 100.0
        thin = rng.random() < (0.05 + (0.15 if u5[2] < 0.25 else 0.0))
        out.append(
            Profile(
                file_id=f"LB-{i:04d}",
                loan_type=lt,
                occupancy=occ,
                dti=round(dti, 1),
                ltv=round(ltv, 1),
                fico=max(520, min(850, fico)),
                income=round(income, 2),
                loan_amount=round(amt, 2),
                property_value=pv,
                delinq_90d=bool(delinq),
                thin_file=thin,
                months_on_file=rng.randint(1, 6) if thin else rng.randint(24, 180),
            )
        )
    return out


def empirical_corr(
    rows: Sequence[Profile],
    keys: Sequence[str] = ("dti", "ltv", "fico", "income"),
) -> dict[str, float]:
    """Pearson matrix over the named profile attrs (for correlation-error report)."""
    vals = {k: [getattr(r, k) for r in rows] for k in keys}

    def pearson(a: Sequence[float], b: Sequence[float]) -> float:
        n = len(a)
        ma = sum(a) / n
        mb = sum(b) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        va = sum((x - ma) ** 2 for x in a)
        vb = sum((y - mb) ** 2 for y in b)
        return cov / math.sqrt(va * vb) if va and vb else float("nan")

    return {
        f"{i}~{j}": round(pearson(vals[i], vals[j]), 3)
        for ii, i in enumerate(keys)
        for j in keys[ii + 1 :]
    }


if __name__ == "__main__":
    rows = sample_batch()
    print(f"{len(rows)} profiles, seedlogged 20261202", asdict(rows[0]))
