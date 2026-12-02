#!/usr/bin/env python3
"""Generators/samplers — stratified borrower profiles via Gaussian copula, stdlib only.

Per (loan_type x occupancy) cell we hold target marginals (documented ASSUMED
targets — see data/schemas/README-note in SPEC; the real HMDA-estimated version
lives in data/adapters/hmda.py and has NOT been run here), draw correlated
latent normals with a Cholesky factor of the target correlation matrix, and
push marginals through the per-cell quantile specs. Deterministic: seed is
logged into the batch manifest.
"""
import math, random, zlib
from dataclasses import dataclass, asdict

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

def cholesky(a):
    n = len(a); l = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            s = sum(l[i][k]*l[j][k] for k in range(j))
            if i == j: l[i][j] = math.sqrt(a[i][i] - s)
            else: l[i][j] = (a[i][j] - s) / l[j][j]
    return l

def _rank_gauss(z):  # standard normal cdf
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def _quantile(u, pts):
    """piecewise-linear quantile: pts = [(q,p),...] with q in 0..1."""
    if u <= pts[0][0]: return pts[0][1]
    if u >= pts[-1][0]: return pts[-1][1]
    for (q0, p0), (q1, p1) in zip(pts, pts[1:]):
        if q0 <= u <= q1:
            return p0 + (p1 - p0) * (u - q0) / (q1 - q0)
    return pts[-1][1]

MARGINALS = {  # per-feature quantile anchors (documented assumptions, not HMDA-estimates)
    "dti":    [(0.00, 5.0), (0.25, 18.0), (0.50, 29.0), (0.75, 41.0), (0.95, 50.0)],
    "ltv":    [(0.00, 30.0), (0.25, 60.0), (0.50, 75.0), (0.75, 88.0), (0.95, 96.0)],
    "fico":   [(0.00, 520.0), (0.10, 580.0), (0.50, 700.0), (0.90, 790.0), (1.0, 850.0)],
    "income": [(0.00, 28000.0), (0.25, 52000.0), (0.50, 82000.0), (0.75, 140000.0), (1.0, 400000.0)],
    "stress": [(0.00, 0.0), (0.85, 0.0), (0.94, 1.0), (1.0, 1.0)],  # delinq_90d via cut
}

def sample_batch(n=500, seed=20261202):
    rng = random.Random(seed)
    L = cholesky(TARGET_RHO)
    cells = list(CELL_WEIGHTS); cums, acc = [], 0.0
    for c in cells: acc += CELL_WEIGHTS[c]; cums.append(acc)
    out = []
    for i in range(n):
        u = rng.random()
        cell = cells[next(k for k, cu in enumerate(cums) if u <= cu)]
        z = [rng.gauss(0, 1) for _ in range(5)]
        x = [sum(L[r][k] * z[k] for k in range(r + 1)) for r in range(5)]
        u5 = [ _rank_gauss(v) for v in x ]
        dti = _quantile(u5[0], MARGINALS["dti"])
        ltv = _quantile(u5[1], MARGINALS["ltv"])
        fico = int(_quantile(u5[2], MARGINALS["fico"]))
        income = _quantile(u5[3], MARGINALS["income"])
        delinq = _quantile(u5[4], MARGINALS["stress"]) > 0.5
        lt, occ = cell
        # property value & loan size scaled to loan type; investment second homes pricier
        base_pv = income * (3.2 + 1.6 * occ) * (0.7 + 1.1 * rng.random())
        pv = max(60000.0, round(base_pv, -3))
        amt = pv * ltv / 100.0 if lt != 4 else pv * min(ltv, 80) / 100.0
        thin = rng.random() < (0.05 + (0.15 if u5[2] < 0.25 else 0.0))
        out.append(Profile(f"LB-{i:04d}", lt, occ, round(dti, 1), round(ltv, 1),
                           max(520, min(850, fico)), round(income, 2), round(amt, 2),
                           pv, bool(delinq), thin, rng.randint(1, 6) if thin else rng.randint(24, 180)))
    return out

def empirical_corr(rows, keys=("dti", "ltv", "fico", "income")):
    """Pearson matrix over the named profile attrs (for correlation-error report)."""
    vals = {k: [getattr(r, k) for r in rows] for k in keys}
    def pearson(a, b):
        n = len(a); ma = sum(a)/n; mb = sum(b)/n
        cov = sum((x-ma)*(y-mb) for x, y in zip(a, b))
        va = sum((x-ma)**2 for x in a); vb = sum((y-mb)**2 for y in b)
        return cov / math.sqrt(va*vb) if va and vb else float("nan")
    return {f"{i}~{j}": round(pearson(vals[i], vals[j]), 3)
            for ii, i in enumerate(keys) for j in keys[ii+1:]}

if __name__ == "__main__":
    rows = sample_batch()
    print(f"{len(rows)} profiles, seedlogged 20261202", asdict(rows[0]))
