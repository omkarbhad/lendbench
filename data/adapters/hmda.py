#!/usr/bin/env python3
"""HMDA adapter — streams FFIEC modified LAR, keeps the 28 fields the generator
conditions on, holds protected attributes OUT of the generation path (fairness
reports only). NOT RUN in the build sandbox: the national file is multi-GB and
FFIEC endpoints were unreachable from the arm64 Docker sandbox used for batch-001
(probe results in repo history). Run it on a machine with bandwidth:

    python3 data/adapters/hmda.py --year 2024 --prefix us --out data/hmda/

Output is consumed by samplers.py as the estimation source for per-cell
marginals + copula rho; until then samplers.py uses documented target values.
"""
import argparse, csv, io, json, os, urllib.request, zipfile

BASE = "https://ffiec.cfpb.gov/data-browser/data/{year}/national/modified-lar?format=csv.zip"
KEEP_FIELDS = [  # 28 fields, generation-eligible only
    "loan_type", "occupancy_type", "loan_amount", "property_value", "action_taken",
    "state", "county_name", "census_tract", "credit_score", "first_lien",
    "loan_term", "intro_rate_period", "debt_to_income", "combined_loan_to_value",
    "interest_rate", "monthly_payment_for_mortgagor", "total_loan_costs",
    "origination_charges", "adjustable_rate_period", "prepayment_penalty_term",
    "prepayment_penalty_cost", "rate_spread", "hoepa_flag", "lien_status",
    "total_units", "affordable_unit_count", "construction_period", "occupancy_type",
]
PROTECTED = ["race_median", "ethnicity_median", "minority_population", "median_age",
             "median_income", "population", "occupancy_median", "housing_median_age",
             "race", "ethnicity", "sex", "age"]  # fairness-report-only; never fed to samplers

def stream(year, out_dir, max_rows=None):
    os.makedirs(out_dir, exist_ok=True)
    url = BASE.format(year=year)
    req = urllib.request.Request(url, headers={"User-Agent": "lendbench/0.1"})
    tmp = os.path.join(out_dir, f"mlar-{year}.csv")
    n = 0
    with urllib.request.urlopen(req) as r, open(tmp + ".zip", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(tmp + ".zip") as zf:
        name = zf.namelist()[0]
        with zf.open(name) as raw, open(tmp, "w", newline="") as out:
            rd = csv.DictReader(io.TextIOWrapper(raw, "utf-8"))
            cols = [c for c in rd.fieldnames if c in KEEP_FIELDS]
            w = csv.DictWriter(out, fieldnames=cols); w.writeheader()
            for row in rd:
                if max_rows and n >= max_rows: break
                w.writerow({c: row.get(c, "") for c in cols}); n += 1
                if n % 100_000 == 0: print(f"streamed {n}", flush=True)
    json.dump({"year": year, "rows": n, "fields": cols, "protected_dropped": PROTECTED},
              open(tmp + ".manifest.json", "w"), indent=1)
    return n

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--prefix", default="us")
    ap.add_argument("--out", default="data/hmda")
    ap.add_argument("--max-rows", type=int, default=None)
    a = ap.parse_args()
    print(stream(a.year, a.out, a.max_rows))
