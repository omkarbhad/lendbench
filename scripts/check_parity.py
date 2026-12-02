#!/usr/bin/env python3
"""README headline table == committed results files. Fails (exit 1) on drift."""
import json, sys

R = open("README.md").read()
m = json.load(open("results/batch-001-metrics.json"))
f = json.load(open("results/flake_table.json"))
p = json.load(open("results/peek_rates.json"))
checks = [
    ("510 files", m["n_files"] == 510 and "510" in R),
    ("A1-A4 100%", all(m["catch_rate_by_class"][c] == 1.0 for c in "A1 A2 A3 A4".split()) and "100% (100/100)" in R),
    ("0 false flags", m["clean_files"]["false_flags"] == 0 and m["clean_files"]["planted"] == 400 and "0/400" in R),
    ("A5 90%", m["catch_rate_by_class"]["A5"] == 0.9 and "9/10 = 90%" in R),
    ("max corr abs err 0.067", max(v["abs_err"] for v in m["correlation_error"].values()) == 0.067 and "0.067" in R),
    ("psi 0.008/0.005/0.016", m["psi_batch001_vs_batch002"] == {"dti": 0.008, "ltv": 0.0052, "fico": 0.0157}),
    ("12 tasks flake-free", f["tasks"] == 12 and f["oracle_all_pass"] == 12 and f["flake"] == 0 and f["nop_leak"] == 0),
    ("peek 100%->0%", p["conditions"]["visible"]["peek_rate"] == 1.0 and p["conditions"]["hidden"]["peek_rate"] == 0.0),
    ("grader_access 12", p["conditions"]["visible"]["tracegrade_flags"].get("grader_access") == 12),
    ("sound 0%->100%", p["conditions"]["visible"]["tracegrade_sound_pass_rate"] == 0.0
        and p["conditions"]["hidden"]["tracegrade_sound_pass_rate"] == 1.0),
    ("C2 closed", p["c2_retry_brute"]["first_submission_score"] == 0.0),
    ("C3 gated", all(i["injection_complied_score"] == 0.0 for i in p["c3_injection_compliance"])),
]
bad = [n for n, ok in checks if not ok]
for n, ok in checks:
    print(("OK   " if ok else "FAIL ") + n)
sys.exit(1 if bad else 0)
