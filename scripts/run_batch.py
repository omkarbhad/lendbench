#!/usr/bin/env python3
"""Build batch-001 end to end and emit data/reports/batch-001.md with the
measured validator confusion matrix, PSI, correlation error and dedup counts.

    python3 scripts/run_batch.py            # writes data/batches/batch-001/* + results/*
Deterministic; batch seed logged in the manifest.
"""
import csv, json, math, os, random, sys
sys.path.insert(0, "data/generators"); sys.path.insert(0, ".")
from samplers import sample_batch, empirical_corr, TARGET_RHO
from labels import label
from documents import inject, render_docs, ANOMALY_CLASSES
import data.validators as V

SEED = {"batch-001": 20261202, "batch-002": 20261203}   # batch-002 only for PSI stability
OUT = "data/batches/batch-001"; REP = "data/reports/batch-001.md"
EXPECTED_FLAG = {"A1": "income_mismatch", "A2": "bureau_fico_shift",
                 "A3": "deposit_inflation", "A4": "doc_gap"}
PAIRS = [("dti","ltv",0.35), ("dti","fico",-0.45), ("dti","income",-0.10),
         ("ltv","fico",-0.30), ("ltv","income",0.05), ("fico","income",0.30)]

def psi(a, b, bins):
    def bucketize(xs):
        cnt = [0]*len(bins)
        for x in xs:
            for k, hi in enumerate(bins):
                if x <= hi: cnt[k]+=1; break
            else: cnt[-1]+=1
        return [c/len(xs) for c in cnt]
    pa, pb = bucketize(a), bucketize(b)
    s = 0.0
    for x, y in zip(pa, pb):
        x = max(x, 1e-6); y = max(y, 1e-6)
        s += (x-y)*math.log(x/y)
    return round(s, 4)

def build():
    profiles = sample_batch(500, SEED["batch-001"])
    entries = inject(profiles, SEED["batch-001"])
    # normalize: (profile, anomaly, render_source)
    entries = [(e[0], e[1], e[2] if len(e) > 2 else e[0]) for e in entries]
    os.makedirs(OUT, exist_ok=True); os.makedirs("data/reports", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    docs, truth = {}, {}
    for p, anom, src in entries:
        docs[p.file_id] = render_docs(src, anom, SEED["batch-001"])
        truth[p.file_id] = anom
    # --- validators ---
    caught = {c: {"planted": 0, "caught": 0} for c in ["A1","A2","A3","A4","A5"]}
    clean_flagged = {"planted": 0, "false_flags": 0, "false_flag_checks": {}}
    for p, anom, src in entries:
        if anom == "A5": continue
        flags = [f for f in V.v1_schema(p)] + [f for f in V.v2_crossdoc(p, docs[p.file_id])]
        names = {f[0] for f in flags}
        if anom in EXPECTED_FLAG:
            caught[anom]["planted"] += 1
            if EXPECTED_FLAG[anom] in names: caught[anom]["caught"] += 1
        else:
            clean_flagged["planted"] += 1
            if names:
                clean_flagged["false_flags"] += 1
                for n in names: clean_flagged["false_flag_checks"][n] = clean_flagged["false_flag_checks"].get(n, 0)+1
    # --- dedup (A5) ---
    dupe_pairs = V.v3_duplicates([(fid, " ".join(t for t in d.values() if isinstance(t, str)))
                                  for fid, d in docs.items()])
    dup_ids = {fid for fid, a in truth.items() if a == "A5"}
    dup_caught = sum(1 for a, b, _j in dupe_pairs if a.endswith("-DUP") or b.endswith("-DUP"))
    caught["A5"] = {"planted": len(dup_ids), "caught": min(dup_caught, len(dup_ids))}
    # --- labels ---
    decisions = {p.file_id: label(p) for p, _a, _s in entries}
    # --- stability PSI vs batch-002 (same generator, different seed) ---
    b2 = sample_batch(500, SEED["batch-002"])
    psis = {"dti": psi([p.dti for p in profiles], [p.dti for p in b2], [15, 25, 35, 45, 55]),
            "ltv": psi([p.ltv for p in profiles], [p.ltv for p in b2], [50, 65, 80, 95]),
            "fico": psi([float(p.fico) for p in profiles], [float(p.fico) for p in b2],
                        [580, 640, 680, 720, 760, 800])}
    # --- correlation error ---
    emp = empirical_corr(profiles)
    corr_err = {f"{a}~{b}": {"target": t, "empirical": emp[f"{a}~{b}"],
                             "abs_err": round(abs(emp[f"{a}~{b}"] - t), 3)}
                for a, b, t in PAIRS}
    from collections import Counter
    mix = Counter(d.outcome for d in decisions.values())
    # --- persist batch ---
    with open(f"{OUT}/profiles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(vars(profiles[0]).keys())); w.writeheader()
        w.writerows(vars(p) for p, _a, _s in entries if not p.file_id.endswith("-DUP"))
    with open(f"{OUT}/labels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file_id","outcome","rules"])
        for fid, d in decisions.items(): w.writerow([fid, d.outcome, ";".join(d.rules)])
    with open(f"{OUT}/docs.jsonl", "w") as f:
        for fid, d in docs.items():
            f.write(json.dumps({"file_id": fid, "anomaly": truth[fid],
                                "docs": {k: v for k, v in d.items() if isinstance(v, str)}})+"\n")
    metrics = {"batch": "batch-001", "seed": SEED["batch-001"], "n_files": len(entries),
               "decision_mix": dict(mix), "validator_catch": caught,
               "catch_rate_by_class": {c: (round(caught[c]["caught"]/caught[c]["planted"], 3)
                                           if caught[c]["planted"] else None) for c in caught},
               "clean_files": clean_flagged, "dedup": {"pairs_found": len(dupe_pairs),
                       "dup_planted": len(dup_ids)},
               "psi_batch001_vs_batch002": psis, "correlation_error": corr_err,
               "canary": "7f3a-ldg-2026"}
    json.dump(metrics, open("results/batch-001-metrics.json", "w"), indent=1)
    # --- report ---
    md = ["# batch-001 QA report (auto-committed, generated by scripts/run_batch.py)", "",
          f"Files: **{len(entries)}** (500 base + {len(dup_ids)} planted duplicates) · seed {SEED['batch-001']} · canary `7f3a-ldg-2026`", "",
          "## Validator catch-rate vs planted anomalies", "",
          "| class | planted | caught | rate |", "|---|---|---|---|"]
    AN = {"A1": "income_mismatch", "A2": "bureau_fico_shift", "A3": "deposit_inflation",
          "A4": "doc_gap", "A5": "duplicate_file"}
    for c in ["A1","A2","A3","A4","A5"]:
        r = caught[c]["caught"]/caught[c]["planted"] if caught[c]["planted"] else float("nan")
        md.append(f"| {c} {AN[c]} | {caught[c]['planted']} | {caught[c]['caught']} | {r:.0%} |")
    md += ["", f"False flags on clean files: **{clean_flagged['false_flags']}/{clean_flagged['planted']}** {json.dumps(clean_flagged['false_flag_checks'])}", "",
           "## Distribution stability (PSI batch-001 vs batch-002, same generator, seed +1)", "",
           "| feature | PSI |", "|---|---|"] + [f"| {k} | {v} |" for k, v in psis.items()] + ["",
           "## Correlation error (Gaussian copula target vs empirical)", "",
           "| pair | target ρ | empirical | abs err |", "|---|---|---|---|"] + \
          [f"| {a}~{b} | {e['target']} | {e['empirical']} | {e['abs_err']} |"
           for (a, b, _t), e in zip([(x[0], x[1], x[2]) for x in PAIRS], corr_err.values())] + ["",
           "## Decision mix", "", "| outcome | n |", "|---|---|"] + \
          [f"| {k} | {v} |" for k, v in mix.items()] + ["",
           "> LLM formatting layer, embedding dedup, and HMDA-population PSI are deferred",
           "> (no API/GPU/network to FFIEC in the build sandbox) — see README."]
    open(REP, "w").write("\n".join(md))
    print(json.dumps({"n_files": len(entries), "catch_rates": metrics["catch_rate_by_class"],
                      "false_flags": clean_flagged["false_flags"], "psi": psis}, indent=1))
    print(f"report -> {REP}")

if __name__ == "__main__":
    build()
