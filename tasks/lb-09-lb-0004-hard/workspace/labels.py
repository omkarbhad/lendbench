#!/usr/bin/env python3
"""Generators/labels — the written credit policy, deterministic, no LLM anywhere.

Approve iff DTI<=43 and LTV<=80 and FICO>=660 and no 90d delinquency.
LTV 80-95 with everything else eligible -> approve + mortgage insurance (MI).
FICO 620-659 otherwise eligible -> manual review. Thin file -> refer.
Anything else -> decline. Before those rules run, documents that contradict the
application beyond tolerance replace the stated value with the more conservative
documented one (D1 income -> DTI re-derived, D2 bureau score -> FICO); see
`label_file`. Every decision carries the rule-ids that fired, so
the label path is fully auditable. This module is the SINGLE source of truth:
the environment (env/tools.py) imports POLICY from here.
"""
from dataclasses import dataclass, field, replace

@dataclass
class Decision:
    file_id: str
    outcome: str                 # approve | approve_mi | manual_review | refer | decline
    rules: list = field(default_factory=list)

# precedence: L4 refer (thin file) > L1 approve > L2 approve+MI > L3 manual review > L5 decline
POLICY = [
    ("L4", "refer: thin file (<24 months on file)",
     lambda p: p.thin_file or p.months_on_file < 24, "refer"),
    ("L1", "approve: DTI<=43 and LTV<=80 and FICO>=660 and no 90d delinquency",
     lambda p: p.dti <= 43 and p.ltv <= 80 and p.fico >= 660 and not p.delinq_90d, "approve"),
    ("L2", "approve with MI: eligible on DTI/FICO/delinq, LTV 80-95",
     lambda p: p.dti <= 43 and 80 < p.ltv <= 95 and p.fico >= 660 and not p.delinq_90d, "approve_mi"),
    ("L3", "manual review: FICO 620-659, rest eligible on DTI/LTV/delinq",
     lambda p: p.dti <= 43 and p.ltv <= 95 and 620 <= p.fico < 660 and not p.delinq_90d, "manual_review"),
    ("L5", "decline: 90d delinquency or ratios beyond grid",
     lambda p: True, "decline"),
]
# document rules: applied to the profile BEFORE the outcome rules (label_file)
DOC_RULES = [
    ("D1", "documented income: if the paystub annualized income is more than 10% BELOW "
           "stated income, underwrite on the paystub income and re-derive DTI as "
           "stated_dti * stated_income / paystub_income"),
    ("D2", "documented score: if the bureau score is more than 25 points BELOW stated "
           "FICO, underwrite on the bureau score"),
]
RULE_INDEX = {rid: text for rid, text, _, _ in POLICY}
RULE_INDEX.update(dict(DOC_RULES))

def label(p) -> Decision:
    for rid, _desc, cond, outcome in POLICY:
        if cond(p):
            return Decision(p.file_id, outcome, [rid] + _context_rules(p))
    return Decision(p.file_id, "decline", ["L5"])

def documented_profile(p, docs):
    """Return (profile underwritten on documented values, doc rule ids applied)."""
    import os
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "validators.py")):
        import validators as V  # flat task-workspace layout
    else:
        from data import validators as V
    over = V.documented_overrides(p, docs)
    fired = (["D1"] if "income" in over else []) + (["D2"] if "fico" in over else [])
    return (replace(p, **over) if over else p), fired

def label_file(p, docs) -> Decision:
    """Policy label for a full file: document rules first, then POLICY."""
    q, fired = documented_profile(p, docs)
    d = label(q)
    return Decision(p.file_id, d.outcome, fired + d.rules)

def _context_rules(p):
    """informational flags that accompany a decision (never override it)."""
    ctx = []
    if p.dti > 43: ctx.append("F:dti_over_43")
    if p.ltv > 95: ctx.append("F:ltv_over_95")
    if p.fico < 620: ctx.append("F:fico_under_620")
    if p.delinq_90d: ctx.append("F:delinq_90d")
    if p.thin_file: ctx.append("F:thin_file")
    return ctx

if __name__ == "__main__":
    from collections import Counter
    from data.generators import samplers
    rows = samplers.sample_batch()
    ds = [label(p) for p in rows]
    print(Counter(d.outcome for d in ds))
