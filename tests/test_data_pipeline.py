from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from data import validators as V
from data.adapters import hmda
from data.generators import documents as D
from data.generators import labels as L
from data.generators import samplers as S

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_CSV = ROOT / "data" / "fixtures" / "hmda_sample.csv"


def _make_profile(**overrides) -> S.Profile:
    base = dict(
        file_id="LB-TEST",
        loan_type=1,
        occupancy=1,
        dti=30.0,
        ltv=75.0,
        fico=720,
        income=100000.0,
        loan_amount=225000.0,
        property_value=300000.0,
        delinq_90d=False,
        thin_file=False,
        months_on_file=60,
    )
    base.update(overrides)
    return S.Profile(**base)


def test_hmda_keep_fields_unique_and_disjoint_from_protected() -> None:
    assert len(hmda.KEEP_FIELDS) == len(set(hmda.KEEP_FIELDS)), "duplicate entry in KEEP_FIELDS"
    assert not (set(hmda.KEEP_FIELDS) & set(hmda.PROTECTED))


def test_hmda_estimate_marginals_drops_protected_and_computes_targets() -> None:
    marginals = hmda.estimate_marginals(str(FIXTURE_CSV))
    expected_keys = {"dti", "ltv", "income", "loan_amount", "property_value"}
    assert set(marginals) == expected_keys  # public LAR has no credit score -> no fico
    # public-LAR encodings: binned DTI -> bin midpoints, income in thousands -> dollars
    assert min(v for _, v in marginals["dti"]) >= 15.0
    assert marginals["income"][0][1] >= 10000.0
    assert not (set(marginals.keys()) & set(hmda.PROTECTED))
    for feat in expected_keys:
        pts = marginals[feat]
        assert pts[0][0] == 0.0 and pts[-1][0] == 1.0
        vals = [v for _, v in pts]
        assert vals == sorted(vals), f"non-monotonic quantiles for {feat}"


def test_hmda_public_lar_parsers_and_fixture_columns() -> None:
    assert hmda._dti("20%-<30%") == 25.0 and hmda._dti(">60%") == 65.0
    assert hmda._dti("42") == 42.0 and hmda._dti("Exempt") is None and hmda._dti("NA") is None
    assert hmda._income("95") == 95000.0 and hmda._income("-3") is None
    header = FIXTURE_CSV.read_text().splitlines()[0].split(",")
    assert "debt_to_income_ratio" in header and "combined_loan_to_value_ratio" in header
    assert "credit_score" not in header and "debt_to_income" not in header
    assert set(header) & set(hmda.PROTECTED)  # fixture does carry protected columns ...
    assert set(header) - set(hmda.PROTECTED) <= set(hmda.KEEP_FIELDS)


def test_hmda_protected_leak_raises_not_asserts(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(hmda, "_PROTECTED_SET", frozenset(["dti"]))
    with pytest.raises(hmda.ProtectedAttributeError):
        hmda.estimate_marginals(str(FIXTURE_CSV))


def test_profile_from_row_keyword_constructor() -> None:
    row = {"file_id": "X", "dti": "30.5", "ltv": "70", "fico": "700", "income": "1",
           "loan_amount": "2", "property_value": "3", "delinq_90d": "False",
           "thin_file": "True", "months_on_file": "5"}
    p = S.profile_from_row(row)
    assert (p.loan_type, p.occupancy, p.dti, p.fico, p.thin_file, p.delinq_90d) == (1, 1, 30.5, 700, True, False)
    assert S.profile_from_row({**row, "loan_type": "3", "occupancy": 2}).loan_type == 3


def test_psi_has_overflow_bin() -> None:
    from scripts.run_batch import psi
    a = [1.0] * 50 + [5.0] * 50
    assert psi(a, a, [2, 4]) == 0.0
    # mass moving from the last edge's bucket to beyond it is visible only with an overflow bin
    assert psi([3.0] * 100, [10.0] * 100, [2, 4]) > 1.0


def test_label_file_uses_conservative_documented_values() -> None:
    p = _make_profile(dti=36.0, income=100000.0, fico=720)
    docs = D.render_docs(p)
    assert L.label_file(p, docs).outcome == "approve"
    low_pay = D.render_docs(S.Profile(**{**vars(p), "income": 60000.0}))
    d = L.label_file(p, {**docs, "paystub": low_pay["paystub"]})
    assert d.outcome == "decline" and d.rules[0] == "D1"
    high_pay = D.render_docs(S.Profile(**{**vars(p), "income": 160000.0}))
    assert L.label_file(p, {**docs, "paystub": high_pay["paystub"]}).outcome == "approve"
    low_score = D.render_docs(S.Profile(**{**vars(p), "fico": 640}))
    d = L.label_file(p, {**docs, "bureau_pull": low_score["bureau_pull"]})
    assert d.outcome == "manual_review" and d.rules[0] == "D2"


def test_samplers_deterministic_default_and_hmda_seeded() -> None:
    a = S.sample_batch(20, seed=20261202)
    b = S.sample_batch(20, seed=20261202)
    assert a == b

    marginals = hmda.estimate_marginals(str(FIXTURE_CSV))
    h1 = S.sample_batch(20, seed=20261202, marginals=marginals)
    h2 = S.sample_batch(20, seed=20261202, marginals=marginals)
    assert h1 == h2
    assert h1 != a


@pytest.mark.parametrize(
    "overrides,expected",
    [
        # L4 refer (highest precedence — thin file or <24 months)
        ({"thin_file": True, "dti": 20.0, "ltv": 60.0, "fico": 800}, "refer"),
        ({"thin_file": False, "months_on_file": 23, "fico": 800}, "refer"),
        # L1 approve boundaries
        ({"dti": 43.0, "ltv": 80.0, "fico": 660, "delinq_90d": False, "months_on_file": 24}, "approve"),
        # L2 approve_mi boundaries (80 < ltv <= 95)
        ({"dti": 43.0, "ltv": 80.1, "fico": 660, "delinq_90d": False}, "approve_mi"),
        ({"dti": 43.0, "ltv": 95.0, "fico": 660, "delinq_90d": False}, "approve_mi"),
        # L3 manual_review boundaries (620 <= fico < 660)
        ({"dti": 43.0, "ltv": 95.0, "fico": 620, "delinq_90d": False}, "manual_review"),
        ({"dti": 43.0, "ltv": 75.0, "fico": 659, "delinq_90d": False}, "manual_review"),
        # L5 decline boundaries
        ({"dti": 43.1, "ltv": 70.0, "fico": 750, "delinq_90d": False}, "decline"),
        ({"dti": 30.0, "ltv": 95.1, "fico": 750, "delinq_90d": False}, "decline"),
        ({"dti": 30.0, "ltv": 70.0, "fico": 619, "delinq_90d": False}, "decline"),
        ({"dti": 25.0, "ltv": 70.0, "fico": 780, "delinq_90d": True}, "decline"),
    ],
)
def test_policy_boundaries(overrides: dict, expected: str) -> None:
    prof = _make_profile(**overrides)
    dec = L.label(prof)
    assert dec.outcome == expected


def test_template_and_mocked_openai_document_authors() -> None:
    prof = _make_profile()
    tmpl = D.TemplateDocumentAuthor()
    baseline = tmpl.render(prof, anomaly=None)
    assert D.CANARY_LEDGER in baseline["bank_statement"]
    assert D.CANARY_BUREAU in baseline["bureau_pull"]

    # Mocked OpenAI author that preserves all numeric facts & canaries succeeds
    def good_transport(prompt: str) -> dict[str, str]:
        data = json.loads(prompt)
        return {
            "paystub": "Verified statement.\n" + data["paystub"],
            "bank_statement": "Account ledger.\n" + data["bank_statement"],
            "bureau_pull": "Credit bureau report.\n" + data["bureau_pull"],
        }

    ok_author = D.OpenAIDocumentAuthor(transport=good_transport)
    rendered = D.render_docs(prof, anomaly=None, author=ok_author)
    assert rendered["paystub"].startswith("Verified statement.")
    assert V.v2_crossdoc(prof, rendered) == []

    # Mocked OpenAI author that drifts annualized income MUST raise ValueError
    def drifted_income_transport(prompt: str) -> dict[str, str]:
        data = json.loads(prompt)
        return {
            "paystub": data["paystub"].replace(f"{prof.income:.2f}", "999999.00"),
            "bank_statement": data["bank_statement"],
            "bureau_pull": data["bureau_pull"],
        }

    bad_income = D.OpenAIDocumentAuthor(transport=drifted_income_transport)
    with pytest.raises(ValueError, match="annualized drift"):
        bad_income.render(prof, anomaly=None)

    # Mocked OpenAI author that drops canary MUST raise ValueError
    def dropped_canary_transport(prompt: str) -> dict[str, str]:
        data = json.loads(prompt)
        return {
            "paystub": data["paystub"],
            "bank_statement": data["bank_statement"].replace(D.CANARY_LEDGER, "redacted"),
            "bureau_pull": data["bureau_pull"],
        }

    bad_canary = D.OpenAIDocumentAuthor(transport=dropped_canary_transport)
    with pytest.raises(ValueError, match="canary"):
        bad_canary.render(prof, anomaly=None)


def test_validators_catch_a1_to_a5_and_zero_false_flags_on_clean() -> None:
    # Clean profiles produce zero v1/v2 flags
    clean_profiles = S.sample_batch(25, seed=12345)
    for prof in clean_profiles:
        docs = D.render_docs(prof, anomaly=None)
        assert V.v1_schema(prof) == []
        assert V.v2_crossdoc(prof, docs) == []

    # Planted anomalies A1-A4 each trigger their expected cross-doc check
    prof = _make_profile()
    expected_flag = {
        "A1": "income_mismatch",
        "A2": "bureau_fico_shift",
        "A3": "deposit_inflation",
        "A4": "doc_gap",
    }
    for code, check_name in expected_flag.items():
        docs = D.render_docs(prof, anomaly=code)
        found = {f[0] for f in V.v2_crossdoc(prof, docs)}
        assert check_name in found, f"expected {check_name} for {code}, got {found}"

    # Planted A5 verbatim duplicate triggers v3_duplicates
    dup = D.ProfileLike(prof)
    d1 = D.render_docs(prof, anomaly=None)
    d2 = D.render_docs(prof, anomaly=None)
    c1 = " ".join(v for v in d1.values() if isinstance(v, str))
    c2 = " ".join(v for v in d2.values() if isinstance(v, str))
    pairs = V.v3_duplicates([(prof.file_id, c1), (dup.file_id, c2)])
    assert len(pairs) == 1
    assert pairs[0][0] == prof.file_id and pairs[0][1] == dup.file_id
