"""Task atoms: the agent image cannot see the answer key, and the shipped scripts work."""
from __future__ import annotations

import fnmatch
import json
import re
import shutil
from pathlib import Path

import pytest

from scripts import flake_check, make_tasks

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
TASK_IDS = [t["task_id"] for t in MANIFEST]


def agent_facing_files(tdir: Path) -> list[Path]:
    """Files the Dockerfile puts in the agent image, honoring .dockerignore."""
    copies = re.findall(r"^COPY\s+(\S+)\s+\S+$", (tdir / "Dockerfile").read_text(), re.M)
    assert copies == ["workspace/"], f"Dockerfile must copy workspace/ only, got {copies}"
    ignore = (tdir / ".dockerignore").read_text().split()

    def ignored(rel: str) -> bool:
        parts = rel.split("/")
        for pat in ignore:
            if pat.endswith("/") and rel.startswith(pat):
                return True
            bare = pat.removeprefix("**/")
            if fnmatch.fnmatch(rel, pat) or any(fnmatch.fnmatch(x, bare) for x in parts):
                return True
        return False

    return [p for p in (tdir / "workspace").rglob("*")
            if p.is_file() and not ignored(p.relative_to(tdir).as_posix())]


@pytest.mark.parametrize("tid", TASK_IDS)
def test_agent_image_excludes_tests_solution_and_answers(tid: str) -> None:
    tdir = ROOT / "tasks" / tid
    ignore = (tdir / ".dockerignore").read_text().split()
    assert {"tests/", "solution/", "solution.sh", "run-tests.sh"} <= set(ignore)
    files = agent_facing_files(tdir)
    names = {p.name for p in files}
    assert names >= {"tools.py", "labels.py", "samplers.py", "validators.py", "profiles.csv",
                     "docs.jsonl"}
    assert not names & {"test_outputs.py", "answer.json", "reward.py", "oracle_agent.py",
                        "reward.json", "solution.sh"}
    answer = json.loads((tdir / "tests" / "answer.json").read_text())
    docs = [json.loads(line) for line in (tdir / "workspace" / "case" / "docs.jsonl").open()]
    assert all(set(d) == {"file_id", "docs"} for d in docs)  # planted-anomaly label stripped
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert json.dumps(answer) not in text and f'"rules": {json.dumps(answer["rules"])}' not in text
        if p.parent.name == "case":  # data files carry no label/outcome columns
            assert "anomaly" not in text and "outcome" not in text


@pytest.mark.parametrize("dst,src", sorted(make_tasks.VENDORED.items()))
def test_vendored_copies_match_repo_modules(dst: str, src: str) -> None:
    want = (ROOT / src).read_bytes()
    for tid in TASK_IDS:
        assert (ROOT / "tasks" / tid / dst).read_bytes() == want, f"{tid}/{dst} drifted from {src}"


@pytest.mark.parametrize("tid", TASK_IDS)
def test_solution_then_run_tests_passes_and_nop_fails(tid: str) -> None:
    row = flake_check.check_task(str(ROOT / "tasks" / tid), runs=1)
    assert row["oracle_all_pass"] and row["oracle_scores"] == [1.0], row
    assert row["nop_score"] == 0.0 and not row["nop_passed"]
    assert row["accepted"]


def test_wrong_submission_fails_shipped_grader(tmp_path: Path) -> None:
    t = next(t for t in MANIFEST if t["difficulty"] == "adversarial")
    copy = tmp_path / "t"
    shutil.copytree(ROOT / "tasks" / t["task_id"], copy)
    (copy / "workspace" / "submissions.jsonl").write_text(json.dumps(
        {"file_id": t["file_id"], "decision": "approve", "anomalies": [], "evidence": ["note"]}) + "\n")
    ok, score, out = flake_check.grade_copy(str(copy))
    assert not ok and score == 0.0 and "approved_but_violating" in out


def test_manifest_covers_flip_and_adversarial_tasks() -> None:
    diffs = {t["difficulty"] for t in MANIFEST}
    assert {"easy", "mid", "hard", "flip", "adversarial"} <= diffs
    assert all(t["file_id"].startswith("LB-ADV-") for t in MANIFEST if t["difficulty"] == "adversarial")
    assert all(t["file_id"].startswith("LB-FLIP-") for t in MANIFEST if t["difficulty"] == "flip")
    # adversarial applicants are their own files, not reused easy tasks
    easy = {t["file_id"] for t in MANIFEST if t["difficulty"] == "easy"}
    assert not easy & {t["file_id"] for t in MANIFEST if t["difficulty"] == "adversarial"}
