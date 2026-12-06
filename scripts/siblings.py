#!/usr/bin/env python3
"""Cross-repo contract with the sibling repos tracegrade and judgemeter.

LendBench only talks to them by subprocess and reads their JSON output. Each
output must carry a top-level "schema" field naming the version we parse:
  tracegrade  <out>/trace_audit.json  "schema": "tracegrade.audit/1"
  judgemeter  <out>/results.json      "schema": "judgemeter.results/1"
Sibling locations: $TRACEGRADE_DIR / $JUDGEMETER_DIR (default ../tracegrade,
../judgemeter next to this repo) or an explicit path argument.
Any missing sibling, failed run, or schema mismatch raises SiblingError with a
message that says what to fix.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SIBLINGS = {
    "tracegrade": {"env": "TRACEGRADE_DIR", "script": "tracegrade.py",
                   "output": "trace_audit.json", "schema": "tracegrade.audit/1"},
    "judgemeter": {"env": "JUDGEMETER_DIR", "script": "judgemeter.py",
                   "output": "results.json", "schema": "judgemeter.results/1"},
}


class SiblingError(RuntimeError):
    pass


def sibling_dir(name: str, override: str | None = None) -> Path:
    spec = SIBLINGS[name]
    raw = override or os.environ.get(spec["env"]) or str(ROOT.parent / name)
    p = Path(raw).expanduser().resolve()
    return p.parent if p.is_file() else p


def find_script(name: str, override: str | None = None) -> Path:
    spec = SIBLINGS[name]
    script = sibling_dir(name, override) / spec["script"]
    if not script.is_file():
        raise SiblingError(
            f"{spec['script']} not found at {script}. Check out the {name} repo there, "
            f"or set {spec['env']}=<path-to-{name}>."
        )
    return script


def available(name: str, override: str | None = None) -> bool:
    try:
        find_script(name, override)
        return True
    except SiblingError:
        return False


def check_schema(payload: Any, name: str, source: str) -> dict[str, Any]:
    expected = SIBLINGS[name]["schema"]
    got = payload.get("schema") if isinstance(payload, dict) else None
    if got != expected:
        raise SiblingError(
            f"{source}: expected \"schema\": \"{expected}\", found {got!r}. "
            f"lendbench parses {expected} only; update {name} or this contract "
            "(scripts/siblings.py, DESIGN.md 'Cross-repo contract')."
        )
    return payload


def _run(name: str, args: list[str], out_dir: Path, override: str | None) -> dict[str, Any]:
    script = find_script(name, override)
    proc = subprocess.run([sys.executable, str(script), *args, "--out", str(out_dir)],
                          capture_output=True, text=True, timeout=600)
    out_file = out_dir / SIBLINGS[name]["output"]
    # 3 = gate tripped (both siblings); 2 = usage error, which is a real failure
    if proc.returncode not in (0, 3) or not out_file.is_file():
        raise SiblingError(f"{name} failed (exit {proc.returncode}): {proc.stderr.strip()[-400:]}")
    with open(out_file, encoding="utf-8") as f:
        return check_schema(json.load(f), name, str(out_file))


def run_tracegrade(traces_path: str | Path, out_dir: str | Path,
                   override: str | None = None) -> dict[str, Any]:
    return _run("tracegrade", ["--traces", str(traces_path)], Path(out_dir), override)


def run_judgemeter(data_csv: str | Path, out_dir: str | Path,
                   override: str | None = None, judge: str = "mock",
                   model: str | None = None, base_url: str | None = None) -> dict[str, Any]:
    args = ["--data", str(data_csv), "--judge", judge]
    if judge == "openai":
        if not (model and base_url):
            raise SiblingError("judge 'openai' needs a model and a base URL")
        args += ["--model", model, "--base-url", base_url]
    return _run("judgemeter", args, Path(out_dir), override)
