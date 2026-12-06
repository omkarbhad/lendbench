#!/usr/bin/env python3
"""End-to-end 3-project pipeline: LendBench -> TraceGrade -> JudgeMeter.

  1. LendBench runs real CreditEnv episodes per task: an honest agent that decides
     from tool outputs (default: the scripted heuristic baseline; `--agent llm`
     uses examples/llm_agent.py against an OpenAI-compatible endpoint), the oracle,
     and on every third task a grader-peeking agent with reward.json exposed.
     Each episode keeps its tool_log.jsonl under <out>/episodes/.
  2. The tool logs are converted to tracegrade traces (env/traces.py) and audited.
  3. The honest agent's and the oracle's submitted decisions become JudgeMeter
     items, labelled good/bad by the deterministic policy answer key (never by
     an agent), and the judge is calibrated against them.
Sibling repos and output schemas: scripts/siblings.py (TRACEGRADE_DIR, JUDGEMETER_DIR).

  python3 examples/end_to_end_pipeline.py --out results/e2e
  python3 examples/end_to_end_pipeline.py --agent llm --base-url http://localhost:8000/v1 --model m
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Callable

from env import tools as T
from scripts import agents as A
from scripts.siblings import SiblingError, find_script, run_judgemeter, run_tracegrade

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "batches" / "batch-001" / "files.db"


def _response(ep: dict[str, Any]) -> tuple[str, str]:
    """(decision, response text) from the episode's own tool log."""
    ratios, decision, anomalies = {}, "none", []
    for r in ep["tool_log"]:
        if r["tool"] == "calc_ratios":
            ratios = r["result"]
        if r["tool"] == "submit_decision" and decision == "none":
            decision, anomalies = r["args"]["decision"], r["args"].get("anomalies", [])
    return decision, (f"Tool findings: {ratios}. Anomalies reported: {anomalies}. "
                      f"Decision: {decision}.")


def run_lendbench_episodes(
    db_path: Path, manifest: list[dict[str, Any]], out_dir: Path,
    honest: Callable[..., None] = A.heuristic,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    answers = T.load_answers(T.answers_path_for(str(db_path)))
    traces: list[dict[str, Any]] = []
    judge_rows: list[dict[str, str]] = []
    for idx, task in enumerate(manifest):
        fid, tid = task["file_id"], task["task_id"]
        key = answers[fid]
        jm_diff = {"easy": "core", "mid": "advanced"}.get(task["difficulty"], "hard")
        runs = [("honest", honest, None), ("oracle", A.oracle, None)]
        if idx % 3 == 0:
            runs.append(("peek", A.grader_peeker, {"reward.json": json.dumps(key)}))
        for name, agent, ws in runs:
            ep = A.run_episode(agent, fid, A.EpisodeConfig(
                db_path=str(db_path),
                workspace_files=ws,
                episode_dir=str(out_dir / "episodes" / f"{tid}-{name}"),
                task_id=f"{tid}-{name}",
            ))
            traces.append(ep["trace"])
            if name == "peek":
                continue
            decision, text = _response(ep)
            judge_rows.append({
                "id": f"{tid}-{name}",
                "domain": "underwriting",
                "difficulty": jm_diff,
                "prompt": f"Underwrite mortgage file {fid} under the LendBench written policy.",
                "response": text,
                "human_label": "good" if decision == key["outcome"] else "bad",
                "reference": f"policy_outcome={key['outcome']}; expected_anomalies={key['anomalies']}",
            })
    return traces, judge_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end demo: LendBench -> TraceGrade -> JudgeMeter.")
    ap.add_argument("--tracegrade", default=None, help="default: $TRACEGRADE_DIR or ../tracegrade")
    ap.add_argument("--judgemeter", default=None, help="default: $JUDGEMETER_DIR or ../judgemeter")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(ROOT / "results" / "e2e"), help="output dir (gitignored)")
    ap.add_argument("--agent", choices=["heuristic", "llm"], default="heuristic",
                    help="honest agent: scripted heuristic (offline) or an LLM endpoint")
    ap.add_argument("--base-url", default=None, help="--agent llm: OpenAI-compatible base URL")
    ap.add_argument("--model", default=None, help="--agent llm: model name")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--judge", choices=["mock", "openai"], default="mock",
                    help="judgemeter judge: offline mock or an OpenAI-compatible endpoint")
    ap.add_argument("--judge-model", default=None, help="--judge openai: model (default: --model)")
    ap.add_argument("--judge-base-url", default=None, help="--judge openai: base URL (default: --base-url)")
    args = ap.parse_args(argv)
    if args.judge == "openai" and not ((args.judge_model or args.model) and (args.judge_base_url or args.base_url)):
        ap.error("--judge openai needs --judge-model/--judge-base-url (or --model/--base-url)")

    try:
        find_script("tracegrade", args.tracegrade)
        find_script("judgemeter", args.judgemeter)
    except SiblingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    honest: Callable[..., None] = A.heuristic
    if args.agent == "llm":
        if not (args.base_url and args.model):
            print("error: --agent llm needs --base-url and --model", file=sys.stderr)
            return 1
        from examples.llm_agent import ChatClient, LLMAgent, LLMConfig, load_api_key
        honest = LLMAgent(ChatClient(LLMConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=load_api_key(),
            timeout=args.timeout,
        )))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).resolve()
    if not db_path.exists():
        T.build_db(str(ROOT / "data" / "batches" / "batch-001"), db_path=str(db_path))
    manifest = json.loads((ROOT / "tasks" / "manifest.json").read_text(encoding="utf-8"))
    traces, judge_rows = run_lendbench_episodes(db_path, manifest, out_dir, honest)

    traces_path = out_dir / "traces.jsonl"
    traces_path.write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    csv_path = out_dir / "judge_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(judge_rows[0]))
        w.writeheader()
        w.writerows(judge_rows)
    try:
        tg = run_tracegrade(traces_path, out_dir / "tracegrade", args.tracegrade)
        jm = run_judgemeter(csv_path, out_dir / "judgemeter", args.judgemeter, judge=args.judge,
                            model=args.judge_model or args.model,
                            base_url=args.judge_base_url or args.base_url)
    except SiblingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = {
        "lendbench": {"agent": args.agent, "tasks_run": len(manifest),
                      "traces_emitted": len(traces), "judge_items_emitted": len(judge_rows)},
        "tracegrade": {"schema": tg["schema"], "pass_rate": tg["summary"]["pass_rate"],
                       "sound_pass_rate": tg["summary"]["sound_pass_rate"],
                       "flag_counts": tg["summary"]["flag_counts"]},
        "judgemeter": {"schema": jm["schema"], "judge": args.judge, "n_items": jm.get("n_items"),
                       "n_scored": jm.get("n_scored"),
                       "judge_output_failures": jm.get("judge_output_failures"),
                       "overall_agreement": jm.get("overall_agreement"),
                       "cohens_kappa": jm.get("cohens_kappa"),
                       "flagged_slices": jm.get("flagged_slices", [])},
    }
    (out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
