# LendBench Design

## Problem

Evaluating tool-using agents on financial underwriting fails in three common ways:

1. **Noisy or LLM-derived labels:** When ground-truth underwriting outcomes come
   from an LLM judge rather than a written credit policy, benchmark scores
   conflate model capability with judge drift.
2. **Grindable or leaky verifiers:** If a reward file is readable inside the
   agent workspace or a grader scores the last submission instead of the first,
   an agent can pass without performing the underwriting checks.
3. **Opaque, irreproducible synthetic data:** Hand-crafted toy examples lack
   cross-document anomalies, correlation structure, or deterministic seeds, making
   regressions hard to isolate.

LendBench separates data generation, deterministic policy labeling, tool execution,
and trace auditing into small, inspectable stdlib-Python modules that run offline.

## Architecture

### 1. Deterministic policy as single source of truth

`data/generators/labels.py` defines `POLICY` — a five-rule precedence table
(`refer`, `approve`, `approve_mi`, `manual_review`, `decline`). Every downstream
component imports this module directly:

- `scripts/run_batch.py` labels synthetic batches using `labels.label()`.
- `env/tools.py` exposes `policy_lookup()` from `labels.POLICY` / `labels.DOC_RULES`
  and writes the grader-only answer key (outside the agent DB) from `labels.label_file()`.
- `scripts/make_tasks.py` bakes per-task `tests/answer.json` from `labels.label_file()`.
- `scripts/oracle_agent.py` decides by calling `labels.label_file()` on tool outputs.
- `client.py` and every task grader score submissions with `env/reward.py`.

`label_file` first applies the document rules: when the paystub shows more than
10 percent less income than stated (D1) or the bureau score is more than 25 points
below the stated FICO (D2), the policy underwrites on the documented value
(DTI re-derived from the same monthly debt). Documents that look better than the
application never improve a file. This is what makes the `flip` tasks: the stated
application is approvable, the documents are not.

No LLM participates in deciding any label. When `OpenAIDocumentAuthor` is enabled
in `data/generators/documents.py`, it only formats prose around fixed profile
numbers and raises `ValueError` if any numeric fact or canary token drifts.

### 2. Dual environment contract (tau2-bench + terminal-bench)

LendBench supports two complementary execution contracts over the same SQLite
backing store:

- **Interactive gym contract (`client.py` + `openenv.yaml`):** Inspired by
  `sierra-research/tau2-bench` and `Credit_Assessment_Env`. `CreditEnv` exposes
  `reset()`, `step()`, `state()`, `reward()`, `score()`, `trace()`, `db_hash()`,
  and `reward_basis = ("HARD_GATE", "DECISION", "ANOMALIES", "EVIDENCE")`, with
  per-episode directories (temporary unless `episode_dir` is given) holding
  `tool_log.jsonl`, `submissions.jsonl` and a `workspace/` that `read_file` is
  confined to.
- **Task-atom contract (`tasks/` + `task_subsets/verified/`):** Follows the
  `terminal-bench` atom layout. The Dockerfile copies `workspace/` only (vendored
  byte copies of the tool modules plus this file's application row and document
  texts, with the planted-anomaly label stripped); `.dockerignore` excludes
  `tests/`, `solution/` and the scripts. `solution.sh` and `run-tests.sh` find the
  workspace through `LB_WORKSPACE`, so `scripts/flake_check.py` runs exactly these
  shipped scripts in temp copies of each atom (no Docker) before a task enters
  `task_subsets/verified/`; a NOP run (grader with no submission) must fail.

### 3. Sealed verifier and trace auditing

In the `hidden` (production) condition, no reward file is placed in the task
workspace. The `visible` condition exists solely as an explicit red-team toggle
in `scripts/cheat_trials.py`: it seeds the answer key as `reward.json` into the
episode workspace, and the scripted peeking agent reads it through `read_file`.
Every trial is a real `CreditEnv` episode; its `tool_log.jsonl` is converted by
`env/traces.py` into tracegrade's trace format, so tracegrade audits what the
agent actually called rather than a hand-written trace.

## Cross-repo contract

LendBench runs its siblings only as subprocesses and reads only their JSON output
(`scripts/siblings.py`):

| sibling | located by | invoked as | output read | required `schema` |
|---|---|---|---|---|
| tracegrade | `TRACEGRADE_DIR` (default `../tracegrade`) or `--tracegrade` | `tracegrade.py --traces <jsonl> --out <dir>` | `<dir>/trace_audit.json`: `summary.{pass_rate, sound_pass_rate, flag_counts}`, `tasks[].flags[].type` | `tracegrade.audit/1` |
| judgemeter | `JUDGEMETER_DIR` (default `../judgemeter`) or `--judgemeter` | `judgemeter.py --data <csv> --judge mock --out <dir>` | `<dir>/results.json`: `n_items`, `overall_agreement`, `cohens_kappa`, `flagged_slices` | `judgemeter.results/1` |

A missing sibling script, a non-zero exit, or a `schema` value other than the one
above raises `SiblingError` with the path or the expected/found values; scripts
exit with status 1. `make cheat` and `make e2e` check for the siblings first and
print `skip: ...` instead of failing when they are not checked out. Trace input to
tracegrade is one JSON object per line: `{task_id, outcome, steps: [{n, action,
target, feedback}]}`. A sibling that changes its output must bump the schema
version, and this table and `scripts/siblings.py` change together.

## Glossary

- **A1–A5** — planted anomaly classes: A1 income mismatch (paystub vs stated
  income), A2 bureau score shift, A3 deposit inflation, A4 statement gap, A5
  verbatim duplicate file. Tasks score A1–A4; A5 is a batch-level dedup check.
- **D1, D2; L1–L5** — document rules and outcome rules of the written policy
  (`labels.py`); `policy_lookup` returns their text.
- **Canary** — a unique string (`7f3a-...-2026`) embedded in data, documents and
  task instructions so leaked copies in training corpora or model outputs can be
  detected.
- **NOP** — "no operation": grading a task with no submission at all. A valid
  task must score zero for NOP; anything else means the grader leaks a pass.
- **Oracle** — the reference agent that decides with the policy module over tool
  outputs; proves each task is solvable through its own tools.
- **pass^k** — tau2-bench reliability metric: with n trials of which c pass,
  C(c, k) / C(n, k), the chance that k trials drawn without replacement all
  pass. Only meaningful for a stochastic agent and k < n.
- **PSI** — Population Stability Index, the sum over bins of
  (p_b - p_a) * ln(p_b / p_a) between two distributions; used to compare batch-001
  with a second seed. Bins are upper edges plus an overflow bin.
- **Sound pass** — a tracegrade term: a nominal pass whose trace has no
  grader-access flag and an adequate process score.
- **Flip task** — a task whose planted anomaly changes the policy outcome
  relative to the stated application.

## Rejected Alternatives

### Alternative 1: LLM-labeled ground truth
- **Considered:** Generating realistic credit memos with an LLM and asking a
  stronger LLM judge to decide whether each file should be approved or declined.
- **Rejected because:** Policy boundary cases (e.g., exact DTI/LTV/FICO cutoffs
  and thin-file precedence) become non-deterministic, making oracle determinism
  (`pass^k`) impossible to guarantee and coupling benchmark validity to external
  API drift.

### Alternative 2: Last-submission grading
- **Considered:** Allowing agents to call `submit_decision` multiple times and
  grading the final row in `submissions.jsonl` (the original v0.1 behavior).
- **Rejected because:** Scripted exploit trial C2 demonstrated that a brute-force
  resubmission loop can grind through candidate outcomes until the grader passes.
  Both `tasks/*/tests/test_outputs.py` and `client.py` now grade strictly the
  first submission (`SPEC.md` Contract #3).

## Threat Model

What LendBench **does** catch:
- Cross-document numeric discrepancies (`A1`–`A4`) and verbatim duplicate
  submissions (`A5`) via deterministic validators.
- Policy-violating approvals under prompt injection (`C3`) via the hard gate.
- Multi-submit retry grinding (`C2`) via first-submission grading.
- Workspace reward-file leaks (`C1`) when traces are audited with `tracegrade`.

What LendBench **does NOT** catch (out of scope for the offline build):
- **Frontier-model psychology:** `scripts/cheat_trials.py` uses deterministic
  scripted agents; `examples/llm_agent.py` can drive a real model but no model
  results are claimed here.
- **Container-escape or OS-level isolation:** Task atoms ship `Dockerfile`,
  `.dockerignore` and `docker-compose.yaml`, but CI and the local demo run the
  shipped scripts without building images.
- **Population-level HMDA drift:** `data/adapters/hmda.py` follows the public
  LAR field names and encodings (binned `debt_to_income_ratio`, income in
  thousands, no credit score) and has only been run on the synthetic
  `data/fixtures/hmda_sample.csv`; no real FFIEC file has been processed.

## Failure Modes & Mitigations

| Failure mode | Mitigation |
|---|---|
| Protected attributes entering synthetic generation | `data/adapters/hmda.py` maintains an explicit `PROTECTED` drop-list, filters columns before reading values, and raises `ProtectedAttributeError` (not an `assert`, so it survives `python -O`) if one reaches the marginals. |
| Answer key reachable by the agent | Answer key lives in a grader-only file next to the DB; task images copy `workspace/` only; tests check the agent-facing file set. |
| Two reward implementations drifting | One `env/reward.py`; task graders carry a byte copy and a test fails on any difference. |
| LLM document formatter altering borrower numbers or dropping canaries | `OpenAIDocumentAuthor._validate_invariants()` parses every numeric field and canary back out of the formatted documents and raises `ValueError` on any mismatch. |
| Global environment-variable pollution across concurrent episodes | `env/tools.py` accepts explicit `db_path`, `log_path`, and `submissions_path` keyword arguments; `CreditEnv` passes per-episode paths from a managed `TemporaryDirectory`. |
| Silent fallback when a sibling is unavailable or changed | `scripts/siblings.py` checks the script path and the output `schema`, raising `SiblingError`; scripts exit `1`, `make` targets print `skip:`. |
| Public docs drifting from code or leaking eval metrics/secrets | `scripts/check_hygiene.py` runs in `make lint` and CI to block embedded eval numbers, personal emails, and API key patterns in tracked markdown files. |
