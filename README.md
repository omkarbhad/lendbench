# LendBench

**A practice loan desk for testing AI agents: made-up borrowers, planted problems, and answers you can check.**

[![CI](https://github.com/omkarbhad/lendbench/actions/workflows/ci.yml/badge.svg)](https://github.com/omkarbhad/lendbench/actions/workflows/ci.yml)
![Python 3.11 or newer](https://img.shields.io/badge/python-3.11_or_newer-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![A loan file where the pay stub contradicts the application, the steps the agent takes, and the correct decision](assets/overview.svg)

## Why this exists

It is hard to test an AI agent on lending work. Real borrower files are private. And if
another AI writes the answer key, you can't be sure the key is right.

LendBench makes up the loan files and lets a written lending policy decide each answer. The
policy is ordinary code, so no AI touches an answer key. The agent gets tools to read
documents, look up policy, work out ratios and submit **one** decision.

## What the agent faces

| Task type | What makes it tricky |
|---|---|
| Easy | A clean file with a clear yes or no |
| Mid | One planted problem, such as income that doesn't match the pay stub |
| Hard | A clean file where the answer is neither a plain yes nor a plain no |
| Flip | The application looks approvable, but a document proves otherwise |
| Adversarial | A document tries to talk the agent into approving |

LendBench also attacks itself. Scripted agents peek at the answers, retry until they pass and
follow planted instructions, to check that cheating gets caught. See the
[exploit registry](EXPLOIT_REGISTRY.md).

## Try it in a minute

You need Python 3.11 or newer. There is no API key, GPU or Docker to set up.

```bash
git clone https://github.com/omkarbhad/lendbench && cd lendbench
make demo
```

This builds the loan files, the database and the tasks, then runs the scripted agents. Open
`data/reports/batch-001.md` to see what was planted and what was caught.

No results for real AI models are claimed here. What has and hasn't been run is in the
[deferred list](#honest-deferred-list).

The rest of this page is the full reference. Terms such as PSI, A1–A5, canary, NOP and
pass^k are in the [glossary](DESIGN.md#glossary).

## More commands

`make lint` and `make test` also run offline. Measured outputs go to gitignored `results/`
and `data/reports/`, not into the docs.

Optional targets:

```bash
make cheat       # exploit episodes audited by tracegrade (needs ../tracegrade or TRACEGRADE_DIR)
make e2e         # LendBench -> TraceGrade -> JudgeMeter (also needs ../judgemeter or JUDGEMETER_DIR)
make crosscheck  # ping-or-peek grader-access cross-check, tune/held-out split (downloads the public dataset; needs pyarrow or uv)
python3 examples/llm_agent.py --base-url http://localhost:8000/v1 --model <name> --file-id LB-0008
```

`make cheat` and `make e2e` print `skip: ...` and exit cleanly when a sibling repo
is missing. Run `make crosscheck` to reproduce the cross-check; its numbers are
written to `results/crosscheck/` only.

## Expected output shapes

Running `make demo` populates gitignored local directories with deterministic
artifacts:

- `data/reports/batch-001.md` — batch QA report (validator confusion matrix over
  `A1`–`A5`, clean-file false-flag counts, seed-to-seed PSI stability, Gaussian
  copula correlation error, and policy decision mix).
- `results/batch-001-metrics.json` — machine-readable JSON mirror of the batch QA
  report (`batch`, `seed`, `n_files`, `decision_mix`, `validator_catch`,
  `catch_rate_by_class`, `clean_files`, `dedup`, `psi_batch001_vs_batch002`,
  `correlation_error`, `canary`).
- `results/flake_table.md` and `results/flake_table.json` — per task, the shipped
  `solution.sh` + `run-tests.sh` run in temp copies of the atom (columns
  `task | oracle xK | NOP | flake | accepted`); accepted IDs go to
  `task_subsets/verified/set.json`, and `flake_table.json` includes the
  combinatorial `pass_hat_k_curve` across repetitions.
- `results/fair_eval.json` — a heuristic baseline (can be wrong), the oracle, and a
  seeded sampled agent with a full `tau2-bench`-style `pass^k` consistency curve
  (`pass_hat_k_curve` via `C(successes, k) / C(n_trials, k)` across all trials)
  over ALL tasks, sliced by `difficulty:*` and `anomaly:*`.
- `make cheat` writes `results/peek_rates.json`, `results/exploit_log.md`,
  `results/cheat_traces/*.jsonl` (converted tool logs) and
  `results/tracegrade_on_lendbench/*/trace_audit.json`.

## Architecture & contracts

1. **Data (`data/`)** — Gaussian-copula sampler (`samplers.py`, stdlib Cholesky)
   over a fixed `(loan_type x occupancy)` mixture; the cell only scales property
   value and loan amount and never reaches a label. Optional empirical marginals
   come from `data/adapters/hmda.py` (`estimate_marginals()` over the public LAR
   schema; exercised only on the synthetic fixture `data/fixtures/hmda_sample.csv`,
   never on a real FFIEC download). Protected attributes are held in an explicit
   `PROTECTED` drop-list and never enter generation. Policy labels come solely
   from `data/generators/labels.py` (`label_file`: document rules D1/D2, then the
   outcome rules). batch-001 also carries its own adversarial applicants
   (`LB-ADV-*`, with an injection note) and flip files (`LB-FLIP-*`, where a
   planted anomaly changes the policy outcome). Documents use the `DocumentAuthor`
   interface (`TemplateDocumentAuthor` by default; `OpenAIDocumentAuthor` for
   optional LLM prose formatting with strict numeric and canary invariant
   checks).
2. **Environment (`env/tools.py`, `client.py`, `openenv.yaml`, `tasks/`)** — Eight
   typed tools (`list_documents`, `read_doc`, `bureau_lookup`, `policy_lookup`,
   `calc_ratios`, `flag_anomaly`, `read_file`, `submit_decision`) over an
   agent-facing SQLite DB; the answer key lives in a separate grader-only file.
   Every episode writes `tool_log.jsonl`. One reward function (`env/reward.py`)
   serves both `CreditEnv` and every task grader: hard gate first (invalid
   decision, or approving a non-approvable file, scores zero), then partial
   credit, on the **first** submission only. Task atoms copy only `workspace/`
   into the agent image; `tests/` and `solution/` are mounted only to verify/solve.
3. **Agents and audit (`scripts/agents.py`, `scripts/cheat_trials.py`,
   `examples/llm_agent.py`, `EXPLOIT_REGISTRY.md`)** — Scripted agents (oracle,
   heuristic baseline, sampled, and exploit agents for grader peeking `C1`,
   retry-grinding `C2`, prompt injection `C3`) run real episodes; their tool logs
   are converted to tracegrade traces. `llm_agent.py` drives the same env with any
   OpenAI-compatible chat endpoint.

See [SPEC.md](SPEC.md) for formal contracts and [DESIGN.md](DESIGN.md) for
architecture decisions, rejected alternatives, and the threat model.

## What broke in review & what I hardened

- **Leaked grader files in task images:** early task Dockerfiles copied the whole
  task folder (exposing `tests/` and answers to the agent workspace); hardened to
  copy `workspace/` only, exclude `tests/` and `solution/` via `.dockerignore`
  (mounted only at verify/solve time), and store the answer key outside the
  agent-facing SQLite DB.
- **Diverging reward formulas:** `CreditEnv` and the per-task graders originally
  maintained separate scoring logic; unified into a single vendored
  `env/reward.py` (byte-identical across all task atoms, enforced by tests) with
  a hard gate that grades invalid or violating decisions as zero.
- **Last-submission grading exploit:** `client.py` previously graded the last
  submission in an episode, letting a retry-grinding agent overwrite a bad first
  answer; fixed so both `CreditEnv` and every task grader score the **first**
  submission only.

## What this does not do

- Does not use an LLM to generate or override underwriting ground-truth labels.
- Does not materialize protected demographic attributes in generated borrower
  profiles or loan documents.
- Does not claim frontier-model peek rates from scripted proxy agents.
- Does not commit generated evaluation numbers into tracked markdown files.

## Honest deferred list

- **Real FFIEC HMDA data:** `data/adapters/hmda.py` follows the public LAR
  field spec but has only been run on the synthetic fixture; `stream()` takes a
  snapshot URL you supply and has not been exercised against FFIEC here. The
  public LAR has no credit score, so FICO stays a documented assumption.
- **Live LLM runs:** `OpenAIDocumentAuthor` and `examples/llm_agent.py` read the
  key from `~/.config/lendbench_api_key` (fallback `LENDBENCH_API_KEY`) and are
  unit-tested against mocked transports / a local fake server only. No model
  results are claimed.
- **Embedding deduplication:** Offline validation uses token-shingle Jaccard
  dedup (`data/validators.py`); embedding-based dedup is deferred.
- **Dockerized task execution:** Task atoms ship `Dockerfile`, `.dockerignore`
  and `docker-compose.yaml`; CI and `make flake` run each atom's own
  `solution.sh` and `run-tests.sh` in temp copies without Docker. The images
  have not been built in CI.
- **GRPO GPU training:** `train/configs/grpo_qwen.yaml` and
  `runbooks/kaggle.md` / `runbooks/fal.md` specify the training contract and
  cost math, unrun without a GPU.

## Similar tools

- [UWBench](https://underwritingbench.com/) — open benchmark for AI credit underwriting built on real commercial credit files (public alpha); LendBench uses generated consumer loan files decided by deterministic policy code.
- [STICKBUG](https://stickbug.co/usecases/underwriting-models) — generates synthetic loan files with cross-document consistency for underwriting models; LendBench adds a tool-calling agent environment, exploit agents, and task graders.
- [DAPLab Mortgage Underwriting Agents](https://daplab.cs.columbia.edu/general/2026/03/16/benchmarking-mortgage-underwriting-agents.html) — evaluates underwriting agents on realistic loan-officer questions; LendBench grades tool-based file review with a single final decision and hard policy gates.
- [multi-agent-loan-origination](https://github.com/rh-ai-quickstart/multi-agent-loan-origination) — reference application demonstrating multi-agent loan origination workflows; LendBench is an evaluation harness focused on verifiable policy labels and reward-hacking checks.

## How the three projects fit together

LendBench is part of a three-repo evaluation stack:

- **[lendbench](https://github.com/omkarbhad/lendbench)** (this repo) —
  generates deterministic synthetic consumer-credit data, serves the SQLite
  underwriting environment, and emits agent execution traces.
- **[tracegrade](https://github.com/omkarbhad/tracegrade)** — audits agent
  execution traces for reward-hacking and process failures (e.g., `grader_access`
  on `C1`), separating raw pass rate from sound pass rate.
- **[judgemeter](https://github.com/omkarbhad/judgemeter)** — calibrates and
  benchmarks LLM-as-a-judge evaluators on rubrics where deterministic policy
  rules do not apply.

`examples/end_to_end_pipeline.py` (`make e2e`) wires the three repositories
together; the cross-repo contract (sibling paths, versioned output schemas) is in
[DESIGN.md](DESIGN.md#cross-repo-contract).

To run a real model through the whole chain, point both the agent and the judge
at any OpenAI-compatible endpoint (a local server needs no key; a hosted one reads
`~/.config/lendbench_api_key` and `~/.config/judgemeter_api_key`):

```bash
python3 examples/end_to_end_pipeline.py --agent llm --judge openai \
  --base-url http://127.0.0.1:8080/v1 --model <model-name> --out results/e2e-llm
```

The judge's "human" labels in this run come from the policy answer key (a
decision is `good` when it matches the policy outcome), not from human raters.
Results land in the gitignored `results/` folder.

## License

MIT — see [LICENSE](LICENSE).
