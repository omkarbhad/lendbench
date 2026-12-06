# LendBench SPEC

One screen: what this repo is, its contracts, and what is deferred.
Measured outputs belong strictly in gitignored `results/` and `data/reports/`;
this file states contracts and layout only.

## Layout
- `data/`                     batch pipeline: adapter -> samplers -> labels -> documents -> validators -> fixtures
- `env/`                      sqlite tool server (eight typed tools), `reward.py` (the one reward function), `traces.py` (tool log -> tracegrade trace)
- `tasks/`                    terminal-bench atoms: `Dockerfile` (copies `workspace/` only), `.dockerignore`, `task.yaml`, `docker-compose.yaml`, `instruction.md`, `workspace/`, `solution.sh` + `solution/`, `run-tests.sh` + `tests/`
- `task_subsets/verified/`    task IDs whose shipped `solution.sh` + `run-tests.sh` pass and whose NOP fails
- `scripts/`                  `run_batch`, `make_tasks`, `flake_check`, `fair_eval`, `agents`, `oracle_agent`, `cheat_trials`, `siblings`, `crosscheck`, `check_hygiene`
- `examples/`                 `end_to_end_pipeline.py` (three-repo demo), `llm_agent.py` (OpenAI-compatible model driver)
- `tests/`                    offline unit, contract, and invariant test suite (`pytest`)
- `results/` (gitignored)     locally generated JSON/MD outputs from `make demo` and `make cheat`
- `data/reports/` (gitignored) locally generated batch QA reports from `make data`
- `EXPLOIT_REGISTRY.md`       public registry of exploit classes (`C1`, `C2`, `C3`), mitigations, and reproduction commands
- `train/`                    GRPO config (UNRUN) · `runbooks/` kaggle/fal cost math (UNRUN)
- `openenv.yaml` + `client.py` gym-contract layer (`reset`/`step`/`state`/`db_hash`, local transport)

## Contracts
1. **Label path is deterministic** — `labels.label_file` (document rules `D1`/`D2`, then `labels.POLICY`) only; no LLM anywhere near decisions.
2. **One reward function, hard gate first** — `env/reward.py:score` is used by `CreditEnv` and (as a byte-identical copy) by every `tasks/*/tests/test_outputs.py`. A decision that is not exactly one of the five valid lowercase values, or that approves a non-approvable file, scores zero total; otherwise decision, anomaly-set and evidence credit are weighted 0.6, 0.3 and 0.1.
3. **Grader judges FIRST submission** — grind-to-pass is impossible (exploit `C2`).
4. **Sealed verifier** — the answer key is never in the agent DB or the agent image: `build_db` writes it to a separate grader-only file, task Dockerfiles copy `workspace/` only, and `.dockerignore` excludes `tests/` and `solution/` (exploit `C1`). The red-team `visible` condition in `make cheat` deliberately breaks this to test detection.
5. **Reproducible offline pipeline** — `make lint`, `make test`, and `make demo` run deterministically with stdlib Python, zero API keys, zero GPU, and zero Docker daemon.
6. **Canaries** — `7f3a-ldg-2026` (data), `7f3a-brw-2026` (bureau), `7f3a-tsk-2026` (tasks).
7. **Protected attributes are never generation inputs** — `data/adapters/hmda.py` enforces an explicit `PROTECTED` drop-list (a raised `ProtectedAttributeError`, not an `assert`). Generated profiles therefore carry no protected attributes, and `fair_eval.py` slices only by difficulty and anomaly class; no protected-attribute fairness report exists in this build.
8. **Episode logs** — every `CreditEnv` episode writes `tool_log.jsonl` (tool, args, result summary, ok); traces handed to tracegrade are converted from it, never hand-written.
9. **Cross-repo contract** — sibling outputs are read only if they carry `"schema": "tracegrade.audit/1"` / `"judgemeter.results/1"` (see `DESIGN.md`).

## Prior work credited
- `tau2-bench` — domain/subset/results organization, `pass^k`, `db_hash`, and `reward_basis`.
- `terminal-bench` — the task atom contract (Dockerfile, task.yaml, solution.sh, run-tests.sh, tests/).
- `Credit_Assessment_Env` — OpenEnv compatibility layer and runbook-as-file culture.
