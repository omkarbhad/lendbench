# Changelog

All notable changes to LendBench are documented in this file.

## [Unreleased]

### Fixed
- Task containers no longer ship the answer key: Dockerfiles copy `workspace/` only, each atom has a `.dockerignore`, expected outcomes live in `tests/answer.json`, and the SQLite `rewards` table moved out of the agent DB into a grader-only answer file.
- `solution.sh` is self-contained (`solution/oracle_agent.py` inside the atom); `scripts/flake_check.py` now runs each atom's `solution.sh` and `run-tests.sh` in temp copies.
- One reward function (`env/reward.py`) for `CreditEnv` and every task grader; invalid or wrong-case decisions score zero; `openenv.yaml` reward basis matches.
- Oracle calls `labels.label_file` instead of re-implementing the policy; one keyword constructor `samplers.profile_from_row` replaces positional `Profile(...)` calls.
- HMDA adapter: public LAR column names and encodings (`debt_to_income_ratio` bins, income in thousands, no credit score), download timeout, raised `ProtectedAttributeError` instead of `assert`.
- PSI has an overflow bin; sampler docs describe the loan-type/occupancy mixture honestly.

### Added
- Document rules D1/D2 in the policy and `flip` tasks where a planted anomaly changes the outcome; adversarial tasks with their own `LB-ADV-*` applicants and an `applicant_note` exposed via `list_documents` / `read_doc`.
- Per-episode `tool_log.jsonl`, `env/traces.py` (tool log to tracegrade trace), scripted agents (`scripts/agents.py`) running real episodes for cheat trials, fair eval and the end-to-end demo.
- `examples/llm_agent.py` (OpenAI-compatible endpoint, stdlib, retries and timeouts) and `--agent llm` in the end-to-end demo.
- `scripts/siblings.py`: sibling paths via `TRACEGRADE_DIR` / `JUDGEMETER_DIR` and versioned output schema checks.
- `scripts/crosscheck.py` / `make crosscheck`: ping-or-peek cross-check with a tune / held-out split.
- CI runs `make demo` and fails if regenerated `tasks/`, `data/` or `task_subsets/` differ from the commit.

### Changed
- `fair_eval.py` evaluates a heuristic baseline, the oracle, and a sampled agent (pass^k with k smaller than the trial count) across all tasks; `flake_check.py` no longer reports pass^k.

## [0.2.0] - 2026-12-02

### Added
- `pyproject.toml`, `LICENSE` (MIT), `DESIGN.md`, `EXPLOIT_REGISTRY.md`, and GitHub Actions CI (`.github/workflows/ci.yml`).
- `CreditEnv.db_hash()`, `CreditEnv.reward_basis`, context manager support, and explicit path plumbing across `env/tools.py` and `client.py`.
- `estimate_marginals()` in `data/adapters/hmda.py` with protected-attribute drop-list enforcement and a synthetic HMDA-schema fixture (`data/fixtures/hmda_sample.csv`).
- `DocumentAuthor` interface in `data/generators/documents.py` with `TemplateDocumentAuthor` (default offline) and `OpenAIDocumentAuthor` (with strict numeric and canary invariant validation).
- `pass_hat_k` (`pass^5`) column in `flake_table.json` and `flake_table.md`, plus CLI `--help` flags in `scripts/flake_check.py` and `scripts/cheat_trials.py`.
- Offline `tests/` suite covering data pipeline, environment/client contracts, C2/C3 invariants, and oracle/NOP determinism.
- `scripts/check_hygiene.py` enforcing that public documentation stays free of embedded evaluation numbers and secrets.

### Fixed
- Closed exploit C2 in `client.py` (`CreditEnv.reward()` now grades the first submission rather than the last submission, matching `SPEC.md` Contract #3).
- Removed duplicate `"occupancy_type"` entry from `KEEP_FIELDS` in `data/adapters/hmda.py`.
- Replaced deprecated `tempfile.mktemp()` calls in `client.py`, `scripts/flake_check.py`, and `scripts/fair_eval.py` with `tempfile.TemporaryDirectory()`.
- Made `scripts/cheat_trials.py` fail loudly with exit code `1` when `tracegrade.py` is missing instead of failing opaquely.

### Changed
- Generated reports and evaluation outputs (`results/`, `data/reports/`, SQLite DBs, and tool logs) are now gitignored and regenerated on demand via `make demo` / `make cheat`.
- Public documentation (`README.md`, `SPEC.md`, `DESIGN.md`, `EXPLOIT_REGISTRY.md`) describes contracts, schemas, output shapes, and reproduction commands without hardcoded evaluation numbers.

## [0.1.0] - 2026-12-01

### Added
- Initial consumer-credit data generator (`data/generators/`), cross-document validators (`data/validators.py`), SQLite tool environment (`env/tools.py`), `CreditEnv` gym client (`client.py`), terminal-bench task atoms (`tasks/`), and adversarial cheat trial harness (`scripts/cheat_trials.py`).
