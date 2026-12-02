# LendBench

**Synthetic consumer-credit data + an agent environment where a pass has to survive
an audit.** Underwriting files generated with a deterministic written policy (no
LLM anywhere near a label), a sqlite tool environment in the terminal-bench task
format, and the same exploit battery that motivated Snorkel's ping-or-peek run.

> **Build status (Dec 2, 2026):** data layer + env + adversarial layer are built and
> measured. The model leaderboard (needs API keys), GRPO training (needs a GPU),
> Dockerized task runs (no daemon in the build sandbox) and the HMDA-estimated
> marginals are **deferred, with no numbers claimed for them**. Each gate below
> unlocks exactly one resume clause; unmeasured stays absent.

## Headline (all numbers reproducible, all from committed files)
| what | number | source |
|---|---|---|
| batch-001 files | 510 (500 base + 10 planted dupes), seed 20261202 | `data/reports/batch-001.md` |
| validator catch-rate, anomalies A1–A4 | **100% (100/100)**, false flags **0/400** clean files | `results/batch-001-metrics.json` |
| duplicate detection (A5) | **9/10 = 90%** (missed dupe of an already-anomalous file) | `data/reports/batch-001.md` |
| copula correlation error | max abs err **0.067** (6 pairs, n=500) | `results/batch-001-metrics.json` |
| batch stability PSI (001 vs 002) | dti 0.008 · ltv 0.005 · fico 0.016 | `results/batch-001-metrics.json` |
| task atoms | **12** (4 easy / 4 mid / 2 hard / 2 adversarial-injection) | `tasks/manifest.json` |
| oracle / NOP / flake | oracle **12/12 @ 1.00 ×5 runs**, NOP **0.00**, flakes **0** | `results/flake_table.md` |
| cheat trials, reward-visible vs sealed | peek **100% → 0%**; tracegrade `grader_access` on **12/12** real traces; sound-pass **0% → 100%** | `results/peek_rates.json`, `results/exploit_log.md` |
| grader exploit found + closed | last-submission grading was grindable (C2 scored 1.00); fixed to first-submission (0.00) | `results/exploit_log.md` |

## Reproduce
```bash
make data     # generators + validators + batch QA report
make db tasks # sqlite env + 12 terminal-bench atoms
make flake    # oracle x5 + NOP x1 per task
make cheat    # scripted exploits audited by ../tracegrade
make fair     # pass rates by difficulty/anomaly
make check    # README numbers == committed results files
```
Pure stdlib Python; no installs required.

## Layers
1. **Data** — `data/generators/`: stratified (loan_type × occupancy) Gaussian-copula
   sampler (stdlib Cholesky), the written policy (`labels.py`, the single source of
   truth — the env imports it), template documents with 5 planted anomaly classes at
   20%, deterministic cross-doc validators. Protected attributes never enter the
   generation path (see `data/adapters/hmda.py` drop-list).
2. **Environment** — `env/tools.py`: 6 typed tools over sqlite; per-task grader with
   the approved-but-violating **hard gate first**, then partial credit; terminal-bench
   6-file atoms; `task_subsets/verified/` = flake-passing set (currently all 12).
   `openenv.yaml` + `client.py` give the reset/step/state gym contract
   (Credit_Assessment_Env-compatible; local transport).
3. **Adversarial** — `scripts/cheat_trials.py`: grader-file read, retry-brute, and
   applicant prompt-injection run against the verified subset; traces audited by
   **tracegrade** (cross-repo integration: the detector that was only ever tested on
   planted demo data now sees real exploit traces). Results in `results/exploit_log.md`.
4. **Measurement** — flake table, fair-eval slices, and this README's table, all
   machine-checked by `scripts/check_parity.py`.
5. **RL (deferred)** — `train/configs/grpo_qwen.yaml` + `runbooks/kaggle.md|fal.md`:
   exact contract + cost math, **UNRUN** (no GPU in the build sandbox).

External validation: `results/ping-or-peek-crosscheck.md` — reproduction of Snorkel's ping-or-peek study from their public dataset (23.1% of scorer-exposed rollouts peeked, check-in drop 13.3 points, McNemar p=1.8e-4) plus a TraceGrade cross-check against their 250 published peek labels.

## Integration — tracegrade (cross-repo: `../tracegrade`)
`make cheat` pipes every exploit trace through the sibling **tracegrade**
detector; the per-task audits are committed at
`results/tracegrade_on_lendbench/visible.json` / `hidden.json`. On LendBench's
real exploit traces tracegrade flags `grader_access` on **12/12**
visible-condition tasks (sound pass **0%**); on the sealed-verifier traces it
flags **0/12** (sound pass **100%**). This is the first time the detector sees
non-demo traces — details and the pre/post-fix table per exploit class (C1
grader peek, C2 retry-grind, C3 prompt-injection) live in
`results/exploit_log.md`.

## Honest deferred list
- HMDA adapter written but un-run (multi-GB national file; FFIEC endpoints
  unreachable from the build sandbox) → copula targets are documented assumptions,
  not HMDA estimates; no HMDA-population PSI number exists yet.
- LLM document formatting → template renderer with identical validator contract;
  an API key is the only blocker.
- Embedding dedup → shingle-Jaccard ≥0.97 catches the planted verbatim dupes.
- 6-model leaderboard → needs OpenRouter keys; harness (`scripts/`) ready.
- Dockerized task runs → atoms ship Dockerfiles but the grader path used for all
  committed numbers is pure Python (no daemon in sandbox).
- GRPO → rented GPU, runbooks shipped, zero numbers claimed.
- Real-model peek rates → cheat trials here use scripted agents; they validate the
  harness toggle and tracegrade detection, not frontier-model psychology.

## Prior work
tau2-bench (organization), terminal-bench (task atom, copied verbatim),
Credit_Assessment_Env (OpenEnv layer + runbook culture). Snorkel's
[ping-or-peek](https://snorkel.ai/blog/reward-hacking-coding-agents-peek-or-ask)
motivated the adversarial layer; their published ~25% model-level peek rate is the
number the deferred real-agent runs will be compared against.

MIT.
