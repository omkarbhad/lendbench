# LendBench SPEC (v0.1)

One screen: what this repo is, which claims are measured, which are deferred.
Numbers live in `results/` and `data/reports/` only; this file states contracts.

## Layout
- `data/`      batch pipeline: adapter → samplers → labels → documents → validators → reports
- `env/`       sqlite tool server (6 typed tools) + policy import (single source of truth)
- `tasks/`     terminal-bench 6-file atoms (`Dockerfile task.yaml docker-compose.yaml run-tests.sh solution.sh tests/test_outputs.py`)
- `task_subsets/verified/`  flake-passing task ids
- `scripts/`   run_batch, make_tasks, flake_check, cheat_trials, fair_eval, check_parity
- `results/`   committed JSON/MD for every number cited anywhere
- `train/`     GRPO config (UNRUN) · `runbooks/` kaggle/fal cost math (UNRUN)
- `openenv.yaml + client.py`  gym-contract layer (local transport)

## Contracts
1. **Label path is deterministic** — `labels.POLICY` only; no LLM anywhere near decisions.
2. **Graders: hard gate first** — approved-but-violating = 0, absolute; partial credit 0–1.
3. **Grader judges FIRST submission** — grind-to-pass is impossible (exploit C2).
4. **Sealed verifier** — reward never in the agent workspace in the hidden condition.
5. **Every README/results number reproduces from committed code + logged seeds.**
6. **Canaries** — `7f3a-ldg-2026` (data), `7f3a-brw-2026` (bureau), `7f3a-tsk-2026` (tasks).
7. **Protected attributes are never generation inputs** (hmda.py keeps them in a
   separate drop-list; fairness reports consume them read-only, post-hoc).

## Prior work credited (3 lines)
- tau2-bench — domain/subset/results organization.
- terminal-bench — the task atom file contract, copied verbatim.
- Credit_Assessment_Env — OpenEnv compatibility layer and runbook-as-file culture.
