PYTHON := python3

.PHONY: data db tasks flake cheat fair all check
all: data db tasks flake cheat fair check

data:   ## generate batch-001 (deterministic, seedlogged) + QA report
	$(PYTHON) scripts/run_batch.py

db:     ## build the sqlite env over batch-001
	LB_DB=data/batches/batch-001/files.db $(PYTHON) -c "import sys; sys.path[:0]=['.','data/generators']; from env.tools import build_db; build_db()"

tasks:  ## write 12 terminal-bench-format task atoms
	$(PYTHON) scripts/make_tasks.py

flake:  ## oracle x5 + NOP x1 per task -> results/flake_table.md
	$(PYTHON) scripts/flake_check.py

cheat:  ## scripted exploit trials + tracegrade integration -> results/exploit_log.md
	$(PYTHON) scripts/cheat_trials.py

fair:   ## pass-rate slices by difficulty/anomaly -> results/fair_eval.json
	$(PYTHON) scripts/fair_eval.py

check:  ## README headline numbers == committed results files
	$(PYTHON) scripts/check_parity.py
