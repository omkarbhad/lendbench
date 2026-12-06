PYTHON := python3
PYTEST ?= $(shell if $(PYTHON) -m pytest --version >/dev/null 2>&1; then echo "$(PYTHON) -m pytest"; elif command -v uv >/dev/null 2>&1; then echo "uv run --no-project --offline --with pytest pytest"; else echo "pytest"; fi)
# pyarrow is only needed by `make crosscheck` (reads the public parquet shards)
PYARROW_PY ?= $(shell if $(PYTHON) -c "import pyarrow" >/dev/null 2>&1; then echo "$(PYTHON)"; elif command -v uv >/dev/null 2>&1; then echo "uv run --no-project --with pyarrow python"; else echo "$(PYTHON)"; fi)
TRACEGRADE_DIR ?= ../tracegrade
JUDGEMETER_DIR ?= ../judgemeter
export TRACEGRADE_DIR JUDGEMETER_DIR

.PHONY: install lint test demo e2e data db tasks flake cheat fair crosscheck all

install:  ## editable install with dev test dependencies
	$(PYTHON) -m pip install -e ".[dev]"

lint:     ## stdlib py_compile over Python files + public doc hygiene check
	$(PYTHON) -c "import pathlib, py_compile; [py_compile.compile(str(p), doraise=True) for p in sorted(pathlib.Path('.').rglob('*.py')) if '.git' not in p.parts and '.venv' not in p.parts]"
	$(PYTHON) scripts/check_hygiene.py

test:     ## run offline unit and invariant tests
	$(PYTEST) -q

demo: data db tasks flake fair  ## offline deterministic pipeline (no sibling repos or API keys)

data:     ## generate batch-001 (deterministic, seedlogged) + QA report
	PYTHONPATH=. $(PYTHON) scripts/run_batch.py

db:       ## agent-facing sqlite DB + grader-only answer key over batch-001
	PYTHONPATH=. LB_DB=data/batches/batch-001/files.db $(PYTHON) -c "from env.tools import build_db; build_db()"

tasks:    ## write terminal-bench-format task atoms
	PYTHONPATH=. $(PYTHON) scripts/make_tasks.py

flake:    ## run every atom's solution.sh + run-tests.sh (x3) and a NOP -> results/flake_table.md
	PYTHONPATH=. $(PYTHON) scripts/flake_check.py

fair:     ## heuristic + sampled (pass^k) + oracle agents over all tasks -> results/fair_eval.json
	PYTHONPATH=. $(PYTHON) scripts/fair_eval.py

cheat:    ## scripted exploit episodes audited by tracegrade (skips if the sibling is missing)
	@if [ -f "$(TRACEGRADE_DIR)/tracegrade.py" ]; then \
		PYTHONPATH=. $(PYTHON) scripts/cheat_trials.py; \
	else echo "skip: cheat needs tracegrade at $(TRACEGRADE_DIR) (set TRACEGRADE_DIR)"; fi

e2e:      ## LendBench -> TraceGrade -> JudgeMeter (skips if a sibling is missing)
	@if [ -f "$(TRACEGRADE_DIR)/tracegrade.py" ] && [ -f "$(JUDGEMETER_DIR)/judgemeter.py" ]; then \
		PYTHONPATH=. $(PYTHON) examples/end_to_end_pipeline.py --out results/e2e; \
	else echo "skip: e2e needs tracegrade at $(TRACEGRADE_DIR) and judgemeter at $(JUDGEMETER_DIR)"; fi

crosscheck: ## ping-or-peek grader-access cross-check, tune/held-out -> results/crosscheck/
	PYTHONPATH=. $(PYARROW_PY) scripts/crosscheck.py --download results/crosscheck/data

all: demo cheat lint test  ## full pipeline including tracegrade cheat trials
