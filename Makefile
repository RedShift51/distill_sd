# Video distillation bench (Wan 2.1 1.3B). Paid targets refuse to run without CONFIRM=1 (modal_app.py also checks the cost ledger).
PY      ?= .venv-torch/bin/python
MODAL   ?= modal
export MODAL_PROFILE ?= winterge77

.PHONY: help test lint test-sd prompts lock raw ledger guard smoke run run-bg collect latency fetch-videos clean

help:
	@echo "free:  make test | lint | test-sd | prompts | lock | raw | ledger"
	@echo "paid:  make smoke CONFIRM=1 | run CONFIRM=1 RUN=s1 | latency CONFIRM=1   (wait for the go-ahead; see PLAN.md for costs)"

test:            ## offline unit tests of the video harness (no GPU, no network)
	$(PY) -m pytest -q tests

lint:            ## ruff (config in pyproject.toml)
	ruff check . && ruff format --check .

test-sd:         ## archived SD experiment tests
	cd experiments/sd15_faces && ../../.venv/bin/python -m pytest -q tests

prompts:         ## regenerate prompts.json (fixed seeds)
	$(PY) make_prompts.py

lock:            ## re-resolve requirements.lock for the Modal image (Linux x86_64, py3.11); resolution only, not a runtime check
	uv pip compile requirements.in --python-version 3.11 --python-platform x86_64-manylinux_2_28 -o requirements.lock

raw:             ## rebuild results/raw.csv from results/raw_<run>.csv
	$(PY) -c "from vdbench.runner import rebuild_raw; print(rebuild_raw('results'), 'rows')"

ledger:          ## print the spend recorded on the Modal volume (free)
	$(MODAL) run modal_app.py::ledger

RUN ?= s1
guard:
	@test "$(CONFIRM)" = "1" || (echo "refusing: this spends money. Re-run with CONFIRM=1 after the go-ahead." && exit 1)

SMOKE_RUN ?= smoke
smoke: guard      ## use a NEW SMOKE_RUN after any environment change: a finished run id is resumed, not redone
	$(MODAL) run modal_app.py::smoke --confirm --run-id $(SMOKE_RUN)

run: guard  ## attached: needs this machine online until it ends
	$(MODAL) run modal_app.py::run --run-id $(RUN) --confirm

run-bg: guard  ## spawned on Modal: safe to go offline; then `make collect`
	$(MODAL) run --detach modal_app.py::run_bg --run-id $(RUN) --confirm

collect:  ## free: pull the shards of a (detached) run into results/raw_<RUN>.csv
	$(MODAL) run modal_app.py::collect --run-id $(RUN)

latency: guard
	$(MODAL) run modal_app.py::latency_run --run-id lat-$(RUN) --confirm

fetch-videos:    ## download generated videos of a run from the Modal volume
	$(MODAL) volume get distill-video-vol runs/$(RUN)/videos results/runs/$(RUN)/videos

clean:
	rm -rf .pytest_cache __pycache__ vdbench/__pycache__ tests/__pycache__
