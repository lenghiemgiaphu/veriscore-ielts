.PHONY: setup install test lint smoke gpu-check audit train train-baseline train-v2 ablations report all-gpu learn api serve ui

CONFIG ?= configs/ensemble_stack.yaml
DATA ?=
PY ?= python
DATA_ARG = $(if $(DATA),--data $(DATA))

setup:
	$(PY) -m pip install -e ".[dev]"

install: setup

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

smoke:
	$(PY) scripts/run_pipeline.py --config configs/smoke_cpu.yaml $(DATA_ARG)

# Trains both real backbones briefly on synthetic rows. Needs a GPU, not your data.
gpu-check:
	$(PY) scripts/make_synthetic_data.py --out data/gpu_check.csv --min-words 1100
	$(PY) scripts/run_pipeline.py --config configs/gpu_check.yaml --data data/gpu_check.csv
	$(PY) scripts/run_pipeline.py --config configs/gpu_check_modernbert.yaml --data data/gpu_check.csv

audit:
	$(PY) scripts/audit_data.py --config configs/base.yaml $(DATA_ARG)

train:
	$(PY) scripts/run_pipeline.py --config $(CONFIG) $(DATA_ARG)

train-baseline:
	$(PY) scripts/run_pipeline.py --config configs/baseline_v1.yaml $(DATA_ARG)

train-v2:
	$(PY) scripts/run_pipeline.py --config configs/v2_deberta_multitask.yaml $(DATA_ARG)
	$(PY) scripts/run_pipeline.py --config configs/v2_modernbert.yaml $(DATA_ARG)
	$(PY) scripts/run_pipeline.py --config configs/ensemble_stack.yaml $(DATA_ARG)

ablations:
	$(PY) scripts/run_ablations.py --config $(CONFIG) $(DATA_ARG)

report:
	$(PY) scripts/export_plots.py --config $(CONFIG)
	$(PY) scripts/update_docs.py --config $(CONFIG)

# One after the other, also under make -j: later runs read what earlier ones saved.
all-gpu:
	$(MAKE) train-baseline
	$(MAKE) train-v2
	$(MAKE) ablations
	$(MAKE) report

# The learning app, opened in the browser.
learn:
	$(PY) scripts/start_app.py

api:
	$(PY) -m uvicorn veriscore.api.app:create_app --factory --host 127.0.0.1 --port 8000

serve: api

ui:
	$(PY) -m streamlit run app/dashboard.py
