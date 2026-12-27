.PHONY: install test lint smoke audit train serve ui

CONFIG ?= configs/ensemble_stack.yaml
DATA ?=

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

smoke:
	python scripts/run_pipeline.py --config configs/smoke_cpu.yaml

audit:
	python scripts/audit_data.py --config configs/base.yaml $(if $(DATA),--data $(DATA))

train:
	python scripts/run_pipeline.py --config $(CONFIG)

serve:
	uvicorn veriscore.api.app:create_app --factory --host 0.0.0.0 --port 8000

ui:
	streamlit run app/dashboard.py
