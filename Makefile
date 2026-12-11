PYTHON ?= python
DATA ?= data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv
.PHONY: install audit train dev test lint build smoke
install:
	$(PYTHON) -m pip install -r requirements-dev.lock.txt
	npm ci --prefix frontend
audit:
	$(PYTHON) -m scripts.audit_data --data-path "$(DATA)"
train:
	$(PYTHON) -m ml.train --data-path "$(DATA)" --recall-target 0.80
dev:
	$(PYTHON) scripts/dev.py
test:
	$(PYTHON) -m pytest --cov=ml --cov=backend/app
	npm --prefix frontend test
lint:
	$(PYTHON) -m ruff check ml backend scripts
	$(PYTHON) -m ruff format --check ml backend scripts
	npm --prefix frontend run lint
	npm --prefix frontend run typecheck
build:
	npm --prefix frontend run build
smoke:
	$(PYTHON) -m scripts.smoke
