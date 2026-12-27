PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: help install data dataset experiments experiments-fast compare export api test lint format docker-build docker-run clean

help:
	@echo "install          create venv and install pinned dependencies"
	@echo "data             download/cache real daily prices"
	@echo "dataset          build point-in-time features into data/processed"
	@echo "experiments      full walk-forward backtest for every model x symbol"
	@echo "experiments-fast CI-sized backtest (fewer folds, fewer LSTM epochs)"
	@echo "compare          test every model against the simple baselines"
	@echo "export           train final models on all history into models/"
	@echo "api              serve the FastAPI app on :8000"
	@echo "test             ruff check + pytest with 80% coverage gate"
	@echo "docker-build     build the CPU-only service image"

install:
	python3.11 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PY) -m finforecast.data.loader --symbols SPY,AAPL,TLT --start 2010-01-01 --end 2024-12-31

dataset:
	$(PY) scripts/make_dataset.py

experiments:
	$(PY) scripts/run_experiments.py

experiments-fast:
	$(PY) scripts/run_experiments.py --fast

compare:
	$(PY) scripts/compare_baselines.py

export:
	$(PY) scripts/export_models.py

api:
	$(PY) -m uvicorn finforecast.api.main:app --host 0.0.0.0 --port 8011

test:
	$(PY) -m ruff check .
	$(PY) -m pytest --cov=finforecast --cov-report=term-missing --cov-fail-under=80

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff check . --fix

docker-build:
	docker build -t finforecastlab:latest .

docker-run:
	docker run --rm -p 8011:8000 finforecastlab:latest

clean:
	rm -rf data/raw/*.csv data/processed/*.parquet results/figures/*.png .pytest_cache .ruff_cache
