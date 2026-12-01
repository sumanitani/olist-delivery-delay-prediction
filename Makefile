PYTHON ?= python3
RUN := $(if $(wildcard .venv/bin/python),.venv/bin/python,$(PYTHON))
export PYTHONPATH := src:$(PYTHONPATH)
export MPLBACKEND := Agg
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1

.PHONY: setup test demo download benchmark
setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install -e '.[dev]'

test:
	$(RUN) -m pytest -q

demo:
	$(RUN) -m olist_delay demo
	$(RUN) -m olist_delay score --input artifacts/example_orders.csv --artifact artifacts/demo.joblib --output reports/local/demo/review_queue.csv

download:
	$(RUN) -m olist_delay download

benchmark:
	$(RUN) -m olist_delay benchmark
