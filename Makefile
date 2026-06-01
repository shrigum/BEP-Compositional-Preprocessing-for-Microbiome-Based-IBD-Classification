.PHONY: build test run run-verbose prepare stats analyse notebooks

build:
	docker compose build

test:
	docker compose run --rm benchmark python -m pytest tests/

run:
	docker compose run --rm benchmark

run-verbose:
	docker compose run --rm benchmark python scripts/evaluate.py -v

prepare:
	docker compose run --rm benchmark python scripts/prepare_datasets.py

stats:
	docker compose run --rm benchmark python scripts/dataset_statistics.py

analyse:
	docker compose run --rm benchmark python scripts/statistical_analysis.py

notebooks:
	docker compose up notebooks
