.PHONY: build test run prepare stats notebooks

build:
	docker compose build

test:
	docker compose run --rm benchmark python -m pytest tests/

run:
	docker compose run --rm benchmark

prepare:
	docker compose run --rm benchmark python scripts/prepare_datasets.py

stats:
	docker compose run --rm benchmark python scripts/dataset_statistics.py

notebooks:
	docker compose up notebooks
