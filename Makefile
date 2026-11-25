.PHONY: setup lint format test clean-data index ask

CONFIG ?= configs/ingestion/b0_token512.yaml
RETRIEVAL_CONFIG ?= configs/retrieval/b0_dense_top3.yaml

setup:
	uv sync --extra dev
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run pytest

clean-data:
	uv run python scripts/clean_data.py

index:
	uv run python scripts/build_index.py --config $(CONFIG)

ask:
	uv run python scripts/ask.py --config $(RETRIEVAL_CONFIG) "$(Q)"
