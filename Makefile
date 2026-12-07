.PHONY: setup lint format test clean-data index ask chat eval-baseline golden-check

CONFIG ?= configs/ingestion/b0_token512.yaml
RETRIEVAL_CONFIG ?= configs/retrieval/b0_dense_top3.yaml
GOLDEN ?= v1
SAMPLE ?= 30
SEED ?= 42
DELAY ?= 1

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

chat:
	uv run python scripts/chat_cli.py --config $(RETRIEVAL_CONFIG)

eval-baseline:
	uv run python scripts/run_eval.py --config $(RETRIEVAL_CONFIG) --sample $(SAMPLE) --seed $(SEED) --delay $(DELAY)

golden-check:
	uv run python scripts/check_golden.py --version $(GOLDEN) --config $(RETRIEVAL_CONFIG)
