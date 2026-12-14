.PHONY: setup lint format test clean-data index ask chat eval golden-check qdrant-up qdrant-down

RETRIEVAL_CONFIG ?= configs/retrieval/b0_dense_top3.yaml
GOLDEN ?= v1
SPLIT ?= dev
METRICS ?= retrieval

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
	uv run python scripts/build_index.py --config $(RETRIEVAL_CONFIG)

qdrant-up:
	docker compose up -d qdrant

qdrant-down:
	docker compose stop qdrant

ask:
	uv run python scripts/ask.py --config $(RETRIEVAL_CONFIG) "$(Q)"

chat:
	uv run python scripts/chat_cli.py --config $(RETRIEVAL_CONFIG)

eval:
	uv run python scripts/run_eval.py --config $(RETRIEVAL_CONFIG) --split $(SPLIT) --metrics $(METRICS) --golden $(GOLDEN)

golden-check:
	uv run python scripts/check_golden.py --version $(GOLDEN) --config $(RETRIEVAL_CONFIG)
