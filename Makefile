.PHONY: setup lint format test clean-data index ask chat eval eval-safety scenarios compare golden-check qdrant-up qdrant-down

RETRIEVAL_CONFIG ?= configs/retrieval/rag_v02_dense.yaml
SAFETY_CONFIG ?= configs/safety/rules_only.yaml
CHAT_USER ?= demo
GOLDEN ?= v1
SPLIT ?= dev
METRICS ?= retrieval
ARGS ?=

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
	uv run python scripts/build_index.py --config $(RETRIEVAL_CONFIG) $(ARGS)

qdrant-up:
	docker compose up -d qdrant

qdrant-down:
	docker compose stop qdrant

ask:
	uv run python scripts/ask.py --config $(RETRIEVAL_CONFIG) "$(Q)"

chat:
	uv run python scripts/chat_cli.py --config $(RETRIEVAL_CONFIG) --safety-config $(SAFETY_CONFIG) --user $(CHAT_USER)

eval:
	uv run python scripts/run_eval.py --config $(RETRIEVAL_CONFIG) --split $(SPLIT) --metrics $(METRICS) --golden $(GOLDEN) $(ARGS)

eval-safety:
	uv run python scripts/eval_safety.py --config $(SAFETY_CONFIG) --split $(SPLIT) $(ARGS)

scenarios:
	uv run python scripts/run_scenarios.py --config $(RETRIEVAL_CONFIG) --safety-config $(SAFETY_CONFIG) $(ARGS)

compare:
	uv run python scripts/compare_runs.py --base $(BASE) --new $(NEW) $(ARGS)

golden-check:
	uv run python scripts/check_golden.py --version $(GOLDEN) --config $(RETRIEVAL_CONFIG)
