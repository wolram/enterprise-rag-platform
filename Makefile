.DEFAULT_GOAL := help

UV ?= uv
COMPOSE ?= docker compose

.PHONY: help install format lint typecheck test test-unit test-integration coverage check run db-up db-down db-reset db-migrate db-logs

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install the locked Python environment
	$(UV) sync --locked --dev

format: ## Format and auto-fix the codebase
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

lint: ## Check formatting and lint rules
	$(UV) run ruff format --check .
	$(UV) run ruff check .

typecheck: ## Run static type checking
	$(UV) run mypy .

test: ## Run all tests (integration tests skip when the database is unavailable)
	$(UV) run pytest

test-unit: ## Run unit tests only
	$(UV) run pytest tests/unit

test-integration: ## Run integration tests (requires the database)
	REQUIRE_DATABASE=1 $(UV) run pytest tests/integration

coverage: ## Run unit tests with branch coverage, failing below 80%
	$(UV) run pytest tests/unit --cov=rag_platform --cov-report=term-missing --cov-fail-under=80

check: lint typecheck coverage ## Reproduce the CI quality checks locally

run: ## Start the API locally with autoreload
	$(UV) run uvicorn rag_platform.main:app --reload --host 127.0.0.1 --port 8000

db-up: ## Start PostgreSQL + pgvector and wait until it is healthy
	$(COMPOSE) up -d --wait db

db-down: ## Stop the database, preserving its data volume
	$(COMPOSE) down --remove-orphans

db-reset: ## Stop the database and permanently delete its data volume
	$(COMPOSE) down --volumes --remove-orphans

db-migrate: ## Apply pending SQL migrations to the local database
	$(UV) run python -m rag_platform.infrastructure.database.migrate

db-logs: ## Follow database logs
	$(COMPOSE) logs -f db
