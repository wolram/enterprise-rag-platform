# Enterprise RAG Platform

A production-oriented Retrieval-Augmented Generation (RAG) platform with modular LLM and embedding providers, traceable sources, automated evaluation, observability, and CI/CD.

The goal is not another chat demo. It is a knowledge-retrieval service built the way a real engineering team would build it: explicit contracts, reproducible environments, automated quality gates, and measurable retrieval quality.

> **Current status — Sprint 001, Day 03 (Embeddings & Vector Storage).** The repository ships the engineering foundation, the ingestion core (PDF/TXT loaders, normalisation, configurable chunking, deterministic metadata, idempotent ingestion), local sentence-transformers embeddings, PostgreSQL + pgvector persistence with SQL migrations, and exact cosine similarity search with metadata filters. HTTP ingestion and retrieval endpoints arrive on Day 4 and are tracked in the [roadmap](#roadmap).

## What works today

- Hexagonal (Ports and Adapters) package layout with a composition root.
- FastAPI application with `GET /health`, Swagger UI at `/docs`, and OpenAPI at `/openapi.json`.
- Typed configuration via `pydantic-settings`; no secrets in source control.
- PostgreSQL 17 with the `vector` extension enabled on first boot through Docker Compose.
- Document ingestion core behind `DocumentLoader` and `DocumentRepository` ports:
  - PDF loader backed by PyMuPDF with one-based page metadata and explicit failures for malformed, empty, and password-protected files.
  - Plain-text loader with UTF-8, BOM-marked UTF-16/UTF-32, and CP1252/Latin-1 decoding.
  - Deterministic text normalisation (NFKC, line endings, whitespace, control and invisible characters).
  - Configurable overlapping chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`) that respects word boundaries.
  - SHA-256 content hashing, deterministic UUIDv5 document/chunk IDs, and idempotent re-ingestion.
- Embedding and vector storage core:
  - `EmbeddingProvider` port with a lazy, CPU-first local sentence-transformers provider (`intfloat/multilingual-e5-small`, 384 dimensions, E5 query/passage prefixes, batching, vector validation).
  - Ingestion embeds chunks in batches and persists documents, chunks, and vectors in one PostgreSQL transaction.
  - Packaged SQL migrations (`make db-migrate`) creating `documents`, `chunks`, and a `vector(384)` column with a unique content-hash constraint.
  - `SearchService` for exact cosine similarity search with optional filename and document-ID filters, plus an in-memory store implementing the same contracts for tests.
- Reproducible dependency management with `uv` and a committed lockfile.
- Ruff (lint + format), mypy in strict mode, and pytest with coverage thresholds.
- GitHub Actions pipeline: lint, formatting, typing, unit tests with coverage, and a PostgreSQL + pgvector integration job.
- MIT license.

**Not implemented yet:** HTTP upload/retrieval endpoints, LLM providers, Ragas evaluation, OpenTelemetry, authentication, and AWS deployment. Ingestion and search are currently invoked programmatically through `IngestionService` and `SearchService`. The local embedding model weights are downloaded on first real use; tests never download models and nothing in this repository calls a paid API.

## Architecture

The system is a modular monolith with Ports and Adapters. The dependency rule points inward: `api → application → domain`, and `infrastructure` implements contracts owned by `domain`. The application layer never imports a concrete model provider, database driver, or document parser.

```mermaid
flowchart LR
    client[Client] --> api["API<br/>FastAPI · REST · Pydantic"]
    api --> app["Application<br/>Ingestion · Retrieval · Query"]
    app --> domain["Domain<br/>Entities · Ports"]
    app --> ports{"Ports"}
    ports --> embeddings["Embedding providers<br/>Local · Bedrock"]
    ports --> retrieval["Retrieval engine<br/>Vector · Full-text · Rerank"]
    ports --> llm["LLM providers<br/>Ollama · Bedrock"]
    ports --> store["Document storage<br/>PostgreSQL + pgvector · S3"]
    embeddings --> db[(PostgreSQL + pgvector)]
    retrieval --> db
```

The diagram shows the target architecture; see [What works today](#what-works-today) for the implemented slice. More detail is in [docs/architecture.md](docs/architecture.md), and the key decisions are recorded as ADRs in [docs/decisions](docs/decisions).

### Repository layout

```text
.
├── src/rag_platform/
│   ├── api/                  # FastAPI routes and Pydantic schemas (inbound adapter)
│   ├── application/          # Ingestion, retrieval, and query use cases
│   ├── domain/               # Entities and provider contracts (ports)
│   ├── infrastructure/       # Embeddings, database, document loaders, LLM adapters
│   ├── config.py             # Typed, environment-driven settings
│   ├── logging_config.py     # Logging bootstrap
│   └── main.py               # Composition root and FastAPI app
├── tests/
│   ├── unit/                 # Fast, isolated tests
│   └── integration/          # Tests against real infrastructure (Docker)
├── evals/                    # Evaluation datasets, metrics, and reports (Week 1, Day 5)
├── docs/
│   ├── architecture.md
│   └── decisions/            # Architecture Decision Records
├── infra/postgres/init/      # Bootstrap SQL for the local database
├── scripts/                  # Operational helper scripts
├── .github/workflows/ci.yml  # GitHub Actions pipeline
├── docker-compose.yml        # PostgreSQL + pgvector for local development
├── Makefile                  # Common developer commands
├── pyproject.toml            # Project metadata and tool configuration
└── uv.lock                   # Reproducible dependency graph
```

## Quick start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (installs and manages Python 3.12 for you)
- Docker with Compose v2 — required for PostgreSQL + pgvector and integration tests
- `make` — optional; every command has a direct equivalent
- Git

No AWS account, API keys, or paid services are required.

### 1. Install dependencies

```bash
git clone https://github.com/wolram/enterprise-rag-platform.git
cd enterprise-rag-platform
cp .env.example .env
make install
```

`make install` runs `uv sync --locked --dev`, which downloads Python 3.12 if needed and installs the exact locked dependency versions into `.venv`.

### 2. Start PostgreSQL + pgvector

```bash
make db-up
```

This runs `docker compose up -d --wait db`. The container is reported healthy only after PostgreSQL accepts connections. On first boot, `infra/postgres/init/001-enable-vector.sql` enables the `vector` extension.

Apply the packaged schema migrations:

```bash
make db-migrate
```

This creates the `documents` and `chunks` tables (including the `vector(384)` embedding column) and records applied versions in `schema_migrations`. The command is idempotent.

### 3. Run the test suite

```bash
make test
```

The database integration tests connect to the service started in the previous step, verify that pgvector is enabled, and exercise persistence and search through the PostgreSQL repository after applying migrations. If PostgreSQL is unreachable, those tests are skipped with an explanation. To make database availability mandatory, run:

```bash
make test-integration
```

To reproduce the checks executed in CI locally:

```bash
make check
```

### 4. Run the API

```bash
make run
```

Then open:

- Liveness: <http://127.0.0.1:8000/health>
- Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI schema: <http://127.0.0.1:8000/openapi.json>

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "service": "Enterprise RAG Platform",
  "version": "0.1.0",
  "environment": "local"
}
```

### 5. Stop the database

```bash
make db-down
```

`make db-down` stops and removes the container but keeps the named data volume, so the next `make db-up` resumes with the same data. To permanently delete the local database volume, run the destructive reset explicitly:

```bash
make db-reset
```

## Configuration

Settings are read from environment variables and from `.env` (see `.env.example`). Defaults are safe for local development only.

| Variable            | Default               | Notes                                      |
| ------------------- | --------------------- | ------------------------------------------ |
| `APP_ENV`           | `local`               | `local`, `test`, `staging`, or `production` |
| `LOG_LEVEL`         | `INFO`                | Standard Python log levels                  |
| `POSTGRES_USER`     | `rag`                 | Database user                               |
| `POSTGRES_PASSWORD` | `rag_local_only`      | Local development credential; never reuse   |
| `POSTGRES_DB`       | `rag`                 | Database name                               |
| `POSTGRES_HOST`     | `localhost`           | Database host                               |
| `POSTGRES_PORT`     | `5432`                | Database port                               |
| `CHUNK_SIZE`        | `800`                 | Maximum characters per chunk (after normalisation) |
| `CHUNK_OVERLAP`     | `120`                 | Maximum overlapping characters between chunks; must be smaller than `CHUNK_SIZE` |
| `EMBEDDING_MODEL`   | `intfloat/multilingual-e5-small` | Local sentence-transformers model; downloaded on first use |
| `EMBEDDING_DIMENSION` | `384`               | Must match the model output and the `chunks.embedding` column; changing it requires a migration |
| `EMBEDDING_BATCH_SIZE` | `32`                | Number of texts embedded per model call |

`Settings.database_url` builds the libpq-compatible connection string used by the application and integration tests. Real credentials must be supplied through the environment or a secret manager and must never be committed.

## Quality gates

| Command              | What it runs                                                        |
| -------------------- | ------------------------------------------------------------------- |
| `make lint`          | `ruff check .` and `ruff format --check .`                          |
| `make format`        | `ruff format .` and `ruff check --fix .`                            |
| `make typecheck`     | `mypy .` (strict on `src` and `tests`)                              |
| `make test`          | `pytest` (unit tests, plus integration tests when the database is up) |
| `make test-unit`     | `pytest tests/unit`                                                 |
| `make test-integration` | `REQUIRE_DATABASE=1 pytest tests/integration`                    |
| `make coverage`      | Unit tests only, with branch measurement; fails below 80% total     |
| `make check`         | Lint, type checking, and coverage exactly as CI runs them           |
| `make run`           | Uvicorn with autoreload on `127.0.0.1:8000`                         |
| `make db-up`         | Start PostgreSQL + pgvector and wait for health                     |
| `make db-down`       | Stop the database while preserving its data volume                  |
| `make db-reset`      | Stop the database and permanently delete its data volume            |
| `make db-migrate`    | Apply pending packaged SQL migrations to the configured database    |

The CI workflow in [.github/workflows/ci.yml](.github/workflows/ci.yml) has two independent jobs:

1. **Quality** — installs from the lockfile, runs Ruff, mypy, and unit tests with coverage.
2. **Database integration** — boots the real `docker-compose.yml` service, waits for health, then runs the integration tests with `REQUIRE_DATABASE=1`.

## Testing strategy

- **Unit tests** are fast and never touch the network or a database.
- **Integration tests** exercise real adapters: the PDF/TXT ingestion pipeline through the ingestion service, and PostgreSQL + pgvector persistence/search through Compose (skipped when the database is unavailable unless `REQUIRE_DATABASE=1`). They use the same `.env` configuration as the application.
- **No paid calls or model downloads in tests**: tests use deterministic fake embedding providers. The local sentence-transformers model is only loaded in real application use, and future LLM/cloud providers are tested at their port boundaries with fakes.
- **Coverage**: CI enforces at least 80% combined line and branch coverage (`--cov-fail-under=80`) with branch measurement enabled. The domain-rule target is tracked as the project grows.

## Engineering workflow

Development follows Conventional Commits, short-lived branches, and pull requests even for a solo maintainer. Every change must pass lint, typing, and tests, and architectural decisions are recorded as ADRs. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow, branch naming, and Definition of Done.

## Roadmap

Sprint 001 — four weeks, with at least one verifiable GitHub deliverable every week.

- [x] **Day 1 — Engineering Foundation:** repository, tooling, hexagonal skeleton, PostgreSQL + pgvector, CI.
- [x] **Day 2 — Document Ingestion:** PDF/TXT loaders, normalisation, configurable chunking, metadata, content hashing, idempotent ingestion.
- [x] **Day 3 — Embeddings & Vector Storage:** embedding port, local provider, pgvector persistence, similarity search, metadata filters.
- [ ] **Day 4 — Retrieval API:** ingestion and retrieval endpoints, error handling, structured logs, HTTP integration tests.
- [ ] **Day 5 — Quality & Delivery:** evaluation dataset, Recall@K and Precision@K, end-to-end tests, Docker image build in CI, `v0.1.0`.

Later epics cover grounded generation with citations, hybrid search and reranking, Ragas evaluation, observability, and AWS deployment. AWS Bedrock remains an optional, opt-in adapter; local execution is the default path.

## License

[MIT](LICENSE) © 2026 Marlow Sousa
