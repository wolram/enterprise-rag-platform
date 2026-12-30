# Architecture

> **Status:** Sprint 001, Day 04. This document describes both the implemented slices and the target architecture. Sections that are not yet built are explicitly marked as planned.

## 1. Purpose

Enterprise RAG Platform ingests documents owned by an organisation and answers questions over them with traceable sources. It is designed as a retrieval service rather than a chat wrapper: retrieval quality, provenance, evaluation, and operational behaviour are first-class concerns.

The initial milestone (`v0.1.0`) covers the path from document ingestion to evaluated retrieval. Answer generation with citations and cloud providers follow in later sprints.

### Architectural drivers

| Driver | Consequence |
| --- | --- |
| Local-first development | Everything needed for development and tests runs on a laptop with Docker. No paid API is required. |
| Swappable models | Embeddings and LLM calls go through ports owned by the domain layer. Local and AWS Bedrock adapters implement the same contracts. |
| Traceable answers | Every chunk keeps document, page, hash, and source metadata so responses can cite their evidence. |
| Measurable retrieval | A versioned evaluation dataset and reproducible metrics are part of the repository, not an afterthought. |
| Reproducibility | Python and dependencies are locked with `uv`; infrastructure is defined in Compose; CI runs the same checks defined in the `Makefile`. |
| Operational readiness | The service is container-ready and designed for structured logs, tracing, and cost tracking before production use. |

### Non-goals for the first release

- A general-purpose conversational agent.
- A vector database other than PostgreSQL + pgvector.
- Multi-tenant authentication and authorisation (later epic).
- Dependence on a specific LLM framework such as LangChain or LlamaIndex.

## 2. Architectural style

The system is a **modular monolith** organised with **Ports and Adapters (Hexagonal Architecture)**. A single deployable API keeps operational complexity low while package boundaries make future extraction possible.

```mermaid
flowchart TB
    subgraph Driving["Driving adapters"]
        HTTP["HTTP API<br/>FastAPI · Pydantic"]
        CLI["CLI / scripts<br/>(planned)"]
    end

    subgraph Core["Application core"]
        APP["Application services<br/>Ingestion · Retrieval · Query"]
        DOMAIN["Domain<br/>Entities · Value objects · Ports"]
    end

    subgraph Driven["Driven adapters"]
        PARSERS["Document loaders<br/>PDF · TXT"]
        EMBED["Embedding providers<br/>Local · AWS Bedrock"]
        INDEX["Retrieval engine<br/>Vector · Full-text · Rerank"]
        GENERATION["LLM providers<br/>Ollama · AWS Bedrock"]
        STORAGE["Persistence<br/>PostgreSQL + pgvector · S3"]
    end

    HTTP --> APP
    CLI --> APP
    APP --> DOMAIN
    APP --> PORTS{{"Ports"}}
    PORTS -. implemented by .-> PARSERS
    PORTS -. implemented by .-> EMBED
    PORTS -. implemented by .-> INDEX
    PORTS -. implemented by .-> GENERATION
    PORTS -. implemented by .-> STORAGE
```

### Dependency rule

```text
api  ──────────────►  application  ──────────────►  domain
                              ▲
                              │ implements ports
                       infrastructure
```

- `domain` contains entities, value objects, and `Protocol` contracts. It imports no framework, driver, or SDK.
- `application` orchestrates use cases through domain contracts. It must not import from `infrastructure` or `api`.
- `infrastructure` contains concrete adapters (PostgreSQL, pgvector, sentence-transformers, Ollama, Bedrock, PyMuPDF). It depends on `domain` and may use third-party libraries.
- `api` translates HTTP requests into application calls and exposes Pydantic schemas. It does not contain retrieval or ingestion logic.
- `main.py` is the composition root: it reads settings, configures logging, builds adapters, wires services, and mounts routes.

## 3. Implemented slices (Days 01–04)

```mermaid
flowchart LR
    client[Client] -->|"GET /health · POST /documents · POST /search"| api["FastAPI app<br/>rag_platform.main"]
    api --> middleware["Request-ID + JSON access logging"]
    api --> errors["Exception handlers<br/>stable error envelope"]
    api --> routes["Health · Documents · Search routes"]
    config["Settings<br/>(env + .env, MAX_UPLOAD_BYTES)"] --> api
    config --> bootstrap["build_local_services"]
    bootstrap --> embed["EmbeddingProvider<br/>sentence-transformers (local, lazy)"]
    bootstrap --> repository["DocumentRepository + VectorStore<br/>PostgreSQL + pgvector · in-memory"]
    routes --> ingestion["IngestionService<br/>(application)"]
    routes --> search["SearchService<br/>(application)"]
    ingestion --> loaders["DocumentLoader adapters<br/>PyMuPDF · TXT"]
    ingestion --> normalizer["normalize_text"]
    ingestion --> chunker["split_text<br/>(ChunkingConfig)"]
    ingestion --> embed
    ingestion --> repository
    search --> embed
    search --> repository

    migrate["SQL migrations<br/>make db-migrate"] --> repository
    repository --> pg[("PostgreSQL 17<br/>pgvector")]

    tests["pytest<br/>unit + integration"] -. verifies .-> api
    tests -. verifies .-> ingestion
    tests -. verifies .-> search
    ci["GitHub Actions"] --> tests
    ci --> compose["Docker Compose"]
    compose --> pg
    tests -. "SELECT extversion" .-> pg
```

Implemented packages:

| Path | Responsibility today |
| --- | --- |
| `src/rag_platform/main.py` | FastAPI application factory: configures logging, resolves settings and services, installs exception handlers and request middleware, and mounts routers. |
| `src/rag_platform/bootstrap.py` | Local composition root wiring lazy sentence-transformers embeddings, PostgreSQL + pgvector, PDF/TXT loaders, `IngestionService`, and `SearchService` without network or database access at construction time. |
| `src/rag_platform/config.py` | Typed settings, validation, chunking + embedding + upload-size configuration, and libpq-compatible database URL. |
| `src/rag_platform/api/` | `GET /health`, `POST /documents`, `POST /search`, Pydantic request/response schemas, dependency providers, stable error envelope handlers, request-ID/access-log middleware, and OpenAPI error metadata. |
| `src/rag_platform/application/ingestion/` | `IngestionService` (load, normalise, chunk, embed, persist), text normalisation, and configurable overlapping chunking. |
| `src/rag_platform/application/retrieval/` | `SearchService` embedding queries and delegating exact similarity search through ports. |
| `src/rag_platform/application/services.py` | `ApplicationServices` container grouping the ingestion and search use cases. |
| `src/rag_platform/domain/` | Framework-free document, embedding, and search entities; chunking rules; domain errors including `StorageError`; `DocumentLoader`, `EmbeddingProvider`, `DocumentRepository`, and `VectorStore` ports. |
| `src/rag_platform/infrastructure/document_loaders/` | PyMuPDF PDF loader and encoding-aware plain-text loader. |
| `src/rag_platform/infrastructure/embeddings/` | Lazy local sentence-transformers provider with E5 prefixes, batching, and vector validation. AWS Bedrock adapter is planned. |
| `src/rag_platform/infrastructure/database/` | PostgreSQL + pgvector repository (wrapping driver failures in `StorageError`), packaged SQL migrations and migration runner, plus an in-memory repository/vector store for tests. |
| `src/rag_platform/infrastructure/llm/` | Package boundary for LLM provider adapters (planned). |
| `src/rag_platform/logging_config.py` | `JsonFormatter` and logging configuration redirecting root and Uvicorn loggers to one-line JSON. |
| `infra/postgres/init/` | First-boot SQL enabling the `vector` extension. |

## 4. Components and contracts

### 4.1 Ports

Ports are small `typing.Protocol` contracts defined in `domain/interfaces`. They exist only where substitution, isolation, or testing requires them.

| Port | Responsibility | Adapters |
| --- | --- | --- |
| `EmbeddingProvider` | Embed a batch of document chunks and embed a single query. | `sentence-transformers` (implemented local default), AWS Bedrock (planned opt-in). |
| `LLMProvider` | Generate a grounded answer from a prompt and retrieved context. | Ollama (planned default), AWS Bedrock Converse API (planned opt-in). |
| `DocumentLoader` | Extract text plus page metadata from a file. | PyMuPDF PDF and plain-text loaders (implemented). |
| `DocumentRepository` / `VectorStore` | Persist documents, chunks, embeddings, and metadata; execute similarity search with filters. | PostgreSQL + pgvector and in-memory adapters (implemented). |
| `DocumentStorage` | Store original source documents. | Local filesystem (planned), Amazon S3 (later epic). |

The implemented `EmbeddingProvider` contract (returns immutable validated vectors):

```python
from collections.abc import Sequence
from typing import Protocol

from rag_platform.domain.entities.embeddings import Embedding


class EmbeddingProvider(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]: ...

    def embed_query(self, text: str) -> Embedding: ...
```

### 4.2 Ingestion pipeline (steps 1–8 implemented)

1. `POST /documents` accepts a multipart PDF or TXT upload, reads at most `MAX_UPLOAD_BYTES + 1` bytes, rejects oversized files with `413 payload_too_large`, and delegates filename/extension validation, parsing, and ingestion to `IngestionService`.
2. Compute a SHA-256 content hash. If the document already exists, return the existing record (idempotent ingestion).
3. Extract text and page-level metadata through a `DocumentLoader`.
4. Normalise text (NFKC, line endings, whitespace, control and invisible characters).
5. Split text into overlapping chunks using configurable character size and overlap.
6. Attach metadata to every chunk: document ID, filename, page, chunk index, content hash, and deterministic chunk ID.
7. Embed chunks in batches through `EmbeddingProvider`, validating dimensions, finiteness, and non-zero vectors.
8. Persist document, chunks, and vectors in one transaction. Reprocessing the same content returns the existing document and never duplicates chunks.

See [ADR-0005](decisions/0005-content-addressed-documents-and-deterministic-ingestion.md) for the identity, deterministic ID, and page-scoped chunking decisions, and [ADR-0006](decisions/0006-local-embeddings-and-exact-cosine-search.md) for the embedding and exact cosine search decisions.

### 4.3 Retrieval and (later) grounded answering

1. Embed the user query with the same provider used at ingestion time (implemented in `SearchService`).
2. Run vector similarity search with optional metadata filters (implemented for exact cosine search with `filename` and `document_id` filters).
3. (Later) combine with PostgreSQL full-text search and rerank candidates.
4. Return chunks with scores and source references (`SearchResult` at the application boundary, serialized by `POST /search` with `chunk_id`, `document_id`, `chunk_index`, `text`, `page`, `filename`, `content_hash`, and `score`).
5. (Later) build a grounded prompt from the top-ranked chunks, call the LLM provider, and return an answer with citations. If evidence is insufficient, the system should say so rather than invent an answer.

### 4.4 HTTP API contract (Day 04)

| Endpoint | Request | Responses |
| --- | --- | --- |
| `GET /health` | — | `200` liveness payload. |
| `POST /documents` | multipart `file` (PDF or TXT) | `201` new document metadata + `already_existed: false`; `200` for identical bytes with original metadata + `already_existed: true`; `400 invalid_document`; `413 payload_too_large`; `415 unsupported_document_format`; `422 document_parse_error` / `empty_document` / `validation_error`; `503 embedding_unavailable` / `storage_unavailable`; `500 internal_error`. |
| `POST /search` | JSON `query` (1–4000 chars), optional `limit` (1–50, default 5), optional `filename`, optional UUID `document_id` | `200` `{query, results}` ordered by descending cosine similarity; `422 invalid_query` for whitespace-only queries; `422 validation_error` for malformed or unknown fields; `503 embedding_unavailable` / `storage_unavailable`; `500 internal_error`. |

All non-success responses use `{"error": {"code", "message", "request_id", "details"}}`. Unknown routes and unsupported methods are wrapped by the same handlers (`404 not_found`, `405 method_not_allowed`). `details` lists field-level validation issues `{field, message, type}` when applicable. Every response carries `X-Request-ID`, which matches `error.request_id` on failures. See [ADR-0007](decisions/0007-http-retrieval-api-error-envelope-and-structured-logs.md).

## 5. Data and storage

PostgreSQL is the single system of record for the first release. The `vector` extension is enabled by `infra/postgres/init/001-enable-vector.sql` when the container initialises a fresh volume, and the first packaged migration also runs `CREATE EXTENSION IF NOT EXISTS vector`.

Current schema (migration `0001_documents_and_chunks`):

- `documents` — `id` UUID primary key, `filename`, `format` (`pdf` or `txt`), `content_hash` SHA-256 with unique constraint and length check, `created_at`.
- `chunks` — `id` UUID primary key, `document_id` foreign key with cascade delete, `chunk_index`, `text`, `page` (nullable), `filename`, `content_hash`, `character_count`, `embedding vector(384)`, `created_at`, unique `(document_id, chunk_index)`.
- B-tree indexes support `document_id` and `filename` filters. Exact cosine search orders by `1 - (embedding <=> query::vector)` with deterministic ID tie-breaking; an approximate ANN index is intentionally deferred (ADR-0004, ADR-0006).

Migrations live inside the package at `src/rag_platform/infrastructure/database/migrations`, are applied idempotently by `make db-migrate` (`python -m rag_platform.infrastructure.database.migrate`), and are tracked in `schema_migrations`. The `vector(384)` dimension matches the default `intfloat/multilingual-e5-small` model; changing model dimension requires a migration and re-embedding. An in-memory repository/vector store mirrors the same contracts for tests and local flows.

## 6. Cross-cutting concerns

- **Configuration:** `pydantic-settings` reads environment variables and `.env`; defaults are local-only. Chunking uses `CHUNK_SIZE` and `CHUNK_OVERLAP`; embeddings use `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`, and `EMBEDDING_BATCH_SIZE`; uploads are bounded by `MAX_UPLOAD_BYTES` (default 10 MiB). `.env` is ignored by Git; `.env.example` documents required values.
- **Secrets:** never committed. AWS credentials, when supported, come from the standard AWS credential chain and are never stored in code or settings files.
- **Logging:** single-line JSON via `JsonFormatter` with UTC ISO-8601 timestamps and structured extras; Uvicorn loggers propagate through the same handler. Middleware assigns a per-request UUID, sets `X-Request-ID`, and logs method, path, status, and duration. Ingestion/retrieval logs record metadata and counts but never document content, query text, or result text. OpenTelemetry tracing remains planned for a later epic.
- **Error handling:** every failure returns the stable `{"error": {code, message, request_id, details}}` envelope. Domain errors map to explicit HTTP status/code pairs at the API boundary (including `StorageError`/`EmbeddingError` → 503); request validation errors return 422 with field details; unexpected exceptions return a generic 500 and log the stack trace server-side only.
- **Testing:** unit tests isolate the core with fake ports and never download embedding models; integration tests exercise real PDF/TXT loaders and PostgreSQL + pgvector through Compose (database tests skip when PostgreSQL is unavailable unless `REQUIRE_DATABASE=1`). No test may call a paid API.
- **Cost control:** local models are the default; sentence-transformers runs on CPU and lazy-loads weights on first real use. Cloud adapters are explicit opt-ins and will be tested with fakes only.

## 7. Deployment evolution

The first release runs locally: Python process via `uv` plus PostgreSQL in Docker. Later epics add a multi-stage application image, a CI job that builds it, and AWS deployment (Terraform, S3, Bedrock) gated behind explicit configuration. AWS is never required for local development or CI.

## 8. Decision records

- [ADR-0001: Modular monolith with Ports and Adapters](decisions/0001-modular-monolith-and-ports-and-adapters.md)
- [ADR-0002: Local-first providers with optional AWS Bedrock](decisions/0002-local-first-with-optional-aws-bedrock.md)
- [ADR-0003: Python 3.12 with uv, Ruff, mypy, and pytest](decisions/0003-python-uv-and-quality-gates.md)
- [ADR-0004: PostgreSQL with pgvector as the initial store](decisions/0004-postgresql-pgvector-as-initial-store.md)
- [ADR-0005: Content-addressed documents and deterministic ingestion](decisions/0005-content-addressed-documents-and-deterministic-ingestion.md)
- [ADR-0006: Local sentence-transformers embeddings and exact cosine search](decisions/0006-local-embeddings-and-exact-cosine-search.md)
- [ADR-0007: HTTP retrieval API, error envelope, and structured logging](decisions/0007-http-retrieval-api-error-envelope-and-structured-logs.md)
