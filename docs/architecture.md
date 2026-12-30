# Architecture

> **Status:** Sprint 001, Day 02. This document describes both the implemented slices and the target architecture. Sections that are not yet built are explicitly marked as planned.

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

## 3. Implemented slices (Days 01–02)

```mermaid
flowchart LR
    client[Client] -->|"GET /health"| api["FastAPI app<br/>rag_platform.main"]
    api --> health["Health route"]
    health --> schemas["HealthResponse<br/>(Pydantic)"]
    config["Settings<br/>(env + .env)"] --> api

    uploader["Caller / future HTTP route"] --> service["IngestionService<br/>(application)"]
    service --> loaders["DocumentLoader adapters<br/>PyMuPDF · TXT"]
    service --> normalizer["normalize_text"]
    service --> chunker["split_text<br/>(ChunkingConfig)"]
    service --> repository["DocumentRepository<br/>in-memory adapter (Day 02)"]

    tests["pytest<br/>unit + integration"] -. verifies .-> api
    tests -. verifies .-> service
    ci["GitHub Actions"] --> tests
    ci --> compose["Docker Compose"]
    compose --> pg[("PostgreSQL 17<br/>pgvector")]
    tests -. "SELECT extversion" .-> pg
```

Implemented packages:

| Path | Responsibility today |
| --- | --- |
| `src/rag_platform/main.py` | Application factory, logging setup, router registration. |
| `src/rag_platform/config.py` | Typed settings, validation, chunking configuration, and libpq-compatible database URL. |
| `src/rag_platform/api/` | `GET /health`, OpenAPI metadata, response schema. HTTP ingestion/retrieval routes are planned for Day 04. |
| `src/rag_platform/application/ingestion/` | `IngestionService`, text normalisation, and configurable overlapping chunking. |
| `src/rag_platform/domain/` | Framework-free document entities, chunking rules, ingestion errors, and `DocumentLoader` / `DocumentRepository` ports. |
| `src/rag_platform/infrastructure/document_loaders/` | PyMuPDF PDF loader and encoding-aware plain-text loader. |
| `src/rag_platform/infrastructure/database/` | In-memory `DocumentRepository` adapter for tests and pre-database local use. PostgreSQL adapter is planned for Day 03. |
| `src/rag_platform/infrastructure/embeddings/`, `llm/` | Package boundaries for provider adapters (planned). |
| `infra/postgres/init/` | First-boot SQL enabling the `vector` extension. |

## 4. Planned components

### 4.1 Ports

Ports are small `typing.Protocol` contracts defined in `domain/interfaces`. They exist only where substitution, isolation, or testing requires them.

| Port | Responsibility | Planned adapters |
| --- | --- | --- |
| `EmbeddingProvider` | Embed a batch of document chunks and embed a single query. | `sentence-transformers` (default, local), AWS Bedrock (opt-in). |
| `LLMProvider` | Generate a grounded answer from a prompt and retrieved context. | Ollama (default, local), AWS Bedrock Converse API (opt-in). |
| `DocumentLoader` | Extract normalised text plus page/section metadata from a file. | PyMuPDF (PDF), plain-text loader. |
| `ChunkRepository` / `VectorStore` | Persist chunks, embeddings, and metadata; execute similarity search with filters. | PostgreSQL + pgvector. |
| `DocumentStorage` | Store original source documents. | Local filesystem (default), Amazon S3 (later epic). |

The first port to be implemented is `EmbeddingProvider` on Day 03:

```python
from typing import Protocol


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...
```

### 4.2 Ingestion pipeline (steps 1–6 implemented on Day 02; steps 7–8 planned for Day 03)

1. Accept a PDF or TXT file and validate type and size. The application service accepts `(filename, content)` today; the HTTP upload route is planned for Day 04.
2. Compute a SHA-256 content hash. If the document already exists, return the existing record (idempotent ingestion).
3. Extract text and page-level metadata through a `DocumentLoader`.
4. Normalise text (NFKC, line endings, whitespace, control and invisible characters).
5. Split text into overlapping chunks using configurable character size and overlap.
6. Attach metadata to every chunk: document ID, filename, page, chunk index, content hash, and deterministic chunk ID.
7. Embed chunks in batches through `EmbeddingProvider` (planned Day 03).
8. Persist document, chunks, and vectors in one transaction (planned Day 03). Reprocessing the same content must not duplicate chunks.

See [ADR-0005](decisions/0005-content-addressed-documents-and-deterministic-ingestion.md) for the identity, deterministic ID, and page-scoped chunking decisions.

### 4.3 Retrieval and (later) grounded answering

1. Embed the user query with the same provider used at ingestion time.
2. Run vector similarity search with optional metadata filters (document, source/filename).
3. (Later) combine with PostgreSQL full-text search and rerank candidates.
4. Return chunks with scores and source references.
5. (Later) build a grounded prompt from the top-ranked chunks, call the LLM provider, and return an answer with citations. If evidence is insufficient, the system should say so rather than invent an answer.

## 5. Data and storage

PostgreSQL is the single system of record for the first release. The `vector` extension is enabled by `infra/postgres/init/001-enable-vector.sql` when the container initialises a fresh volume. The vector column dimension will match the configured embedding model (384 for `intfloat/multilingual-e5-small`).

Planned tables (Day 03):

- `documents` — identity, filename, media type, SHA-256 hash (unique), status, timestamps.
- `chunks` — document reference, page, chunk index, text, token/character counts, metadata, embedding vector.

Schema migrations will be introduced with the first persistent model; no database schema exists yet. Day 02 persists ingested documents and chunks in an in-memory repository adapter only.

## 6. Cross-cutting concerns

- **Configuration:** `pydantic-settings` reads environment variables and `.env`; defaults are local-only. Chunking is configured with `CHUNK_SIZE` and `CHUNK_OVERLAP`, validated so overlap is smaller than size. `.env` is ignored by Git; `.env.example` documents required values.
- **Secrets:** never committed. AWS credentials, when supported, come from the standard AWS credential chain and are never stored in code or settings files.
- **Logging:** standard logging configured from `LOG_LEVEL` today; structured request-scoped logging is planned for Day 04, with OpenTelemetry tracing in a later epic.
- **Error handling:** standardised API error envelopes are planned for Day 04. Domain errors will map to stable HTTP responses at the adapter boundary.
- **Testing:** unit tests isolate the core with fake ports; integration tests use real PostgreSQL + pgvector through Compose; no test may call a paid API.
- **Cost control:** local models are the default. Cloud adapters are explicit opt-ins and will be tested with fakes only.

## 7. Deployment evolution

The first release runs locally: Python process via `uv` plus PostgreSQL in Docker. Later epics add a multi-stage application image, a CI job that builds it, and AWS deployment (Terraform, S3, Bedrock) gated behind explicit configuration. AWS is never required for local development or CI.

## 8. Decision records

- [ADR-0001: Modular monolith with Ports and Adapters](decisions/0001-modular-monolith-and-ports-and-adapters.md)
- [ADR-0002: Local-first providers with optional AWS Bedrock](decisions/0002-local-first-with-optional-aws-bedrock.md)
- [ADR-0003: Python 3.12 with uv, Ruff, mypy, and pytest](decisions/0003-python-uv-and-quality-gates.md)
- [ADR-0004: PostgreSQL with pgvector as the initial store](decisions/0004-postgresql-pgvector-as-initial-store.md)
- [ADR-0005: Content-addressed documents and deterministic ingestion](decisions/0005-content-addressed-documents-and-deterministic-ingestion.md)
