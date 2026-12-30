# ADR-0007: HTTP retrieval API, error envelope, and structured logging

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** Marlow Sousa

## Context

Day 04 exposes the existing ingestion and retrieval use cases over HTTP. Clients need predictable upload and search contracts, stable machine-readable failures, correlated request logs, and a secure default for unexpected exceptions. Tests and local development must keep using in-memory adapters and fake embeddings without downloading models or requiring PostgreSQL.

The API also has to stay a thin inbound adapter: it validates transport-level inputs, delegates to `IngestionService` and `SearchService`, and maps outcomes to HTTP without duplicating business rules.

## Decision

1. Add two endpoints under the existing `/health` route:
   - `POST /documents` accepts a required multipart `file` field. The handler reads at most `MAX_UPLOAD_BYTES + 1` bytes, rejects larger uploads with `413 payload_too_large`, and delegates filename validation, extension checks, parsing, embedding, and persistence to `IngestionService`. A new document returns `201`; identical bytes return `200` with `already_existed: true` and the original stored metadata.
   - `POST /search` accepts a JSON object with `query`, optional `limit` (1–50, default 5), optional `filename`, and optional UUID `document_id`. Unknown fields are forbidden. It delegates to `SearchService` with optional `SearchFilters` and returns ranked chunks with traceable metadata and cosine similarity scores.
2. Introduce `MAX_UPLOAD_BYTES` (default 10 MiB, bounded to 1 byte–100 MiB) in `Settings` and `.env.example`. The limit is enforced before reading the full upload or calling loaders and embeddings.
3. Standardise every non-success HTTP response on:
   ```json
   {"error": {"code": "invalid_query", "message": "...", "request_id": "...", "details": null}}
   ```
   `ValidationIssue` entries populate `details` for request-validation failures. Domain errors map to stable statuses and codes at the API boundary: `UnsupportedDocumentFormatError` → 415, `InvalidDocumentError` → 400, `DocumentParseError`/`EmptyDocumentError`/`InvalidQueryError` → 422, `EmbeddingError` and `StorageError` → 503, and other domain errors → 400. Request-validation failures return 422 `validation_error`. Framework 404/405 responses are wrapped in the same envelope, and unexpected exceptions return a generic 500 `internal_error` while the stack trace is logged server-side only.
   - Add a `StorageError` domain exception and map PostgreSQL driver failures in the repository adapter to it so database outages surface as 503 without leaking driver details.
4. Add request correlation and structured logging:
   - A `JsonFormatter` emits one-line JSON with an ISO-8601 UTC timestamp, level, logger, message, structured extras, and optional exception/stack text. Root and Uvicorn loggers use it.
   - Middleware assigns a per-request UUID hex `request_id`, sets `X-Request-ID` on every response, and logs method, path, status, and duration once per request (`request failed` with exception on unhandled errors). Error handlers repeat the request ID in the response envelope.
   - Ingestion logs document ID, filename, format, chunk count, byte size, and duplicate flag; search logs query length, limit, filter flags, and result count. Raw document content, raw query text, and result text are never logged.
5. Add a small composition root and dependency layer:
   - `ApplicationServices` groups the ingestion and search use cases.
   - `build_local_services(settings)` constructs lazy sentence-transformers embeddings, the PostgreSQL + pgvector repository, real PDF/TXT loaders, and both services. Construction performs no network access and opens no database connection.
   - `create_app(settings, *, services=None)` stores settings and services on `app.state`; FastAPI dependencies expose them to routes. Tests inject in-memory services through the same factory.
6. Add `python-multipart` for multipart form parsing. All blocking ingestion/search work runs in FastAPI's threadpool (async upload route via `run_in_threadpool`; synchronous search route).

## Consequences

### Positive

- HTTP clients get stable status codes, error codes, request IDs, and OpenAPI error-response schemas.
- Ingestion and search logic remains in the application layer and stays independently testable.
- Uploads are bounded before expensive parsing and embedding work.
- Logs are machine-parseable and correlatable without leaking document or query content.
- Importing the app and opening the test client do not download models or connect to PostgreSQL when services are injected.

### Negative / trade-offs

- Multipart upload reads the file into memory up to the configured limit; very large uploads need a future streaming path.
- The generic 500 handler relies on logging for diagnosis and returns no internal error details to clients.
- Request IDs are generated server-side and not propagated from incoming headers, so gateways cannot supply their own correlation IDs yet.
- Structured logs are JSON lines but not yet exported through OpenTelemetry.
- Tests use deterministic fake embeddings; true semantic ranking quality still needs the Day 05 evaluation dataset and a real model run.

### Follow-up work

- Day 05: evaluation dataset and Recall@K/Precision@K measurement, end-to-end tests, application Docker image build, and `v0.1.0`.
- Later: authentication/authorisation, streaming uploads, rate limiting, OpenTelemetry tracing, and LLM-backed grounded generation.
