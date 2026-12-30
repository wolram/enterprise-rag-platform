# ADR-0005: Content-addressed documents and deterministic ingestion

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Marlow Sousa

## Context

Document ingestion must be repeatable and idempotent: uploading the same file twice must not create duplicate documents or chunks. Retrieval also needs stable identifiers so that evaluation results and citations remain comparable across runs.

Before the PostgreSQL adapter exists, ingestion still needs to be testable without a database. The ingestion use case must therefore depend only on domain ports and domain-owned value objects.

## Decision

1. Document identity is the **SHA-256 hash of the raw uploaded bytes**. The filename is metadata, not identity: identical content uploaded under another name resolves to the existing document and keeps its original recorded filename.
2. Document and chunk identifiers are deterministic UUIDv5 values derived from the content hash. Re-ingesting the same content yields the same IDs.
3. Chunks are built **per page** so each chunk carries one unambiguous one-based PDF page number (or `None` for unpaginated TXT files). Chunk indices are sequential across the whole document.
4. Chunking is character-based with configurable size and overlap. Splits prefer whitespace boundaries, overlap never starts inside a word, and unbroken tokens longer than the chunk size are split at the character limit.
5. Normalisation uses Unicode NFKC, standardises line endings, removes control and invisible formatting characters, collapses horizontal whitespace, and limits consecutive blank lines.
6. The application service depends on `DocumentLoader` and `DocumentRepository` ports. Day 02 ships real PDF/TXT loaders and an in-memory repository adapter; PostgreSQL persistence arrives on Day 03.

## Consequences

### Positive

- Idempotent ingestion can be verified without a database.
- Deterministic IDs simplify testing, caching, and citation stability.
- Page-scoped chunks preserve provenance and avoid ambiguous page metadata.
- Loaders and persistence can be swapped without touching the ingestion use case.

### Negative / trade-offs

- Uploading changed bytes under the same filename creates a new document; filename uniqueness is not enforced.
- Re-uploading the same content under a new filename does not update the stored filename.
- Character counts approximate token budgets; embedding adapters may later need token-aware limits.
- The in-memory repository is process-local and not concurrency-safe across workers.

### Follow-up work

- Day 03: add a PostgreSQL repository with a unique constraint on `documents.content_hash` and transactional document + chunk persistence, handling concurrent duplicate ingestion.
- Day 03: embed chunks through an `EmbeddingProvider` port after chunking.
- Day 04: expose ingestion and retrieval through HTTP endpoints with request-size limits and error mapping.
- If filename updates or document versioning become requirements, add them as explicit operations rather than overloading content identity.
