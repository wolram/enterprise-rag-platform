# Architecture Decision Records

Architecture Decision Records (ADRs) capture decisions that are expensive to reverse or that shape the structure of the system. They are short, numbered, immutable once accepted, and superseded by a new ADR when a decision changes.

## Index

| ADR | Title | Status | Date |
| --- | --- | --- | --- |
| [0001](0001-modular-monolith-and-ports-and-adapters.md) | Modular monolith with Ports and Adapters | Accepted | 2026-12-29 |
| [0002](0002-local-first-with-optional-aws-bedrock.md) | Local-first providers with optional AWS Bedrock | Accepted | 2026-12-29 |
| [0003](0003-python-uv-and-quality-gates.md) | Python 3.12 with uv, Ruff, mypy, and pytest | Accepted | 2026-12-29 |
| [0004](0004-postgresql-pgvector-as-initial-store.md) | PostgreSQL with pgvector as the initial store | Accepted | 2026-12-29 |
| [0005](0005-content-addressed-documents-and-deterministic-ingestion.md) | Content-addressed documents and deterministic ingestion | Accepted | 2026-12-29 |
| [0006](0006-local-embeddings-and-exact-cosine-search.md) | Local sentence-transformers embeddings and exact cosine search | Accepted | 2026-12-30 |
| [0007](0007-http-retrieval-api-error-envelope-and-structured-logs.md) | HTTP retrieval API, error envelope, and structured logging | Accepted | 2026-12-30 |

## Template

```markdown
# ADR-NNNN: Title

- **Status:** Proposed | Accepted | Superseded by ADR-XXXX
- **Date:** YYYY-MM-DD
- **Deciders:** names or roles

## Context

What problem or force requires a decision?

## Decision

What was decided, stated in one or two sentences.

## Consequences

### Positive

### Negative / trade-offs

### Follow-up work
```
