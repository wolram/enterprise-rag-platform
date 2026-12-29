# ADR-0004: PostgreSQL with pgvector as the initial store

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Marlow Sousa

## Context

The platform needs to store documents, chunk metadata, and embedding vectors, then run similarity search with metadata filters. The first release must run locally and leave room for hybrid retrieval (vector plus full-text search) and reranking later.

A dedicated vector database would add another stateful service, backup procedure, and operational surface before the workload justifies it.

## Decision

Use **PostgreSQL 17** with the **pgvector** extension as the single store for relational metadata, full-text indexes, and vector embeddings. Local development uses the `pgvector/pgvector:pg17` image through Docker Compose. The extension is enabled on a fresh volume by `infra/postgres/init/001-enable-vector.sql`.

The application will use cosine distance for the initial embedding index, with an exact search baseline before introducing approximate indexes (HNSW or IVFFlat). The embedding dimension is fixed per ingested corpus and must match the configured model.

## Consequences

### Positive

- One transactional store keeps documents, chunks, and vectors consistent.
- PostgreSQL full-text search is available for hybrid retrieval without new infrastructure.
- Metadata filters combine naturally with vector ordering in SQL.
- The same database image is used locally and in the CI integration job.

### Negative / trade-offs

- Vector search performance at very large scale depends on index tuning and may eventually require a specialised store.
- The vector column dimension is tied to the embedding model; changing models requires a migration and re-embedding strategy.

### Follow-up work

- Add schema migrations before the first table is introduced (Day 03).
- Measure exact versus approximate search latency and recall before selecting an index configuration.
