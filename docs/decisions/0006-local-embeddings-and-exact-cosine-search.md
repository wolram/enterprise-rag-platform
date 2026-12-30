# ADR-0006: Local sentence-transformers embeddings and exact cosine search

- **Status:** Accepted
- **Date:** 2026-12-30
- **Deciders:** Marlow Sousa

## Context

Day 03 adds embeddings and vector persistence. The platform must keep local development free and deterministic, never call paid APIs during tests, and store embeddings alongside traceable chunk metadata so retrieval can cite sources.

The default embedding model named in the architecture is `intfloat/multilingual-e5-small`, a 384-dimensional multilingual model distributed through sentence-transformers. Its expected input uses `query: ` and `passage: ` prefixes, and it returns vectors that should be compared with cosine similarity. The storage schema dimension therefore depends on the chosen model.

## Decision

1. Define an `EmbeddingProvider` port with `dimension`, `embed_documents(texts)`, and `embed_query(text)`. The first adapter is `SentenceTransformerEmbeddingProvider`:
   - default model `intfloat/multilingual-e5-small`, 384 dimensions, CPU-first;
   - lazy model loading on first use, with explicit batching via `EMBEDDING_BATCH_SIZE`;
   - E5 `passage: ` and `query: ` prefixes applied at the adapter boundary;
   - embeddings normalised for cosine similarity, with dimension, finiteness, and non-zero validation.
2. Ingestion embeds chunk texts after chunking and before persistence. Documents, chunks, and vectors are saved in one PostgreSQL transaction. A unique constraint on `documents.content_hash` makes concurrent duplicate ingestion safe; `save` returns `False` without changing existing data on conflict.
3. Add packaged SQL migrations applied through `make db-migrate` and tracked in `schema_migrations`. The initial schema uses `chunks.embedding vector(384)` and supporting B-tree indexes on document and filename filters.
4. Similarity search is exact cosine search using pgvector's `<=>` distance operator (`1 - distance` as the similarity score), ordered by descending score with deterministic ID tie-breaking. Optional `filename` and `document_id` filters are applied in SQL. No approximate index is added yet (ADR-0004 baseline).
5. The in-memory repository implements the same repository and vector-store contracts using exact cosine similarity, so unit tests and pre-database local flows exercise retrieval without PostgreSQL. Tests use deterministic fake embedding providers and never download a model.

## Consequences

### Positive

- Local ingestion and retrieval require no paid API; the model runs on CPU.
- Vector validation and dimensional consistency fail early with domain errors.
- Transactional writes plus the unique content hash prevent duplicate documents and partial chunk sets.
- Exact search provides a reproducible quality baseline before adding an approximate index or hybrid retrieval.
- Packaged migrations make schema changes repeatable and testable.

### Negative / trade-offs

- `vector(384)` is coupled to the default model; switching embedding models with a different dimension requires a migration and re-embedding.
- Exact cosine search scans chunks linearly and will need an HNSW/IVFFlat index (or partitioning) at larger corpus sizes.
- The E5 prefixes are model-specific; another sentence-transformers model may need different prefixes.
- The first real embedding call downloads model weights from Hugging Face and needs network access and disk space.
- Raw query embeddings and document embeddings must use the same model/provider configuration.

### Follow-up work

- Day 04: wire ingestion and retrieval use cases into HTTP endpoints with request validation and error mapping.
- Later: add an approximate vector index once corpus size and evaluation justify it, then hybrid search and reranking.
- Support an opt-in AWS Bedrock `EmbeddingProvider` adapter tested exclusively with fakes.
- Add evaluation datasets and Recall@K/Precision@K measurement for the retrieval baseline.
