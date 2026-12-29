# ADR-0002: Local-first providers with optional AWS Bedrock

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Marlow Sousa

## Context

Development and automated tests must be reproducible at zero marginal cost. AWS Bedrock is pay-per-use for the models and resources involved; a new account should not be assumed to include free inference. Contributors may not have an AWS account, and tests depending on metered APIs are slow, flaky, and expensive.

The platform should still demonstrate how a cloud provider integrates behind the same contracts.

## Decision

Local execution is the default and only required path:

- Embeddings: `sentence-transformers` with `intfloat/multilingual-e5-small` (starting model).
- Generation: Ollama.
- Storage: PostgreSQL + pgvector in Docker, local filesystem for source documents.

AWS Bedrock is an **opt-in** adapter for both embeddings and generation, added in a later epic. It uses the standard AWS credential chain (no secrets in code or configuration files) and the Bedrock Converse API where applicable. Bedrock is never required for local development or CI.

Tests never call paid APIs. Cloud adapters are verified with fakes and unit tests; any live smoke test is manual and documented as such.

## Consequences

### Positive

- Zero-cost onboarding and CI.
- Deterministic, offline-capable unit tests.
- Provider-neutral application code, validated by having at least two implementations of each port.
- No accidental cloud spend.

### Negative / trade-offs

- Local model downloads and CPU inference can be slower than hosted models.
- The local and cloud paths may differ in quality and latency; evaluation reports must state which providers were used.

### Follow-up work

- Record embedding model and dimension in evaluation metadata.
- Add explicit configuration flags for cloud adapters and fail fast when their prerequisites are missing.
