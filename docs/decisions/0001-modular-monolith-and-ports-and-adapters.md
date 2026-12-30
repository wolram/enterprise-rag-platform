# ADR-0001: Modular monolith with Ports and Adapters

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Marlow Sousa

## Context

The platform must integrate several replaceable external capabilities: embedding models (local and cloud), LLM providers (Ollama and AWS Bedrock), document parsers, and storage. Tests must run without paid API calls or network access where possible. At the same time, the first release must remain small enough for one engineer to build and operate.

Microservices would add deployment, networking, and observability overhead before there is a proven need to scale components independently. A framework-centric design (for example, letting LangChain own orchestration) would hide the retrieval mechanics that this project exists to demonstrate.

## Decision

Build a single deployable **modular monolith** structured around **Ports and Adapters**. Domain contracts are Python `Protocol` definitions; concrete adapters live in `infrastructure`; use cases live in `application`; FastAPI is an inbound adapter. The dependency rule points inward, and `main.py` is the only composition root.

No central LLM framework is a core dependency. Retrieval, chunking, embedding, and orchestration are implemented explicitly.

## Consequences

### Positive

- Core use cases are testable with in-memory fakes and no external services.
- Local and Bedrock providers can be swapped without changing business logic.
- One repository, one test suite, and one deployment unit keep delivery fast.
- Understanding of retrieval internals remains in the team rather than in a framework.

### Negative / trade-offs

- The team owns orchestration, provider adapters, and evaluation plumbing that a framework might provide.
- Package boundaries must be defended in code review to prevent `application` importing `infrastructure` directly.

### Follow-up work

- Introduce each port only when there is a concrete adapter or test need.
- Add an import-boundary check in CI if boundary violations appear in review.
