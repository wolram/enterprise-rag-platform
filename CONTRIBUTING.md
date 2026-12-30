# Contributing

This repository is managed as a small engineering squad would manage it: one scoped issue at a time, a pull request for every change, automated quality gates, and a written record of decisions. These rules apply to solo work as well as to outside contributors.

## Development workflow

1. **Define one small issue.** It must state context, scope, acceptance criteria, and a test plan. Avoid mixing refactoring with behaviour changes.
2. **Create a short-lived branch** from an up-to-date `main` (see naming below).
3. **Agree on the approach before coding.** For non-trivial work, write down the design or update an ADR first.
4. **Implement the smallest complete change.**
5. **Add or update automated tests.** Bug fixes start with a failing regression test. New behaviour needs tests at the lowest useful level; adapter behaviour needs integration tests.
6. **Run the quality gates locally**: `make check` and `make test`.
7. **Open a pull request** using the repository template and link the issue.
8. **Review and let CI run.** All required checks must be green before merge. Do not merge with failing or skipped checks unless the PR explains why a check is not applicable.
9. **Update documentation** (README, architecture, ADR) in the same PR when behaviour or decisions change.
10. **Squash merge** with a Conventional Commit title and delete the branch.

Direct pushes to `main` are not allowed. Enable branch protection or a ruleset on GitHub so that pull requests and the CI checks are required.

## Branch naming

Use `<type>/<issue-id>-<short-slug>` in lowercase kebab-case.

| Type | Use for | Example |
| --- | --- | --- |
| `feat` | New capability | `feat/rag-010-pdf-loader` |
| `fix` | Bug fix | `fix/rag-032-empty-query` |
| `test` | Test-only change | `test/rag-025-recall-at-k` |
| `refactor` | Internal restructuring without behaviour change | `refactor/rag-034-error-mapping` |
| `docs` | Documentation only | `docs/rag-001-architecture-notes` |
| `chore` | Tooling, dependencies, CI | `chore/rag-006-ci-cache` |

If an issue has no ID yet, use the next available `RAG-XXX` identifier from the backlog.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional scope>): <imperative summary>

[optional body explaining why, not what]

[optional footer, e.g. Refs: #12]
```

Allowed types: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`, `revert`.

Common scopes: `api`, `ingestion`, `retrieval`, `embeddings`, `llm`, `db`, `config`, `ci`, `deps`, `docs`.

Examples:

```text
feat(ingestion): add configurable overlap to chunking engine
fix(db): roll back document insert when embedding fails
ci: run integration tests against pgvector service
docs(adr): record local-first provider strategy
```

Guidelines:

- Subject in the imperative mood, lowercase, no trailing period, 72 characters or fewer.
- Explain the **why** in the body when it is not obvious from the diff.
- Reference issues with `Refs: #12` or `Closes: #12` in the footer.
- Never commit secrets, real `.env` files, or credentials.

## Pull requests

- Keep PRs small enough to review in one sitting; one issue per PR.
- Fill in the PR template, including how the change was verified.
- Report only test results you actually observed. Do not claim a command passed if it was not run.
- If a check could not be run locally (for example, Docker is unavailable), say so and rely on CI; do not mark it as verified locally.
- At least one approval is required when more than one maintainer is active. A solo maintainer still opens the PR, lets CI run, and reviews the diff before merging.
- Do not modify a domain contract, public API schema, or accepted ADR without a justification in the PR; supersede ADRs with a new ADR instead of editing history.

## Definition of Done

A task is done when all of the following are true:

- [ ] **Implementation is functional** and matches the acceptance criteria.
- [ ] **Automated tests are added or updated** and pass.
- [ ] **Error handling is implemented** for expected failure modes, with safe error responses at API boundaries.
- [ ] **Lint, formatting, and type checking pass** (`make lint`, `make typecheck`).
- [ ] **Documentation is updated** (README, architecture, docstrings, ADR) when behaviour or decisions change.
- [ ] **CI is passing** for the pull request.
- [ ] **Commit and pull request are recorded** with a Conventional Commit title and a linked issue.

Not every line of code needs a ceremony. These are the quality gates for a completed increment.

## Testing rules

- Unit tests must be deterministic, isolated, and must not access the network, a database, or paid APIs.
- Integration tests use real local infrastructure started by Docker Compose and are marked with `@pytest.mark.integration`. They fail when `REQUIRE_DATABASE=1` and the database is unreachable; otherwise they skip with an explanation.
- External model providers are tested through fakes that satisfy the domain `Protocol`. No test may call AWS Bedrock, Ollama, or another metered or non-deterministic service.
- Assert behaviour and contracts, not implementation details.
- CI enforces at least 80% combined line and branch coverage (`--cov-fail-under=80`) with branch measurement enabled. New domain logic should be fully covered; do not lower the threshold to make a failing check pass.

## Local checks

```bash
make install              # uv sync --locked --dev
make format               # ruff format + ruff check --fix
make lint                 # ruff format --check + ruff check
make typecheck            # mypy .
make test                 # pytest (integration tests skip when the database is down)
make db-up                # docker compose up -d --wait db
make test-integration     # REQUIRE_DATABASE=1 pytest tests/integration
make db-reset             # destructive: deletes the local PostgreSQL volume
make check                # lint + typecheck + coverage, matching CI quality job
```

## Architecture decisions

Record a decision as an ADR in [`docs/decisions`](docs/decisions) when it changes module boundaries, provider contracts, storage, evaluation methodology, security posture, or deployment topology. Use the next sequential number and follow the template in [`docs/decisions/README.md`](docs/decisions/README.md). Accepted ADRs are not rewritten; a later ADR supersedes them.

## Secrets and credentials

- Never commit `.env`, credentials, tokens, private keys, or account identifiers that are not already public.
- `.env.example` contains safe local defaults only.
- AWS access, when supported, comes from the standard credential chain or CI OIDC; credentials are never stored in settings files or code.
- If a secret is committed accidentally, treat it as compromised: rotate it first, then remove it from history.
