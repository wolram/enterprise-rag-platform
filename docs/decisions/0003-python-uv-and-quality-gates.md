# ADR-0003: Python 3.12 with uv, Ruff, mypy, and pytest

- **Status:** Accepted
- **Date:** 2026-12-29
- **Deciders:** Marlow Sousa

## Context

The foundation must be reproducible on another engineer's machine and in CI. The toolchain should install Python and dependencies deterministically, enforce formatting and typing, and run fast tests on every pull request.

## Decision

- **Runtime:** Python 3.12 (`requires-python = ">=3.12,<3.13"`, pinned in `.python-version`).
- **Packaging and dependencies:** `uv` with a committed `uv.lock`; CI and onboarding use `uv sync --locked --dev`.
- **Linting and formatting:** Ruff with a broad rule set (`E`, `F`, `I`, `B`, `UP`, `SIM`, `C4`, `PT`, `RUF`), 100-character lines, and `ruff format`.
- **Typing:** mypy in strict mode across `src` and `tests`, with the Pydantic plugin.
- **Testing:** pytest, pytest-cov (80% minimum combined line and branch coverage, with branch measurement enabled), and a project layout using `src/rag_platform`.
- **CI:** GitHub Actions runs quality checks and a PostgreSQL integration job on pushes to `main` and on every pull request.
- **Docker:** the application image and its CI build job are deferred to Day 05 of Sprint 001.

## Consequences

### Positive

- One lockfile captures Python and package resolution; local and CI environments match.
- Formatting and typing decisions are automated, reducing review noise.
- Strict typing catches adapter contract mismatches early.

### Negative / trade-offs

- The locked Python range must be widened deliberately when upgrading.
- Strict mypy requires explicit types in tests and adapter boundaries.

### Follow-up work

- Add dependency vulnerability scanning (for example, `pip-audit`) in the testing epic.
- Add a Dependabot or Renovate configuration for controlled dependency updates.
