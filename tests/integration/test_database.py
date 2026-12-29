"""Integration tests that require the PostgreSQL + pgvector service."""

import os
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from psycopg import Connection

from rag_platform.config import Settings


@pytest.fixture
def db_connection() -> Iterator[Connection[Any]]:
    settings = Settings(_env_file=None)
    try:
        connection = psycopg.connect(settings.database_url, connect_timeout=3)
    except psycopg.OperationalError as exc:
        if os.environ.get("REQUIRE_DATABASE") == "1":
            pytest.fail(f"PostgreSQL is required but unavailable: {exc}")
        pytest.skip(f"PostgreSQL is not available: {exc}")

    with connection:
        yield connection


def test_pgvector_extension_is_enabled(db_connection: Connection[Any]) -> None:
    row = db_connection.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()

    assert row is not None, "pgvector extension is not installed"
    assert isinstance(row[0], str)
    assert row[0]
