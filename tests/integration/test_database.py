"""Integration tests that require the PostgreSQL + pgvector service."""

from typing import Any

from psycopg import Connection


def test_pgvector_extension_is_enabled(db_connection: Connection[Any]) -> None:
    row = db_connection.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()

    assert row is not None, "pgvector extension is not installed"
    assert isinstance(row[0], str)
    assert row[0]
