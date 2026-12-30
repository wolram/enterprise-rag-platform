"""Shared fixtures for integration tests that use PostgreSQL + pgvector."""

import os
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from psycopg import Connection

from rag_platform.config import Settings


@pytest.fixture
def db_connection() -> Iterator[Connection[Any]]:
    settings = Settings()
    try:
        connection = psycopg.connect(settings.database_url, connect_timeout=3)
    except psycopg.OperationalError as exc:
        if os.environ.get("REQUIRE_DATABASE") == "1":
            pytest.fail(f"PostgreSQL is required but unavailable: {exc}")
        pytest.skip(f"PostgreSQL is not available: {exc}")

    with connection:
        yield connection
