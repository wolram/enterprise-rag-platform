"""Unit tests for packaged SQL migrations and the migration runner."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

import pytest
from psycopg import Connection

from rag_platform.config import Settings
from rag_platform.infrastructure.database import migrate as migrate_module
from rag_platform.infrastructure.database.migrate import (
    apply_migrations,
    load_migrations,
)


class StubResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class StubConnection:
    def __init__(self, results: list[list[tuple[Any, ...]]] | None = None) -> None:
        self.results = list(results or [])
        self.execute_calls: list[tuple[str, Any]] = []

    def execute(self, sql: str, params: Any = None) -> StubResult:
        self.execute_calls.append((sql, params))
        rows = self.results.pop(0) if self.results else []
        return StubResult(rows)


def test_load_migrations_reads_packaged_sql_in_order() -> None:
    migrations = load_migrations()

    assert [migration.version for migration in migrations] == ["0001_documents_and_chunks"]
    sql = migrations[0].sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS documents" in sql
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql
    assert "embedding vector(384) NOT NULL" in sql


def test_apply_migrations_applies_pending_migrations() -> None:
    connection = StubConnection(results=[[], []])

    applied = apply_migrations(cast(Connection[Any], connection))

    assert applied == ["0001_documents_and_chunks"]
    assert len(connection.execute_calls) == 4
    create_tracking_sql, _ = connection.execute_calls[0]
    assert "CREATE TABLE IF NOT EXISTS schema_migrations" in create_tracking_sql
    select_sql, _ = connection.execute_calls[1]
    assert "SELECT version FROM schema_migrations" in select_sql
    migration_sql, _ = connection.execute_calls[2]
    assert "CREATE TABLE IF NOT EXISTS chunks" in migration_sql
    insert_sql, insert_params = connection.execute_calls[3]
    assert "INSERT INTO schema_migrations" in insert_sql
    assert insert_params == ("0001_documents_and_chunks",)


def test_apply_migrations_skips_already_applied_versions() -> None:
    connection = StubConnection(results=[[], [("0001_documents_and_chunks",)]])

    applied = apply_migrations(cast(Connection[Any], connection))

    assert applied == []
    assert len(connection.execute_calls) == 2


def test_main_connects_with_settings_and_applies_migrations(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection = StubConnection(results=[[], []])
    dsns: list[str] = []

    @contextmanager
    def fake_connect(dsn: str, *, connect_timeout: int) -> Iterator[Connection[Any]]:
        dsns.append(f"{dsn}|timeout={connect_timeout}")
        yield cast(Connection[Any], connection)

    settings = Settings(_env_file=None, app_env="test")
    monkeypatch.setattr(migrate_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        "rag_platform.infrastructure.database.migrate.psycopg.connect",
        fake_connect,
    )

    with caplog.at_level("INFO"):
        migrate_module.main()

    assert dsns == [f"{settings.database_url}|timeout=5"]
    assert "Applied migrations: 0001_documents_and_chunks" in caplog.text


def test_main_logs_when_schema_is_up_to_date(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connection = StubConnection(results=[[], [("0001_documents_and_chunks",)]])

    @contextmanager
    def fake_connect(dsn: str, *, connect_timeout: int) -> Iterator[Connection[Any]]:
        yield cast(Connection[Any], connection)

    settings = Settings(_env_file=None, app_env="test")
    monkeypatch.setattr(migrate_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        "rag_platform.infrastructure.database.migrate.psycopg.connect",
        fake_connect,
    )

    with caplog.at_level("INFO"):
        migrate_module.main()

    assert "Database schema is up to date" in caplog.text
