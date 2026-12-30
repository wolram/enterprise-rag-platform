"""Apply packaged SQL migrations to PostgreSQL and track applied versions."""

import logging
from dataclasses import dataclass
from importlib import resources
from typing import Any

import psycopg
from psycopg import Connection

from rag_platform.config import get_settings

logger = logging.getLogger(__name__)

_MIGRATIONS_PACKAGE = "rag_platform.infrastructure.database.migrations"


@dataclass(frozen=True, slots=True)
class Migration:
    """One versioned SQL migration."""

    version: str
    sql: str


def load_migrations() -> tuple[Migration, ...]:
    """Load packaged ``.sql`` migrations in filename order."""
    root = resources.files(_MIGRATIONS_PACKAGE)
    migrations: list[Migration] = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.is_file() and entry.name.endswith(".sql"):
            migrations.append(
                Migration(
                    version=entry.name.removesuffix(".sql"),
                    sql=entry.read_text(encoding="utf-8"),
                )
            )
    return tuple(migrations)


def apply_migrations(connection: Connection[Any]) -> list[str]:
    """Apply pending migrations and return their versions.

    The caller controls the transaction boundary. Each migration is recorded
    in ``schema_migrations`` only after its SQL succeeds.
    """
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """
    )
    applied_rows = connection.execute("SELECT version FROM schema_migrations").fetchall()
    applied = {str(row[0]) for row in applied_rows}

    newly_applied: list[str] = []
    for migration in load_migrations():
        if migration.version in applied:
            continue
        connection.execute(migration.sql)
        connection.execute(
            "INSERT INTO schema_migrations (version) VALUES (%s)",
            (migration.version,),
        )
        newly_applied.append(migration.version)
    return newly_applied


def main() -> None:
    """Run pending migrations against the configured database."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = get_settings()
    with psycopg.connect(settings.database_url, connect_timeout=5) as connection:
        applied = apply_migrations(connection)
    if applied:
        logger.info("Applied migrations: %s", ", ".join(applied))
    else:
        logger.info("Database schema is up to date")


if __name__ == "__main__":
    main()
