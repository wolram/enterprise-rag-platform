"""Unit tests for application settings."""

import pytest
from pydantic import ValidationError

from rag_platform.config import Settings, get_settings


def test_defaults_target_local_development() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "Enterprise RAG Platform"
    assert settings.app_env == "local"
    assert settings.log_level == "INFO"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 120
    assert settings.embedding_model == "intfloat/multilingual-e5-small"
    assert settings.embedding_dimension == 384
    assert settings.embedding_batch_size == 32
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.database_url == "postgresql://rag:rag_local_only@localhost:5432/rag"


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("POSTGRES_USER", "alice")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss word")
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("POSTGRES_DB", "knowledge")

    settings = Settings(_env_file=None)

    assert settings.app_env == "test"
    assert settings.log_level == "DEBUG"
    assert settings.database_url == ("postgresql://alice:p%40ss%20word@db.internal:6543/knowledge")


def test_database_url_encodes_reserved_database_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_DB", "knowledge base?copy")

    settings = Settings(_env_file=None)

    assert settings.database_url.endswith("/knowledge%20base%3Fcopy")


def test_database_url_brackets_ipv6_literals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "::1")

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql://rag:rag_local_only@[::1]:5432/rag"


def test_database_url_preserves_bracketed_ipv6_literals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "[::1]")

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql://rag:rag_local_only@[::1]:5432/rag"


def test_chunking_settings_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "1200")
    monkeypatch.setenv("CHUNK_OVERLAP", "200")

    settings = Settings(_env_file=None)

    assert settings.chunk_size == 1200
    assert settings.chunk_overlap == 200


def test_chunk_overlap_must_be_smaller_than_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "200")
    monkeypatch.setenv("CHUNK_OVERLAP", "200")

    with pytest.raises(ValidationError, match="chunk_overlap must be smaller"):
        Settings(_env_file=None)


def test_negative_chunk_overlap_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_OVERLAP", "-1")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_embedding_settings_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "custom/model")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "16")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "2048")

    settings = Settings(_env_file=None)

    assert settings.embedding_model == "custom/model"
    assert settings.embedding_dimension == 768
    assert settings.embedding_batch_size == 16
    assert settings.max_upload_bytes == 2048


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EMBEDDING_MODEL", ""),
        ("EMBEDDING_DIMENSION", "0"),
        ("EMBEDDING_BATCH_SIZE", "0"),
        ("MAX_UPLOAD_BYTES", "0"),
        ("MAX_UPLOAD_BYTES", "104857601"),
    ],
)
def test_invalid_embedding_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_LEVEL", "LOUD")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_invalid_postgres_port_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_PORT", "70000")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()
