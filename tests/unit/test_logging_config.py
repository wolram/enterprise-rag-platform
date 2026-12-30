"""Unit tests for structured JSON logging and request correlation."""

import json
import logging
import sys
from datetime import datetime
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_platform.api.middleware import register_request_logging
from rag_platform.config import Settings
from rag_platform.logging_config import JsonFormatter, configure_logging
from rag_platform.main import create_app
from tests.support import build_in_memory_services


class ListHandler(logging.Handler):
    """Collect log records for assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _record(**extras: object) -> logging.LogRecord:
    record = logging.LogRecord(
        name="rag_platform.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    for key, value in extras.items():
        setattr(record, key, value)
    return record


def _extra(record: logging.LogRecord, name: str) -> Any:
    return getattr(record, name)


def test_json_formatter_emits_single_line_json_with_structured_extras() -> None:
    record = _record(request_id="abc123", count=3, flag=True)

    formatted = JsonFormatter().format(record)

    assert "\n" not in formatted
    payload = json.loads(formatted)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "rag_platform.test"
    assert payload["message"] == "hello world"
    assert payload["request_id"] == "abc123"
    assert payload["count"] == 3
    assert payload["flag"] is True
    timestamp = datetime.fromisoformat(payload["timestamp"])
    assert timestamp.utcoffset() is not None
    assert "args" not in payload
    assert "exc_info" not in payload


def test_json_formatter_includes_exception_and_stack_info() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        exc_info = sys.exc_info()
    record = _record(exc_info=exc_info, stack_info="stack details")

    payload = json.loads(JsonFormatter().format(record))

    assert "RuntimeError: boom" in payload["exception"]
    assert payload["stack"] == "stack details"


def test_json_formatter_stringifies_non_serializable_extras() -> None:
    record = _record(payload=object())

    payload = json.loads(JsonFormatter().format(record))

    assert isinstance(payload["payload"], str)
    assert "object" in payload["payload"]


def test_configure_logging_installs_json_handler_and_redirects_uvicorn() -> None:
    uvicorn_access = logging.getLogger("uvicorn.access")
    uvicorn_access.addHandler(logging.NullHandler())

    configure_logging(Settings(_env_file=None, app_env="test", log_level="WARNING"))

    root = logging.getLogger()
    assert root.level == logging.WARNING
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)
    assert uvicorn_access.handlers == []
    assert uvicorn_access.propagate is True


def test_http_requests_emit_correlated_structured_logs_without_content() -> None:
    services, _ = build_in_memory_services(chunk_size=200, chunk_overlap=0)
    settings = Settings(_env_file=None, app_env="test", log_level="DEBUG")
    app = create_app(settings, services=services)
    handler = ListHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    secret_content = b"confidential payload for logging test"
    secret_query = "confidential payload"

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            upload = client.post(
                "/documents",
                files={"file": ("notes.txt", secret_content, "text/plain")},
            )
            search = client.post("/search", json={"query": secret_query})
    finally:
        root.removeHandler(handler)

    assert health.status_code == 200
    assert upload.status_code == 201
    assert search.status_code == 200

    request_records = [
        record for record in handler.records if record.name == "rag_platform.api.requests"
    ]
    assert len(request_records) == 3
    assert [
        (_extra(record, "method"), _extra(record, "path"), _extra(record, "status_code"))
        for record in request_records
    ] == [
        ("GET", "/health", 200),
        ("POST", "/documents", 201),
        ("POST", "/search", 200),
    ]
    for record in request_records:
        assert record.getMessage() == "request completed"
        assert _extra(record, "request_id")
        duration_ms = _extra(record, "duration_ms")
        assert isinstance(duration_ms, float)
        assert duration_ms >= 0

    ingest_records = [
        record for record in handler.records if record.name == "rag_platform.api.routes.documents"
    ]
    assert len(ingest_records) == 1
    ingest = ingest_records[0]
    assert ingest.getMessage() == "document ingested"
    assert _extra(ingest, "document_filename") == "notes.txt"
    assert _extra(ingest, "chunk_count") == 1
    assert _extra(ingest, "already_existed") is False
    assert _extra(ingest, "size_bytes") == len(secret_content)
    assert _extra(ingest, "format") == "txt"

    search_records = [
        record for record in handler.records if record.name == "rag_platform.api.routes.search"
    ]
    assert len(search_records) == 1
    search_record = search_records[0]
    assert search_record.getMessage() == "search completed"
    assert _extra(search_record, "query_length") == len(secret_query)
    assert _extra(search_record, "limit") == 5
    assert _extra(search_record, "result_count") == 1
    assert _extra(search_record, "has_filename_filter") is False
    assert _extra(search_record, "has_document_filter") is False

    formatted_lines = [JsonFormatter().format(record) for record in handler.records]
    for line in formatted_lines:
        assert "confidential payload for logging test" not in line
        assert "confidential payload" not in line


def test_failed_request_logs_exception_and_status_500() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", log_level="DEBUG"))
    handler = ListHandler()
    root = logging.getLogger()
    root.addHandler(handler)

    @app.get("/explode")
    def explode() -> None:
        raise RuntimeError("unexpected explosion")

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.get("/explode")
    finally:
        root.removeHandler(handler)

    assert response.status_code == 500
    request_id = response.headers["X-Request-ID"]
    failed_records = [
        record
        for record in handler.records
        if record.name == "rag_platform.api.requests" and record.getMessage() == "request failed"
    ]
    assert len(failed_records) == 1
    failed = failed_records[0]
    assert _extra(failed, "request_id") == request_id
    assert _extra(failed, "method") == "GET"
    assert _extra(failed, "path") == "/explode"
    assert _extra(failed, "status_code") == 500
    assert isinstance(_extra(failed, "duration_ms"), float)
    error_records = [
        record for record in handler.records if record.name == "rag_platform.api.errors"
    ]
    assert len(error_records) == 1
    assert error_records[0].getMessage() == "unhandled request error"


def test_request_logging_assigns_request_id_on_plain_route() -> None:
    mini_app = FastAPI()
    register_request_logging(mini_app)

    @mini_app.get("/plain")
    async def plain() -> dict[str, str]:
        return {"status": "ok"}

    with TestClient(mini_app) as client:
        response = client.get("/plain")

    assert response.status_code == 200
    assert len(response.headers["X-Request-ID"]) == 32


def test_health_response_includes_request_id() -> None:
    app = create_app(Settings(_env_file=None, app_env="test", log_level="DEBUG"))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert len(response.headers["X-Request-ID"]) == 32
