"""HTTP integration tests using real loaders and an in-memory vector store."""

from collections.abc import Iterator, Sequence

import pymupdf
import pytest
from fastapi.testclient import TestClient
from httpx2 import Response

from rag_platform.config import Settings
from rag_platform.main import create_app
from tests.support import KeywordEmbeddingProvider, build_in_memory_services


def _make_pdf(pages: Sequence[str]) -> bytes:
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    try:
        for text in pages:
            document.new_page().insert_text((72, 72), text)
        return bytes(document.tobytes())  # type: ignore[no-untyped-call]
    finally:
        document.close()  # type: ignore[no-untyped-call]


def _create_client(*, chunk_size: int = 200) -> TestClient:
    services, _ = build_in_memory_services(
        chunk_size=chunk_size,
        chunk_overlap=0,
        provider=KeywordEmbeddingProvider(),
    )
    settings = Settings(_env_file=None, app_env="test", log_level="DEBUG")
    return TestClient(create_app(settings, services=services))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with _create_client() as test_client:
        yield test_client


def _upload(
    client: TestClient,
    filename: str,
    content: bytes,
    content_type: str = "text/plain",
) -> Response:
    return client.post(
        "/documents",
        files={"file": (filename, content, content_type)},
    )


def _assert_request_id(response: Response) -> str:
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32
    int(request_id, 16)
    return request_id


def test_txt_and_pdf_uploads_are_ranked_and_filterable(client: TestClient) -> None:
    alpha_content = b"alpha retrieval engine"
    beta_content = b"beta database engine"
    pdf_content = _make_pdf(["alpha gamma delta guide"])

    alpha_response = _upload(client, "alpha.txt", alpha_content)
    beta_response = _upload(client, "beta.txt", beta_content)
    pdf_response = _upload(client, "manual.pdf", pdf_content, "application/pdf")

    assert alpha_response.status_code == 201
    assert beta_response.status_code == 201
    assert pdf_response.status_code == 201
    alpha_body = alpha_response.json()
    beta_body = beta_response.json()
    pdf_body = pdf_response.json()
    assert alpha_body["document"]["format"] == "txt"
    assert alpha_body["document"]["filename"] == "alpha.txt"
    assert alpha_body["document"]["chunk_count"] == 1
    assert alpha_body["already_existed"] is False
    assert beta_body["document"]["filename"] == "beta.txt"
    assert pdf_body["document"]["format"] == "pdf"
    assert pdf_body["document"]["chunk_count"] == 1
    _assert_request_id(alpha_response)
    _assert_request_id(beta_response)
    _assert_request_id(pdf_response)

    response = client.post("/search", json={"query": "alpha"})
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "alpha"
    assert [item["filename"] for item in body["results"]] == [
        "alpha.txt",
        "manual.pdf",
        "beta.txt",
    ]
    top = body["results"][0]
    assert top["document_id"] == alpha_body["document"]["id"]
    assert top["filename"] == "alpha.txt"
    assert top["chunk_index"] == 0
    assert top["page"] is None
    assert top["text"] == "alpha retrieval engine"
    assert top["content_hash"] == alpha_body["document"]["content_hash"]
    assert top["score"] == pytest.approx(1.0)
    scores = [item["score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)
    _assert_request_id(response)

    filtered_by_filename = client.post(
        "/search",
        json={"query": "beta", "filename": "alpha.txt"},
    )
    assert filtered_by_filename.status_code == 200
    assert [item["filename"] for item in filtered_by_filename.json()["results"]] == ["alpha.txt"]

    filtered_by_document = client.post(
        "/search",
        json={
            "query": "alpha",
            "document_id": pdf_body["document"]["id"],
            "limit": 10,
        },
    )
    assert filtered_by_document.status_code == 200
    filtered_results = filtered_by_document.json()["results"]
    assert len(filtered_results) == 1
    assert filtered_results[0]["document_id"] == pdf_body["document"]["id"]
    assert filtered_results[0]["page"] == 1
    assert filtered_results[0]["text"] == "alpha gamma delta guide"

    no_match = client.post("/search", json={"query": "alpha", "filename": "missing.txt"})
    assert no_match.status_code == 200
    assert no_match.json() == {"query": "alpha", "results": []}


def test_pdf_upload_preserves_page_metadata_in_search(client: TestClient) -> None:
    content = _make_pdf(["alpha first page", "beta second page"])

    upload = client.post(
        "/documents",
        files={"file": ("report.pdf", content, "application/pdf")},
    )
    assert upload.status_code == 201
    assert upload.json()["document"]["chunk_count"] == 2

    response = client.post("/search", json={"query": "beta"})

    assert response.status_code == 200
    results = response.json()["results"]
    assert [item["page"] for item in results] == [2, 1]
    assert results[0]["filename"] == "report.pdf"
    assert results[0]["text"] == "beta second page"
    assert results[0]["score"] == pytest.approx(1.0)


def test_reuploading_identical_content_returns_original_document(
    client: TestClient,
) -> None:
    content = b"alpha unique idempotent content"

    first = _upload(client, "original.txt", content)
    second = _upload(client, "copy.txt", content)

    assert first.status_code == 201
    assert second.status_code == 200
    first_body = first.json()
    second_body = second.json()
    assert first_body["already_existed"] is False
    assert second_body["already_existed"] is True
    assert second_body["document"] == first_body["document"]
    assert second_body["document"]["filename"] == "original.txt"

    search = client.post("/search", json={"query": "alpha"})
    results = search.json()["results"]
    assert len(results) == 1
    assert results[0]["document_id"] == first_body["document"]["id"]
    assert results[0]["filename"] == "original.txt"


def test_unknown_route_returns_404_envelope(client: TestClient) -> None:
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["request_id"] == _assert_request_id(response)


def test_unsupported_upload_returns_415_envelope(client: TestClient) -> None:
    response = _upload(client, "payload.exe", b"binary", "application/octet-stream")

    assert response.status_code == 415
    error = response.json()["error"]
    assert error["code"] == "unsupported_document_format"
    assert error["message"]
    assert error["request_id"] == _assert_request_id(response)

    assert client.post("/search", json={"query": "alpha"}).json()["results"] == []


def test_malformed_pdf_and_blank_txt_return_422_envelopes(client: TestClient) -> None:
    malformed = _upload(client, "broken.pdf", b"not a pdf", "application/pdf")
    blank = _upload(client, "blank.txt", b"   \n\t", "text/plain")

    assert malformed.status_code == 422
    malformed_error = malformed.json()["error"]
    assert malformed_error["code"] == "document_parse_error"
    assert malformed_error["request_id"] == _assert_request_id(malformed)

    assert blank.status_code == 422
    blank_error = blank.json()["error"]
    assert blank_error["code"] == "empty_document"
    assert blank_error["request_id"] == _assert_request_id(blank)


@pytest.mark.parametrize(
    ("payload", "status_code", "code"),
    [
        ({"query": "   "}, 422, "invalid_query"),
        ({"query": "alpha", "document_id": "not-a-uuid"}, 422, "validation_error"),
        ({"query": "alpha", "limit": 0}, 422, "validation_error"),
        ({"query": "alpha", "extra": True}, 422, "validation_error"),
    ],
)
def test_invalid_search_requests_return_envelopes(
    client: TestClient,
    payload: dict[str, object],
    status_code: int,
    code: str,
) -> None:
    response = client.post("/search", json=payload)

    assert response.status_code == status_code
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == _assert_request_id(response)
    if code == "validation_error":
        assert error["details"]
