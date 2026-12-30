"""Unit tests for the PyMuPDF document loader adapter."""

import pymupdf
import pytest

from rag_platform.domain.entities.documents import DocumentFormat
from rag_platform.domain.exceptions import DocumentParseError
from rag_platform.infrastructure.document_loaders.pdf import PdfDocumentLoader


def make_pdf(page_texts: list[str]) -> bytes:
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    try:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return bytes(document.tobytes())  # type: ignore[no-untyped-call]
    finally:
        document.close()  # type: ignore[no-untyped-call]


def test_pdf_loader_extracts_text_with_one_based_pages() -> None:
    loader = PdfDocumentLoader()

    loaded = loader.load(make_pdf(["First page", "", "Third page"]))

    assert loaded.format == DocumentFormat.PDF
    assert [page.page for page in loaded.pages] == [1, 2, 3]
    assert "First page" in loaded.pages[0].text
    assert loaded.pages[1].text == ""
    assert "Third page" in loaded.pages[2].text


def test_pdf_loader_rejects_empty_content() -> None:
    loader = PdfDocumentLoader()

    with pytest.raises(DocumentParseError, match="empty"):
        loader.load(b"")


def test_pdf_loader_rejects_malformed_content() -> None:
    loader = PdfDocumentLoader()

    with pytest.raises(DocumentParseError, match="Could not parse"):
        loader.load(b"this is not a pdf")


def test_pdf_loader_rejects_password_protected_pdf() -> None:
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    try:
        page = document.new_page()
        page.insert_text((72, 72), "Secret content")
        encrypted = bytes(
            document.tobytes(  # type: ignore[no-untyped-call]
                encryption=pymupdf.PDF_ENCRYPT_AES_256,  # type: ignore[attr-defined]
                owner_pw="owner",
                user_pw="secret",
                permissions=0,
            )
        )
    finally:
        document.close()  # type: ignore[no-untyped-call]

    loader = PdfDocumentLoader()
    with pytest.raises(DocumentParseError, match="Password-protected"):
        loader.load(encrypted)
