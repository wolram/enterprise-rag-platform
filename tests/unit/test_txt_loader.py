"""Unit tests for the plain-text document loader."""

import pytest

from rag_platform.domain.entities.documents import DocumentFormat
from rag_platform.domain.exceptions import DocumentParseError
from rag_platform.infrastructure.document_loaders.txt import TxtDocumentLoader


def test_txt_loader_decodes_utf8_without_bom() -> None:
    loader = TxtDocumentLoader()

    loaded = loader.load("Ação e café".encode())

    assert loaded.format == DocumentFormat.TXT
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page is None
    assert loaded.pages[0].text == "Ação e café"


def test_txt_loader_strips_utf8_bom() -> None:
    loader = TxtDocumentLoader()

    loaded = loader.load(b"\xef\xbb\xbfhello")

    assert loaded.pages[0].text == "hello"


def test_txt_loader_decodes_utf16_with_bom() -> None:
    loader = TxtDocumentLoader()

    little_endian = loader.load(b"\xff\xfe" + "olá mundo".encode("utf-16-le"))
    big_endian = loader.load(b"\xfe\xff" + "olá mundo".encode("utf-16-be"))

    assert little_endian.pages[0].text == "olá mundo"
    assert big_endian.pages[0].text == "olá mundo"


def test_txt_loader_decodes_utf32_with_bom() -> None:
    loader = TxtDocumentLoader()

    little_endian = loader.load(b"\xff\xfe\x00\x00" + "wide text".encode("utf-32-le"))
    big_endian = loader.load(b"\x00\x00\xfe\xff" + "wide text".encode("utf-32-be"))

    assert little_endian.pages[0].text == "wide text"
    assert big_endian.pages[0].text == "wide text"


def test_txt_loader_falls_back_to_cp1252() -> None:
    loader = TxtDocumentLoader()

    loaded = loader.load("Ação €".encode("cp1252"))

    assert loaded.pages[0].text == "Ação €"


def test_txt_loader_falls_back_to_latin1_when_cp1252_fails() -> None:
    loader = TxtDocumentLoader()

    loaded = loader.load(b"caf\xe9 \x81")

    assert loaded.pages[0].text == "café \x81"


def test_txt_loader_returns_empty_page_for_empty_content() -> None:
    loader = TxtDocumentLoader()

    loaded = loader.load(b"")

    assert loaded.pages[0].text == ""


@pytest.mark.parametrize(
    "content",
    [
        b"\xff\xfe\x00",
        b"\xff\xfe\x00\x00\x41",
        b"\xef\xbb\xbf\xff",
    ],
)
def test_txt_loader_wraps_decode_errors_for_malformed_bom_content(content: bytes) -> None:
    loader = TxtDocumentLoader()

    with pytest.raises(DocumentParseError, match="Could not decode"):
        loader.load(content)
