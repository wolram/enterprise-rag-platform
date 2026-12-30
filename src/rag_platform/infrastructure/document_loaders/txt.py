"""Plain-text document loader with encoding detection."""

import codecs

from rag_platform.domain.entities.documents import (
    DocumentFormat,
    LoadedDocument,
    LoadedPage,
)
from rag_platform.domain.exceptions import DocumentParseError

_UTF32_BOMS = (codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


class TxtDocumentLoader:
    """Decode plain-text bytes into a single unpaginated document."""

    def load(self, content: bytes) -> LoadedDocument:
        """Decode UTF-8, BOM-marked UTF-16/UTF-32, or Windows-1252/Latin-1 bytes."""
        text = _decode_text(content)
        return LoadedDocument(
            format=DocumentFormat.TXT,
            pages=(LoadedPage(page=None, text=text),),
        )


def _decode_text(content: bytes) -> str:
    try:
        if content.startswith(_UTF32_BOMS):
            return content.decode("utf-32")
        if content.startswith(_UTF16_BOMS):
            return content.decode("utf-16")
        if content.startswith(codecs.BOM_UTF8):
            return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError("Could not decode text document") from exc

    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        pass

    try:
        return content.decode("cp1252")
    except UnicodeDecodeError:
        return content.decode("latin-1")
