"""PDF document loader backed by PyMuPDF."""

import pymupdf

from rag_platform.domain.entities.documents import (
    DocumentFormat,
    LoadedDocument,
    LoadedPage,
)
from rag_platform.domain.exceptions import DocumentParseError


class PdfDocumentLoader:
    """Extract text from each PDF page, preserving one-based page numbers."""

    def load(self, content: bytes) -> LoadedDocument:
        """Parse PDF bytes into per-page text."""
        if not content:
            raise DocumentParseError("PDF content is empty")

        try:
            # PyMuPDF 1.28 ships partial type hints; the factory lacks annotations.
            with pymupdf.open(  # type: ignore[no-untyped-call]
                stream=content, filetype="pdf"
            ) as document:
                if document.needs_pass:
                    raise DocumentParseError("Password-protected PDF documents are not supported")
                pages = tuple(
                    LoadedPage(page=number, text=page.get_text("text"))
                    for number, page in enumerate(document, start=1)
                )
        except DocumentParseError:
            raise
        except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
            raise DocumentParseError("Could not parse PDF document") from exc

        return LoadedDocument(format=DocumentFormat.PDF, pages=pages)
