"""Document loader adapters (PDF, plain text)."""

from rag_platform.infrastructure.document_loaders.pdf import PdfDocumentLoader
from rag_platform.infrastructure.document_loaders.txt import TxtDocumentLoader

__all__ = ["PdfDocumentLoader", "TxtDocumentLoader"]
