"""Domain errors raised for expected failure modes."""


class DomainError(Exception):
    """Base class for errors that are part of the domain contract."""


class IngestionError(DomainError):
    """Base class for document ingestion failures."""


class UnsupportedDocumentFormatError(IngestionError):
    """Raised when no loader supports the supplied document format."""


class InvalidDocumentError(IngestionError):
    """Raised when document input is missing or malformed before parsing."""


class DocumentParseError(IngestionError):
    """Raised when a loader cannot extract content from a document."""


class EmptyDocumentError(IngestionError):
    """Raised when a document contains no extractable text."""


class EmbeddingError(DomainError):
    """Raised when text cannot be converted into a valid embedding vector."""


class SearchError(DomainError):
    """Base class for retrieval query failures."""


class InvalidQueryError(SearchError):
    """Raised when a retrieval query or its parameters are invalid."""


class StorageError(DomainError):
    """Raised when a persistence or retrieval backend operation fails."""
