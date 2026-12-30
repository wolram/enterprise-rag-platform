"""Local embedding provider backed by sentence-transformers."""

from collections.abc import Callable, Sequence
from threading import Lock
from typing import Protocol, cast

from rag_platform.domain.entities.embeddings import Embedding, validate_embedding
from rag_platform.domain.exceptions import EmbeddingError

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_EMBEDDING_BATCH_SIZE = 32
DEFAULT_QUERY_PREFIX = "query: "
DEFAULT_DOCUMENT_PREFIX = "passage: "


class TextEncoder(Protocol):
    """The minimal encoder surface used from a sentence-transformers model."""

    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> Sequence[Sequence[float]]:
        """Encode sentences into vectors."""
        ...


ModelLoader = Callable[[str, str], TextEncoder]


def _load_sentence_transformer(model_name: str, device: str) -> TextEncoder:
    from sentence_transformers import SentenceTransformer

    return cast(TextEncoder, SentenceTransformer(model_name, device=device))


class SentenceTransformerEmbeddingProvider:
    """Lazy, CPU-first local embeddings with the E5 query/passage prefixes.

    The model is only loaded on first use. Text inputs are embedded in batches
    and every vector is normalised so cosine similarity can be used directly.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        device: str = "cpu",
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        document_prefix: str = DEFAULT_DOCUMENT_PREFIX,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._device = device
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._model_loader = model_loader or _load_sentence_transformer
        self._model: TextEncoder | None = None
        self._model_lock = Lock()

    @property
    def dimension(self) -> int:
        """Return the configured embedding dimension."""
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        """Embed document chunks in order using configured batches."""
        if not texts:
            return []
        prepared = [f"{self._document_prefix}{text}" for text in texts]
        return self._embed_batches(prepared)

    def embed_query(self, text: str) -> Embedding:
        """Embed a single query after stripping surrounding whitespace."""
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingError("Query text must not be empty")
        prepared = f"{self._query_prefix}{cleaned}"
        model = self._get_model()
        try:
            raw = model.encode(
                [prepared],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError("Embedding model failed to encode query") from exc
        return self._coerce_vectors(raw, expected_count=1)[0]

    def _embed_batches(self, prepared: list[str]) -> list[Embedding]:
        model = self._get_model()
        embeddings: list[Embedding] = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            try:
                raw = model.encode(
                    batch,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            except Exception as exc:
                raise EmbeddingError("Embedding model failed to encode documents") from exc
            embeddings.extend(self._coerce_vectors(raw, expected_count=len(batch)))
        return embeddings

    def _coerce_vectors(
        self,
        raw: Sequence[Sequence[float]],
        *,
        expected_count: int,
    ) -> list[Embedding]:
        if len(raw) != expected_count:
            raise EmbeddingError(
                f"Embedding model returned {len(raw)} vectors for {expected_count} inputs"
            )
        return [validate_embedding(vector, expected_dimension=self._dimension) for vector in raw]

    def _get_model(self) -> TextEncoder:
        model = self._model
        if model is not None:
            return model
        with self._model_lock:
            if self._model is None:
                try:
                    self._model = self._model_loader(self._model_name, self._device)
                except Exception as exc:
                    raise EmbeddingError(
                        f"Could not load embedding model '{self._model_name}'"
                    ) from exc
            return self._model
