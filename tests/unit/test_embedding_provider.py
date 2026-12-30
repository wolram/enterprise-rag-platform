"""Unit tests for the local sentence-transformers embedding provider."""

import sys
import types
from collections.abc import Sequence
from typing import Any, cast

import pytest

from rag_platform.domain.exceptions import EmbeddingError
from rag_platform.infrastructure.embeddings.sentence_transformers import (
    SentenceTransformerEmbeddingProvider,
    TextEncoder,
)


class FakeEncoder:
    """Deterministic encoder that records calls and options."""

    def __init__(
        self,
        *,
        dimension: int = 3,
        error: Exception | None = None,
        returned: list[list[float]] | None = None,
    ) -> None:
        self.dimension = dimension
        self.error = error
        self.returned = returned
        self.calls: list[list[str]] = []
        self.normalize_flags: list[bool] = []
        self.progress_flags: list[bool] = []

    def encode(
        self,
        sentences: Sequence[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> Sequence[Sequence[float]]:
        self.calls.append(list(sentences))
        self.normalize_flags.append(normalize_embeddings)
        self.progress_flags.append(show_progress_bar)
        if self.error is not None:
            raise self.error
        if self.returned is not None:
            return self.returned
        return [
            tuple(
                1.0 if index == position % self.dimension else 0.0
                for index in range(self.dimension)
            )
            for position in range(len(sentences))
        ]


def _provider(
    encoder: TextEncoder,
    *,
    batch_size: int = 32,
    dimension: int = 3,
    device: str = "cpu",
) -> tuple[SentenceTransformerEmbeddingProvider, list[tuple[str, str]]]:
    loader_calls: list[tuple[str, str]] = []

    def loader(model_name: str, resolved_device: str) -> TextEncoder:
        loader_calls.append((model_name, resolved_device))
        return encoder

    provider = SentenceTransformerEmbeddingProvider(
        model_name="test/model",
        dimension=dimension,
        batch_size=batch_size,
        device=device,
        model_loader=loader,
    )
    return provider, loader_calls


def test_embed_documents_batches_prefixes_and_reuses_model() -> None:
    encoder = FakeEncoder(dimension=3)
    provider, loader_calls = _provider(encoder, batch_size=2)

    first = provider.embed_documents(["alpha", "beta", "gamma"])
    second = provider.embed_documents(["delta"])

    assert len(first) == 3
    assert len(second) == 1
    assert encoder.calls == [
        ["passage: alpha", "passage: beta"],
        ["passage: gamma"],
        ["passage: delta"],
    ]
    assert encoder.normalize_flags == [True, True, True]
    assert encoder.progress_flags == [False, False, False]
    assert loader_calls == [("test/model", "cpu")]
    assert provider.dimension == 3


def test_embed_query_strips_prefixes_and_reuses_loaded_model() -> None:
    encoder = FakeEncoder(dimension=3)
    provider, loader_calls = _provider(encoder, device="cpu")

    embedding = provider.embed_query("  what is rag?  ")
    provider.embed_query("second query")

    assert embedding == (1.0, 0.0, 0.0)
    assert encoder.calls == [["query: what is rag?"], ["query: second query"]]
    assert loader_calls == [("test/model", "cpu")]


def test_embed_documents_does_not_load_model_for_empty_input() -> None:
    encoder = FakeEncoder()
    provider, loader_calls = _provider(encoder)

    assert provider.embed_documents([]) == []
    assert encoder.calls == []
    assert loader_calls == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_embed_query_rejects_empty_text_without_loading_model(query: str) -> None:
    encoder = FakeEncoder()
    provider, loader_calls = _provider(encoder)

    with pytest.raises(EmbeddingError, match="must not be empty"):
        provider.embed_query(query)

    assert loader_calls == []


@pytest.mark.parametrize(
    ("constructor_kwargs", "message"),
    [
        ({"model_name": " "}, "model_name"),
        ({"dimension": 0}, "dimension"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_invalid_constructor_arguments_are_rejected(
    constructor_kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        SentenceTransformerEmbeddingProvider(**constructor_kwargs)  # type: ignore[arg-type]


def test_model_loader_errors_are_wrapped_and_retried() -> None:
    attempts: list[int] = []

    def failing_loader(model_name: str, device: str) -> TextEncoder:
        attempts.append(1)
        raise RuntimeError("download failed")

    provider = SentenceTransformerEmbeddingProvider(
        model_name="test/model",
        dimension=3,
        model_loader=failing_loader,
    )

    with pytest.raises(EmbeddingError, match="Could not load"):
        provider.embed_documents(["alpha"])
    with pytest.raises(EmbeddingError, match="Could not load"):
        provider.embed_query("alpha")

    assert len(attempts) == 2


def test_document_encode_errors_are_wrapped() -> None:
    encoder = FakeEncoder(error=RuntimeError("boom"))
    provider, _ = _provider(encoder)

    with pytest.raises(EmbeddingError, match="encode documents"):
        provider.embed_documents(["alpha"])


def test_query_encode_errors_are_wrapped() -> None:
    encoder = FakeEncoder(error=RuntimeError("boom"))
    provider, _ = _provider(encoder)

    with pytest.raises(EmbeddingError, match="encode query"):
        provider.embed_query("alpha")


def test_document_vector_count_mismatch_is_rejected() -> None:
    encoder = FakeEncoder(returned=[[1.0, 0.0, 0.0]])
    provider, _ = _provider(encoder)

    with pytest.raises(EmbeddingError, match="returned 1 vectors for 2 inputs"):
        provider.embed_documents(["alpha", "beta"])


def test_query_vector_count_mismatch_is_rejected() -> None:
    encoder = FakeEncoder(returned=[])
    provider, _ = _provider(encoder)

    with pytest.raises(EmbeddingError, match="returned 0 vectors for 1 inputs"):
        provider.embed_query("alpha")


def test_wrong_vector_dimension_from_model_is_rejected() -> None:
    encoder = FakeEncoder(returned=[[1.0, 0.0]])
    provider, _ = _provider(encoder, dimension=3)

    with pytest.raises(EmbeddingError, match="dimensions"):
        provider.embed_documents(["alpha"])


def test_zero_vector_from_model_is_rejected() -> None:
    encoder = FakeEncoder(returned=[[0.0, 0.0, 0.0]])
    provider, _ = _provider(encoder, dimension=3)

    with pytest.raises(EmbeddingError, match="zero vector"):
        provider.embed_query("alpha")


def test_default_loader_imports_sentence_transformers_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[str, str]] = []

    class FakeSentenceTransformer:
        def __init__(self, model_name: str, *, device: str) -> None:
            created.append((model_name, device))

        def encode(
            self,
            sentences: Sequence[str],
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> list[list[float]]:
            return [[1.0, 0.0] for _ in sentences]

    fake_module: Any = cast("Any", types.ModuleType("sentence_transformers"))
    fake_module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    provider = SentenceTransformerEmbeddingProvider(
        model_name="local/model",
        dimension=2,
        device="cpu",
    )

    embedding = provider.embed_query("hello")

    assert embedding == (1.0, 0.0)
    assert created == [("local/model", "cpu")]


def test_custom_loader_factory_is_used_with_configured_model() -> None:
    encoder = FakeEncoder()
    received: list[tuple[str, str]] = []

    def loader(model: str, device: str) -> TextEncoder:
        received.append((model, device))
        return encoder

    provider = SentenceTransformerEmbeddingProvider(
        model_name="custom/model",
        dimension=3,
        device="cuda",
        model_loader=loader,
    )

    provider.embed_documents(["alpha"])

    assert received == [("custom/model", "cuda")]
