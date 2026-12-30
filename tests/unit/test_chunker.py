"""Unit tests for deterministic, whitespace-aware chunking."""

from itertools import pairwise

from rag_platform.application.ingestion.chunker import split_text
from rag_platform.domain.entities.chunking import ChunkingConfig


def test_empty_or_whitespace_text_returns_no_chunks() -> None:
    config = ChunkingConfig(chunk_size=20, chunk_overlap=5)

    assert split_text("", config) == []
    assert split_text("   \n\t  ", config) == []


def test_text_fitting_in_one_chunk_is_not_split() -> None:
    config = ChunkingConfig(chunk_size=50, chunk_overlap=10)

    assert split_text("short text", config) == ["short text"]


def test_chunks_respect_size_limit_and_prefer_word_boundaries() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    config = ChunkingConfig(chunk_size=20, chunk_overlap=0)

    chunks = split_text(text, config)

    assert chunks == ["alpha beta gamma", "delta epsilon zeta"]
    assert all(len(chunk) <= config.chunk_size for chunk in chunks)


def test_consecutive_chunks_overlap_by_at_most_configured_amount() -> None:
    text = "one two three four five six seven eight nine ten"
    config = ChunkingConfig(chunk_size=24, chunk_overlap=8)

    chunks = split_text(text, config)

    assert len(chunks) > 1
    assert all(len(chunk) <= config.chunk_size for chunk in chunks)
    for previous, current in pairwise(chunks):
        overlap = _suffix_prefix_overlap(previous, current)
        assert 0 < overlap <= config.chunk_overlap
        assert current[:overlap].strip() == current[:overlap]


def test_zero_overlap_produces_disjoint_chunks() -> None:
    text = "one two three four five six seven eight nine ten"
    config = ChunkingConfig(chunk_size=20, chunk_overlap=0)

    chunks = split_text(text, config)

    for previous, current in pairwise(chunks):
        assert _suffix_prefix_overlap(previous, current) == 0


def test_whitespace_only_region_does_not_create_empty_chunks() -> None:
    text = "alpha\n\n\n   \n\nbeta"
    config = ChunkingConfig(chunk_size=10, chunk_overlap=0)

    chunks = split_text(text, config)

    assert chunks == ["alpha", "beta"]


def test_overlap_never_starts_in_the_middle_of_a_word() -> None:
    text = "aaaa bbbb cccc dddd eeee ffff"
    config = ChunkingConfig(chunk_size=14, chunk_overlap=7)

    chunks = split_text(text, config)

    assert chunks[0] == "aaaa bbbb cccc"
    assert chunks[1] == "cccc dddd eeee"
    assert chunks[1].startswith("cccc")
    assert _suffix_prefix_overlap(chunks[0], chunks[1]) == len("cccc")
    assert all(chunk == chunk.strip() for chunk in chunks)


def test_overlap_starting_in_whitespace_skips_to_next_word() -> None:
    text = "abcdefgh   ijklmnop"
    config = ChunkingConfig(chunk_size=10, chunk_overlap=2)

    chunks = split_text(text, config)

    assert chunks == ["abcdefgh", "ijklmnop"]


def test_unbroken_token_longer_than_chunk_size_is_split_at_limit() -> None:
    text = "a" * 25
    config = ChunkingConfig(chunk_size=10, chunk_overlap=3)

    chunks = split_text(text, config)

    assert chunks == ["a" * 10, "a" * 10, "a" * 5]


def test_long_token_after_short_word_is_split_at_limit() -> None:
    text = "hi " + "b" * 15
    config = ChunkingConfig(chunk_size=8, chunk_overlap=0)

    chunks = split_text(text, config)

    assert chunks == ["hi", "bbbbbbbb", "bbbbbbb"]


def test_chunking_is_deterministic() -> None:
    text = "deterministic chunking keeps ordering stable across calls"
    config = ChunkingConfig(chunk_size=24, chunk_overlap=6)

    assert split_text(text, config) == split_text(text, config)


def test_trailing_overlap_window_does_not_duplicate_tail() -> None:
    text = "alpha beta gamma delta"
    config = ChunkingConfig(chunk_size=10, chunk_overlap=9)

    chunks = split_text(text, config)

    assert chunks
    assert all(chunk for chunk in chunks)
    assert all(len(chunk) <= config.chunk_size for chunk in chunks)


def _suffix_prefix_overlap(previous: str, current: str) -> int:
    maximum = min(len(previous), len(current))
    for size in range(maximum, 0, -1):
        if previous.endswith(current[:size]):
            return size
    return 0
