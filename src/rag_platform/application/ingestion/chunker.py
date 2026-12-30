"""Deterministic, whitespace-aware text chunking."""

from rag_platform.domain.entities.chunking import ChunkingConfig


def split_text(text: str, config: ChunkingConfig) -> list[str]:
    """Split normalized text into chunks bounded by character count.

    Chunks never exceed ``config.chunk_size`` characters. Boundaries prefer
    whitespace so words stay intact, and consecutive chunks within the same
    text overlap by at most ``config.chunk_overlap`` characters without
    starting in the middle of a word. An unbroken token longer than the chunk
    size is split at the character limit and may not overlap.

    The function is pure and deterministic: the same text and configuration
    always produce the same chunks.
    """
    remaining = text.strip()
    if not remaining:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(remaining)

    while True:
        limit = min(start + config.chunk_size, text_length)
        if limit == text_length:
            end = text_length
        else:
            boundary = _last_whitespace(remaining, start + 1, limit + 1)
            end = boundary if boundary is not None else limit

        chunks.append(remaining[start:end].rstrip())

        if end >= text_length:
            break

        next_start = _next_chunk_start(remaining, start, end, config.chunk_overlap)
        start = _skip_whitespace(remaining, next_start)

    return chunks


def _skip_whitespace(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _last_whitespace(text: str, low: int, high: int) -> int | None:
    """Return the last whitespace index in ``text[low:high]``."""
    for index in range(high - 1, low - 1, -1):
        if text[index].isspace():
            return index
    return None


def _next_chunk_start(text: str, start: int, end: int, overlap: int) -> int:
    """Choose the next chunk start, aligned to a word when overlap allows it."""
    if overlap == 0:
        return end

    cursor = max(end - overlap, start + 1)
    while cursor < end and text[cursor].isspace():
        cursor += 1
    if cursor >= end:
        return end

    # If the overlap window starts inside a word, skip that word entirely so
    # the next chunk never begins with a partial token.
    if not text[cursor - 1].isspace():
        while cursor < end and not text[cursor].isspace():
            cursor += 1
        while cursor < end and text[cursor].isspace():
            cursor += 1

    return cursor
