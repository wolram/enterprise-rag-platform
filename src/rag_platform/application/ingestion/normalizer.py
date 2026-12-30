"""Text normalisation used before chunking and embedding."""

import re
import unicodedata

_CONTROL_CHARACTERS = {codepoint: None for codepoint in range(32) if codepoint not in (9, 10)}
_CONTROL_CHARACTERS[127] = None
_INVISIBLE_CHARACTERS = {
    ord("\u200b"): None,  # zero-width space
    ord("\u2060"): None,  # word joiner
    ord("\ufeff"): None,  # byte order mark / zero-width no-break space
}

_HORIZONTAL_WHITESPACE = re.compile(r"[^\S\n]+")
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalise extracted text while preserving paragraph boundaries.

    The transformation applies Unicode NFKC compatibility normalisation,
    standardises line endings, removes control and invisible formatting
    characters, collapses horizontal whitespace, and limits consecutive blank
    lines to one.
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.translate(_CONTROL_CHARACTERS)
    normalized = normalized.translate(_INVISIBLE_CHARACTERS)

    lines = [_HORIZONTAL_WHITESPACE.sub(" ", line).strip() for line in normalized.split("\n")]
    normalized = "\n".join(lines)
    normalized = _EXCESS_BLANK_LINES.sub("\n\n", normalized)
    return normalized.strip()
