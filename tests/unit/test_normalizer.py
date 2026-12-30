"""Unit tests for text normalisation."""

from rag_platform.application.ingestion.normalizer import normalize_text


def test_normalize_collapses_horizontal_whitespace_and_trims_lines() -> None:
    text = "  Hello \t  world  \n   second\tline   "

    assert normalize_text(text) == "Hello world\nsecond line"


def test_normalize_standardises_line_endings() -> None:
    assert normalize_text("first\r\nsecond\rthird\n") == "first\nsecond\nthird"


def test_normalize_removes_control_and_invisible_characters() -> None:
    text = "keep\x00this\x07 \u200bvisible\ufeff\u2060text\x7f"

    assert normalize_text(text) == "keepthis visibletext"


def test_normalize_applies_nfkc_compatibility_normalisation() -> None:
    text = "\ufb01le \uff21\uff22\uff23 \u00a0nbsp"

    assert normalize_text(text) == "file ABC nbsp"


def test_normalize_limits_consecutive_blank_lines() -> None:
    text = "first\n\n\n\n\nsecond\n\n\nthird"

    assert normalize_text(text) == "first\n\nsecond\n\nthird"


def test_normalize_returns_empty_string_for_whitespace_only_input() -> None:
    assert normalize_text(" \t\n\r\n\x00 ") == ""
