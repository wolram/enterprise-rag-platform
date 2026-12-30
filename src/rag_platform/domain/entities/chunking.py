"""Chunking configuration value object."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Character-based chunk sizing rules.

    Sizes are measured in Unicode code points after text normalisation.
    """

    chunk_size: int = 800
    chunk_overlap: int = 120

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap must be zero or greater")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
