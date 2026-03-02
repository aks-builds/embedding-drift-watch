"""Text chunking utilities.

Chunking configuration is part of a vector's provenance: changing the chunk
size or overlap changes what gets embedded, which is a common (and often
overlooked) cause of embedding drift.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkConfig:
    """Configuration for splitting a document into chunks."""

    size: int = 200
    overlap: int = 0
    unit: str = "char"  # "char" or "word"

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("chunk size must be positive")
        if self.overlap < 0:
            raise ValueError("chunk overlap cannot be negative")
        if self.overlap >= self.size:
            raise ValueError("chunk overlap must be smaller than chunk size")
        if self.unit not in ("char", "word"):
            raise ValueError("unit must be 'char' or 'word'")

    def as_dict(self) -> dict:
        return {"size": self.size, "overlap": self.overlap, "unit": self.unit}


def chunk_text(text: str, config: ChunkConfig | None = None) -> list[str]:
    """Split ``text`` into overlapping chunks according to ``config``."""
    config = config or ChunkConfig()
    if not text:
        return []

    if config.unit == "word":
        tokens = text.split()
    else:
        tokens = list(text)

    # step < size whenever overlap > 0, so consecutive windows share
    # `overlap` tokens with the previous chunk.
    step = config.size - config.overlap
    chunks = []
    for start in range(0, len(tokens), step):
        piece = tokens[start : start + config.size]
        if not piece:
            continue
        chunk = " ".join(piece) if config.unit == "word" else "".join(piece)
        chunks.append(chunk)
        if start + config.size >= len(tokens):
            break
    return chunks
