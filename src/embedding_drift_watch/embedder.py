"""Deterministic, offline embedding via the hashing trick."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


def _char_ngrams(text: str, n: int) -> list[str]:
    normalized = text.lower()
    if len(normalized) < n:
        return [normalized] if normalized else []
    return [normalized[i : i + n] for i in range(len(normalized) - n + 1)]


def _hash_to_index(token: str, dims: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % dims


def _hash_sign(token: str) -> float:
    digest = hashlib.sha256((token + "::sign").encode("utf-8")).digest()
    return 1.0 if digest[0] % 2 == 0 else -1.0


@dataclass(frozen=True)
class EmbedderConfig:
    """Parameters that affect the resulting vector space.

    Any change here changes the embedding, and should be recorded in
    provenance so downstream drift can be traced back to a config change
    rather than a genuine change in the underlying data/model.
    """

    dims: int = 256
    ngram_size: int = 3
    name: str = "hashing-char-ngram"
    version: str = "1"

    def as_dict(self) -> dict:
        return {
            "dims": self.dims,
            "ngram_size": self.ngram_size,
            "name": self.name,
            "version": self.version,
        }
