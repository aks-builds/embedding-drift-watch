"""Deterministic, offline embedding via the hashing trick.

This is not meant to compete with real embedding models on quality - it
exists so the whole tool runs without any network access or API keys,
which makes drift-detection experiments fully reproducible and testable.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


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


def normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a vector, returning a zero vector unchanged."""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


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


class HashingEmbedder:
    """A deterministic char-ngram hashing-trick vectorizer."""

    def __init__(self, config: EmbedderConfig | None = None, use_cache: bool = True):
        self.config = config or EmbedderConfig()
        self._use_cache = use_cache
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        """Embed a single piece of text into a vector.

        Results are cached per instance, since the same canary text is
        often re-embedded many times across repeated ``check`` runs.
        """
        if not self._use_cache:
            return self._compute(text)
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        result = self._compute(text)
        self._cache[text] = result
        return result

    def _compute(self, text: str) -> np.ndarray:
        vec = np.zeros(self.config.dims, dtype=np.float64)
        ngrams = _char_ngrams(text, self.config.ngram_size)
        for gram in ngrams:
            idx = _hash_to_index(gram, self.config.dims)
            vec[idx] += _hash_sign(gram)
        return normalize(vec)

    def embed_many(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts, returning a (len(texts), dims) matrix."""
        if not texts:
            return np.zeros((0, self.config.dims))
        return np.vstack([self.embed(t) for t in texts])
