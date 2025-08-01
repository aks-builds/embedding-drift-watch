"""Deterministic, offline embedding via the hashing trick."""
from __future__ import annotations

import hashlib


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
