"""Provenance tracking for stored embedding vectors."""
from __future__ import annotations

import hashlib


def compute_preprocessing_hash(text: str) -> str:
    """Hash of the exact text that was embedded, post-preprocessing."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
