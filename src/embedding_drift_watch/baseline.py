"""Persistent storage of baseline vectors and their provenance."""
from __future__ import annotations

from .exceptions import BaselineError
from .provenance import Provenance


class BaselineStore:
    """Stores canary embeddings, doc ids and provenance for later comparison."""

    FORMAT_VERSION = 1

    def __init__(self, doc_ids: list[str], vectors, provenance: list[Provenance]):
        if len(doc_ids) != vectors.shape[0] or len(doc_ids) != len(provenance):
            raise BaselineError("doc_ids, vectors and provenance must have matching length")
        self.doc_ids = doc_ids
        self.vectors = vectors
        self.provenance = provenance
