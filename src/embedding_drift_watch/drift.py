"""Drift metrics comparing a fresh set of embeddings to a stored baseline."""
from __future__ import annotations

import numpy as np

from .exceptions import DriftComparisonError


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity. 0 means identical direction, up to 2 means opposite."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def cosine_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix, vectorized."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    unit = vectors / safe_norms
    sims = unit @ unit.T
    return 1.0 - sims
