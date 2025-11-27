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


def top_k_neighbors(vectors: np.ndarray, k: int) -> list[set[int]]:
    """Indices of the top-k nearest neighbors (by cosine distance) per row."""
    if k <= 0:
        raise DriftComparisonError("k must be positive")
    dist = cosine_distance_matrix(vectors)
    n = dist.shape[0]
    k = min(k, n - 1)
    neighbors = []
    for i in range(n):
        row = dist[i].copy()
        row[i] = np.inf
        idx = np.argsort(row)[:k]
        neighbors.append(set(idx.tolist()))
    return neighbors


def jaccard_similarity(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


def nn_stability(old_vectors: np.ndarray, new_vectors: np.ndarray, k: int = 5) -> float:
    """Average Jaccard similarity of each doc's top-k neighbor set, old vs new."""
    if old_vectors.shape != new_vectors.shape:
        raise DriftComparisonError("baseline and new vectors must have the same shape")
    old_neighbors = top_k_neighbors(old_vectors, k)
    new_neighbors = top_k_neighbors(new_vectors, k)
    scores = [jaccard_similarity(o, n) for o, n in zip(old_neighbors, new_neighbors)]
    return float(np.mean(scores)) if scores else 1.0
