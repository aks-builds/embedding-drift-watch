"""Drift metrics comparing a fresh set of embeddings to a stored baseline."""
from __future__ import annotations

import numpy as np

from .exceptions import DriftComparisonError


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine similarity. 0 means identical direction, up to 2 means opposite."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    distance = 1.0 - np.dot(a, b) / (na * nb)
    # Floating-point rounding can push an identical pair's cosine
    # similarity a hair above 1.0 (e.g. 1.0000000000000002), which would
    # otherwise surface as a confusing "-0.0" distance.
    return float(min(max(distance, 0.0), 2.0))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Plain Euclidean distance between two vectors."""
    return float(np.linalg.norm(a - b))


def cosine_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix, vectorized."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0, 1.0, norms)
    unit = vectors / safe_norms
    sims = unit @ unit.T
    return 1.0 - sims


def top_k_neighbors(vectors: np.ndarray, k: int) -> "list[set[int]]":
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


def jaccard_similarity(a: "set[int]", b: "set[int]") -> float:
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


from dataclasses import dataclass, field


@dataclass
class DriftReport:
    doc_ids: list[str]
    per_doc_distance: list[float]
    nn_stability_score: float
    mean_distance: float = field(init=False)
    median_distance: float = field(init=False)
    status: str = field(init=False)

    WARN_THRESHOLD = 0.15
    CRITICAL_THRESHOLD = 0.35

    def __post_init__(self) -> None:
        self.mean_distance = float(np.mean(self.per_doc_distance)) if self.per_doc_distance else 0.0
        self.median_distance = float(np.median(self.per_doc_distance)) if self.per_doc_distance else 0.0
        self.status = self._classify()

    @property
    def drift_score(self) -> float:
        """Aggregate 0-100 score: 0 = no drift, 100 = maximal drift."""
        distance_component = min(self.mean_distance / self.CRITICAL_THRESHOLD, 1.0)
        stability_component = 1.0 - self.nn_stability_score
        return round(100 * (0.5 * distance_component + 0.5 * stability_component), 2)

    def _classify(self) -> str:
        if self.mean_distance >= self.CRITICAL_THRESHOLD or self.nn_stability_score < 0.5:
            return "critical"
        if self.mean_distance >= self.WARN_THRESHOLD or self.nn_stability_score < 0.8:
            return "warn"
        return "ok"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "mean_distance": self.mean_distance,
            "median_distance": self.median_distance,
            "nn_stability_score": self.nn_stability_score,
            "drift_score": self.drift_score,
            "per_doc_distance": dict(zip(self.doc_ids, self.per_doc_distance)),
        }

    def worst_offenders(self, n: int = 3) -> list[tuple[str, float]]:
        """The n canary docs with the largest baseline-vs-fresh distance."""
        pairs = sorted(zip(self.doc_ids, self.per_doc_distance), key=lambda p: p[1], reverse=True)
        return pairs[:n]


_METRICS = {"cosine": cosine_distance, "euclidean": euclidean_distance}


def compare_to_baseline(
    doc_ids: list[str],
    baseline_vectors: np.ndarray,
    new_vectors: np.ndarray,
    k: int = 5,
    metric: str = "cosine",
) -> DriftReport:
    if baseline_vectors.shape != new_vectors.shape:
        raise DriftComparisonError(
            f"shape mismatch: baseline {baseline_vectors.shape} vs new {new_vectors.shape}"
        )
    if metric not in _METRICS:
        raise DriftComparisonError(f"unknown metric: {metric!r}")
    distance_fn = _METRICS[metric]
    per_doc = [distance_fn(baseline_vectors[i], new_vectors[i]) for i in range(len(doc_ids))]
    stability = nn_stability(baseline_vectors, new_vectors, k=k)
    return DriftReport(doc_ids=doc_ids, per_doc_distance=per_doc, nn_stability_score=stability)
