"""Simulate embedding drift by perturbing canary text, then compare to a
freshly created baseline.

Run with:  python examples/simulate_drift.py

This mirrors what ``edw check`` does against a real, saved baseline; this
script just keeps everything in memory so it can run without touching
disk.
"""
from pathlib import Path

from embedding_drift_watch.canary import CanarySet
from embedding_drift_watch.drift import compare_to_baseline
from embedding_drift_watch.embedder import EmbedderConfig, HashingEmbedder

EXAMPLE_DIR = Path(__file__).parent / "canary"


def perturb_text(text: str) -> str:
    """A stand-in for "the corpus changed": reverse word order."""
    return " ".join(reversed(text.split()))


def main() -> None:
    canary = CanarySet.from_directory(EXAMPLE_DIR)
    embedder = HashingEmbedder(EmbedderConfig())

    doc_ids = [doc.doc_id for doc in canary]
    baseline_vectors = embedder.embed_many([doc.text for doc in canary])
    drifted_vectors = embedder.embed_many([perturb_text(doc.text) for doc in canary])

    report = compare_to_baseline(doc_ids, baseline_vectors, drifted_vectors)
    print(f"status={report.status} drift_score={report.drift_score}")


if __name__ == "__main__":
    main()
