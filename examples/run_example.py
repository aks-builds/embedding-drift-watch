"""Minimal example using the embedding_drift_watch library directly.

Run with:  python examples/run_example.py
"""
from pathlib import Path

from embedding_drift_watch.canary import CanarySet
from embedding_drift_watch.embedder import EmbedderConfig, HashingEmbedder

EXAMPLE_DIR = Path(__file__).parent / "canary"


def main() -> None:
    canary = CanarySet.from_directory(EXAMPLE_DIR)
    embedder = HashingEmbedder(EmbedderConfig())

    for doc in canary:
        vector = embedder.embed(doc.text)
        print(f"{doc.doc_id}: dim={vector.shape[0]} norm={float(vector.dot(vector)) ** 0.5:.4f}")


if __name__ == "__main__":
    main()
