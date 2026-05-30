"""Measure embedding throughput for HashingEmbedder.

Run with:  python examples/benchmark.py
"""
import time

from embedding_drift_watch.embedder import EmbedderConfig, HashingEmbedder

SAMPLE_TEXT = "the quick brown fox jumps over the lazy dog " * 20


def time_embedding(n: int = 2000, use_cache: bool = False) -> float:
    embedder = HashingEmbedder(EmbedderConfig(), use_cache=use_cache)
    start = time.perf_counter()
    for i in range(n):
        embedder.embed(f"{SAMPLE_TEXT} {i}")
    return time.perf_counter() - start


def main() -> None:
    elapsed = time_embedding()
    print(f"embedded 2000 texts in {elapsed:.3f}s ({2000 / elapsed:.0f} texts/sec)")


if __name__ == "__main__":
    main()
