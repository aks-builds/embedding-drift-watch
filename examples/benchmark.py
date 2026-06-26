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
    cached = time_embedding(use_cache=True)
    uncached = time_embedding(use_cache=False)
    print(f"cache warm:  {2000 / cached:.0f} texts/sec")
    print(f"cache cold:  {2000 / uncached:.0f} texts/sec")

    try:
        import matplotlib.pyplot as plt

        plt.bar(["cached", "uncached"], [2000 / cached, 2000 / uncached])
        plt.ylabel("texts/sec")
        plt.savefig("benchmark.png")
        print("wrote benchmark.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
