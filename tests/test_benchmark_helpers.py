import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

from benchmark import time_embedding


def test_time_embedding_returns_positive_duration():
    elapsed = time_embedding(n=10)
    assert elapsed > 0
