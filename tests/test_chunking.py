import pytest

from embedding_drift_watch.chunking import ChunkConfig


def test_default_config():
    config = ChunkConfig()
    assert config.size == 200
    assert config.overlap == 0
    assert config.unit == "char"


def test_rejects_non_positive_size():
    with pytest.raises(ValueError):
        ChunkConfig(size=0)


def test_rejects_overlap_larger_than_size():
    with pytest.raises(ValueError):
        ChunkConfig(size=10, overlap=10)


def test_rejects_unknown_unit():
    with pytest.raises(ValueError):
        ChunkConfig(unit="sentence")
