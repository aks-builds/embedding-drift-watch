from embedding_drift_watch.provenance import compute_preprocessing_hash


def test_hash_is_deterministic():
    assert compute_preprocessing_hash("hello") == compute_preprocessing_hash("hello")


def test_hash_differs_for_different_text():
    assert compute_preprocessing_hash("hello") != compute_preprocessing_hash("world")


def test_hash_is_short_hex_string():
    digest = compute_preprocessing_hash("hello")
    assert len(digest) == 16
    int(digest, 16)  # should not raise


from embedding_drift_watch.chunking import ChunkConfig
from embedding_drift_watch.embedder import EmbedderConfig
from embedding_drift_watch.provenance import Provenance


def test_provenance_create_captures_config():
    prov = Provenance.create(EmbedderConfig(name="m", version="2"), ChunkConfig(size=50), "chunk text")
    assert prov.model_name == "m"
    assert prov.model_version == "2"
    assert prov.chunk_config == {"size": 50, "overlap": 0, "unit": "char"}


def test_provenance_roundtrip():
    original = Provenance.create(EmbedderConfig(), ChunkConfig(), "text")
    restored = Provenance.from_dict(original.to_dict())
    assert restored == original
