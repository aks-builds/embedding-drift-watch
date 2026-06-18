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


from embedding_drift_watch.provenance import diff_provenance


def test_diff_provenance_detects_model_version_change():
    old = Provenance.create(EmbedderConfig(version="1"), ChunkConfig(), "text")
    new = Provenance.create(EmbedderConfig(version="2"), ChunkConfig(), "text")
    reasons = diff_provenance(old, new)
    assert any("model version changed" in r for r in reasons)


def test_diff_provenance_detects_chunk_config_change():
    old = Provenance.create(EmbedderConfig(), ChunkConfig(size=100), "text")
    new = Provenance.create(EmbedderConfig(), ChunkConfig(size=200), "text")
    reasons = diff_provenance(old, new)
    assert any("chunk config changed" in r for r in reasons)


def test_diff_provenance_ignores_timestamp_only_difference():
    old = Provenance.create(EmbedderConfig(), ChunkConfig(), "text")
    new = Provenance(
        model_name=old.model_name,
        model_version=old.model_version,
        preprocessing_hash=old.preprocessing_hash,
        chunk_config=old.chunk_config,
        created_at=old.created_at + 1000,
    )
    assert diff_provenance(old, new) == []


def test_diff_provenance_reports_multiple_simultaneous_changes():
    old = Provenance.create(EmbedderConfig(version="1"), ChunkConfig(size=100), "text a")
    new = Provenance.create(EmbedderConfig(version="2"), ChunkConfig(size=200), "text b")
    reasons = diff_provenance(old, new)
    assert len(reasons) == 3


def test_diff_provenance_no_changes_returns_empty_list():
    prov = Provenance.create(EmbedderConfig(), ChunkConfig(), "same text")
    assert diff_provenance(prov, prov) == []
