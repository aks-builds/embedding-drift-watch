import numpy as np
import pytest

from embedding_drift_watch.baseline import BaselineStore
from embedding_drift_watch.exceptions import BaselineError


def test_length_mismatch_raises():
    with pytest.raises(BaselineError):
        BaselineStore(["a", "b"], np.zeros((1, 4)), [])


from embedding_drift_watch.provenance import Provenance
from embedding_drift_watch.chunking import ChunkConfig
from embedding_drift_watch.embedder import EmbedderConfig


def _dummy_provenance():
    return Provenance.create(EmbedderConfig(), ChunkConfig(), "text")


def test_save_creates_expected_files(tmp_path):
    store = BaselineStore(["a"], np.zeros((1, 4)), [_dummy_provenance()])
    store.save(tmp_path / "baseline")
    assert (tmp_path / "baseline" / "vectors.npy").exists()
    assert (tmp_path / "baseline" / "meta.json").exists()


def test_save_load_roundtrip(tmp_path):
    prov = [Provenance.create(EmbedderConfig(), ChunkConfig(), "text")]
    original = BaselineStore(["a"], np.ones((1, 4)), prov)
    original.save(tmp_path / "baseline")

    loaded = BaselineStore.load(tmp_path / "baseline")
    assert loaded.doc_ids == original.doc_ids
    assert np.array_equal(loaded.vectors, original.vectors)
    assert loaded.provenance[0].model_name == prov[0].model_name


def test_load_handles_missing_created_at(tmp_path):
    import json

    prov = [Provenance.create(EmbedderConfig(), ChunkConfig(), "text")]
    store = BaselineStore(["a"], np.ones((1, 4)), prov)
    store.save(tmp_path / "baseline")

    meta_path = tmp_path / "baseline" / "meta.json"
    meta = json.loads(meta_path.read_text())
    del meta["created_at"]
    meta_path.write_text(json.dumps(meta))

    loaded = BaselineStore.load(tmp_path / "baseline")
    assert loaded.doc_ids == ["a"]


def test_export_csv_writes_header_and_rows(tmp_path):
    prov = [Provenance.create(EmbedderConfig(name="m", version="1"), ChunkConfig(), "text")]
    store = BaselineStore(["a"], np.ones((1, 4)), prov)
    csv_path = tmp_path / "baseline.csv"
    store.export_csv(csv_path)
    lines = csv_path.read_text().splitlines()
    assert lines[0] == "# 1 canary docs"
    assert lines[1] == "doc_id,model_name,model_version,preprocessing_hash"
    assert lines[2].startswith("a,m,1,")
