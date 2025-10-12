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
