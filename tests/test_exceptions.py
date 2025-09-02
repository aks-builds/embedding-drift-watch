import pytest

from embedding_drift_watch.exceptions import CanarySetError, EmbeddingDriftWatchError


def test_canary_set_error_is_embedding_drift_watch_error():
    assert issubclass(CanarySetError, EmbeddingDriftWatchError)


def test_can_raise_and_catch_base_error():
    with pytest.raises(EmbeddingDriftWatchError):
        raise CanarySetError("boom")
