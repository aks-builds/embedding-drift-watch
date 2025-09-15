import pytest

from embedding_drift_watch.canary import CanaryDoc, CanarySet
from embedding_drift_watch.exceptions import CanarySetError


def test_canary_set_rejects_empty_list():
    with pytest.raises(CanarySetError):
        CanarySet([])


def test_canary_set_holds_docs():
    docs = [CanaryDoc(doc_id="a", text="hello")]
    canary = CanarySet(docs)
    assert list(canary) == docs
