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


def test_from_directory_loads_txt_files(tmp_path):
    (tmp_path / "doc1.txt").write_text("first document")
    (tmp_path / "doc2.txt").write_text("second document")
    canary = CanarySet.from_directory(tmp_path)
    ids = sorted(d.doc_id for d in canary)
    assert ids == ["doc1", "doc2"]


def test_from_directory_skips_blank_files(tmp_path):
    (tmp_path / "real.txt").write_text("has content")
    (tmp_path / "blank.txt").write_text("   \n  ")
    canary = CanarySet.from_directory(tmp_path)
    ids = [d.doc_id for d in canary]
    assert ids == ["real"]


def test_from_jsonl_loads_records(tmp_path):
    jsonl = tmp_path / "canaries.jsonl"
    jsonl.write_text('{"id": "a", "text": "alpha"}\n{"id": "b", "text": "beta"}\n')
    canary = CanarySet.from_jsonl(jsonl)
    ids = [d.doc_id for d in canary]
    assert ids == ["a", "b"]


def test_canary_set_len_and_iter():
    docs = [CanaryDoc(doc_id="a", text="x"), CanaryDoc(doc_id="b", text="y")]
    canary = CanarySet(docs)
    assert len(canary) == 2
    assert [d.doc_id for d in canary] == ["a", "b"]
