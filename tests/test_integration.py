"""End-to-end tests exercising the CLI the way a real user would."""
from embedding_drift_watch.baseline import BaselineStore
from embedding_drift_watch.cli import main


def test_end_to_end_no_drift_when_corpus_is_unchanged(tmp_path):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc0.txt").write_text("retrieval augmented generation and vector search")
    (canary_dir / "doc1.txt").write_text("chunking configuration affects embedding provenance")
    baseline_dir = tmp_path / "baseline"

    assert main(["init-baseline", "--canary", str(canary_dir), "--baseline", str(baseline_dir)]) == 0
    assert main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir)]) == 0

    store = BaselineStore.load(baseline_dir)
    assert len(store.doc_ids) == 2
