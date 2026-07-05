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


def test_end_to_end_detects_drift_after_embedder_version_change(tmp_path):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc0.txt").write_text("retrieval augmented generation and vector search over time")
    baseline_dir = tmp_path / "baseline"

    assert main(["init-baseline", "--canary", str(canary_dir), "--baseline", str(baseline_dir)]) == 0

    exit_code = main(
        [
            "check",
            "--canary",
            str(canary_dir),
            "--baseline",
            str(baseline_dir),
            "--ngram-size",
            "1",
            "--output",
            "json",
        ]
    )
    assert exit_code == 1
