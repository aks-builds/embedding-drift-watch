from embedding_drift_watch.cli import main


def test_init_baseline_creates_baseline_dir(tmp_path):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc1.txt").write_text("hello world")
    baseline_dir = tmp_path / "baseline"

    exit_code = main(["init-baseline", "--canary", str(canary_dir), "--baseline", str(baseline_dir)])

    assert exit_code == 0
    assert (baseline_dir / "vectors.npy").exists()


def test_main_is_importable_and_callable():
    assert callable(main)
