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


def _init_and_check(tmp_path, canary_texts):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    for i, text in enumerate(canary_texts):
        (canary_dir / f"doc{i}.txt").write_text(text)
    baseline_dir = tmp_path / "baseline"
    main(["init-baseline", "--canary", str(canary_dir), "--baseline", str(baseline_dir)])
    return canary_dir, baseline_dir


def test_check_reports_ok_status_when_nothing_changed(tmp_path, capsys):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document", "beta document"])
    exit_code = main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "status: ok" in out


def test_check_exit_code_nonzero_when_embedder_version_changes(tmp_path):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document about vectors and search"])
    exit_code = main(
        [
            "check",
            "--canary",
            str(canary_dir),
            "--baseline",
            str(baseline_dir),
            "--ngram-size",
            "1",
        ]
    )
    assert exit_code == 1


import json as _json


def test_check_json_output_is_valid_json(tmp_path, capsys):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    capsys.readouterr()  # discard init-baseline output
    main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--output", "json"])
    out = capsys.readouterr().out
    payload = _json.loads(out)
    assert "drift_score" in payload


def test_check_score_only_prints_number(tmp_path, capsys):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    capsys.readouterr()  # discard init-baseline output
    main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--score-only"])
    out = capsys.readouterr().out.strip()
    float(out)  # should not raise


def test_missing_canary_path_returns_error_exit_code(tmp_path):
    exit_code = main(
        ["init-baseline", "--canary", str(tmp_path / "nope"), "--baseline", str(tmp_path / "baseline")]
    )
    assert exit_code == 2


def test_update_baseline_overwrites_existing_baseline(tmp_path):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    exit_code = main(
        ["update-baseline", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--dims", "8"]
    )
    assert exit_code == 0
    from embedding_drift_watch.baseline import BaselineStore

    store = BaselineStore.load(baseline_dir)
    assert store.vectors.shape[1] == 8


def test_check_top_k_flag_is_accepted(tmp_path):
    canary_dir, baseline_dir = _init_and_check(
        tmp_path, ["alpha document", "beta document", "gamma document"]
    )
    exit_code = main(
        ["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--top-k", "1"]
    )
    assert exit_code == 0


def test_verbose_flag_does_not_crash(tmp_path):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    exit_code = main(
        ["--verbose", "check", "--canary", str(canary_dir), "--baseline", str(baseline_dir)]
    )
    assert exit_code == 0


def test_check_warns_when_doc_ids_differ(tmp_path, capsys):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    (canary_dir / "extra.txt").write_text("a brand new canary document")
    main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir)])
    err = capsys.readouterr().err
    assert "differ from baseline" in err


def test_config_file_overrides_dims(tmp_path):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc.txt").write_text("hello world")
    baseline_dir = tmp_path / "baseline"
    config_path = tmp_path / "config.toml"
    config_path.write_text("dims = 32\n")

    main(
        [
            "init-baseline",
            "--canary",
            str(canary_dir),
            "--baseline",
            str(baseline_dir),
            "--config",
            str(config_path),
        ]
    )

    from embedding_drift_watch.baseline import BaselineStore

    store = BaselineStore.load(baseline_dir)
    assert store.vectors.shape[1] == 32


def test_config_file_with_partial_keys_falls_back_to_defaults(tmp_path):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc.txt").write_text("hello world")
    baseline_dir = tmp_path / "baseline"
    config_path = tmp_path / "config.toml"
    config_path.write_text("ngram_size = 2\n")  # dims intentionally omitted

    main(
        [
            "init-baseline",
            "--canary",
            str(canary_dir),
            "--baseline",
            str(baseline_dir),
            "--config",
            str(config_path),
        ]
    )

    from embedding_drift_watch.baseline import BaselineStore

    store = BaselineStore.load(baseline_dir)
    assert store.vectors.shape[1] == 256  # default dims preserved


def test_check_summary_flag_lists_worst_offenders(tmp_path, capsys):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document", "beta document"])
    capsys.readouterr()
    main(["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--summary"])
    out = capsys.readouterr().out
    assert "worst offenders:" in out


def test_no_cache_flag_is_accepted(tmp_path):
    canary_dir, baseline_dir = _init_and_check(tmp_path, ["alpha document"])
    exit_code = main(
        ["check", "--canary", str(canary_dir), "--baseline", str(baseline_dir), "--no-cache"]
    )
    assert exit_code == 0


def test_check_missing_baseline_gives_clear_error(tmp_path, capsys):
    canary_dir = tmp_path / "canary"
    canary_dir.mkdir()
    (canary_dir / "doc.txt").write_text("hello")
    exit_code = main(
        ["check", "--canary", str(canary_dir), "--baseline", str(tmp_path / "does-not-exist")]
    )
    err = capsys.readouterr().err
    assert exit_code == 2
    assert "no baseline found" in err


def test_init_baseline_missing_canary_dir_gives_clear_error(tmp_path, capsys):
    exit_code = main(
        ["init-baseline", "--canary", str(tmp_path / "missing"), "--baseline", str(tmp_path / "b")]
    )
    err = capsys.readouterr().err
    assert exit_code == 2
    assert "canary path not found" in err
