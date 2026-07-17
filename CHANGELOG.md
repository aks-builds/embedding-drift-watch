# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

## [1.0.0] - 2026-07-17

### Added
- Project scaffolding: package layout, license, pytest configuration.
- `ChunkConfig` and `chunk_text` for splitting documents into overlapping
  char- or word-based chunks.
- `HashingEmbedder`: a deterministic, offline char-ngram hashing-trick
  vectorizer built on numpy.

### Fixed
- `HashingEmbedder.embed` now L2-normalizes its output; it previously
  returned raw, un-normalized vectors.

### Added
- `Provenance` record (model name/version, preprocessing hash, chunk
  config, timestamp) with JSON-friendly serialization.
- `CanarySet` for loading a fixed benchmark of canary documents from a
  directory of `.txt` files or a `.jsonl` file.
- `BaselineStore` for saving/loading canary vectors and provenance to disk.
- `examples/` with a small runnable canary set.
- Drift metrics: `cosine_distance`, `cosine_distance_matrix`,
  `top_k_neighbors`, `jaccard_similarity`, `nn_stability`.
- `BaselineStore.export_csv` for human-readable baseline inspection.
- `DriftReport` (mean/median distance, nn stability, status, drift_score)
  and `compare_to_baseline`.
- CI workflow running pytest on every push and pull request.

### Added (CLI)
- `edw` console entry point with `init-baseline` and `check` subcommands.
- `--output json` and `--score-only` flags on `check`.
- `update-baseline` subcommand and `--top-k`/`--verbose` flags.
- `diff_provenance` to explain what changed between two provenance
  records.

### Added (config)
- `--config` TOML file support on all CLI subcommands, overriding
  `--dims`/`--ngram-size`/`--chunk-size`/`--chunk-overlap`.

### Fixed
- `chunk_text` no longer emits a duplicate trailing chunk when
  `overlap > 0`.

### Added (docs)
- README FAQ, ASCII architecture diagram, and `examples/simulate_drift.py`
  demonstrating an end-to-end drift scenario.

### Added (performance)
- Per-instance embedding cache on `HashingEmbedder`, with `--no-cache` to
  disable it.
- `euclidean_distance` and a `metric` parameter on `compare_to_baseline`.
- CI now runs across Python 3.9-3.12.

### Added (polish)
- README table of contents.
- mypy configuration and tightened type hints across `drift.py` and
  `canary.py`.
- Clearer CLI error messages for missing baselines/canary paths.

### Notes
- Closing out 2025 with baseline storage, drift metrics and CI in place.

### Notes
- 0.3.0: caching, config files, type hints, CI matrix and a benchmark script.


### Added (v1.0 prep)
- End-to-end integration tests covering the full init-baseline / check /
  update-baseline flow.
- README installation section, tags, and a full CLI walkthrough.

### Notes
- 1.0.0: stable CLI surface (init-baseline / check / update-baseline), README screenshot, and end-to-end integration tests.
