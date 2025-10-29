# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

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
