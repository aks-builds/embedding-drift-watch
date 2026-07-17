"""Command-line interface for embedding-drift-watch."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np

from .baseline import BaselineStore
from .canary import CanarySet
from .chunking import ChunkConfig, chunk_text
from .embedder import EmbedderConfig, HashingEmbedder
from .exceptions import EmbeddingDriftWatchError
from .provenance import Provenance


def _load_config_file(config_path: str) -> dict:
    """Read a TOML file of CLI defaults.

    Raises ``ConfigError`` if the file is missing or cannot be parsed.
    """
    from .exceptions import ConfigError

    path = Path(config_path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid config file {path}: {exc}") from exc


def _apply_config_defaults(args: argparse.Namespace) -> None:
    if not getattr(args, "config", None):
        return
    config = _load_config_file(args.config)
    for key in ("dims", "ngram_size", "chunk_size", "chunk_overlap"):
        # Missing keys simply fall back to whatever argparse already set
        # (its own --flag value or default), so a partial config file is
        # always safe to pass.
        if key in config:
            setattr(args, key, config[key])


def _load_canary(canary_path: str) -> CanarySet:
    path = Path(canary_path)
    if path.is_dir():
        return CanarySet.from_directory(path)
    if path.is_file():
        return CanarySet.from_jsonl(path)
    from .exceptions import CanarySetError

    raise CanarySetError(f"canary path not found: {path}")


def _embed_canary_set(canary: CanarySet, embedder: HashingEmbedder, chunk_config: ChunkConfig):
    doc_ids = []
    vectors = []
    provenance = []
    for doc in canary:
        chunks = chunk_text(doc.text, chunk_config) or [doc.text]
        chunk_vectors = embedder.embed_many(chunks)
        pooled = chunk_vectors.mean(axis=0)
        doc_ids.append(doc.doc_id)
        vectors.append(pooled)
        provenance.append(Provenance.create(embedder.config, chunk_config, chunks[0]))
    return doc_ids, np.vstack(vectors), provenance


def cmd_init_baseline(args: argparse.Namespace) -> int:
    canary = _load_canary(args.canary)
    embedder = HashingEmbedder(
        EmbedderConfig(dims=args.dims, ngram_size=args.ngram_size),
        use_cache=not args.no_cache,
    )
    chunk_config = ChunkConfig(size=args.chunk_size, overlap=args.chunk_overlap)
    doc_ids, vectors, provenance = _embed_canary_set(canary, embedder, chunk_config)
    store = BaselineStore(doc_ids, vectors, provenance)
    store.save(args.baseline)
    print(f"Saved baseline for {len(doc_ids)} canary docs to {args.baseline}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from .drift import compare_to_baseline

    store = BaselineStore.load(args.baseline)
    canary = _load_canary(args.canary)
    embedder = HashingEmbedder(
        EmbedderConfig(dims=args.dims, ngram_size=args.ngram_size),
        use_cache=not args.no_cache,
    )
    chunk_config = ChunkConfig(size=args.chunk_size, overlap=args.chunk_overlap)
    doc_ids, vectors, _ = _embed_canary_set(canary, embedder, chunk_config)

    if doc_ids != store.doc_ids:
        print("warning: canary doc ids differ from baseline doc ids", file=sys.stderr)

    report = compare_to_baseline(store.doc_ids, store.vectors, vectors, k=args.top_k)

    if args.score_only:
        print(report.drift_score)
    elif args.output == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"status: {report.status}")
        print(f"drift_score: {report.drift_score}")
        print(f"mean_distance: {report.mean_distance:.4f}")
        print(f"nn_stability_score: {report.nn_stability_score:.4f}")
        if args.summary:
            print("worst offenders:")
            for doc_id, distance in report.worst_offenders():
                print(f"  {doc_id}: {distance:.4f}")
    return 0 if report.status == "ok" else 1


def cmd_update_baseline(args: argparse.Namespace) -> int:
    return cmd_init_baseline(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edw", description="Detect embedding drift in RAG pipelines.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--canary", required=True, help="Directory of .txt files or a .jsonl file")
    common.add_argument("--baseline", required=True, help="Baseline directory")
    common.add_argument("--dims", type=int, default=256)
    common.add_argument("--ngram-size", type=int, default=3)
    common.add_argument("--chunk-size", type=int, default=200)
    common.add_argument("--chunk-overlap", type=int, default=0)
    common.add_argument("--config", default=None, help="TOML file overriding the flags above")
    common.add_argument("--no-cache", action="store_true", help="Disable per-run embedding cache")

    init_p = sub.add_parser("init-baseline", parents=[common], help="Create a new baseline")
    init_p.set_defaults(func=cmd_init_baseline)

    update_p = sub.add_parser("update-baseline", parents=[common], help="Overwrite an existing baseline")
    update_p.set_defaults(func=cmd_update_baseline)

    check_p = sub.add_parser("check", parents=[common], help="Compare canary docs to the baseline")
    check_p.add_argument("--output", choices=["text", "json"], default="text")
    check_p.add_argument("--top-k", type=int, default=5)
    check_p.add_argument("--score-only", action="store_true")
    check_p.add_argument("--summary", action="store_true", help="Print the worst-drifted canary docs")
    check_p.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.DEBUG)
    try:
        _apply_config_defaults(args)
        return args.func(args)
    except EmbeddingDriftWatchError as exc:
        # Every subcommand error surfaces here with exit code 2, so callers
        # can distinguish "drift detected" (1) from "something is broken"
        # (2) without inspecting stderr text.
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
