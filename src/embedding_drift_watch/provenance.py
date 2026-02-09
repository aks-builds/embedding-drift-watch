"""Provenance tracking for stored embedding vectors."""
from __future__ import annotations

import hashlib


def compute_preprocessing_hash(text: str) -> str:
    """Hash of the exact text that was embedded, post-preprocessing."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


import time
from dataclasses import dataclass, field

from .chunking import ChunkConfig
from .embedder import EmbedderConfig


@dataclass(frozen=True)
class Provenance:
    model_name: str
    model_version: str
    preprocessing_hash: str
    chunk_config: dict
    created_at: float = field(default_factory=time.time)

    @classmethod
    def create(
        cls,
        embedder_config: EmbedderConfig,
        chunk_config: ChunkConfig,
        chunk_text: str,
    ) -> "Provenance":
        return cls(
            model_name=embedder_config.name,
            model_version=embedder_config.version,
            preprocessing_hash=compute_preprocessing_hash(chunk_text),
            chunk_config=chunk_config.as_dict(),
        )

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "preprocessing_hash": self.preprocessing_hash,
            "chunk_config": self.chunk_config,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Provenance":
        return cls(
            model_name=data["model_name"],
            model_version=data["model_version"],
            preprocessing_hash=data["preprocessing_hash"],
            chunk_config=data["chunk_config"],
            created_at=data.get("created_at", 0.0),
        )


def diff_provenance(old: Provenance, new: Provenance) -> list[str]:
    """Return human-readable reasons two provenance records differ.

    Timestamp differences alone are not reported, since ``created_at``
    always differs between two runs and is not itself a cause of drift.
    """
    reasons = []
    if old.model_name != new.model_name:
        reasons.append(f"model changed: {old.model_name} -> {new.model_name}")
    if old.model_version != new.model_version:
        reasons.append(f"model version changed: {old.model_version} -> {new.model_version}")
    if old.chunk_config != new.chunk_config:
        reasons.append(f"chunk config changed: {old.chunk_config} -> {new.chunk_config}")
    if old.preprocessing_hash != new.preprocessing_hash:
        reasons.append("source text/preprocessing changed")
    return reasons
