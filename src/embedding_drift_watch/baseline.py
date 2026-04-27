"""Persistent storage of baseline vectors and their provenance."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .exceptions import BaselineError
from .provenance import Provenance


class BaselineStore:
    """Stores canary embeddings, doc ids and provenance for later comparison."""

    FORMAT_VERSION = 1

    def __init__(self, doc_ids: list[str], vectors, provenance: list[Provenance]):
        if len(doc_ids) != vectors.shape[0] or len(doc_ids) != len(provenance):
            raise BaselineError("doc_ids, vectors and provenance must have matching length")
        self.doc_ids = doc_ids
        self.vectors = vectors
        self.provenance = provenance
        self.created_at = time.time()

    def save(self, path: str | Path) -> None:
        import numpy as np

        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = {
            "format_version": self.FORMAT_VERSION,
            "created_at": self.created_at,
            "doc_ids": self.doc_ids,
            "provenance": [p.to_dict() for p in self.provenance],
        }
        (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BaselineStore":
        import numpy as np

        directory = Path(path)
        vectors_file = directory / "vectors.npy"
        meta_file = directory / "meta.json"
        if not vectors_file.is_file() or not meta_file.is_file():
            raise BaselineError(f"no baseline found at {directory}")
        vectors = np.load(vectors_file)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        provenance = [Provenance.from_dict(p) for p in meta["provenance"]]
        store = cls(meta["doc_ids"], vectors, provenance)
        store.created_at = meta.get("created_at", store.created_at)
        return store

    def export_csv(self, path: str | Path) -> None:
        """Export a lightweight, human-readable summary of the baseline."""
        lines = [f"# {len(self.doc_ids)} canary docs"]
        lines.append("doc_id,model_name,model_version,preprocessing_hash")
        for doc_id, prov in zip(self.doc_ids, self.provenance):
            lines.append(f"{doc_id},{prov.model_name},{prov.model_version},{prov.preprocessing_hash}")
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
