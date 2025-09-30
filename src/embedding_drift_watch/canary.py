"""Loading canary document sets used as a fixed benchmark for drift checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .exceptions import CanarySetError


@dataclass(frozen=True)
class CanaryDoc:
    doc_id: str
    text: str


class CanarySet:
    """A fixed, named collection of canary documents."""

    def __init__(self, docs: list[CanaryDoc]):
        if not docs:
            raise CanarySetError("canary set must contain at least one document")
        self.docs = docs

    @classmethod
    def from_directory(cls, path: str | Path) -> "CanarySet":
        directory = Path(path)
        if not directory.is_dir():
            raise CanarySetError(f"canary directory not found: {directory}")
        docs = []
        for file in sorted(directory.glob("*.txt")):
            text = file.read_text(encoding="utf-8").strip()
            if text:
                docs.append(CanaryDoc(doc_id=file.stem, text=text))
        return cls(docs)

    def __len__(self) -> int:
        return len(self.docs)

    def __iter__(self):
        return iter(self.docs)
