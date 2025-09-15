"""Loading canary document sets used as a fixed benchmark for drift checks."""
from __future__ import annotations

from dataclasses import dataclass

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

    def __len__(self) -> int:
        return len(self.docs)

    def __iter__(self):
        return iter(self.docs)
