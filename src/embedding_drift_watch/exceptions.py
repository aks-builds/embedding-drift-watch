"""Custom exceptions for embedding-drift-watch."""


class EmbeddingDriftWatchError(Exception):
    """Base class for all errors raised by this package."""


class CanarySetError(EmbeddingDriftWatchError):
    """Raised when a canary document set cannot be loaded."""
