"""Custom exceptions for embedding-drift-watch."""


class EmbeddingDriftWatchError(Exception):
    """Base class for all errors raised by this package."""


class CanarySetError(EmbeddingDriftWatchError):
    """Raised when a canary document set cannot be loaded."""


class BaselineError(EmbeddingDriftWatchError):
    """Raised when a baseline cannot be saved or loaded."""


class DriftComparisonError(EmbeddingDriftWatchError):
    """Raised when two sets of vectors cannot be meaningfully compared."""


class ConfigError(EmbeddingDriftWatchError):
    """Raised when a CLI config file is invalid."""
