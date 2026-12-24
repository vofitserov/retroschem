"""Custom exception hierarchy for the Training Data Browser & Label Editor."""

from __future__ import annotations


class InvalidItemIdError(ValueError):
    """Raised when an item_id is malformed or contains path traversal characters."""


class InvalidVariantError(ValueError):
    """Raised when an image variant query parameter is unsupported."""


class InvalidLayerError(ValueError):
    """Raised when a full-resolution conversion layer name is unsupported."""


class TrainingItemNotFoundError(KeyError):
    """Raised when a dataset or tile item_id does not exist in the catalog."""


class OverlayNotFoundError(FileNotFoundError):
    """Raised when an optional overlay image (pass1/pass2) is unavailable for a tile."""


class InvalidLabelDataError(ValueError):
    """Raised when a label save payload fails schema, class, or coordinate validation."""


class BackupNotFoundError(FileNotFoundError):
    """Raised when revert is requested for a tile that has no .bak backup file."""


__all__ = [
    "BackupNotFoundError",
    "InvalidItemIdError",
    "InvalidLabelDataError",
    "InvalidLayerError",
    "InvalidVariantError",
    "OverlayNotFoundError",
    "TrainingItemNotFoundError",
]
