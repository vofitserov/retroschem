"""Shared pure-stdlib training pipeline utilities (hashing, edit distance, box IoU).

Single source of truth eliminating duplicated `_sha256_file`, `_levenshtein`, and
`iou` helpers across `training/` while delegating `iou_xyxy` directly to
`backend.common.geometry.iou_xyxy`. Zero heavy ML/CV imports at import time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

from backend.common.geometry import iou_xyxy


def sha256_file(path: Union[Path, str]) -> str:
    """Compute hex SHA-256 digest of a file in 64 KB streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def levenshtein(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


# Backward-compatible aliases matching legacy private helper names
_sha256_file = sha256_file
_levenshtein = levenshtein

__all__ = [
    "_levenshtein",
    "_sha256_file",
    "iou_xyxy",
    "levenshtein",
    "sha256_file",
]
