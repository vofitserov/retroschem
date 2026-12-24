"""Backward-compatible re-export shim for ``backend.ocr.ocr_recall_config``."""

from __future__ import annotations

from ..ocr import ocr_recall_config as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
