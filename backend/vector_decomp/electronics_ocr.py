"""Backward-compatible re-export shim for ``backend.ocr.electronics_ocr``."""

from __future__ import annotations

from ..ocr import electronics_ocr as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
