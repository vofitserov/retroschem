"""Backward-compatible re-export shim for ``backend.ocr.vertical_ocr``."""

from __future__ import annotations

from ..ocr import vertical_ocr as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
