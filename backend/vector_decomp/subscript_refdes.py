"""Backward-compatible re-export shim for ``backend.ocr.subscript_refdes``."""

from __future__ import annotations

from ..ocr import subscript_refdes as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
