"""Backward-compatible re-export shim for ``backend.ocr.schematic_ocr_engine``."""

from __future__ import annotations

from ..ocr import schematic_ocr_engine as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
