"""Backward-compatible re-export shim for ``backend.ocr.text_remover``."""

from __future__ import annotations

from ..ocr import text_remover as _impl
from ..ocr._compat import install_compat_shim

install_compat_shim(__name__, _impl)
