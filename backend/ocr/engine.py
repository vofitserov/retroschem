"""OCR engine access: lazy singleton and thread-safe worker pool of pure-ONNX SchematicOCREngine."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading
from typing import Any, Iterator, List, Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Lazy singleton & thread-safe worker pool for 100% pure-ONNX SchematicOCREngine
# (YOLOv11n-Text + electronics_ocr; ZERO RapidOCR dependencies!)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None


_OCR_POOL_LOCK = threading.Lock()
_SCOPED_OCR_ENGINE: ContextVar[Optional[Any]] = ContextVar("retroschem_scoped_ocr_engine", default=None)


@contextmanager
def use_ocr_engine(engine: Any) -> Iterator[Any]:
    """Bind a specific OCR engine (e.g., from `_get_ocr_worker_engines`) for the current task/thread."""
    tok = _SCOPED_OCR_ENGINE.set(engine)
    try:
        yield engine
    finally:
        _SCOPED_OCR_ENGINE.reset(tok)


def _pad_crop_for_native_ocr(
    img_bgr: np.ndarray,
    *,
    min_side: int = 64,
    limit_side_len: int = 736,
) -> np.ndarray:
    """
    Right/bottom-pad compact crops with crisp white (255, 255, 255) to at least
    `min_side` and an exact multiple of 32 while preserving exact `(0, 0)` pixel
    coordinates (zero downscaling).
    """
    h, w = img_bgr.shape[:2]
    if h >= min_side and w >= min_side and (h % 32 == 0) and (w % 32 == 0):
        return img_bgr
    target_h = max(min_side, ((h + 31) // 32) * 32)
    target_w = max(min_side, ((w + 31) // 32) * 32)
    pad_b = target_h - h
    pad_r = target_w - w
    if pad_b <= 0 and pad_r <= 0:
        return img_bgr
    return cv2.copyMakeBorder(
        img_bgr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def _get_ocr_engine():
    """Return the active pure-ONNX `SchematicOCREngine` (scoped worker if bound, else singleton)."""
    scoped = _SCOPED_OCR_ENGINE.get()
    if scoped is not None:
        return scoped
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from ..vector_decomp.schematic_ocr_engine import get_schematic_ocr_engine

        _OCR_ENGINE = get_schematic_ocr_engine()
    return _OCR_ENGINE


def _get_ocr_worker_engines(n_workers: int) -> List[Any]:
    """Return `n_workers` thread-safe `SchematicOCREngine` instances (cached lazily)."""
    n_req = max(1, min(int(n_workers), 3))
    base = _get_ocr_engine()
    if n_req == 1:
        return [base]

    # Respect monkeypatched/mocked _OCR_ENGINE in unit tests
    from ..vector_decomp.schematic_ocr_engine import SchematicOCREngine, get_schematic_ocr_worker_engines

    if not isinstance(base, SchematicOCREngine):
        return [base]

    with _OCR_POOL_LOCK:
        return get_schematic_ocr_worker_engines(n_req)
