"""OCR engine access facade: lazy singleton and thread-safe worker pool.

Stage: Stage 2 (Offline OCR & Text Removal — Pure-ONNX Engine Lifecycle); shared with
Stage 1 (orientation detection), Stage 3 (IC-pin, port, and oversized-IC OCR), and tiling.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading
from typing import Any, Iterator, List, Optional

import cv2
import numpy as np

from . import schematic_ocr_engine as _schematic_ocr_engine


# ---------------------------------------------------------------------------
# Lazy singleton & thread-safe worker pool for 100% pure-ONNX SchematicOCREngine
# (YOLOv11n-Text + electronics_ocr; ZERO RapidOCR dependencies!)
# ---------------------------------------------------------------------------
_OCR_ENGINE = None


_OCR_POOL_LOCK = threading.Lock()
_SCOPED_OCR_ENGINE: ContextVar[Optional[Any]] = ContextVar("retroschem_scoped_ocr_engine", default=None)


@contextmanager
def use_ocr_engine(engine: Any) -> Iterator[Any]:
    """Bind a task-scoped OCR engine instance in the current execution context.

    Stage: Stage 2 (Offline OCR & Text Removal — Worker Engine Context Binding).
    Inputs: `engine` (OCR engine instance, typically from `_get_ocr_worker_engines`).
    Outputs: Yields `engine`; sets and resets `_SCOPED_OCR_ENGINE` `ContextVar` on exit.
    """
    tok = _SCOPED_OCR_ENGINE.set(engine)
    try:
        yield engine
    finally:
        _SCOPED_OCR_ENGINE.reset(tok)


def _pad_crop_for_native_ocr(
    img_bgr: np.ndarray,
    *,
    min_side: int = 64,
) -> np.ndarray:
    """Pad compact BGR crops on the right and bottom to a 32-px multiple without scaling.

    Stage: Stage 2 & Stage 3 (Offline OCR & Port/Local Crop Preparation).
    Inputs: `img_bgr` (`np.ndarray`, shape `(H, W, 3)` uint8 BGR crop), `min_side` (`int`, min side in px).
    Outputs: White-padded BGR `np.ndarray` (or original array if already aligned) preserving `(0, 0)` coords.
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
    """Return the active `SchematicOCREngine`, preferring any task-scoped binding.

    Stage: Stage 2 (Offline OCR & Text Removal — Singleton Engine Lookup; shared with Stages 1 & 3).
    Inputs: None (reads `_SCOPED_OCR_ENGINE` and module singleton `_OCR_ENGINE`).
    Outputs: Active `SchematicOCREngine` (or test double); lazily initializes `_OCR_ENGINE` if unset.
    """
    scoped = _SCOPED_OCR_ENGINE.get()
    if scoped is not None:
        return scoped
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = _schematic_ocr_engine.get_schematic_ocr_engine()
    return _OCR_ENGINE


def _get_ocr_worker_engines(n_workers: int) -> List[Any]:
    """Provision up to 3 thread-safe `SchematicOCREngine` worker instances.

    Stage: Stage 2 (Offline OCR & Text Removal — Parallel Tile Worker Pool).
    Inputs: `n_workers` (`int` requested concurrency, clamped to `[1, 3]`).
    Outputs: `List[Any]` of worker engines (or `[base]` when single-worker or mocked in tests).
    """
    n_req = max(1, min(int(n_workers), 3))
    base = _get_ocr_engine()
    if n_req == 1:
        return [base]

    # Respect monkeypatched/mocked _OCR_ENGINE in unit tests
    if not isinstance(base, _schematic_ocr_engine.SchematicOCREngine):
        return [base]

    with _OCR_POOL_LOCK:
        return _schematic_ocr_engine.get_schematic_ocr_worker_engines(n_req)
