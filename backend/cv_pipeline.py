"""Backward-compatible facade for the unified recognition pipeline (`backend.recognition`).

Delegates end-to-end schematic extraction (`extract_schematic_from_gif`) to
`backend.recognition.pipeline.recognize_dict` and re-exports Stage-1 scan helpers and
read-only diagnostic preview renderers at their legacy names for existing routes, tools,
and tests.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .common.scale import use_scale
from .models import CVOptions, SchematicModel
from .recognition.core import DEFAULT_LARGE_SHEET_MIN_PX
from .recognition.pipeline import recognize_dict
from .recognition.report import (
    build_diagnostic_previews as _build_diagnostic_previews,
    encode_png_b64 as _encode_png_b64,
)
from .recognition.stages.s1_scan import (
    _preprocess_vintage_image,
    _remove_halftone_stipple_bands,
    _sniff_image_format,
    compute_symbol_normalization as _compute_symbol_normalization,
    decode_gif_bytes,
    detect_page_orientation_90,
    probe_symbol_span_from_image as _probe_symbol_span_from_image,
    rotate_image_ccw,
)

try:
    from .vision_model.detector import get_detector as _get_vision_detector
except Exception:  # pragma: no cover - optional vision model package
    _get_vision_detector = None  # type: ignore[assignment]

# Images larger than this (max side, px) use the tiled large-sheet pipeline.
LARGE_SHEET_MIN_PX = DEFAULT_LARGE_SHEET_MIN_PX


def _probe_symbol_span(bgr: np.ndarray) -> Optional[float]:
    """Median 2-pin symbol span (px) from ONE untiled detector pass."""
    if _get_vision_detector is None:
        return None
    return _probe_symbol_span_from_image(bgr, get_detector_fn=_get_vision_detector)


def _symbol_normalization(bgr: np.ndarray, opts: CVOptions) -> Optional[Dict[str, Any]]:
    """Symbol-size-driven working-resolution factor (None when disabled)."""
    return _compute_symbol_normalization(bgr, opts, get_detector_fn=_get_vision_detector)


def extract_schematic_from_gif(
    image_bytes: bytes,
    filename: str = "vintage_circuit.gif",
    options: Optional[CVOptions] = None,
) -> Dict[str, Any]:
    """
    Main legacy entrypoint: convert raw GIF (or PNG/JPG) bytes into a structured
    `SchematicModel` dict via `backend.recognition.recognize_dict`.

    Opens a fresh per-image `ScaleContext` scope (filled as stroke, symbol, and text
    sizes get measured).
    """
    with use_scale():
        return recognize_dict(image_bytes, filename=filename, options=options)


__all__ = [
    "CVOptions",
    "LARGE_SHEET_MIN_PX",
    "SchematicModel",
    "_build_diagnostic_previews",
    "_encode_png_b64",
    "_get_vision_detector",
    "_preprocess_vintage_image",
    "_probe_symbol_span",
    "_remove_halftone_stipple_bands",
    "_sniff_image_format",
    "_symbol_normalization",
    "decode_gif_bytes",
    "detect_page_orientation_90",
    "extract_schematic_from_gif",
    "rotate_image_ccw",
    "use_scale",
]
