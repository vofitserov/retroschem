"""Backward-compatible facade for full-sheet tiled perception + global wire tracing.

All tiling, stitching, global wire tracing, CAD routing, sheet OCR association, and
reporting now live in `backend.recognition.{tiling, pipeline, stages, report}`.
Zero imports from `backend.cv_pipeline` (circular dependency eliminated).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np

from backend.common.geometry import auto_grid_scale, encode_png_b64 as _encode_png_b64
from backend.models import CVOptions
from backend.recognition.core import (
    DEFAULT_GRID_OFFSET,
    DEFAULT_GRID_STEP,
    DEFAULT_TILE_MAX_PX,
    DEFAULT_TILE_MIN_PX,
    DEFAULT_TILE_OVERLAP,
)
from backend.recognition.pipeline import recognize_sheet_bgr
from backend.recognition.report import (
    build_compact_vector_svg as _build_compact_vector_svg,
    build_detected_modules as _build_detected_modules,
    build_sheet_previews as _build_sheet_previews,
    build_tiled_layers_meta as _build_layers_meta,
)
from backend.recognition.stages.s5_wires import (
    build_rail_and_port_flags as _build_global_net_flags,
    prune_disconnected_ext_ports as _filter_disconnected_ext_ports,
)
from backend.recognition.stages.s6_layout import sync_ic_pin_nets as _sync_ic_pin_nets
from backend.recognition.stages.s7_values import associate_sheet_ocr as _associate_sheet_ocr
from backend.recognition.tiling import (
    _crop_core_mask,
    _dedupe_cross_seam_elements,
    _dedupe_cross_seam_grounds,
    _dedupe_external_ports,
    _dedupe_sheet_tokens,
    _dedupe_xyc_points,
    _detect_sheet_non_circuit_blocks,
    _in_half_open,
    _merge_disjoint_rects,
    _partition,
    _plan_dedicated_ic_cores,
    _pt_in_rect,
    _scale_tokens_to_work,
    _sheet_resize,
    _shift_element_to_global_work,
    _shift_port_dict,
)

GRID = DEFAULT_GRID_STEP
OFFSET = float(DEFAULT_GRID_OFFSET)
TILE_MIN_PX = int(os.environ.get("RETROSCHEM_TILED_MIN", str(DEFAULT_TILE_MIN_PX)))
TILE_MAX_PX = int(os.environ.get("RETROSCHEM_TILED_MAX", str(DEFAULT_TILE_MAX_PX)))
OVERLAP = float(DEFAULT_TILE_OVERLAP)
SHEET_OCR_MODE = os.environ.get("RETROSCHEM_TILED_OCR", "full").strip().lower()


def _snap(v: float) -> int:
    return int(round(v / GRID) * GRID)


def _auto_grid_scale(comp_layer: Any, w: int) -> float:
    """Same formula as `s6_layout.extract_line_layer`."""
    return auto_grid_scale(comp_layer.elements, w)


def extract_tiled_layered(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Legacy full-sheet tiled entrypoint delegating cleanly to `backend.recognition.pipeline`."""
    return recognize_sheet_bgr(
        bgr=bgr,
        img_meta=img_meta,
        filename=filename,
        options=opts,
        force_tiled=True,
        max_workers=max_workers,
    ).to_legacy_dict()


__all__ = [
    "GRID",
    "OFFSET",
    "OVERLAP",
    "SHEET_OCR_MODE",
    "TILE_MAX_PX",
    "TILE_MIN_PX",
    "_associate_sheet_ocr",
    "_auto_grid_scale",
    "_build_compact_vector_svg",
    "_build_detected_modules",
    "_build_global_net_flags",
    "_build_layers_meta",
    "_build_sheet_previews",
    "_crop_core_mask",
    "_dedupe_cross_seam_elements",
    "_dedupe_cross_seam_grounds",
    "_dedupe_external_ports",
    "_dedupe_sheet_tokens",
    "_dedupe_xyc_points",
    "_detect_sheet_non_circuit_blocks",
    "_encode_png_b64",
    "_filter_disconnected_ext_ports",
    "_in_half_open",
    "_merge_disjoint_rects",
    "_partition",
    "_plan_dedicated_ic_cores",
    "_pt_in_rect",
    "_scale_tokens_to_work",
    "_sheet_resize",
    "_shift_element_to_global_work",
    "_shift_port_dict",
    "_snap",
    "_sync_ic_pin_nets",
    "extract_tiled_layered",
]
