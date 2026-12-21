"""Main entry point of the native-resolution large-schematic pipeline (see large_sheet_pipeline)."""

from __future__ import annotations

import time
from typing import Any, Dict

import cv2
import numpy as np

from ...common.scale import ensure_scale, median_text_height, sheet_stroke_width, update_scale
from ...models import CVOptions
from ...vision_model.polarity_tta import refine_bjt_polarity
from ..transistor_arrow import annotate_transistor_pixels
from .annotate_stage import annotate_with_ocr
from .context import LargeSheetContext, renumber_elements
from .detect_stage import (
    detect_missed_bridge_diodes,
    run_tiled_vision,
    verify_diode_polarity,
)
from .ic_stage import extract_ic_pins, refine_ic_frames
from .modules import cluster_detected_modules
from .previews import _build_compact_vector_svg, _build_large_sheet_previews
from .project_stage import project_to_schematic
from .report import build_layers_meta, build_result, build_tiling_stats, build_vector_summary
from .trace_stage import trace_and_stitch


def _new_context(bgr: np.ndarray, opts: CVOptions, max_workers: int) -> LargeSheetContext:
    """Working grayscale/BGR images, inverting dark blueprints."""
    orig_h, orig_w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray[::4, ::4])) < 115.0:
        gray = 255 - gray
        bgr_work = cv2.bitwise_not(bgr)
    else:
        bgr_work = bgr
    return LargeSheetContext(
        bgr_work=bgr_work,
        gray=gray,
        orig_w=orig_w,
        orig_h=orig_h,
        opts=opts,
        max_workers=max_workers,
    )


def extract_large_schematic(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    detector: Any,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """
    Full native-resolution large-schematic extraction pipeline (`max(h, w) > 2200`):
      - Step A: Auto-scaled overlapping tiled YOLOv11n-pose detection + non-circuit exclusion
      - Step B: Detect-first local OCR + spatially partitioned O(N) annotation
      - Step C: Parallel tile-local crossing-aware wire tracing + boundary-portal O(N) global net stitching
      - Step D: Spatially-indexed LTspice grid projection + module clustering + crisp <=2400px previews

    All tiles share ONE sheet-level `ScaleContext` (tiler symbol estimate + sampled stroke).
    """
    with ensure_scale():
        return _extract_large_schematic(bgr, img_meta, filename, opts, detector=detector, max_workers=max_workers)


def _extract_large_schematic(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    detector: Any,
    max_workers: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ctx = _new_context(bgr, opts, max_workers)

    # Step A: tiled vision + local-ROI refinements before OCR
    run_tiled_vision(ctx, detector)
    update_scale(
        symbol_px=getattr(ctx.tile_plan, "estimated_symbol_px", None) or None,
        stroke_w=sheet_stroke_width(ctx.gray),
    )
    detect_missed_bridge_diodes(ctx)
    verify_diode_polarity(ctx)
    annotate_transistor_pixels(ctx.elements, ctx.gray)
    refine_bjt_polarity(ctx.bgr_work, ctx.elements, detector)

    # Step B: OCR annotation, then IC frame cleanup and pin extraction
    annotate_with_ocr(ctx)
    update_scale(text_h=median_text_height(ctx.ocr_tokens))
    renumber_elements(ctx)
    refine_ic_frames(ctx)
    renumber_elements(ctx)
    extract_ic_pins(ctx)

    # Step C: tile-local tracing + global net stitching
    tracing = trace_and_stitch(ctx)

    # Step D: schematic projection, modules, previews and reporting
    proj = project_to_schematic(ctx, tracing, filename)
    detected_modules = cluster_detected_modules(
        ctx.elements,
        ctx.orig_w,
        ctx.orig_h,
        estimated_symbol_px=float(ctx.tile_plan.estimated_symbol_px or 85.0),
    )
    previews = _build_large_sheet_previews(
        bgr=ctx.bgr_work,
        gray=ctx.gray,
        elements=ctx.elements,
        ocr_tokens=ctx.ocr_tokens,
        trace=proj.trace,
        modules=detected_modules,
        non_circuit_blocks=ctx.non_circuit_blocks,
        max_side=2400,
        plus_marks=ctx.plus_marks,
        external_ports=tracing.external_ports,
        dotted_tracks=tracing.dotted_tracks,
    )
    vector_svg = _build_compact_vector_svg(ctx.orig_w, ctx.orig_h, proj.trace, ctx.elements)
    vector_summary = build_vector_summary(ctx, proj.trace)
    tiling_stats = build_tiling_stats(ctx, tracing, proj, (time.perf_counter() - t0) * 1000.0)
    layers_meta = build_layers_meta(ctx, tracing, proj)

    return build_result(
        ctx,
        img_meta,
        tracing,
        proj,
        tiling_stats=tiling_stats,
        detected_modules=detected_modules,
        layers_meta=layers_meta,
        previews=previews,
        vector_summary=vector_summary,
        vector_svg=vector_svg,
    )
