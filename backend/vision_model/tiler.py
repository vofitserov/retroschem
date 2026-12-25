"""Public coordinator & re-export facade for large-schematic tiled detection.

Stage: Stage 0/3 (Adaptive Tiling — Large-Sheet Detection Coordinator).
Composes ``tile_planner`` (auto-scale probing & ink-gated Keep-Core plans),
``tile_stitcher`` (Keep-Core stitching, box/keypoint fusion, non-circuit blocks),
and ``tile_geometry`` (window geometry & collinear IC merging).
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np

from backend.vision_model.schema import VisionResult
from backend.vision_model.tile_geometry import (
    DetectorLike,
    LargeSheetTilePlan,
    TileWindow,
    compute_tile_windows,
    infer_rotation_from_keypoints,
    merge_adjacent_rects as _merge_adjacent_rects,
    merge_collinear_ic_detections,
)
from backend.vision_model.tile_planner import (
    _AUX_SUPPRESS_CONF,
    _SCALE_PROBE_CLASSES,
    _estimate_symbol_span_fallback,
    build_medium_tile_plan,
    estimate_symbol_scale_and_plan_tiles,
)
from backend.vision_model.tile_stitcher import (
    _SYMMETRIC_TWO_PIN_CLASSES,
    _TileDetectionCandidate,
    _align_keypoints_to_anchor,
    _empty_tiled_result,
    _fuse_detection_cluster,
    _run_detector_on_tiles,
    _stitch_tile_results,
    detect_non_circuit_blocks,
)


def detect_large_schematic_tiled(
    image: np.ndarray,
    detector: DetectorLike,
    plan: Optional[LargeSheetTilePlan] = None,
    *,
    batch_size: int = 4,
    conf_threshold: Optional[float] = None,
    junction_conf_threshold: Optional[float] = None,
    crossing_conf_threshold: Optional[float] = None,
    cap_plus_conf_threshold: Optional[float] = None,
    ic_pin_conf_threshold: Optional[float] = None,
    switch_pin_conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    jc_iou_threshold: Optional[float] = None,
    jc_dedup_radius: float = 14.0,
    cap_plus_dedup_radius: Optional[float] = None,
    coarse_only: bool = False,
) -> Tuple[VisionResult, LargeSheetTilePlan]:
    """Run auto-scaled, ink-gated tiled ONNX detection and stitch results with Keep-Core fusion.

    Stage: Stage 0/3 (Adaptive Tiling — Large-Sheet Detection Coordinator).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``orig_px``/``work_px``, ``detector``
        (``DetectorLike``), optional precomputed ``plan`` (``LargeSheetTilePlan``),
        ``batch_size``, optional per-class confidence/IoU thresholds, dedup radii in px
        (``jc_dedup_radius``, ``cap_plus_dedup_radius``), and ``coarse_only`` flag.
    Outputs: ``(stitched_res, plan)`` tuple containing the global ``VisionResult`` in
        input image coordinates and the ``LargeSheetTilePlan`` used.
    """
    t0 = time.perf_counter()
    if plan is None:
        plan = estimate_symbol_scale_and_plan_tiles(image, detector)

    img_h, img_w = image.shape[:2] if (image is not None and image.size > 0) else (0, 0)
    model_name = detector.weights_path.name if hasattr(detector, "weights_path") else ""
    if img_h == 0 or img_w == 0 or not plan.active_windows:
        return _empty_tiled_result(model_name, (time.perf_counter() - t0) * 1000.0, img_w, img_h), plan

    active_windows = plan.active_windows
    aux_default = _AUX_SUPPRESS_CONF if coarse_only else None
    tile_results = _run_detector_on_tiles(
        image,
        detector,
        active_windows,
        batch_size=batch_size,
        conf_threshold=conf_threshold,
        junction_conf_threshold=aux_default if junction_conf_threshold is None else junction_conf_threshold,
        crossing_conf_threshold=aux_default if crossing_conf_threshold is None else crossing_conf_threshold,
        cap_plus_conf_threshold=aux_default if cap_plus_conf_threshold is None else cap_plus_conf_threshold,
        ic_pin_conf_threshold=aux_default if ic_pin_conf_threshold is None else ic_pin_conf_threshold,
        switch_pin_conf_threshold=aux_default if switch_pin_conf_threshold is None else switch_pin_conf_threshold,
        iou_threshold=iou_threshold,
        jc_iou_threshold=jc_iou_threshold,
    )
    if tile_results is None:
        return _empty_tiled_result(model_name, (time.perf_counter() - t0) * 1000.0, img_w, img_h), plan

    stitched_res = _stitch_tile_results(
        active_windows,
        tile_results,
        detector,
        img_w,
        img_h,
        model_name,
        (time.perf_counter() - t0) * 1000.0,
        jc_dedup_radius=jc_dedup_radius,
        cap_plus_dedup_radius=cap_plus_dedup_radius,
        coarse_only=coarse_only,
        merge_ics_fn=merge_collinear_ic_detections,
    )
    return stitched_res, plan


def detect_coarse_sheet_layout(
    image: np.ndarray,
    detector: DetectorLike,
    plan: Optional[LargeSheetTilePlan] = None,
    *,
    batch_size: int = 8,
    conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
) -> Tuple[VisionResult, List[Tuple[int, int, int, int]], LargeSheetTilePlan]:
    """Run a fast coarse tiled scan to locate components and non-circuit legend/title blocks.

    Stage: Stage 0/2 (Adaptive Tiling — Coarse Sheet Layout Pre-Scan).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``orig_px``/``work_px``, ``detector``
        (``DetectorLike``), optional ``plan`` (``LargeSheetTilePlan``), ``batch_size``,
        and optional ``conf_threshold`` / ``iou_threshold``.
    Outputs: ``(coarse_vr, non_circuit_blocks, used_plan)`` where ``coarse_vr`` has
        auxiliary classes suppressed and ``non_circuit_blocks`` lists ``(x0, y0, x1, y1)``
        rectangles in input image coordinates.
    """
    coarse_vr, used_plan = detect_large_schematic_tiled(
        image,
        detector,
        plan=plan,
        batch_size=batch_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        coarse_only=True,
    )
    non_circuit_blocks = detect_non_circuit_blocks(used_plan, coarse_vr)
    return coarse_vr, non_circuit_blocks, used_plan


__all__ = [
    "LargeSheetTilePlan",
    "TileWindow",
    "_SCALE_PROBE_CLASSES",
    "_SYMMETRIC_TWO_PIN_CLASSES",
    "_TileDetectionCandidate",
    "_align_keypoints_to_anchor",
    "_estimate_symbol_span_fallback",
    "_fuse_detection_cluster",
    "_merge_adjacent_rects",
    "build_medium_tile_plan",
    "compute_tile_windows",
    "detect_coarse_sheet_layout",
    "detect_large_schematic_tiled",
    "detect_non_circuit_blocks",
    "estimate_symbol_scale_and_plan_tiles",
    "infer_rotation_from_keypoints",
    "merge_collinear_ic_detections",
]
