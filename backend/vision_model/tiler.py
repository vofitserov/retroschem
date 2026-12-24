"""
Auto-Scale Calibration + Ink-Gated Overlapping Tiling + Keep-Core Stitching +
Batched ONNX Inference for huge full-chassis schematics (e.g. 9527x6806 scans).

Dependencies: Python stdlib + numpy + cv2 + backend.vision_model.{schema, tile_geometry, scale_norm}.
Never imports `detector.py` (uses `DetectorLike` protocol from `tile_geometry.py`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import inspect
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model.scale_norm import _PROBE_CLASSES as _SCALE_PROBE_CLASSES
from backend.vision_model.schema import (
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from backend.vision_model.tile_geometry import (
    DetectorLike,
    LargeSheetTilePlan,
    TileWindow,
    compute_tile_windows,
    infer_rotation_from_keypoints,
    is_unclipped_in_tile as _is_unclipped_in_tile,
    merge_adjacent_rects as _merge_adjacent_rects,
    merge_collinear_ic_detections,
    tile_centeredness as _tile_centeredness,
)
from ..common.geometry import iou_xyxy

# 2-pin symmetric classes whose keypoints (p0, p1) may flip order between adjacent tiles.
# NOTE: `ind` is intentionally EXCLUDED because directed `p0 -> p1` encodes 4-way loop-bulge
# orientation (R0/R90/R180/R270) via the right-hand rule and also carries tap1/tap2 keypoints.
_SYMMETRIC_TWO_PIN_CLASSES = frozenset({"res", "cap"})

# Default candidate crop scales (in native pixels) for symbol-scale probing
_DEFAULT_PROBE_SCALES: Tuple[int, int] = (800, 1100)

# Threshold > 1.0 suppresses auxiliary class postprocessing inside VisionDetector.
_AUX_SUPPRESS_CONF: float = 1.1


# ---------------------------------------------------------------------------
# Fast low-res ink / edge / corner activity analysis
# ---------------------------------------------------------------------------


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Convert BGR / BGRA / Grayscale ndarray to 2D uint8 grayscale."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)


def _build_lowres_activity_maps(
    image: np.ndarray,
    max_dim: int = 1000,
) -> Tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Build downsampled (~1000px max dim) integral images for ink, Canny edge,
    and Harris corner density after suppressing outer page-border frame lines."""
    img_h, img_w = image.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(1, img_h, img_w)))
    sw, sh = max(1, int(round(img_w * scale))), max(1, int(round(img_h * scale)))

    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    gray_s = _to_gray_uint8(small)

    # Background-adaptive polarity (handles light paper, yellowed scans, and dark-mode blueprints)
    bg = float(np.percentile(gray_s, 80)) if gray_s.size else 255.0
    if bg < 128.0:
        gray_s = 255 - gray_s
        bg = 255.0 - bg
    ink_thr = max(140.0, min(240.0, bg - 20.0))
    ink_raw = (gray_s < ink_thr).astype(np.uint8)

    # Suppress continuous outer page-border frame lines & grid-index margins (e.g. A-H / 1-8)
    clean_gray = gray_s.copy()
    if sw >= 64 and sh >= 64:
        h_lines = cv2.morphologyEx(ink_raw, cv2.MORPH_OPEN, np.ones((1, max(15, int(round(sw * 0.45)))), np.uint8))
        v_lines = cv2.morphologyEx(ink_raw, cv2.MORPH_OPEN, np.ones((max(15, int(round(sh * 0.45))), 1), np.uint8))
        bx, by = max(4, int(round(sw * 0.10))), max(4, int(round(sh * 0.10)))

        v_mean, h_mean = v_lines.mean(axis=0), h_lines.mean(axis=1)
        left_hits = np.flatnonzero(v_mean[:bx] > 0.35)
        right_hits = np.flatnonzero(v_mean[sw - bx :] > 0.35)
        top_hits = np.flatnonzero(h_mean[:by] > 0.35)
        bot_hits = np.flatnonzero(h_mean[sh - by :] > 0.35)

        frame_l = int(left_hits[-1]) + 3 if left_hits.size else 0
        frame_r = (sw - bx + int(right_hits[0]) - 2) if right_hits.size else sw
        frame_t = int(top_hits[-1]) + 3 if top_hits.size else 0
        frame_b = (sh - by + int(bot_hits[0]) - 2) if bot_hits.size else sh

        if (int(frame_l > 0) + int(frame_r < sw) + int(frame_t > 0) + int(frame_b < sh)) >= 3 and frame_l < frame_r and frame_t < frame_b:
            bg_fill = int(round(bg))
            clean_gray[:frame_t, :] = bg_fill
            clean_gray[frame_b:, :] = bg_fill
            clean_gray[:, :frame_l] = bg_fill
            clean_gray[:, frame_r:] = bg_fill

    clean_ink = (clean_gray < ink_thr).astype(np.uint8)
    clean_edge = (cv2.Canny(clean_gray, 35, 110) > 0).astype(np.uint8)
    if sw >= 5 and sh >= 5:
        harris = cv2.cornerHarris(clean_gray.astype(np.float32), 2, 3, 0.04)
        h_max = float(harris.max()) if harris.size else 0.0
        clean_corner = (harris > 0.001 * h_max).astype(np.uint8) if h_max > 0.0 else np.zeros_like(clean_ink)
    else:
        clean_corner = np.zeros_like(clean_ink)

    return scale, sw, sh, cv2.integral(clean_ink), cv2.integral(clean_edge), cv2.integral(clean_corner)


def _rect_mean_from_integral(integral: np.ndarray, sx0: int, sy0: int, sx1: int, sy1: int) -> float:
    """Compute mean value inside [sx0, sx1) x [sy0, sy1) in O(1) from a cv2.integral image."""
    h_map, w_map = integral.shape[0] - 1, integral.shape[1] - 1
    x0 = max(0, min(w_map - 1, sx0))
    y0 = max(0, min(h_map - 1, sy0))
    x1 = max(x0 + 1, min(w_map, sx1))
    y1 = max(y0 + 1, min(h_map, sy1))
    area = float((x1 - x0) * (y1 - y0))
    if area <= 0.0:
        return 0.0
    return float(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]) / area


def _find_top_activity_centers(
    img_w: int,
    img_h: int,
    scale: float,
    sw: int,
    sh: int,
    ink_ii: np.ndarray,
    edge_ii: np.ndarray,
    corner_ii: np.ndarray,
    *,
    n_patches: int = 4,
    patch_hint_px: int = 960,
) -> List[Tuple[int, int]]:
    """Locate 3-4 spatially separated highest-activity patch centers (in native pixels)."""
    cell_s = max(16, min(sw, sh, max(24, int(round(patch_hint_px * scale)))))
    step_s = max(8, cell_s // 2)

    ys_s = list(range(0, max(1, sh - cell_s + 1), step_s))
    xs_s = list(range(0, max(1, sw - cell_s + 1), step_s))
    if ys_s[-1] + cell_s < sh:
        ys_s.append(max(0, sh - cell_s))
    if xs_s[-1] + cell_s < sw:
        xs_s.append(max(0, sw - cell_s))

    candidates: List[Tuple[float, int, int]] = []
    for sy0 in ys_s:
        sy1 = min(sh, sy0 + cell_s)
        for sx0 in xs_s:
            sx1 = min(sw, sx0 + cell_s)
            ink_d = _rect_mean_from_integral(ink_ii, sx0, sy0, sx1, sy1)
            if ink_d < 0.004 or ink_d > 0.65:
                continue
            edge_d = _rect_mean_from_integral(edge_ii, sx0, sy0, sx1, sy1)
            crn_d = _rect_mean_from_integral(corner_ii, sx0, sy0, sx1, sy1)
            score = 0.55 * crn_d + 0.35 * edge_d + 0.10 * min(ink_d, 0.40)
            candidates.append((score, int(round((sx0 + sx1) * 0.5 / scale)), int(round((sy0 + sy1) * 0.5 / scale))))

    if not candidates:
        return [(img_w // 2, img_h // 2)]

    candidates.sort(key=lambda item: item[0], reverse=True)
    min_sep = max(500.0, 0.16 * float(min(img_w, img_h)))
    min_sep2 = min_sep * min_sep
    picked: List[Tuple[int, int]] = []

    def _add_separated(pool: Sequence[Tuple[float, int, int]], sep2: float) -> None:
        for _, cx, cy in pool:
            if len(picked) >= n_patches:
                break
            if all((cx - px) ** 2 + (cy - py) ** 2 >= sep2 for px, py in picked):
                picked.append((cx, cy))

    # Quadrant-balanced selection so no single dense subcircuit biases sheet-wide symbol scale.
    if n_patches >= 4 and len(candidates) >= 4:
        med_x = float(np.median([c[1] for c in candidates]))
        med_y = float(np.median([c[2] for c in candidates]))
        quad_first: Dict[int, Tuple[float, int, int]] = {}
        for cand in candidates:
            q = (1 if cand[1] >= med_x else 0) + (2 if cand[2] >= med_y else 0)
            if q not in quad_first:
                quad_first[q] = cand
                if len(quad_first) == 4:
                    break
        _add_separated(sorted(quad_first.values(), key=lambda item: item[0], reverse=True), min_sep2)

    _add_separated(candidates, min_sep2)
    if len(picked) < min(2, n_patches):
        _add_separated(candidates, (0.5 * min_sep) ** 2)
    return picked


# ---------------------------------------------------------------------------
# Batched detector helper (safe kwargs + OpenCV thread contention guard)
# ---------------------------------------------------------------------------


def _filter_supported_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Return subset of ``kwargs`` accepted by ``fn`` (all if ``**kwargs`` is present)."""
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return kwargs
    allowed = {
        p.name
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {k: v for k, v in kwargs.items() if k in allowed}


def _call_detector_crops(
    detector: DetectorLike,
    crops: Sequence[np.ndarray],
    *,
    batch_size: int = 4,
    **kwargs: Any,
) -> Optional[List[Optional[VisionResult]]]:
    """Run ``detector.detect_batch`` (or per-crop ``detect``) with OpenCV thread guard."""
    if not crops:
        return []
    if hasattr(detector, "detect_batch"):
        batch_fn = detector.detect_batch
        call_kw = _filter_supported_kwargs(batch_fn, kwargs)
        if batch_size > 1 and len(crops) > 1:
            prev_cv_threads = cv2.getNumThreads()
            try:
                cv2.setNumThreads(1)
                return batch_fn(crops, batch_size=batch_size, **call_kw)
            finally:
                cv2.setNumThreads(prev_cv_threads)
        return batch_fn(crops, batch_size=batch_size, **call_kw)

    call_kw = _filter_supported_kwargs(detector.detect, kwargs)
    return [detector.detect(crop, force_tiling=False, **call_kw) for crop in crops]


# ---------------------------------------------------------------------------
# Symbol-scale estimation (detector probe + stroke/CC fallback)
# ---------------------------------------------------------------------------


def _crop_centered(image: np.ndarray, cx: int, cy: int, crop_size: int) -> np.ndarray:
    """Extract a native-resolution square crop centered near (cx, cy), clamped to bounds."""
    h, w = image.shape[:2]
    cw, ch = min(w, crop_size), min(h, crop_size)
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return image[y0 : y0 + ch, x0 : x0 + cw]


def _summarize_probe_spans(
    strict_by_scale: Dict[int, List[float]],
    strict_by_patch: Dict[int, List[float]],
    strict_res_by_patch: Dict[int, List[float]],
    strict_compact_by_patch: Dict[int, List[float]],
    relaxed_spans: Sequence[float],
    any_comp_spans: Sequence[float],
) -> Optional[float]:
    """Aggregate probe-crop symbol spans into a scale-robust median native symbol span (px)."""
    non_empty_scales = [(ps, vals) for ps, vals in strict_by_scale.items() if vals]
    if non_empty_scales:
        if len(non_empty_scales) == 2:
            (_, s_a), (_, s_b) = non_empty_scales
            if len(s_a) >= max(6, 3 * len(s_b)):
                return float(np.median(s_a))
            if len(s_b) >= max(6, 3 * len(s_a)):
                return float(np.median(s_b))
        # Equal-weight, class-balanced median across spatial patches so dense power stages
        # don't outweigh RF stages and bimodal res/cap ratios don't cause 18px scale cliffs.
        patch_medians: List[float] = []
        for p_idx, vals in strict_by_patch.items():
            if not vals:
                continue
            r_vals, c_vals = strict_res_by_patch.get(p_idx), strict_compact_by_patch.get(p_idx)
            if r_vals and c_vals:
                r_med, c_med = float(np.median(r_vals)), float(np.median(c_vals))
                if max(r_med, c_med) >= 1.35 * max(1.0, min(r_med, c_med)):
                    patch_medians.append(0.45 * r_med + 0.55 * c_med)
                else:
                    patch_medians.append(float(np.median(vals)))
            else:
                patch_medians.append(float(np.median(vals)))
        if patch_medians:
            return float(np.median(patch_medians))
        return float(np.median([v for _, vals in non_empty_scales for v in vals]))

    if relaxed_spans:
        return float(np.median(relaxed_spans))
    return float(np.median(any_comp_spans)) if any_comp_spans else None


def _estimate_symbol_span_with_detector(
    image: np.ndarray,
    detector: DetectorLike,
    centers: Sequence[Tuple[int, int]],
    probe_scales: Tuple[int, int] = _DEFAULT_PROBE_SCALES,
) -> Optional[float]:
    """Probe top-activity patches at 2 candidate crop scales using the ONNX detector
    and return the median native span (px) of detected res/cap/polcap/diode symbols."""
    if not centers or (hasattr(detector, "is_available") and not detector.is_available):
        return None

    max_side = max(image.shape[:2])
    unique_scales = list(dict.fromkeys(eff for ps in probe_scales if (eff := min(ps, max_side)) >= 64))
    if not unique_scales:
        return None

    probe_crops = [_crop_centered(image, cx, cy, ps) for cx, cy in centers for ps in unique_scales]
    probe_meta = [(p_idx, ps) for p_idx in range(len(centers)) for ps in unique_scales]

    results = _call_detector_crops(
        detector,
        probe_crops,
        batch_size=min(8, len(probe_crops)),
        junction_conf_threshold=_AUX_SUPPRESS_CONF,
        crossing_conf_threshold=_AUX_SUPPRESS_CONF,
        cap_plus_conf_threshold=_AUX_SUPPRESS_CONF,
        ic_pin_conf_threshold=_AUX_SUPPRESS_CONF,
    )
    if not results:
        return None

    strict_by_scale: Dict[int, List[float]] = {ps: [] for ps in unique_scales}
    strict_by_patch: Dict[int, List[float]] = defaultdict(list)
    strict_res_by_patch: Dict[int, List[float]] = defaultdict(list)
    strict_compact_by_patch: Dict[int, List[float]] = defaultdict(list)
    relaxed_spans: List[float] = []
    any_comp_spans: List[float] = []

    for (p_idx, ps), res in zip(probe_meta, results):
        if res is None:
            continue
        for det in res.detections:
            span = float(max(det.bbox[2], det.bbox[3]))
            if span < 8.0:
                continue
            if det.comp_type in _SCALE_PROBE_CLASSES:
                if det.confidence >= 0.30:
                    strict_by_scale[ps].append(span)
                    strict_by_patch[p_idx].append(span)
                    (strict_res_by_patch if det.comp_type == "res" else strict_compact_by_patch)[p_idx].append(span)
                elif det.confidence >= 0.25:
                    relaxed_spans.append(span)
            elif det.comp_type not in ("ic", "opamp"):
                any_comp_spans.append(span)

    return _summarize_probe_spans(
        strict_by_scale, strict_by_patch, strict_res_by_patch, strict_compact_by_patch, relaxed_spans, any_comp_spans
    )


def _estimate_symbol_span_fallback(image: np.ndarray, centers: Sequence[Tuple[int, int]]) -> float:
    """Deterministic stroke-width + non-wire connected-component span heuristic used
    when no ONNX detector is provided or no probe detections are found."""
    if not centers:
        return 52.0

    stroke_ests: List[float] = []
    cc_spans: List[float] = []
    for cx, cy in centers[:3]:
        gray = _to_gray_uint8(_crop_centered(image, cx, cy, 800))
        if gray.size == 0:
            continue
        bg = float(np.percentile(gray, 80))
        if bg < 128.0:
            gray = 255 - gray
            bg = 255.0 - bg
        bw = (gray < max(80.0, bg - max(45.0, 0.22 * bg))).astype(np.uint8) * 255
        if float(bw.mean()) < 0.5:
            continue

        dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
        dil = cv2.dilate(dist, np.ones((3, 3), np.uint8))
        ridge = (bw > 0) & (dist >= dil - 1e-4) & (dist > 0.0)
        if np.any(ridge):
            sw = float(2.0 * np.mean(dist[ridge]))
            stroke_ests.append(sw)
        else:
            sw = 2.5

        wlen = max(18, int(round(12.0 * sw)))
        h_wire = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, wlen), np.uint8))
        v_wire = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((wlen, 1), np.uint8))
        non_wire = cv2.subtract(bw, cv2.bitwise_or(h_wire, v_wire))

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(non_wire, connectivity=8)
        for idx in range(1, n_cc):
            cw, ch = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
            sp, mn = max(cw, ch), min(cw, ch)
            if 12 <= sp <= 160 and mn >= 5 and int(stats[idx, cv2.CC_STAT_AREA]) >= 25:
                cc_spans.append(float(sp))

    est_sw = (float(np.median(stroke_ests)) if stroke_ests else 3.0) * 14.0
    est = 1.2 * (0.55 * float(np.percentile(cc_spans, 75)) + 0.45 * est_sw) if len(cc_spans) >= 5 else 1.2 * est_sw
    return float(np.clip(est, 24.0, 120.0))


# ---------------------------------------------------------------------------
# Public API 1: Auto-scale estimation & ink-gated overlapping tile planning
# ---------------------------------------------------------------------------


def _snap_tile_size(est_span: float, min_t: int, max_t: int) -> int:
    """Snap calibrated tile size to a multiple of 16 (YOLO P4 stride) clamped to [min_t, max_t]."""
    return int(min(max_t, max(min_t, int(round((18.0 * est_span) / 16.0)) * 16)))


def _apply_ink_gating(
    windows: Sequence[TileWindow],
    scale: float,
    ink_ii: np.ndarray,
    edge_ii: np.ndarray,
    rows: int,
    cols: int,
    skip_empty: bool,
) -> Tuple[int, int]:
    """Measure Keep-Core ink/edge density per tile in O(1) and mark blank tiles inactive."""
    core_inks: List[float] = []
    core_edges: List[float] = []
    for win in windows:
        sy0 = int(round(win.core_y0 * scale))
        sy1 = max(sy0 + 1, int(round(win.core_y1 * scale)))
        sx0 = int(round(win.core_x0 * scale))
        sx1 = max(sx0 + 1, int(round(win.core_x1 * scale)))
        core_inks.append(_rect_mean_from_integral(ink_ii, sx0, sy0, sx1, sy1))
        core_edges.append(_rect_mean_from_integral(edge_ii, sx0, sy0, sx1, sy1))

    ink_gate = max(0.003, min(0.032, 0.10 * (float(np.percentile(core_inks, 90)) if core_inks else 0.0)))
    edge_gate = max(0.004, min(0.035, 0.11 * (float(np.percentile(core_edges, 90)) if core_edges else 0.0)))

    active_count = skipped_count = 0
    for win, ink_d, edge_d in zip(windows, core_inks, core_edges):
        if not skip_empty:
            is_active = True
        elif rows == 1 and cols == 1:
            is_active = bool(ink_d >= 0.001 and edge_d >= 0.001)
        else:
            is_active = bool(ink_d >= ink_gate and edge_d >= edge_gate)
        if is_active:
            active_count += 1
        else:
            skipped_count += 1
        win.ink_density = round(float(ink_d), 6)
        win.edge_density = round(float(edge_d), 6)
        win.active = is_active
    return active_count, skipped_count


def estimate_symbol_scale_and_plan_tiles(
    image: np.ndarray,
    detector: Optional[DetectorLike] = None,
    *,
    overlap: float = 0.28,
    min_tile_px: int = 640,
    max_tile_px: int = 1360,
    skip_empty: bool = True,
    estimated_symbol_px_override: Optional[float] = None,
) -> LargeSheetTilePlan:
    """Auto-calibrate schematic symbol scale and construct an ink-gated overlapping
    tile plan with Keep-Core interior boundaries."""
    if image is None or image.size == 0:
        return LargeSheetTilePlan(0, 0, 0.0, int(min_tile_px), float(overlap), 0, 0, [], 0, 0)

    img_h, img_w = image.shape[:2]
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    min_t = max(64, int(min_tile_px))
    max_t = max(min_t, int(max_tile_px))

    scale, sw, sh, ink_ii, edge_ii, corner_ii = _build_lowres_activity_maps(image, max_dim=1000)

    sheet_ink = _rect_mean_from_integral(ink_ii, 0, 0, sw, sh)
    if estimated_symbol_px_override is not None and estimated_symbol_px_override > 0.0:
        est_span = float(estimated_symbol_px_override)
    elif sheet_ink < 1e-4:
        est_span = 52.0
    else:
        centers = _find_top_activity_centers(img_w, img_h, scale, sw, sh, ink_ii, edge_ii, corner_ii, n_patches=4)
        est_det = _estimate_symbol_span_with_detector(image, detector, centers) if detector is not None else None
        est_span = est_det if (est_det is not None and est_det > 0.0) else _estimate_symbol_span_fallback(image, centers)

    tile_size = _snap_tile_size(est_span, min_t, max_t)
    rows, cols, windows = compute_tile_windows(img_w, img_h, tile_size, eff_overlap, id_prefix="tile")
    active_count, skipped_count = _apply_ink_gating(windows, scale, ink_ii, edge_ii, rows, cols, skip_empty)

    return LargeSheetTilePlan(
        img_width=img_w,
        img_height=img_h,
        estimated_symbol_px=round(float(est_span), 2),
        tile_size=tile_size,
        overlap=eff_overlap,
        rows=rows,
        cols=cols,
        windows=windows,
        active_count=active_count,
        skipped_count=skipped_count,
    )


def build_medium_tile_plan(
    img_w: int,
    img_h: int,
    estimated_symbol_px: float,
    *,
    tile_size_override: Optional[int] = None,
    overlap: float = 0.28,
    min_tile_px: int = 640,
    max_tile_px: int = 1360,
) -> LargeSheetTilePlan:
    """Construct a symbol-scale-calibrated overlapping tile plan with Keep-Core bounds
    for medium-dense schematics (1100..2200px) without full-sheet ink-gating overhead."""
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    min_t = max(64, int(min_tile_px))
    max_t = max(min_t, int(max_tile_px))
    est_span = max(16.0, float(estimated_symbol_px))
    tile_size = (
        int(min(max_t, max(min_t, int(tile_size_override))))
        if tile_size_override is not None
        else _snap_tile_size(est_span, min_t, max_t)
    )
    rows, cols, windows = compute_tile_windows(
        img_w, img_h, tile_size, eff_overlap, id_prefix="med", default_ink_density=0.1, default_edge_density=0.1
    )
    return LargeSheetTilePlan(
        img_width=img_w,
        img_height=img_h,
        estimated_symbol_px=round(est_span, 2),
        tile_size=tile_size,
        overlap=eff_overlap,
        rows=rows,
        cols=cols,
        windows=windows,
        active_count=len(windows),
        skipped_count=0,
    )


# ---------------------------------------------------------------------------
# Keep-Core stitching & class-aware weighted box + keypoint fusion
# ---------------------------------------------------------------------------


@dataclass
class _TileDetectionCandidate:
    det: VisionDetection
    tile_id: str
    centeredness: float
    weight: float


@dataclass
class _TilePointCandidate:
    kind: str  # "junction", "crossing", or "cap_plus"
    x: float
    y: float
    confidence: float
    bbox: Tuple[int, int, int, int]
    tile_id: str
    centeredness: float


@dataclass
class _PointCluster:
    kind: str
    x_sum: float
    y_sum: float
    w_sum: float
    best_conf: float
    bbox: Tuple[int, int, int, int]
    tile_ids: set[str]


def _det_xyxy(det: VisionDetection) -> Tuple[float, float, float, float]:
    bx, by, bw, bh = det.bbox
    return (float(bx), float(by), float(bx + bw), float(by + bh))


def _grid_insert(
    grid: Dict[Tuple[int, int], List[int]],
    box: Tuple[float, float, float, float],
    idx: int,
    cell: float,
) -> None:
    for gy in range(int(box[1] // cell), int(box[3] // cell) + 1):
        for gx in range(int(box[0] // cell), int(box[2] // cell) + 1):
            grid[(gx, gy)].append(idx)


def _grid_neighbors(
    grid: Dict[Tuple[int, int], List[int]],
    box: Tuple[float, float, float, float],
    cell: float,
    pad: int = 0,
) -> set[int]:
    return {
        idx
        for gy in range(int(box[1] // cell) - pad, int(box[3] // cell) + pad + 1)
        for gx in range(int(box[0] // cell) - pad, int(box[2] // cell) + pad + 1)
        for idx in grid[(gx, gy)]
    }


def _align_keypoints_to_anchor(
    comp_type: str,
    anchor_kpts: Sequence[VisionKeypoint],
    cand_kpts: Sequence[VisionKeypoint],
) -> Dict[str, VisionKeypoint]:
    """Align a candidate detection's keypoints to the anchor's pin names (handling swapped
    p0/p1 on symmetric res/cap while keeping directed `ind` windings in exact named order)."""
    if comp_type in _SYMMETRIC_TWO_PIN_CLASSES and len(anchor_kpts) == 2 and len(cand_kpts) == 2:
        a0, a1 = anchor_kpts[0], anchor_kpts[1]
        c0, c1 = cand_kpts[0], cand_kpts[1]
        d_same = math.hypot(a0.x - c0.x, a0.y - c0.y) + math.hypot(a1.x - c1.x, a1.y - c1.y)
        d_swap = math.hypot(a0.x - c1.x, a0.y - c1.y) + math.hypot(a1.x - c0.x, a1.y - c0.y)
        return {a0.name: c1, a1.name: c0} if d_swap < d_same else {a0.name: c0, a1.name: c1}
    return {kp.name: kp for kp in cand_kpts}


def _fuse_detection_cluster(
    cluster: Sequence[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    *,
    coarse_only: bool = False,
) -> VisionDetection:
    """Merge overlapping same-class detections from adjacent tiles using
    confidence * centeredness weighted box (& optional keypoint) fusion."""
    anchor = cluster[0]
    if len(cluster) == 1:
        return anchor.det

    w_sum = sum(c.weight for c in cluster)
    if w_sum <= 1e-9:
        return anchor.det

    fx1 = float(np.clip(sum(c.weight * c.det.bbox[0] for c in cluster) / w_sum, 0.0, float(img_w)))
    fy1 = float(np.clip(sum(c.weight * c.det.bbox[1] for c in cluster) / w_sum, 0.0, float(img_h)))
    fx2 = float(
        np.clip(sum(c.weight * (c.det.bbox[0] + c.det.bbox[2]) for c in cluster) / w_sum, fx1 + 1.0, float(max(img_w, 1)))
    )
    fy2 = float(
        np.clip(sum(c.weight * (c.det.bbox[1] + c.det.bbox[3]) for c in cluster) / w_sum, fy1 + 1.0, float(max(img_h, 1)))
    )

    bx, by = int(round(fx1)), int(round(fy1))
    bw, bh = max(1, int(round(fx2 - fx1))), max(1, int(round(fy2 - fy1)))
    fused_bbox = (bx, by, bw, bh)
    cx, cy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)
    best_conf = float(max(c.det.confidence for c in cluster))
    comp_type = anchor.det.comp_type

    if coarse_only:
        return VisionDetection(
            class_id=anchor.det.class_id,
            comp_type=comp_type,
            bbox=fused_bbox,
            cx=cx,
            cy=cy,
            confidence=best_conf,
            rotation="R0",
            keypoints=[],
        )

    anchor_kpts = anchor.det.keypoints
    max_kp_dist = max(18.0, 0.40 * float(max(bw, bh)))
    aligned_members = [
        (c.weight, _align_keypoints_to_anchor(comp_type, anchor_kpts, c.det.keypoints)) for c in cluster
    ]

    fused_kpts: List[VisionKeypoint] = []
    for akp in anchor_kpts:
        kp_w_sum = kp_x_sum = kp_y_sum = 0.0
        kp_max_conf = akp.conf
        for member_w, kp_map in aligned_members:
            mkp = kp_map.get(akp.name)
            if mkp is None or mkp.conf < 0.25:
                continue
            if akp.conf >= 0.25 and math.hypot(mkp.x - akp.x, mkp.y - akp.y) > max_kp_dist:
                continue
            wt = member_w * mkp.conf
            kp_w_sum += wt
            kp_x_sum += wt * mkp.x
            kp_y_sum += wt * mkp.y
            kp_max_conf = max(kp_max_conf, mkp.conf)

        if kp_w_sum > 1e-9:
            fused_kpts.append(
                VisionKeypoint(
                    name=akp.name,
                    x=float(np.clip(kp_x_sum / kp_w_sum, 0.0, float(img_w))),
                    y=float(np.clip(kp_y_sum / kp_w_sum, 0.0, float(img_h))),
                    conf=float(kp_max_conf),
                )
            )
        else:
            fused_kpts.append(VisionKeypoint(name=akp.name, x=akp.x, y=akp.y, conf=akp.conf))

    return VisionDetection(
        class_id=anchor.det.class_id,
        comp_type=comp_type,
        bbox=fused_bbox,
        cx=cx,
        cy=cy,
        confidence=best_conf,
        rotation=infer_rotation_from_keypoints(comp_type, fused_kpts, fused_bbox),
        keypoints=fused_kpts,
    )


def _fuse_same_class_candidates(
    candidates: List[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    same_class_iou: float,
    *,
    cell: float = 128.0,
    coarse_only: bool = False,
) -> List[Tuple[float, VisionDetection]]:
    """Pass 1: O(N) spatial-grid same-class cross-tile weighted box/keypoint fusion."""
    candidates.sort(key=lambda c: c.weight, reverse=True)
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    boxes_xyxy = [_det_xyxy(c.det) for c in candidates]
    for idx, box in enumerate(boxes_xyxy):
        _grid_insert(grid, box, idx, cell)

    consumed = [False] * len(candidates)
    fused_with_weight: List[Tuple[float, VisionDetection]] = []
    for i, anchor in enumerate(candidates):
        if consumed[i]:
            continue
        consumed[i] = True
        cluster: List[_TileDetectionCandidate] = [anchor]
        used_tiles = {anchor.tile_id}

        ax1, ay1, ax2, ay2 = boxes_xyxy[i]
        a_span = max(1.0, max(ax2 - ax1, ay2 - ay1))
        for j in sorted(_grid_neighbors(grid, boxes_xyxy[i], cell)):
            if j <= i or consumed[j]:
                continue
            other = candidates[j]
            if other.det.class_id != anchor.det.class_id or other.tile_id in used_tiles:
                continue
            iou = iou_xyxy(boxes_xyxy[i], boxes_xyxy[j])
            match = iou >= same_class_iou
            if not match and iou >= 0.18:
                ox1, oy1, ox2, oy2 = boxes_xyxy[j]
                o_span = max(1.0, max(ox2 - ox1, oy2 - oy1))
                match = math.hypot(anchor.det.cx - other.det.cx, anchor.det.cy - other.det.cy) <= 0.35 * min(a_span, o_span)
            if match:
                consumed[j] = True
                used_tiles.add(other.tile_id)
                cluster.append(other)

        fused_with_weight.append((anchor.weight, _fuse_detection_cluster(cluster, img_w, img_h, coarse_only=coarse_only)))
    return fused_with_weight


def _dedup_cross_class_detections(
    fused_with_weight: List[Tuple[float, VisionDetection]],
    cross_class_iou: float,
    cell: float = 128.0,
) -> Tuple[List[VisionDetection], List[Tuple[float, float, float, float]], Dict[Tuple[int, int], List[int]]]:
    """Pass 2: High-overlap cross-class deduplication keeping ext_port independent."""
    fused_with_weight.sort(key=lambda pair: pair[0], reverse=True)
    final_dets: List[VisionDetection] = []
    final_boxes: List[Tuple[float, float, float, float]] = []
    final_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for _, det in fused_with_weight:
        box = _det_xyxy(det)
        is_ep = det.comp_type == "ext_port"
        if any(
            (final_dets[prev_idx].comp_type == "ext_port") == is_ep
            and iou_xyxy(box, final_boxes[prev_idx]) >= cross_class_iou
            for prev_idx in _grid_neighbors(final_grid, box, cell)
        ):
            continue
        _grid_insert(final_grid, box, len(final_dets), cell)
        final_dets.append(det)
        final_boxes.append(box)
    return final_dets, final_boxes, final_grid


def _filter_uncovered_fallbacks(
    fallback_candidates: Sequence[_TileDetectionCandidate],
    final_dets: Sequence[VisionDetection],
    final_boxes: Sequence[Tuple[float, float, float, float]],
    final_grid: Dict[Tuple[int, int], List[int]],
    fallback_cover_iou: float,
    fallback_cover_dist_ratio: float,
    cell: float = 128.0,
) -> List[_TileDetectionCandidate]:
    """Pass 3: Select unclipped margin-zone detections not already covered by a primary."""
    uncovered: List[_TileDetectionCandidate] = []
    for fb in fallback_candidates:
        fb_box = _det_xyxy(fb.det)
        fb_span = max(1.0, float(max(fb.det.bbox[2], fb.det.bbox[3])))
        is_ep = fb.det.comp_type == "ext_port"
        covered = False
        for prev_idx in _grid_neighbors(final_grid, fb_box, cell, pad=1):
            prev_det = final_dets[prev_idx]
            if (prev_det.comp_type == "ext_port") != is_ep:
                continue
            if iou_xyxy(fb_box, final_boxes[prev_idx]) >= fallback_cover_iou:
                covered = True
                break
            prev_span = max(1.0, float(max(prev_det.bbox[2], prev_det.bbox[3])))
            if math.hypot(fb.det.cx - prev_det.cx, fb.det.cy - prev_det.cy) <= fallback_cover_dist_ratio * max(fb_span, prev_span):
                covered = True
                break
        if not covered:
            uncovered.append(fb)
    return uncovered


def _stitch_component_candidates(
    candidates: List[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    *,
    same_class_iou: float = 0.35,
    cross_class_iou: float = 0.72,
    fallback_candidates: Optional[List[_TileDetectionCandidate]] = None,
    fallback_cover_iou: float = 0.20,
    fallback_cover_dist_ratio: float = 0.40,
    coarse_only: bool = False,
    _run_collinear_ic_merge: bool = True,
) -> List[VisionDetection]:
    """Deduplicate & fuse Keep-Core component detections across overlapping tiles
    in O(N) time using a spatial grid hash, rescuing uncovered margin detections
    and unifying co-linear split DIP IC fragments."""
    cell = 128.0
    final_dets: List[VisionDetection] = []
    final_boxes: List[Tuple[float, float, float, float]] = []
    final_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    if candidates:
        fused_with_weight = _fuse_same_class_candidates(
            candidates, img_w, img_h, same_class_iou, cell=cell, coarse_only=coarse_only
        )
        final_dets, final_boxes, final_grid = _dedup_cross_class_detections(fused_with_weight, cross_class_iou, cell=cell)

    if fallback_candidates:
        uncovered = _filter_uncovered_fallbacks(
            fallback_candidates, final_dets, final_boxes, final_grid, fallback_cover_iou, fallback_cover_dist_ratio, cell=cell
        )
        if uncovered:
            final_dets.extend(
                _stitch_component_candidates(
                    uncovered,
                    img_w,
                    img_h,
                    same_class_iou=same_class_iou,
                    cross_class_iou=cross_class_iou,
                    fallback_candidates=None,
                    coarse_only=coarse_only,
                    _run_collinear_ic_merge=False,
                )
            )

    return merge_collinear_ic_detections(final_dets, img_w, img_h) if _run_collinear_ic_merge else final_dets


def _cluster_tile_point_candidates(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> List[Tuple[str, float, float, float, Tuple[int, int, int, int]]]:
    """Deduplicate tile point candidates within ``radius_px`` using an O(N) spatial hash,
    performing weighted coordinate refinement for same-kind cross-tile duplicates."""
    if not candidates:
        return []

    candidates.sort(key=lambda c: (c.confidence, c.centeredness), reverse=True)
    r = max(1.0, float(radius_px))
    r2 = r * r

    accepted: List[_PointCluster] = []
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for cand in candidates:
        gx, gy = int(math.floor(cand.x / r)), int(math.floor(cand.y / r))
        matched_idx: Optional[int] = None
        best_d2 = r2 + 1.0
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for idx in grid[(nx, ny)]:
                    entry = accepted[idx]
                    d2 = (cand.x - entry.x_sum / entry.w_sum) ** 2 + (cand.y - entry.y_sum / entry.w_sum) ** 2
                    if d2 <= r2 and d2 < best_d2:
                        best_d2, matched_idx = d2, idx

        if matched_idx is not None:
            entry = accepted[matched_idx]
            if entry.kind == cand.kind and cand.tile_id not in entry.tile_ids:
                wt = cand.confidence * (0.5 + 0.5 * cand.centeredness)
                entry.x_sum += wt * cand.x
                entry.y_sum += wt * cand.y
                entry.w_sum += wt
                entry.tile_ids.add(cand.tile_id)
            continue

        wt0 = max(1e-4, cand.confidence * (0.5 + 0.5 * cand.centeredness))
        grid[(gx, gy)].append(len(accepted))
        accepted.append(_PointCluster(cand.kind, wt0 * cand.x, wt0 * cand.y, wt0, cand.confidence, cand.bbox, {cand.tile_id}))

    return [(e.kind, e.x_sum / e.w_sum, e.y_sum / e.w_sum, e.best_conf, e.bbox) for e in accepted]


def _deduplicate_junctions_and_crossings(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> Tuple[List[VisionJunction], List[VisionCrossing]]:
    """Deduplicate junctions and crossings across overlapping tiles with mutual exclusivity."""
    junctions: List[VisionJunction] = []
    crossings: List[VisionCrossing] = []
    for kind, px, py, conf, bbox in _cluster_tile_point_candidates(candidates, radius_px=radius_px):
        if kind == "junction":
            junctions.append(VisionJunction(x=px, y=py, confidence=conf, bbox=bbox))
        else:
            crossings.append(VisionCrossing(x=px, y=py, confidence=conf, bbox=bbox))
    return junctions, crossings


def _deduplicate_cap_plus_marks(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> List[VisionCapPlus]:
    """Deduplicate capacitor '+' polarity marks independently of junctions/crossings."""
    return [
        VisionCapPlus(x=px, y=py, confidence=conf, bbox=bbox)
        for _, px, py, conf, bbox in _cluster_tile_point_candidates(candidates, radius_px=radius_px)
    ]


# ---------------------------------------------------------------------------
# Public API 2: Ink-gated batched tiled inference + Keep-Core stitching
# ---------------------------------------------------------------------------


def _empty_tiled_result(model_name: str, elapsed_ms: float, img_w: int, img_h: int) -> VisionResult:
    res = VisionResult(
        detections=[],
        junctions=[],
        crossings=[],
        cap_plus_marks=[],
        ic_pins=[],
        model_name=model_name,
        inference_ms=elapsed_ms,
        image_width=img_w,
        image_height=img_h,
        tiled=True,
    )
    res._collinear_ics_merged = True  # type: ignore[attr-defined]
    return res


def _run_detector_on_tiles(
    image: np.ndarray,
    detector: DetectorLike,
    active_windows: Sequence[TileWindow],
    *,
    batch_size: int,
    conf_threshold: Optional[float],
    junction_conf_threshold: Optional[float],
    crossing_conf_threshold: Optional[float],
    cap_plus_conf_threshold: Optional[float],
    ic_pin_conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    jc_iou_threshold: Optional[float] = None,
) -> Optional[List[Optional[VisionResult]]]:
    """Slice active tile crops and run batched or per-tile detector inference."""
    crops = [image[w.y0 : w.y1, w.x0 : w.x1] for w in active_windows]
    kwargs: Dict[str, Any] = {
        "conf_threshold": conf_threshold,
        "junction_conf_threshold": junction_conf_threshold,
        "crossing_conf_threshold": crossing_conf_threshold,
        "iou_threshold": iou_threshold,
        "jc_iou_threshold": jc_iou_threshold,
    }
    if cap_plus_conf_threshold is not None:
        kwargs["cap_plus_conf_threshold"] = cap_plus_conf_threshold
    if ic_pin_conf_threshold is not None:
        kwargs["ic_pin_conf_threshold"] = ic_pin_conf_threshold
    return _call_detector_crops(detector, crops, batch_size=batch_size, **kwargs)


def _translate_detection(
    det: VisionDetection,
    ox: int,
    oy: int,
    img_w: int,
    img_h: int,
    *,
    include_keypoints: bool = True,
) -> VisionDetection:
    """Shift a tile-local ``VisionDetection`` into global native sheet coordinates."""
    bx, by, bw, bh = det.bbox
    global_kpts = (
        [
            VisionKeypoint(
                name=kp.name,
                x=float(np.clip(kp.x + ox, 0.0, float(img_w))),
                y=float(np.clip(kp.y + oy, 0.0, float(img_h))),
                conf=kp.conf,
            )
            for kp in det.keypoints
        ]
        if include_keypoints
        else []
    )
    return VisionDetection(
        class_id=det.class_id,
        comp_type=det.comp_type,
        bbox=(bx + ox, by + oy, bw, bh),
        cx=det.cx + ox,
        cy=det.cy + oy,
        confidence=det.confidence,
        rotation=det.rotation if include_keypoints else "R0",
        keypoints=global_kpts,
    )


def _collect_tile_component_candidates(
    win: TileWindow,
    res: VisionResult,
    active_windows: Sequence[TileWindow],
    img_w: int,
    img_h: int,
    comp_candidates: List[_TileDetectionCandidate],
    margin_fallback_candidates: List[_TileDetectionCandidate],
    *,
    margin_rescue_min_conf: float = 0.40,
    margin_edge_clearance: float = 12.0,
    coarse_only: bool = False,
) -> None:
    """Translate tile component detections to global coords and bucket into Keep-Core vs margin rescue."""
    ox, oy = win.x0, win.y0
    for det in res.detections:
        gcx, gcy = det.cx + ox, det.cy + oy
        in_core = win.contains_core(gcx, gcy)
        if not in_core:
            if det.confidence < margin_rescue_min_conf:
                continue
            bx, by, bw, bh = det.bbox
            gx0, gy0 = float(bx + ox), float(by + oy)
            if not _is_unclipped_in_tile(
                gx0, gy0, gx0 + float(bw), gy0 + float(bh), win, img_w, img_h, edge_clearance=margin_edge_clearance
            ):
                continue
            if not any(aw.contains_core(gcx, gcy) for aw in active_windows):
                continue

        global_det = _translate_detection(det, ox, oy, img_w, img_h, include_keypoints=not coarse_only)
        centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
        cand = _TileDetectionCandidate(global_det, win.tile_id, centered, det.confidence * (0.5 + 0.5 * centered))
        (comp_candidates if in_core else margin_fallback_candidates).append(cand)


def _collect_tile_aux_candidates(
    win: TileWindow,
    res: VisionResult,
    img_w: int,
    img_h: int,
    ic_pin_candidates: List[_TileDetectionCandidate],
    point_candidates: List[_TilePointCandidate],
    cap_plus_candidates: List[_TilePointCandidate],
) -> None:
    """Keep-Core filter & translate tile junctions, crossings, cap_plus marks, and IC pins."""
    ox, oy = win.x0, win.y0

    def _append_points(items: Sequence[Any], kind: str, target: List[_TilePointCandidate]) -> None:
        for pt in items:
            gx, gy = float(pt.x) + ox, float(pt.y) + oy
            if not win.contains_core(gx, gy):
                continue
            bx, by, bw, bh = pt.bbox
            conf = float(getattr(pt, "confidence", getattr(pt, "conf", 0.0)))
            target.append(
                _TilePointCandidate(kind, gx, gy, conf, (bx + ox, by + oy, bw, bh), win.tile_id, _tile_centeredness(gx, gy, win, img_w, img_h))
            )

    _append_points(res.junctions, "junction", point_candidates)
    _append_points(res.crossings, "crossing", point_candidates)
    _append_points(getattr(res, "cap_plus_marks", None) or (), "cap_plus", cap_plus_candidates)

    for ip_det in getattr(res, "ic_pins", None) or ():
        gcx, gcy = ip_det.cx + ox, ip_det.cy + oy
        if not win.contains_core(gcx, gcy):
            continue
        global_ip = _translate_detection(ip_det, ox, oy, img_w, img_h, include_keypoints=True)
        centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
        ic_pin_candidates.append(_TileDetectionCandidate(global_ip, win.tile_id, centered, ip_det.confidence * (0.5 + 0.5 * centered)))


def _deduplicate_ic_pin_candidates(
    ic_pin_candidates: List[_TileDetectionCandidate],
    detector: DetectorLike,
) -> List[VisionDetection]:
    """Deduplicate global IC perimeter pin detections by pin-center distance and IoU."""
    if not ic_pin_candidates:
        return []
    ic_pin_candidates.sort(key=lambda c: c.weight, reverse=True)
    accepted_pts: List[Tuple[float, float]] = []
    ip_min_d2 = float(getattr(detector, "ic_pin_min_dist_px", 6.0)) ** 2
    ip_iou_thr = float(getattr(detector, "ic_pin_iou_threshold", 0.35))
    stitched: List[VisionDetection] = []
    for cand in ic_pin_candidates:
        d = cand.det
        pin_kp = next((kp for kp in d.keypoints if kp.name == "pin" and kp.conf >= 0.25), None)
        px_r, py_r = (pin_kp.x, pin_kp.y) if pin_kp is not None else (d.cx, d.cy)
        if any((px_r - ax) ** 2 + (py_r - ay) ** 2 < ip_min_d2 for ax, ay in accepted_pts):
            continue
        if any(iou_xyxy(d.bbox_xyxy, prev.bbox_xyxy) > ip_iou_thr for prev in stitched):
            continue
        accepted_pts.append((px_r, py_r))
        stitched.append(d)
    return stitched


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
    iou_threshold: Optional[float] = None,
    jc_iou_threshold: Optional[float] = None,
    jc_dedup_radius: float = 14.0,
    cap_plus_dedup_radius: Optional[float] = None,
    coarse_only: bool = False,
) -> Tuple[VisionResult, LargeSheetTilePlan]:
    """Run auto-scaled, ink-gated batched ONNX inference over active overlapping tiles
    and stitch detections cleanly with Keep-Core filtering + class-aware weighted
    box/keypoint fusion.

    When ``coarse_only=True``, runs a lightweight layout-only fast path that skips
    keypoint fusion, 4-way rotation inference, and junction / crossing / cap_plus /
    ic_pin postprocessing & stitching while preserving exact coarse component boxes
    for ``detect_non_circuit_blocks`` and IC-core planning.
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
        iou_threshold=iou_threshold,
        jc_iou_threshold=jc_iou_threshold,
    )
    if tile_results is None:
        return _empty_tiled_result(model_name, (time.perf_counter() - t0) * 1000.0, img_w, img_h), plan

    comp_candidates: List[_TileDetectionCandidate] = []
    margin_fallback_candidates: List[_TileDetectionCandidate] = []
    ic_pin_candidates: List[_TileDetectionCandidate] = []
    point_candidates: List[_TilePointCandidate] = []
    cap_plus_candidates: List[_TilePointCandidate] = []

    for win, res in zip(active_windows, tile_results):
        if res is None:
            continue
        if not model_name and res.model_name:
            model_name = res.model_name
        _collect_tile_component_candidates(
            win, res, active_windows, img_w, img_h, comp_candidates, margin_fallback_candidates, coarse_only=coarse_only
        )
        if not coarse_only:
            _collect_tile_aux_candidates(
                win, res, img_w, img_h, ic_pin_candidates, point_candidates, cap_plus_candidates
            )

    stitched_detections = _stitch_component_candidates(
        comp_candidates,
        img_w,
        img_h,
        same_class_iou=0.35,
        cross_class_iou=float(getattr(detector, "cross_class_iou_threshold", 0.72)),
        fallback_candidates=margin_fallback_candidates,
        coarse_only=coarse_only,
    )

    if coarse_only:
        stitched_junctions: List[VisionJunction] = []
        stitched_crossings: List[VisionCrossing] = []
        stitched_cap_plus: List[VisionCapPlus] = []
        stitched_ic_pins: List[VisionDetection] = []
    else:
        stitched_junctions, stitched_crossings = _deduplicate_junctions_and_crossings(
            point_candidates, radius_px=jc_dedup_radius
        )
        cp_radius = float(jc_dedup_radius if cap_plus_dedup_radius is None else cap_plus_dedup_radius)
        stitched_cap_plus = _deduplicate_cap_plus_marks(cap_plus_candidates, radius_px=cp_radius)
        stitched_ic_pins = _deduplicate_ic_pin_candidates(ic_pin_candidates, detector)

    stitched_res = VisionResult(
        detections=stitched_detections,
        junctions=stitched_junctions,
        crossings=stitched_crossings,
        cap_plus_marks=stitched_cap_plus,
        ic_pins=stitched_ic_pins,
        model_name=model_name,
        inference_ms=(time.perf_counter() - t0) * 1000.0,
        image_width=img_w,
        image_height=img_h,
        tiled=True,
    )
    stitched_res._collinear_ics_merged = True  # type: ignore[attr-defined]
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
    """Lightweight coarse sheet pre-scan for adaptive multi-tile planning.

    Delegates to ``detect_large_schematic_tiled(..., coarse_only=True)`` to skip
    keypoint fusion, rotation inference, and junction / crossing / cap_plus / ic_pin
    stitching, then identifies ``non_circuit_blocks``.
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


# ---------------------------------------------------------------------------
# Public API 3: Non-circuit block detection (title blocks, switch/legend tables)
# ---------------------------------------------------------------------------


def detect_non_circuit_blocks(
    plan: LargeSheetTilePlan,
    vision_res: VisionResult,
    *,
    min_ink_density: Optional[float] = None,
    component_pad_px: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """Identify high-ink active tiles/regions containing 0 detected components
    (e.g. title blocks, switch legend tables, resistor notes blocks) so local OCR
    skips them and never floods schematic annotation with legend text."""
    active_wins = plan.active_windows
    if not active_wins:
        return []

    if min_ink_density is None:
        med_ink = float(np.median([w.ink_density for w in active_wins]))
        ink_thr = max(0.03, min(0.055, 0.20 * med_ink))
    else:
        ink_thr = float(min_ink_density)

    pad = (
        max(24, int(round(max(40.0, plan.estimated_symbol_px) * 0.55)))
        if component_pad_px is None
        else max(0, int(component_pad_px))
    )

    det_boxes = [
        (float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3]), d.cx, d.cy)
        for d in vision_res.detections
    ]

    raw_blocks: List[Tuple[int, int, int, int]] = []
    for win in active_wins:
        if win.ink_density < ink_thr:
            continue

        cx0, cy0, cx1, cy1 = win.core_x0, win.core_y0, win.core_x1, win.core_y1
        if any(
            (cx0 <= dcx <= cx1 and cy0 <= dcy <= cy1) or (dx0 < cx1 and dx1 > cx0 and dy0 < cy1 and dy1 > cy0)
            for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes
        ):
            continue

        # Trim block edges slightly away from any component lying right outside the core
        # so nearby component RefDes/value labels are never masked out.
        rx0, ry0, rx1, ry1 = cx0, cy0, cx1, cy1
        if pad > 0:
            for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes:
                ex0, ey0, ex1, ey1 = dx0 - pad, dy0 - pad, dx1 + pad, dy1 + pad
                if ex0 >= rx1 or ex1 <= rx0 or ey0 >= ry1 or ey1 <= ry0:
                    continue
                if dcx < rx0:
                    rx0 = max(rx0, int(math.ceil(ex1)))
                elif dcx > rx1:
                    rx1 = min(rx1, int(math.floor(ex0)))
                elif dcy < ry0:
                    ry0 = max(ry0, int(math.ceil(ey1)))
                elif dcy > ry1:
                    ry1 = min(ry1, int(math.floor(ey0)))

        if (rx1 - rx0) >= 64 and (ry1 - ry0) >= 64:
            raw_blocks.append((rx0, ry0, rx1, ry1))

    return _merge_adjacent_rects(raw_blocks, gap_px=32)


__all__ = [
    "LargeSheetTilePlan",
    "TileWindow",
    "build_medium_tile_plan",
    "compute_tile_windows",
    "detect_coarse_sheet_layout",
    "detect_large_schematic_tiled",
    "detect_non_circuit_blocks",
    "estimate_symbol_scale_and_plan_tiles",
    "infer_rotation_from_keypoints",
    "merge_collinear_ic_detections",
]
