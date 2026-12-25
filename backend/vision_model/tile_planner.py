"""Low-res integral activity maps, symbol-scale probing, ink gating, and tile planning.

Stage: Stage 0 (Adaptive Tiling — Tile Planner).
Dependencies: Python stdlib + numpy + cv2 + ``backend.vision_model.{onnx_runtime, scale_norm, schema, tile_geometry}``.
Never imports ``detector.py`` or ``tile_stitcher.py``.
"""

from __future__ import annotations

from collections import defaultdict
import inspect
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model.onnx_runtime import to_gray_uint8 as _to_gray_uint8
from backend.vision_model.scale_norm import _PROBE_CLASSES as _SCALE_PROBE_CLASSES
from backend.vision_model.schema import VisionResult
from backend.vision_model.tile_geometry import (
    DetectorLike,
    LargeSheetTilePlan,
    TileWindow,
    compute_tile_windows,
)

# Default candidate crop scales (in native pixels) for symbol-scale probing
_DEFAULT_PROBE_SCALES: Tuple[int, int] = (800, 1100)

# Threshold > 1.0 suppresses auxiliary class postprocessing inside VisionDetector.
_AUX_SUPPRESS_CONF: float = 1.1


# ---------------------------------------------------------------------------
# Fast low-res ink / edge / corner activity analysis
# ---------------------------------------------------------------------------


def _build_lowres_activity_maps(
    image: np.ndarray,
    max_dim: int = 1000,
) -> Tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Build downsampled integral images for ink, Canny edge, and Harris corner activity.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``orig_px``/``work_px`` and ``max_dim``
        maximum side length (default 1000 px); normalizes dark/light polarity and masks
        detected outer page-border frame lines.
    Outputs: ``(scale, sw, sh, ink_ii, edge_ii, corner_ii)`` with downscale factor,
        low-res dimensions ``(sw, sh)``, and three ``(sh + 1, sw + 1)`` ``cv2.integral`` arrays.
    """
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
    """Compute O(1) mean density inside ``[sx0, sx1) x [sy0, sy1)`` from a ``cv2.integral`` map.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``integral`` ``(sh + 1, sw + 1)`` summed-area table and rectangle bounds
        ``(sx0, sy0, sx1, sy1)`` in low-res map pixel coordinates.
    Outputs: Clamped rectangular mean density as ``float`` (``0.0`` if area is degenerate).
    """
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
    """Select spatially separated, quadrant-balanced highest-activity probe patch centers.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: Native sheet dims ``(img_w, img_h)``, low-res ``(scale, sw, sh)`` and integral
        maps ``(ink_ii, edge_ii, corner_ii)``, target count ``n_patches``, and sliding
        window size hint ``patch_hint_px`` in native px.
    Outputs: List of up to ``n_patches`` ``(cx, cy)`` centers in native ``orig_px``/``work_px``
        (falls back to sheet center when no active cells qualify).
    """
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
        """Greedily append spatially separated centers from ``pool`` into ``picked``.

        Stage: Stage 0 (Adaptive Tiling — Tile Planner).
        Inputs: ``pool`` sequence of ``(score, cx, cy)`` candidates in native px and
            minimum squared Euclidean separation ``sep2`` in px^2.
        Outputs: ``None``; appends up to ``n_patches`` centers into outer ``picked`` in place.
        """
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
    """Filter ``kwargs`` down to keyword parameters accepted by ``fn``.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``fn`` callable to inspect and ``kwargs`` candidate keyword dict.
    Outputs: Subset dict accepted by ``fn`` (returns all ``kwargs`` if ``fn`` takes ``**kwargs``).
    """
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
    """Run detector inference over tile crops using ``detect_batch`` or per-crop ``detect``.

    Stage: Stage 0/3 (Adaptive Tiling — Batched Crop Dispatch).
    Inputs: ``detector`` (``DetectorLike``), ``crops`` sequence of ``tile_px`` ndarrays,
        ``batch_size`` (sets OpenCV to 1 thread during multi-crop batching to avoid thread
        contention), and forwarded threshold ``kwargs``.
    Outputs: List of ``Optional[VisionResult]`` aligned with ``crops``, or ``None``.
    """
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
    """Extract a native-resolution square crop centered near ``(cx, cy)``, clamped to bounds.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in native px, center ``(cx, cy)``, and
        requested square side ``crop_size`` in px.
    Outputs: Cropped ndarray view in ``tile_px`` of shape ``(min(H, crop_size), min(W, crop_size)[, C])``.
    """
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
    """Aggregate multi-scale probe symbol spans into one scale-robust native symbol span.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: Strict 2-pin probe spans grouped by scale (``strict_by_scale``) and patch
        (``strict_by_patch``, ``strict_res_by_patch``, ``strict_compact_by_patch``), plus
        fallback pools ``relaxed_spans`` and ``any_comp_spans`` in native px.
    Outputs: Equal-weight, class-balanced median native symbol span in px, or ``None``.
    """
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
    """Probe top-activity patches at two crop scales with the ONNX detector to estimate symbol span.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``image`` ndarray in native px, ``detector`` (``DetectorLike``), ``centers``
        sequence of ``(cx, cy)`` probe coordinates, and ``probe_scales`` crop sizes in px.
    Outputs: Median native span in px of detected 2-pin symbols, or ``None`` if unavailable.
    """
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
    """Estimate native symbol span via stroke-width distance transform and non-wire CC heuristic.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``image`` ndarray in native px and ``centers`` sequence of ``(cx, cy)`` probe
        centers (inspects up to 3 crops of 800 px).
    Outputs: Deterministic estimated symbol span clamped to ``[24.0, 120.0]`` px (``52.0`` if empty).
    """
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
# Auto-scale estimation & ink-gated overlapping tile planning
# ---------------------------------------------------------------------------


def _snap_tile_size(est_span: float, min_t: int, max_t: int) -> int:
    """Calibrate tile size as ``18 * est_span`` snapped to a multiple of 16 (YOLO P4 stride).

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``est_span`` estimated native symbol span in px and clamp bounds ``[min_t, max_t]``.
    Outputs: Clamped integer tile side length in px.
    """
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
    """Measure O(1) Keep-Core ink and edge density per tile and deactivate blank tiles.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``windows`` sequence of ``TileWindow``, low-res ``scale``, integral maps
        ``(ink_ii, edge_ii)``, grid dimensions ``(rows, cols)``, and ``skip_empty`` flag.
    Outputs: ``(active_count, skipped_count)`` tuple; mutates ``ink_density``,
        ``edge_density``, and ``active`` on each ``TileWindow`` in place.
    """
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
    """Auto-calibrate schematic symbol scale and build an ink-gated overlapping tile plan.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``orig_px``/``work_px``, optional
        ``detector`` for probe inference, ``overlap`` fraction (clamped to ``[0.05, 0.49]``),
        ``min_tile_px``/``max_tile_px`` bounds, ``skip_empty`` flag, and optional
        ``estimated_symbol_px_override``.
    Outputs: ``LargeSheetTilePlan`` with calibrated ``tile_size``, Keep-Core ``TileWindow``
        grid, and active/skipped counts.
    """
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
    """Build an all-active symbol-calibrated Keep-Core tile plan for medium schematics.

    Stage: Stage 0 (Adaptive Tiling — Tile Planner).
    Inputs: Native sheet size ``(img_w, img_h)``, ``estimated_symbol_px`` span in px,
        optional ``tile_size_override``, ``overlap`` fraction, and ``min_tile_px``/``max_tile_px``
        bounds (skips full-sheet low-res ink gating).
    Outputs: ``LargeSheetTilePlan`` covering ``(img_w, img_h)`` with all tiles marked active.
    """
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


__all__ = [
    "_AUX_SUPPRESS_CONF",
    "_DEFAULT_PROBE_SCALES",
    "_SCALE_PROBE_CLASSES",
    "_apply_ink_gating",
    "_build_lowres_activity_maps",
    "_call_detector_crops",
    "_crop_centered",
    "_estimate_symbol_span_fallback",
    "_estimate_symbol_span_with_detector",
    "_filter_supported_kwargs",
    "_find_top_activity_centers",
    "_rect_mean_from_integral",
    "_snap_tile_size",
    "_summarize_probe_spans",
    "_to_gray_uint8",
    "build_medium_tile_plan",
    "estimate_symbol_scale_and_plan_tiles",
]
