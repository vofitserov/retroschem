"""
Auto-Scale Calibration + Ink-Gated Overlapping Tiling + Keep-Core Stitching +
Batched ONNX Inference for huge full-chassis schematics (e.g. 9527x6806 scans).

Dependencies: Python stdlib + numpy + cv2 + backend.vision_model.{schema, detector}.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import cv2
import numpy as np

from backend.vision_model.detector import infer_rotation_from_keypoints
from backend.vision_model.schema import (
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from ..common.geometry import iou_xyxy

if TYPE_CHECKING:
    from backend.vision_model.detector import VisionDetector


# 2-pin component classes whose span directly calibrates schematic symbol scale
_SCALE_PROBE_CLASSES = frozenset({"res", "cap", "polcap", "diode"})

# 2-pin symmetric classes whose keypoints (p0, p1) may flip order between adjacent tiles.
# NOTE: `ind` is intentionally EXCLUDED because directed `p0 -> p1` encodes 4-way loop-bulge
# orientation (R0/R90/R180/R270) via the right-hand rule and also carries tap1/tap2 keypoints.
_SYMMETRIC_TWO_PIN_CLASSES = frozenset({"res", "cap"})

# Default candidate crop scales (in native pixels) for symbol-scale probing
_DEFAULT_PROBE_SCALES: Tuple[int, int] = (800, 1100)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TileWindow:
    """Single overlapping tile window with Keep-Core stitching bounds and activity metrics."""

    tile_id: str
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    ink_density: float
    edge_density: float
    active: bool

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def rect(self) -> Tuple[int, int, int, int]:
        """Full tile rectangle as (x0, y0, x1, y1)."""
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def core_rect(self) -> Tuple[int, int, int, int]:
        """Keep-Core interior rectangle as (core_x0, core_y0, core_x1, core_y1)."""
        return (self.core_x0, self.core_y0, self.core_x1, self.core_y1)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Full tile bounding box as (x, y, w, h)."""
        return (self.x0, self.y0, self.width, self.height)

    def contains_core(self, x: float, y: float) -> bool:
        """Return True if global point (x, y) lies inside this tile's Keep-Core region."""
        return (
            self.core_x0 <= x <= self.core_x1
            and self.core_y0 <= y <= self.core_y1
        )


@dataclass
class LargeSheetTilePlan:
    """Auto-calibrated overlapping tile layout and ink-gating summary for a large sheet."""

    img_width: int
    img_height: int
    estimated_symbol_px: float
    tile_size: int
    overlap: float
    rows: int
    cols: int
    windows: List[TileWindow]
    active_count: int
    skipped_count: int

    @property
    def total_tiles(self) -> int:
        return len(self.windows)

    @property
    def skip_ratio(self) -> float:
        total = len(self.windows)
        return (self.skipped_count / float(total)) if total > 0 else 0.0

    @property
    def active_windows(self) -> List[TileWindow]:
        return [w for w in self.windows if w.active]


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
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _build_lowres_activity_maps(
    image: np.ndarray,
    max_dim: int = 1000,
) -> Tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build fast downsampled (~1000px max dim) integral images for ink, Canny edge,
    and Harris corner density after suppressing outer page-border frame lines.

    Returns:
        (scale, small_w, small_h, ink_integral, edge_integral, corner_integral)
    """
    img_h, img_w = image.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(1, img_h, img_w)))
    sw = max(1, int(round(img_w * scale)))
    sh = max(1, int(round(img_h * scale)))

    if scale < 1.0:
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = image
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
        h_len = max(15, int(round(sw * 0.45)))
        v_len = max(15, int(round(sh * 0.45)))
        h_lines = cv2.morphologyEx(ink_raw, cv2.MORPH_OPEN, np.ones((1, h_len), np.uint8))
        v_lines = cv2.morphologyEx(ink_raw, cv2.MORPH_OPEN, np.ones((v_len, 1), np.uint8))

        bx = max(4, int(round(sw * 0.10)))
        by = max(4, int(round(sh * 0.10)))
        frame_l, frame_r, frame_t, frame_b = 0, sw, 0, sh

        for c in range(0, bx):
            if float(v_lines[:, c].mean()) > 0.35:
                frame_l = max(frame_l, c + 3)
        for c in range(sw - bx, sw):
            if float(v_lines[:, c].mean()) > 0.35:
                frame_r = min(frame_r, c - 2)
        for r in range(0, by):
            if float(h_lines[r, :].mean()) > 0.35:
                frame_t = max(frame_t, r + 3)
        for r in range(sh - by, sh):
            if float(h_lines[r, :].mean()) > 0.35:
                frame_b = min(frame_b, r - 2)

        border_sides = (
            int(frame_l > 0)
            + int(frame_r < sw)
            + int(frame_t > 0)
            + int(frame_b < sh)
        )
        if border_sides >= 3 and frame_l < frame_r and frame_t < frame_b:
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
        clean_corner = (
            (harris > 0.001 * h_max).astype(np.uint8)
            if h_max > 0.0
            else np.zeros_like(clean_ink)
        )
    else:
        clean_corner = np.zeros_like(clean_ink)

    return (
        scale,
        sw,
        sh,
        cv2.integral(clean_ink),
        cv2.integral(clean_edge),
        cv2.integral(clean_corner),
    )


def _rect_mean_from_integral(
    integral: np.ndarray,
    sx0: int,
    sy0: int,
    sx1: int,
    sy1: int,
) -> float:
    """Compute mean value inside [sx0, sx1) x [sy0, sy1) in O(1) from a cv2.integral image."""
    h_map = integral.shape[0] - 1
    w_map = integral.shape[1] - 1
    x0 = max(0, min(w_map - 1, sx0))
    y0 = max(0, min(h_map - 1, sy0))
    x1 = max(x0 + 1, min(w_map, sx1))
    y1 = max(y0 + 1, min(h_map, sy1))
    area = float((x1 - x0) * (y1 - y0))
    if area <= 0.0:
        return 0.0
    total = float(
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )
    return total / area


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
    """
    Locate 3–4 spatially separated highest-activity patch centers (in native pixels)
    for fast symbol-scale calibration.
    """
    cell_s = max(16, min(sw, sh, max(24, int(round(patch_hint_px * scale)))))
    step_s = max(8, cell_s // 2)

    candidates: List[Tuple[float, int, int]] = []
    ys_s = list(range(0, max(1, sh - cell_s + 1), step_s))
    xs_s = list(range(0, max(1, sw - cell_s + 1), step_s))
    if ys_s[-1] + cell_s < sh:
        ys_s.append(max(0, sh - cell_s))
    if xs_s[-1] + cell_s < sw:
        xs_s.append(max(0, sw - cell_s))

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
            cx = int(round((sx0 + sx1) * 0.5 / scale))
            cy = int(round((sy0 + sy1) * 0.5 / scale))
            candidates.append((score, cx, cy))

    if not candidates:
        return [(img_w // 2, img_h // 2)]

    candidates.sort(key=lambda item: item[0], reverse=True)
    min_sep = max(500.0, 0.16 * float(min(img_w, img_h)))
    min_sep2 = min_sep * min_sep

    # Quadrant-balanced top-activity selection across the active region so no single
    # dense subcircuit (e.g. large PSU resistors) biases sheet-wide symbol scale.
    picked: List[Tuple[int, int]] = []
    if n_patches >= 4 and len(candidates) >= 4:
        med_x = float(np.median([c[1] for c in candidates]))
        med_y = float(np.median([c[2] for c in candidates]))
        quads: Dict[int, List[Tuple[float, int, int]]] = {0: [], 1: [], 2: [], 3: []}
        for cand in candidates:
            q = (1 if cand[1] >= med_x else 0) + (2 if cand[2] >= med_y else 0)
            quads[q].append(cand)
        # Pick the top-scoring well-separated patch from each populated quadrant
        quad_tops: List[Tuple[float, int, int]] = []
        for q in range(4):
            if quads[q]:
                quad_tops.append(quads[q][0])
        quad_tops.sort(key=lambda item: item[0], reverse=True)
        for _, cx, cy in quad_tops:
            if all((cx - px) ** 2 + (cy - py) ** 2 >= min_sep2 for px, py in picked):
                picked.append((cx, cy))
                if len(picked) >= n_patches:
                    break

    for _, cx, cy in candidates:
        if len(picked) >= n_patches:
            break
        if all((cx - px) ** 2 + (cy - py) ** 2 >= min_sep2 for px, py in picked):
            picked.append((cx, cy))

    # If image is compact and min_sep yielded fewer than 2 patches, relax separation
    if len(picked) < min(2, n_patches):
        relaxed_sep2 = (0.5 * min_sep) ** 2
        for _, cx, cy in candidates:
            if all((cx - px) ** 2 + (cy - py) ** 2 >= relaxed_sep2 for px, py in picked):
                picked.append((cx, cy))
                if len(picked) >= n_patches:
                    break

    return picked


# ---------------------------------------------------------------------------
# Symbol-scale estimation (detector probe + stroke/CC fallback)
# ---------------------------------------------------------------------------


def _crop_centered(
    image: np.ndarray,
    cx: int,
    cy: int,
    crop_size: int,
) -> np.ndarray:
    """Extract a native-resolution square crop centered near (cx, cy), clamped to bounds."""
    h, w = image.shape[:2]
    cw = min(w, crop_size)
    ch = min(h, crop_size)
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return image[y0 : y0 + ch, x0 : x0 + cw]


def _estimate_symbol_span_with_detector(
    image: np.ndarray,
    detector: "VisionDetector",
    centers: Sequence[Tuple[int, int]],
    probe_scales: Tuple[int, int] = _DEFAULT_PROBE_SCALES,
) -> Optional[float]:
    """
    Probe top-activity patches at 2 candidate crop scales using the ONNX detector
    and return the median native span (px) of detected res/cap/polcap/diode symbols.
    """
    if not centers:
        return None
    if hasattr(detector, "is_available") and not detector.is_available:
        return None

    img_h, img_w = image.shape[:2]
    max_side = max(img_h, img_w)
    unique_scales: List[int] = []
    for ps in probe_scales:
        eff = min(ps, max_side)
        if eff >= 64 and eff not in unique_scales:
            unique_scales.append(eff)
    if not unique_scales:
        return None

    probe_crops: List[np.ndarray] = []
    probe_meta: List[Tuple[int, int]] = []  # (patch_idx, probe_scale)
    for p_idx, (cx, cy) in enumerate(centers):
        for ps in unique_scales:
            probe_crops.append(_crop_centered(image, cx, cy, ps))
            probe_meta.append((p_idx, ps))

    if hasattr(detector, "detect_batch"):
        results = detector.detect_batch(probe_crops, batch_size=min(4, len(probe_crops)))
    else:
        results = [detector.detect(c, force_tiling=False) for c in probe_crops]

    if not results:
        return None

    # Collect native symbol spans grouped by scale and by (patch, class-size-bucket)
    # Separating long resistors (`res`) from compact passives (`cap`/`polcap`/`diode`)
    # eliminates bimodal median cliffs when a patch flips from 49% to 51% capacitors.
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
            bw, bh = det.bbox[2], det.bbox[3]
            span = float(max(bw, bh))
            if span < 8.0:
                continue
            if det.comp_type in _SCALE_PROBE_CLASSES:
                if det.confidence >= 0.30:
                    strict_by_scale[ps].append(span)
                    strict_by_patch[p_idx].append(span)
                    if det.comp_type == "res":
                        strict_res_by_patch[p_idx].append(span)
                    else:
                        strict_compact_by_patch[p_idx].append(span)
                elif det.confidence >= 0.25:
                    relaxed_spans.append(span)
            elif det.comp_type not in ("ic", "opamp"):
                any_comp_spans.append(span)

    non_empty_scales = [
        (ps, vals) for ps, vals in strict_by_scale.items() if vals
    ]
    if non_empty_scales:
        if len(non_empty_scales) == 2:
            (_, s_a), (_, s_b) = non_empty_scales
            # If one scale strongly dominates (>=3x detections), prefer it to avoid OOD bias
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
            r_vals = strict_res_by_patch.get(p_idx)
            c_vals = strict_compact_by_patch.get(p_idx)
            if r_vals and c_vals:
                r_med = float(np.median(r_vals))
                c_med = float(np.median(c_vals))
                # Only stratify when long resistors and compact passives form a genuinely
                # bimodal gap (>=1.35x); on unimodal sheets preserve the exact raw median.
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
    if any_comp_spans:
        return float(np.median(any_comp_spans))
    return None


def _estimate_symbol_span_fallback(
    image: np.ndarray,
    centers: Sequence[Tuple[int, int]],
) -> float:
    """
    Deterministic stroke-width + non-wire connected-component span heuristic used
    when no ONNX detector is provided or no probe detections are found.
    """
    if not centers:
        return 52.0

    stroke_ests: List[float] = []
    cc_spans: List[float] = []

    for cx, cy in centers[:3]:
        crop = _crop_centered(image, cx, cy, 800)
        gray = _to_gray_uint8(crop)
        if gray.size == 0:
            continue
        bg = float(np.percentile(gray, 80))
        if bg < 128.0:
            gray = 255 - gray
            bg = 255.0 - bg
        thr = max(80.0, bg - max(45.0, 0.22 * bg))
        bw = (gray < thr).astype(np.uint8) * 255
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
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            sp = max(cw, ch)
            mn = min(cw, ch)
            if 12 <= sp <= 160 and mn >= 5 and area >= 25:
                cc_spans.append(float(sp))

    sw_med = float(np.median(stroke_ests)) if stroke_ests else 3.0
    est_sw = sw_med * 14.0
    if len(cc_spans) >= 5:
        cc_p75 = float(np.percentile(cc_spans, 75))
        est = 1.2 * (0.55 * cc_p75 + 0.45 * est_sw)
    else:
        est = 1.2 * est_sw
    return float(np.clip(est, 24.0, 120.0))


# ---------------------------------------------------------------------------
# Public API 1: Auto-scale estimation & ink-gated overlapping tile planning
# ---------------------------------------------------------------------------


def estimate_symbol_scale_and_plan_tiles(
    image: np.ndarray,
    detector: Optional["VisionDetector"] = None,
    *,
    overlap: float = 0.28,
    min_tile_px: int = 640,
    max_tile_px: int = 1360,
    skip_empty: bool = True,
    estimated_symbol_px_override: Optional[float] = None,
) -> LargeSheetTilePlan:
    """
    Auto-calibrate schematic symbol scale and construct an ink-gated overlapping
    tile plan with Keep-Core interior boundaries.

    1. Builds a fast ~1000px activity map (ink, Canny edges, Harris corners) with
       outer page-border frame suppression.
    2. Finds 3–4 spatially separated highest-activity patches and probes them at
       two candidate crop scales (800px, 1100px) using ``detector`` (falling back
       to a stroke/CC span heuristic if ``detector`` is None or unavailable) to
       measure median native symbol span ``S``.
    3. Sets ``tile_size = clip(round(18 * S), min_tile_px, max_tile_px)``.
    4. Lays out overlapping ``TileWindow``s across the full native image with
       interior Keep-Core edges inset by ``overlap * 0.45`` (outer borders flush
       with ``0 / W / H``) and gates out empty margins / blank whitespace.
    """
    if image is None or image.size == 0:
        return LargeSheetTilePlan(
            img_width=0,
            img_height=0,
            estimated_symbol_px=0.0,
            tile_size=int(min_tile_px),
            overlap=float(overlap),
            rows=0,
            cols=0,
            windows=[],
            active_count=0,
            skipped_count=0,
        )

    img_h, img_w = image.shape[:2]
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    min_t = max(64, int(min_tile_px))
    max_t = max(min_t, int(max_tile_px))

    # Step 1: Fast low-res activity maps (~1000px max dim)
    scale, sw, sh, ink_ii, edge_ii, corner_ii = _build_lowres_activity_maps(
        image, max_dim=1000
    )

    # Quick check for completely blank sheets
    sheet_ink = _rect_mean_from_integral(ink_ii, 0, 0, sw, sh)
    if estimated_symbol_px_override is not None and estimated_symbol_px_override > 0.0:
        est_span = float(estimated_symbol_px_override)
    elif sheet_ink < 1e-4:
        est_span = 52.0
    else:
        centers = _find_top_activity_centers(
            img_w, img_h, scale, sw, sh, ink_ii, edge_ii, corner_ii, n_patches=4
        )
        est_span_det = (
            _estimate_symbol_span_with_detector(image, detector, centers)
            if detector is not None
            else None
        )
        if est_span_det is not None and est_span_det > 0.0:
            est_span = est_span_det
        else:
            est_span = _estimate_symbol_span_fallback(image, centers)

    # Snap calibrated tile size to a multiple of 16 (YOLO P4 stride) to avoid
    # single-pixel scale jitter across checkpoints while staying within <=8px of 18*S.
    raw_tile = int(round((18.0 * est_span) / 16.0)) * 16
    tile_size = int(min(max_t, max(min_t, raw_tile)))

    # Step 2: Lay out overlapping grid covering full native image
    tw = min(tile_size, img_w)
    th = min(tile_size, img_h)
    stride_x = max(64, int(round(tw * (1.0 - eff_overlap))))
    stride_y = max(64, int(round(th * (1.0 - eff_overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    rows = len(ys)
    cols = len(xs)

    inset_x = int(round(tw * eff_overlap * 0.45))
    inset_y = int(round(th * eff_overlap * 0.45))

    # Step 3: Measure per-tile Keep-Core ink & edge densities in O(1) via integral maps
    raw_entries: List[Tuple[int, int, int, int, int, int, int, int, int, int, float, float]] = []
    core_inks: List[float] = []
    core_edges: List[float] = []

    for r, y0 in enumerate(ys):
        y1 = min(img_h, y0 + th)
        cy0 = 0 if r == 0 else min(y1 - 1, y0 + inset_y)
        cy1 = img_h if r == rows - 1 else max(cy0 + 1, y1 - inset_y)

        sy0 = int(round(cy0 * scale))
        sy1 = max(sy0 + 1, int(round(cy1 * scale)))

        for c, x0 in enumerate(xs):
            x1 = min(img_w, x0 + tw)
            cx0 = 0 if c == 0 else min(x1 - 1, x0 + inset_x)
            cx1 = img_w if c == cols - 1 else max(cx0 + 1, x1 - inset_x)

            sx0 = int(round(cx0 * scale))
            sx1 = max(sx0 + 1, int(round(cx1 * scale)))

            ink_d = _rect_mean_from_integral(ink_ii, sx0, sy0, sx1, sy1)
            edge_d = _rect_mean_from_integral(edge_ii, sx0, sy0, sx1, sy1)
            core_inks.append(ink_d)
            core_edges.append(edge_d)
            raw_entries.append((r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d))

    # Step 4: Adaptive ink + edge gating (skips blank margins & empty paper, keeps sparse circuits)
    p90_ink = float(np.percentile(core_inks, 90)) if core_inks else 0.0
    p90_edge = float(np.percentile(core_edges, 90)) if core_edges else 0.0
    ink_gate = max(0.003, min(0.032, 0.10 * p90_ink))
    edge_gate = max(0.004, min(0.035, 0.11 * p90_edge))

    windows: List[TileWindow] = []
    active_count = 0
    skipped_count = 0

    for r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d in raw_entries:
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

        windows.append(
            TileWindow(
                tile_id=f"tile_r{r:02d}_c{c:02d}",
                row=r,
                col=c,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                core_x0=cx0,
                core_y0=cy0,
                core_x1=cx1,
                core_y1=cy1,
                ink_density=round(float(ink_d), 6),
                edge_density=round(float(edge_d), 6),
                active=is_active,
            )
        )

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
    """
    Construct a symbol-scale-calibrated overlapping tile plan with Keep-Core bounds
    for medium-dense schematics (1100..2200px) without full-sheet ink-gating overhead.
    """
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    min_t = max(64, int(min_tile_px))
    max_t = max(min_t, int(max_tile_px))
    est_span = max(16.0, float(estimated_symbol_px))
    if tile_size_override is not None:
        tile_size = int(min(max_t, max(min_t, int(tile_size_override))))
    else:
        raw_tile = int(round((18.0 * est_span) / 16.0)) * 16
        tile_size = int(min(max_t, max(min_t, raw_tile)))

    tw = min(tile_size, img_w)
    th = min(tile_size, img_h)
    stride_x = max(64, int(round(tw * (1.0 - eff_overlap))))
    stride_y = max(64, int(round(th * (1.0 - eff_overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    rows, cols = len(ys), len(xs)
    inset_x = int(round(tw * eff_overlap * 0.45))
    inset_y = int(round(th * eff_overlap * 0.45))

    windows: List[TileWindow] = []
    for r, y0 in enumerate(ys):
        y1 = min(img_h, y0 + th)
        cy0 = 0 if r == 0 else min(y1 - 1, y0 + inset_y)
        cy1 = img_h if r == rows - 1 else max(cy0 + 1, y1 - inset_y)
        for c, x0 in enumerate(xs):
            x1 = min(img_w, x0 + tw)
            cx0 = 0 if c == 0 else min(x1 - 1, x0 + inset_x)
            cx1 = img_w if c == cols - 1 else max(cx0 + 1, x1 - inset_x)
            windows.append(
                TileWindow(
                    tile_id=f"med_r{r:02d}_c{c:02d}",
                    row=r,
                    col=c,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    core_x0=cx0,
                    core_y0=cy0,
                    core_x1=cx1,
                    core_y1=cy1,
                    ink_density=0.1,
                    edge_density=0.1,
                    active=True,
                )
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


def _tile_centeredness(
    gx: float,
    gy: float,
    win: TileWindow,
    img_w: int,
    img_h: int,
) -> float:
    """
    Score in [0, 1] reflecting how safely interior (gx, gy) sits within ``win``.
    Outer image boundaries (x0==0, y0==0, x1==img_w, y1==img_h) are not penalized.
    """
    half_w = max(1.0, 0.5 * float(win.x1 - win.x0))
    half_h = max(1.0, 0.5 * float(win.y1 - win.y0))

    d_left = 1.0 if win.x0 <= 0 else (gx - win.x0) / half_w
    d_right = 1.0 if win.x1 >= img_w else (win.x1 - gx) / half_w
    d_top = 1.0 if win.y0 <= 0 else (gy - win.y0) / half_h
    d_bot = 1.0 if win.y1 >= img_h else (win.y1 - gy) / half_h
    return float(np.clip(min(d_left, d_right, d_top, d_bot), 0.0, 1.0))


def _align_keypoints_to_anchor(
    comp_type: str,
    anchor_kpts: Sequence[VisionKeypoint],
    cand_kpts: Sequence[VisionKeypoint],
) -> Dict[str, VisionKeypoint]:
    """
    Align a candidate detection's keypoints to the anchor's pin names.
    Handles symmetric 2-pin components (res/cap) whose p0/p1 labels may swap
    across overlapping tiles by selecting the minimum-distance pairing.
    Directed `ind` windings (p0, p1, tap1, tap2) are kept in exact named order.
    """
    if (
        comp_type in _SYMMETRIC_TWO_PIN_CLASSES
        and len(anchor_kpts) == 2
        and len(cand_kpts) == 2
    ):
        a0, a1 = anchor_kpts[0], anchor_kpts[1]
        c0, c1 = cand_kpts[0], cand_kpts[1]
        d_same = math.hypot(a0.x - c0.x, a0.y - c0.y) + math.hypot(a1.x - c1.x, a1.y - c1.y)
        d_swap = math.hypot(a0.x - c1.x, a0.y - c1.y) + math.hypot(a1.x - c0.x, a1.y - c0.y)
        if d_swap < d_same:
            return {a0.name: c1, a1.name: c0}
        return {a0.name: c0, a1.name: c1}
    return {kp.name: kp for kp in cand_kpts}


def _fuse_detection_cluster(
    cluster: Sequence[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
) -> VisionDetection:
    """
    Merge overlapping same-class detections from adjacent tiles using
    confidence * centeredness weighted box & keypoint fusion.
    """
    anchor = cluster[0]
    if len(cluster) == 1:
        return anchor.det

    w_sum = sum(c.weight for c in cluster)
    if w_sum <= 1e-9:
        return anchor.det

    fx1 = sum(c.weight * c.det.bbox[0] for c in cluster) / w_sum
    fy1 = sum(c.weight * c.det.bbox[1] for c in cluster) / w_sum
    fx2 = sum(c.weight * (c.det.bbox[0] + c.det.bbox[2]) for c in cluster) / w_sum
    fy2 = sum(c.weight * (c.det.bbox[1] + c.det.bbox[3]) for c in cluster) / w_sum

    fx1 = float(np.clip(fx1, 0.0, float(img_w)))
    fy1 = float(np.clip(fy1, 0.0, float(img_h)))
    fx2 = float(np.clip(fx2, fx1 + 1.0, float(max(img_w, 1))))
    fy2 = float(np.clip(fy2, fy1 + 1.0, float(max(img_h, 1))))

    bx = int(round(fx1))
    by = int(round(fy1))
    bw = max(1, int(round(fx2 - fx1)))
    bh = max(1, int(round(fy2 - fy1)))
    fused_bbox = (bx, by, bw, bh)
    cx = 0.5 * (fx1 + fx2)
    cy = 0.5 * (fy1 + fy2)

    # Keypoint fusion aligned to anchor pin names
    anchor_kpts = anchor.det.keypoints
    comp_type = anchor.det.comp_type
    max_kp_dist = max(18.0, 0.40 * float(max(bw, bh)))

    aligned_members = [
        (c.weight, _align_keypoints_to_anchor(comp_type, anchor_kpts, c.det.keypoints))
        for c in cluster
    ]

    fused_kpts: List[VisionKeypoint] = []
    for akp in anchor_kpts:
        kp_w_sum = 0.0
        kp_x_sum = 0.0
        kp_y_sum = 0.0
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
            if mkp.conf > kp_max_conf:
                kp_max_conf = mkp.conf

        if kp_w_sum > 1e-9:
            kx = float(np.clip(kp_x_sum / kp_w_sum, 0.0, float(img_w)))
            ky = float(np.clip(kp_y_sum / kp_w_sum, 0.0, float(img_h)))
            fused_kpts.append(
                VisionKeypoint(name=akp.name, x=kx, y=ky, conf=float(kp_max_conf))
            )
        else:
            fused_kpts.append(
                VisionKeypoint(name=akp.name, x=akp.x, y=akp.y, conf=akp.conf)
            )

    best_conf = max(c.det.confidence for c in cluster)
    rotation = infer_rotation_from_keypoints(comp_type, fused_kpts, fused_bbox)

    return VisionDetection(
        class_id=anchor.det.class_id,
        comp_type=comp_type,
        bbox=fused_bbox,
        cx=cx,
        cy=cy,
        confidence=float(best_conf),
        rotation=rotation,
        keypoints=fused_kpts,
    )


def _is_unclipped_in_tile(
    gx0: float,
    gy0: float,
    gx1: float,
    gy1: float,
    win: TileWindow,
    img_w: int,
    img_h: int,
    edge_clearance: float = 12.0,
) -> bool:
    """
    Return True if the full global bbox stays at least ``edge_clearance`` pixels
    inside every cut interior edge of ``win`` (outer sheet edges are not cut).
    """
    if win.x0 > 0 and gx0 < win.x0 + edge_clearance:
        return False
    if win.x1 < img_w and gx1 > win.x1 - edge_clearance:
        return False
    if win.y0 > 0 and gy0 < win.y0 + edge_clearance:
        return False
    if win.y1 < img_h and gy1 > win.y1 - edge_clearance:
        return False
    return True


def merge_collinear_ic_detections(
    detections: Sequence[VisionDetection],
    img_w: int,
    img_h: int,
    max_gap_px: float = 22.0,
) -> List[VisionDetection]:
    """
    Unify co-linear horizontal or vertical `ic` box fragments (e.g. a wide 750px DIP-16 IC
    that straddled a tile seam or was split across left/right halves) into ONE single `ic`
    detection without ever merging distinct adjacent ICs separated by wires/components.
    """
    ics = [d for d in detections if d.comp_type == "ic"]
    others = [d for d in detections if d.comp_type != "ic"]
    if len(ics) <= 1:
        return list(detections)

    # Precompute centers of non-IC components so two distinct ICs with a component between them never merge
    other_centers = [(o.cx, o.cy) for o in others if o.comp_type != "gnd"]

    def _has_component_in_gap(gx0: float, gy0: float, gx1: float, gy1: float) -> bool:
        if gx1 <= gx0 or gy1 <= gy0:
            return False
        for ocx, ocy in other_centers:
            if gx0 <= ocx <= gx1 and gy0 <= ocy <= gy1:
                return True
        return False

    def _can_merge(a: VisionDetection, b: VisionDetection) -> bool:
        ax0, ay0, aw, ah = a.bbox
        bx0, by0, bw, bh = b.bbox
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh

        # Case 1: Horizontal co-linear DIP fragments (same top & bottom edges)
        y_ov = max(0, min(ay1, by1) - max(ay0, by0))
        min_h = max(1.0, float(min(ah, bh)))
        if (
            y_ov / min_h >= 0.58
            and abs(ay0 - by0) <= max(38.0, 0.35 * min_h)
            and abs(ay1 - by1) <= max(38.0, 0.35 * min_h)
        ):
            h_gap = max(ax0, bx0) - min(ax1, bx1)
            if h_gap <= max_gap_px:
                if h_gap > 4.0 and _has_component_in_gap(
                    float(min(ax1, bx1)),
                    float(min(ay0, by0)),
                    float(max(ax0, bx0)),
                    float(max(ay1, by1)),
                ):
                    return False
                return True

        # Case 2: Vertical co-linear DIP fragments (same left & right edges)
        x_ov = max(0, min(ax1, bx1) - max(ax0, bx0))
        min_w = max(1.0, float(min(aw, bw)))
        if (
            x_ov / min_w >= 0.58
            and abs(ax0 - bx0) <= max(38.0, 0.35 * min_w)
            and abs(ax1 - bx1) <= max(38.0, 0.35 * min_w)
        ):
            v_gap = max(ay0, by0) - min(ay1, by1)
            if v_gap <= max_gap_px:
                if v_gap > 4.0 and _has_component_in_gap(
                    float(min(ax0, bx0)),
                    float(min(ay1, by1)),
                    float(max(ax1, bx1)),
                    float(max(ay0, by0)),
                ):
                    return False
                return True

        return False

    merged = list(ics)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = merged[i], merged[j]
                if _can_merge(a, b):
                    ax0, ay0, aw, ah = a.bbox
                    bx0, by0, bw, bh = b.bbox
                    ux0 = max(0, min(ax0, bx0))
                    uy0 = max(0, min(ay0, by0))
                    ux1 = min(img_w, max(ax0 + aw, bx0 + bw)) if img_w > 0 else max(ax0 + aw, bx0 + bw)
                    uy1 = min(img_h, max(ay0 + ah, by0 + bh)) if img_h > 0 else max(ay0 + ah, by0 + bh)
                    uw, uh = max(1, ux1 - ux0), max(1, uy1 - uy0)
                    kpts = [
                        VisionKeypoint(name="p0", x=float(ux0 + 0.1 * uw), y=float(uy0), conf=max(a.confidence, b.confidence)),
                        VisionKeypoint(name="p1", x=float(ux1 - 0.1 * uw), y=float(uy0), conf=max(a.confidence, b.confidence)),
                        VisionKeypoint(name="p2", x=float(ux1 - 0.1 * uw), y=float(uy1), conf=max(a.confidence, b.confidence)),
                        VisionKeypoint(name="p3", x=float(ux0 + 0.1 * uw), y=float(uy1), conf=max(a.confidence, b.confidence)),
                    ]
                    merged[i] = VisionDetection(
                        class_id=a.class_id,
                        comp_type="ic",
                        bbox=(ux0, uy0, uw, uh),
                        cx=0.5 * (ux0 + ux1),
                        cy=0.5 * (uy0 + uy1),
                        confidence=float(max(a.confidence, b.confidence)),
                        rotation="R0" if uw >= uh else "R90",
                        keypoints=kpts,
                    )
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break

    return others + merged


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
    _run_collinear_ic_merge: bool = True,
) -> List[VisionDetection]:
    """
    Deduplicate & fuse Keep-Core component detections across overlapping tiles
    in O(N) time using a spatial grid hash.

    When ``fallback_candidates`` (unclipped margin-zone detections from adjacent
    tiles) are provided, primaries are stitched first and a fallback is rescued
    ONLY if no stitched primary already covers it (IoU < 0.20 and center distance
    > 0.40 * max_dim).
    """
    cell = 128.0
    final_dets: List[VisionDetection] = []
    final_boxes: List[Tuple[float, float, float, float]] = []
    final_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    if candidates:
        candidates.sort(key=lambda c: c.weight, reverse=True)

        # Spatial grid for fast neighbor lookup
        grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        boxes_xyxy: List[Tuple[float, float, float, float]] = []
        for idx, cand in enumerate(candidates):
            bx, by, bw, bh = cand.det.bbox
            x1, y1, x2, y2 = float(bx), float(by), float(bx + bw), float(by + bh)
            boxes_xyxy.append((x1, y1, x2, y2))
            gx0, gy0 = int(x1 // cell), int(y1 // cell)
            gx1, gy1 = int(x2 // cell), int(y2 // cell)
            for gy in range(gy0, gy1 + 1):
                for gx in range(gx0, gx1 + 1):
                    grid[(gx, gy)].append(idx)

        # Pass 1: Same-class cross-tile weighted fusion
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
            gx0, gy0 = int(ax1 // cell), int(ay1 // cell)
            gx1, gy1 = int(ax2 // cell), int(ay2 // cell)

            neighbor_ids = set()
            for gy in range(gy0, gy1 + 1):
                for gx in range(gx0, gx1 + 1):
                    neighbor_ids.update(grid[(gx, gy)])

            for j in sorted(neighbor_ids):
                if j <= i or consumed[j]:
                    continue
                other = candidates[j]
                if other.det.class_id != anchor.det.class_id:
                    continue
                # Single-tile NMS already resolved within-tile boxes; only fuse cross-tile duplicates
                if other.tile_id in used_tiles:
                    continue
                iou = iou_xyxy(boxes_xyxy[i], boxes_xyxy[j])
                if iou >= same_class_iou:
                    consumed[j] = True
                    used_tiles.add(other.tile_id)
                    cluster.append(other)
                elif iou >= 0.18:
                    ox1, oy1, ox2, oy2 = boxes_xyxy[j]
                    o_span = max(1.0, max(ox2 - ox1, oy2 - oy1))
                    dist = math.hypot(anchor.det.cx - other.det.cx, anchor.det.cy - other.det.cy)
                    if dist <= 0.35 * min(a_span, o_span):
                        consumed[j] = True
                        used_tiles.add(other.tile_id)
                        cluster.append(other)

            fused_det = _fuse_detection_cluster(cluster, img_w, img_h)
            fused_with_weight.append((anchor.weight, fused_det))

        # Pass 2: Cross-class high-overlap deduplication
        fused_with_weight.sort(key=lambda pair: pair[0], reverse=True)

        for _, det in fused_with_weight:
            bx, by, bw, bh = det.bbox
            box = (float(bx), float(by), float(bx + bw), float(by + bh))
            gx0, gy0 = int(box[0] // cell), int(box[1] // cell)
            gx1, gy1 = int(box[2] // cell), int(box[3] // cell)

            suppressed = False
            checked = set()
            for gy in range(gy0, gy1 + 1):
                for gx in range(gx0, gx1 + 1):
                    for prev_idx in final_grid[(gx, gy)]:
                        if prev_idx in checked:
                            continue
                        checked.add(prev_idx)
                        # Keep ext_port (class 23) independent of core circuit symbols (0..21)
                        if (final_dets[prev_idx].comp_type == "ext_port") != (det.comp_type == "ext_port"):
                            continue
                        if iou_xyxy(box, final_boxes[prev_idx]) >= cross_class_iou:
                            suppressed = True
                            break
                    if suppressed:
                        break
                if suppressed:
                    break

            if suppressed:
                continue

            new_idx = len(final_dets)
            final_dets.append(det)
            final_boxes.append(box)
            for gy in range(gy0, gy1 + 1):
                for gx in range(gx0, gx1 + 1):
                    final_grid[(gx, gy)].append(new_idx)

    # Pass 3: Rescue unclipped margin-zone detections missed by the primary Keep-Core tile
    if fallback_candidates:
        uncovered_fallbacks: List[_TileDetectionCandidate] = []
        for fb in fallback_candidates:
            bx, by, bw, bh = fb.det.bbox
            fb_box = (float(bx), float(by), float(bx + bw), float(by + bh))
            fb_span = max(1.0, float(max(bw, bh)))
            gx0 = int(fb_box[0] // cell) - 1
            gy0 = int(fb_box[1] // cell) - 1
            gx1 = int(fb_box[2] // cell) + 1
            gy1 = int(fb_box[3] // cell) + 1

            covered = False
            checked = set()
            for gy in range(gy0, gy1 + 1):
                for gx in range(gx0, gx1 + 1):
                    for prev_idx in final_grid[(gx, gy)]:
                        if prev_idx in checked:
                            continue
                        checked.add(prev_idx)
                        prev_det = final_dets[prev_idx]
                        if (prev_det.comp_type == "ext_port") != (fb.det.comp_type == "ext_port"):
                            continue
                        if iou_xyxy(fb_box, final_boxes[prev_idx]) >= fallback_cover_iou:
                            covered = True
                            break
                        prev_span = max(1.0, float(max(prev_det.bbox[2], prev_det.bbox[3])))
                        dist = math.hypot(fb.det.cx - prev_det.cx, fb.det.cy - prev_det.cy)
                        if dist <= fallback_cover_dist_ratio * max(fb_span, prev_span):
                            covered = True
                            break
                    if covered:
                        break
                if covered:
                    break

            if not covered:
                uncovered_fallbacks.append(fb)

        if uncovered_fallbacks:
            rescued = _stitch_component_candidates(
                uncovered_fallbacks,
                img_w,
                img_h,
                same_class_iou=same_class_iou,
                cross_class_iou=cross_class_iou,
                fallback_candidates=None,
                _run_collinear_ic_merge=False,
            )
            final_dets.extend(rescued)

    # Pass 4: Unify any co-linear wide DIP IC fragments split across tile seams
    if _run_collinear_ic_merge:
        final_dets = merge_collinear_ic_detections(final_dets, img_w, img_h)

    return final_dets


def _cluster_tile_point_candidates(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> List[Tuple[str, float, float, float, Tuple[int, int, int, int]]]:
    """
    Deduplicate tile point candidates within ``radius_px`` using an O(N) spatial hash,
    performing weighted coordinate refinement for same-kind cross-tile duplicates.
    Returns ``(kind, x, y, confidence, bbox)`` tuples.
    """
    if not candidates:
        return []

    candidates.sort(
        key=lambda c: (c.confidence, c.centeredness),
        reverse=True,
    )
    r = max(1.0, float(radius_px))
    r2 = r * r
    cell = r

    # Each accepted cluster stores [kind, x_sum, y_sum, w_sum, best_conf, bbox, tile_ids]
    accepted: List[List[object]] = []
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for cand in candidates:
        gx = int(math.floor(cand.x / cell))
        gy = int(math.floor(cand.y / cell))

        matched_idx: Optional[int] = None
        best_d2 = r2 + 1.0
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for idx in grid[(nx, ny)]:
                    entry = accepted[idx]
                    ax = float(entry[1]) / float(entry[3])  # type: ignore[arg-type]
                    ay = float(entry[2]) / float(entry[3])  # type: ignore[arg-type]
                    d2 = (cand.x - ax) ** 2 + (cand.y - ay) ** 2
                    if d2 <= r2 and d2 < best_d2:
                        best_d2 = d2
                        matched_idx = idx

        if matched_idx is not None:
            entry = accepted[matched_idx]
            # Same-kind cross-tile duplicate -> refine position via weighted average
            if entry[0] == cand.kind and cand.tile_id not in entry[6]:  # type: ignore[operator]
                wt = cand.confidence * (0.5 + 0.5 * cand.centeredness)
                entry[1] = float(entry[1]) + wt * cand.x  # type: ignore[arg-type]
                entry[2] = float(entry[2]) + wt * cand.y  # type: ignore[arg-type]
                entry[3] = float(entry[3]) + wt  # type: ignore[arg-type]
                entry[6].add(cand.tile_id)  # type: ignore[attr-defined]
            continue

        wt0 = max(1e-4, cand.confidence * (0.5 + 0.5 * cand.centeredness))
        new_idx = len(accepted)
        accepted.append(
            [
                cand.kind,
                wt0 * cand.x,
                wt0 * cand.y,
                wt0,
                cand.confidence,
                cand.bbox,
                {cand.tile_id},
            ]
        )
        grid[(gx, gy)].append(new_idx)

    return [
        (
            str(entry[0]),
            float(entry[1]) / float(entry[3]),  # type: ignore[arg-type]
            float(entry[2]) / float(entry[3]),  # type: ignore[arg-type]
            float(entry[4]),  # type: ignore[arg-type]
            entry[5],  # type: ignore[assignment]
        )
        for entry in accepted
    ]


def _deduplicate_junctions_and_crossings(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> Tuple[List[VisionJunction], List[VisionCrossing]]:
    """
    Deduplicate junctions and crossings across overlapping tiles within ``radius_px``
    using an O(N) spatial hash, keeping mutual junction-vs-crossing exclusivity and
    performing weighted coordinate refinement for same-kind cross-tile duplicates.
    """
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
    """
    Deduplicate capacitor '+' polarity marks independently of junctions/crossings
    within ``radius_px`` using the same O(N) spatial hash + weighted refinement.
    """
    return [
        VisionCapPlus(x=px, y=py, confidence=conf, bbox=bbox)
        for _, px, py, conf, bbox in _cluster_tile_point_candidates(candidates, radius_px=radius_px)
    ]


# ---------------------------------------------------------------------------
# Public API 2: Ink-gated batched tiled inference + Keep-Core stitching
# ---------------------------------------------------------------------------


def detect_large_schematic_tiled(
    image: np.ndarray,
    detector: "VisionDetector",
    plan: Optional[LargeSheetTilePlan] = None,
    *,
    batch_size: int = 4,
    conf_threshold: Optional[float] = None,
    junction_conf_threshold: Optional[float] = None,
    crossing_conf_threshold: Optional[float] = None,
    cap_plus_conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    jc_iou_threshold: Optional[float] = None,
    jc_dedup_radius: float = 14.0,
    cap_plus_dedup_radius: Optional[float] = None,
) -> Tuple[VisionResult, LargeSheetTilePlan]:
    """
    Run auto-scaled, ink-gated batched ONNX inference over active overlapping tiles
    and stitch detections cleanly with Keep-Core filtering + class-aware weighted
    box/keypoint fusion.

    Returns:
        ``(VisionResult, LargeSheetTilePlan)`` in global native-image pixel coords.
    """
    t0 = time.perf_counter()

    if plan is None:
        plan = estimate_symbol_scale_and_plan_tiles(image, detector)

    img_h, img_w = (image.shape[:2] if image is not None and image.size > 0 else (0, 0))
    model_name = (
        detector.weights_path.name
        if hasattr(detector, "weights_path")
        else ""
    )

    if img_h == 0 or img_w == 0 or not plan.active_windows:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        empty_res = VisionResult(
            detections=[],
            junctions=[],
            crossings=[],
            cap_plus_marks=[],
            model_name=model_name,
            inference_ms=elapsed_ms,
            image_width=img_w,
            image_height=img_h,
            tiled=True,
        )
        empty_res._collinear_ics_merged = True  # type: ignore[attr-defined]
        return empty_res, plan

    active_windows = plan.active_windows
    crops = [image[w.y0 : w.y1, w.x0 : w.x1] for w in active_windows]
    extra_kwargs: Dict[str, object] = {}
    if cap_plus_conf_threshold is not None:
        extra_kwargs["cap_plus_conf_threshold"] = cap_plus_conf_threshold

    if hasattr(detector, "detect_batch"):
        tile_results = detector.detect_batch(
            crops,
            batch_size=batch_size,
            conf_threshold=conf_threshold,
            junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold,
            iou_threshold=iou_threshold,
            jc_iou_threshold=jc_iou_threshold,
            **extra_kwargs,
        )
    else:
        tile_results = [
            detector.detect(
                crop,
                conf_threshold=conf_threshold,
                junction_conf_threshold=junction_conf_threshold,
                crossing_conf_threshold=crossing_conf_threshold,
                iou_threshold=iou_threshold,
                jc_iou_threshold=jc_iou_threshold,
                force_tiling=False,
                **extra_kwargs,
            )
            for crop in crops
        ]

    if tile_results is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        empty_res = VisionResult(
            detections=[],
            junctions=[],
            crossings=[],
            cap_plus_marks=[],
            model_name=model_name,
            inference_ms=elapsed_ms,
            image_width=img_w,
            image_height=img_h,
            tiled=True,
        )
        empty_res._collinear_ics_merged = True  # type: ignore[attr-defined]
        return empty_res, plan

    comp_candidates: List[_TileDetectionCandidate] = []
    margin_fallback_candidates: List[_TileDetectionCandidate] = []
    ic_pin_candidates: List[_TileDetectionCandidate] = []
    point_candidates: List[_TilePointCandidate] = []
    cap_plus_candidates: List[_TilePointCandidate] = []
    margin_rescue_min_conf = 0.40
    margin_edge_clearance = 12.0

    for win, res in zip(active_windows, tile_results):
        if res is None:
            continue
        if not model_name and res.model_name:
            model_name = res.model_name

        ox, oy = win.x0, win.y0

        # Keep-Core primary filter + unclipped margin-zone fallback collection
        for det in res.detections:
            gcx = det.cx + ox
            gcy = det.cy + oy
            in_core = win.contains_core(gcx, gcy)
            bx, by, bw, bh = det.bbox
            gx0, gy0 = float(bx + ox), float(by + oy)
            gx1, gy1 = gx0 + float(bw), gy0 + float(bh)

            if not in_core:
                if det.confidence < margin_rescue_min_conf:
                    continue
                if not _is_unclipped_in_tile(
                    gx0, gy0, gx1, gy1, win, img_w, img_h, edge_clearance=margin_edge_clearance
                ):
                    continue
                # Only rescue margin detections whose center lies inside an active tile's core
                # (so empty skipped border strips never receive stray margin ghosts).
                if not any(aw.contains_core(gcx, gcy) for aw in active_windows):
                    continue

            global_kpts = [
                VisionKeypoint(
                    name=kp.name,
                    x=float(np.clip(kp.x + ox, 0.0, float(img_w))),
                    y=float(np.clip(kp.y + oy, 0.0, float(img_h))),
                    conf=kp.conf,
                )
                for kp in det.keypoints
            ]
            global_det = VisionDetection(
                class_id=det.class_id,
                comp_type=det.comp_type,
                bbox=(bx + ox, by + oy, bw, bh),
                cx=gcx,
                cy=gcy,
                confidence=det.confidence,
                rotation=det.rotation,
                keypoints=global_kpts,
            )
            centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
            weight = det.confidence * (0.5 + 0.5 * centered)
            cand = _TileDetectionCandidate(
                det=global_det,
                tile_id=win.tile_id,
                centeredness=centered,
                weight=weight,
            )
            if in_core:
                comp_candidates.append(cand)
            else:
                margin_fallback_candidates.append(cand)

        # Keep-Core filter for junctions
        for junc in res.junctions:
            gx = junc.x + ox
            gy = junc.y + oy
            if not win.contains_core(gx, gy):
                continue
            bx, by, bw, bh = junc.bbox
            point_candidates.append(
                _TilePointCandidate(
                    kind="junction",
                    x=gx,
                    y=gy,
                    confidence=junc.confidence,
                    bbox=(bx + ox, by + oy, bw, bh),
                    tile_id=win.tile_id,
                    centeredness=_tile_centeredness(gx, gy, win, img_w, img_h),
                )
            )

        # Keep-Core filter for IC perimeter pins (class 24)
        for ip_det in getattr(res, "ic_pins", None) or ():
            gcx = ip_det.cx + ox
            gcy = ip_det.cy + oy
            if not win.contains_core(gcx, gcy):
                continue
            bx, by, bw, bh = ip_det.bbox
            global_kpts = [
                VisionKeypoint(
                    name=kp.name,
                    x=float(np.clip(kp.x + ox, 0.0, float(img_w))),
                    y=float(np.clip(kp.y + oy, 0.0, float(img_h))),
                    conf=kp.conf,
                )
                for kp in ip_det.keypoints
            ]
            global_ip = VisionDetection(
                class_id=ip_det.class_id,
                comp_type=ip_det.comp_type,
                bbox=(bx + ox, by + oy, bw, bh),
                cx=gcx,
                cy=gcy,
                confidence=ip_det.confidence,
                rotation=ip_det.rotation,
                keypoints=global_kpts,
            )
            centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
            ic_pin_candidates.append(
                _TileDetectionCandidate(
                    det=global_ip,
                    tile_id=win.tile_id,
                    centeredness=centered,
                    weight=ip_det.confidence * (0.5 + 0.5 * centered),
                )
            )

        # Keep-Core filter for crossings
        for cross in res.crossings:
            gx = cross.x + ox
            gy = cross.y + oy
            if not win.contains_core(gx, gy):
                continue
            bx, by, bw, bh = cross.bbox
            point_candidates.append(
                _TilePointCandidate(
                    kind="crossing",
                    x=gx,
                    y=gy,
                    confidence=cross.confidence,
                    bbox=(bx + ox, by + oy, bw, bh),
                    tile_id=win.tile_id,
                    centeredness=_tile_centeredness(gx, gy, win, img_w, img_h),
                )
            )

        # Keep-Core filter for capacitor '+' polarity marks (class 22)
        for cp in getattr(res, "cap_plus_marks", None) or ():
            gx = float(cp.x) + ox
            gy = float(cp.y) + oy
            if not win.contains_core(gx, gy):
                continue
            bx, by, bw, bh = cp.bbox
            cp_conf = float(getattr(cp, "confidence", getattr(cp, "conf", 0.0)))
            cap_plus_candidates.append(
                _TilePointCandidate(
                    kind="cap_plus",
                    x=gx,
                    y=gy,
                    confidence=cp_conf,
                    bbox=(bx + ox, by + oy, bw, bh),
                    tile_id=win.tile_id,
                    centeredness=_tile_centeredness(gx, gy, win, img_w, img_h),
                )
            )

    cross_iou = (
        float(detector.cross_class_iou_threshold)
        if hasattr(detector, "cross_class_iou_threshold")
        else 0.72
    )
    stitched_detections = _stitch_component_candidates(
        comp_candidates,
        img_w,
        img_h,
        same_class_iou=0.35,
        cross_class_iou=cross_iou,
        fallback_candidates=margin_fallback_candidates,
    )
    stitched_junctions, stitched_crossings = _deduplicate_junctions_and_crossings(
        point_candidates,
        radius_px=jc_dedup_radius,
    )
    cp_radius = float(jc_dedup_radius if cap_plus_dedup_radius is None else cap_plus_dedup_radius)
    stitched_cap_plus = _deduplicate_cap_plus_marks(
        cap_plus_candidates,
        radius_px=cp_radius,
    )

    stitched_ic_pins: List[VisionDetection] = []
    if ic_pin_candidates:
        ic_pin_candidates.sort(key=lambda c: c.weight, reverse=True)
        accepted_ip_pts: List[Tuple[float, float]] = []
        ip_min_d = float(getattr(detector, "ic_pin_min_dist_px", 6.0))
        ip_min_d2 = ip_min_d * ip_min_d
        ip_iou_thr = float(getattr(detector, "ic_pin_iou_threshold", 0.35))
        for cand in ic_pin_candidates:
            d = cand.det
            pin_kp = next((kp for kp in d.keypoints if kp.name == "pin" and kp.conf >= 0.25), None)
            px_r = pin_kp.x if pin_kp is not None else d.cx
            py_r = pin_kp.y if pin_kp is not None else d.cy
            if any((px_r - ax) ** 2 + (py_r - ay) ** 2 < ip_min_d2 for ax, ay in accepted_ip_pts):
                continue
            if any(iou_xyxy(d.bbox_xyxy, prev.bbox_xyxy) > ip_iou_thr for prev in stitched_ic_pins):
                continue
            accepted_ip_pts.append((px_r, py_r))
            stitched_ic_pins.append(d)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stitched_res = VisionResult(
        detections=stitched_detections,
        junctions=stitched_junctions,
        crossings=stitched_crossings,
        cap_plus_marks=stitched_cap_plus,
        ic_pins=stitched_ic_pins,
        model_name=model_name,
        inference_ms=elapsed_ms,
        image_width=img_w,
        image_height=img_h,
        tiled=True,
    )
    stitched_res._collinear_ics_merged = True  # type: ignore[attr-defined]
    return stitched_res, plan


# ---------------------------------------------------------------------------
# Public API 3: Non-circuit block detection (title blocks, switch/legend tables)
# ---------------------------------------------------------------------------


def _merge_adjacent_rects(
    rects: Sequence[Tuple[int, int, int, int]],
    gap_px: int = 32,
) -> List[Tuple[int, int, int, int]]:
    """Merge touching/overlapping axis-aligned (x0, y0, x1, y1) rectangles cleanly."""
    if not rects:
        return []

    # Pass 1: Horizontal merge for same-band rows.
    # Sort by x0 before y1 and require symmetric interval adjacency (x0 <= px1+gap AND px0 <= x1+gap)
    # so a right-side trimmed tile (y1 slightly smaller) can NEVER merge across the full sheet with x0=0.
    cur = list(rects)
    changed = True
    while changed:
        changed = False
        cur.sort(key=lambda r: (r[1], r[0], r[3]))
        merged_h: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in cur:
            merged = False
            for i in range(len(merged_h) - 1, -1, -1):
                px0, py0, px1, py1 = merged_h[i]
                if y0 - py0 > 4:
                    break
                if (
                    abs(y0 - py0) <= 4
                    and abs(y1 - py1) <= 4
                    and x0 <= px1 + gap_px
                    and px0 <= x1 + gap_px
                ):
                    merged_h[i] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
                    merged = True
                    changed = True
                    break
            if not merged:
                merged_h.append((x0, y0, x1, y1))
        cur = merged_h

    # Pass 2: Vertical merge for aligned columns (same symmetric adjacency guard).
    changed = True
    while changed:
        changed = False
        cur.sort(key=lambda r: (r[0], r[1], r[2]))
        merged_v: List[Tuple[int, int, int, int]] = []
        for x0, y0, x1, y1 in cur:
            merged = False
            for i in range(len(merged_v) - 1, -1, -1):
                px0, py0, px1, py1 = merged_v[i]
                if x0 - px0 > 4:
                    break
                if (
                    abs(x0 - px0) <= 4
                    and abs(x1 - px1) <= 4
                    and y0 <= py1 + gap_px
                    and py0 <= y1 + gap_px
                ):
                    merged_v[i] = (min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1))
                    merged = True
                    changed = True
                    break
            if not merged:
                merged_v.append((x0, y0, x1, y1))
        cur = merged_v

    cur.sort(key=lambda r: (r[1], r[0]))
    return cur


def detect_non_circuit_blocks(
    plan: LargeSheetTilePlan,
    vision_res: VisionResult,
    *,
    min_ink_density: Optional[float] = None,
    component_pad_px: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """
    Identify high-ink active tiles/regions containing 0 detected components
    (e.g. title blocks, switch legend tables, resistor notes blocks) so local OCR
    skips them and never floods schematic annotation with legend text.

    Returns:
        List of axis-aligned ``(x0, y0, x1, y1)`` rectangles in global native coords.
    """
    active_wins = plan.active_windows
    if not active_wins:
        return []

    if min_ink_density is None:
        med_ink = float(np.median([w.ink_density for w in active_wins]))
        ink_thr = max(0.03, min(0.055, 0.20 * med_ink))
    else:
        ink_thr = float(min_ink_density)

    if component_pad_px is None:
        pad = max(24, int(round(max(40.0, plan.estimated_symbol_px) * 0.55)))
    else:
        pad = max(0, int(component_pad_px))

    # Precompute detection xyxy boxes
    det_boxes: List[Tuple[float, float, float, float, float, float]] = []
    for det in vision_res.detections:
        bx, by, bw, bh = det.bbox
        det_boxes.append((float(bx), float(by), float(bx + bw), float(by + bh), det.cx, det.cy))

    raw_blocks: List[Tuple[int, int, int, int]] = []

    for win in active_wins:
        if win.ink_density < ink_thr:
            continue

        cx0, cy0, cx1, cy1 = win.core_x0, win.core_y0, win.core_x1, win.core_y1

        # Reject if any detected component overlaps this tile's Keep-Core
        has_component = False
        for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes:
            if cx0 <= dcx <= cx1 and cy0 <= dcy <= cy1:
                has_component = True
                break
            if dx0 < cx1 and dx1 > cx0 and dy0 < cy1 and dy1 > cy0:
                has_component = True
                break
        if has_component:
            continue

        # Trim block edges slightly away from any component lying right outside the core
        # so nearby component RefDes/value labels are never masked out.
        rx0, ry0, rx1, ry1 = cx0, cy0, cx1, cy1
        if pad > 0:
            for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes:
                ex0, ey0, ex1, ey1 = dx0 - pad, dy0 - pad, dx1 + pad, dy1 + pad
                if ex0 >= rx1 or ex1 <= rx0 or ey0 >= ry1 or ey1 <= ry0:
                    continue
                # Trim only the closest intruding side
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
    "detect_large_schematic_tiled",
    "detect_non_circuit_blocks",
    "estimate_symbol_scale_and_plan_tiles",
    "merge_collinear_ic_detections",
]
