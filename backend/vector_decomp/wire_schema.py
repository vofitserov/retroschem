"""
Shared wire-tracing data structures, component body masks, GND validation,
and the plug-in `WireCostField` + analytical soft-cost provider for Wire Tracer V2.

Re-exports the canonical dataclasses and mask builders from `wire_mask.py` so
identity equality (`wire_schema.GraphTraceResult is wire_mask.GraphTraceResult`)
holds across both V1 and V2 during side-by-side A/B rollout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..common.color import non_neutral_ink_mask
from ..common.scale import param as _sp, px as _spx
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_mask import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    _CroppedMask,
    _DIR_VECS,
    _IntUnionFind,
    _MaskLike,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _VISION_PIN_TO_LTSPICE,
    _best_nearby_conf,
    _build_component_body_masks,
    _build_dot_ink_mask,
    _build_gnd_seed_mask,
    _classify_4way_intersection,
    _extract_runs_from_axis_mask,
    _fill_small_pinholes,
    _find_local_dt_peak,
    _gnd_anchor_px,
    _infer_2pin_is_horiz,
    _is_3pin_crystal,
    _is_global_rail_flag_name,
    _is_on_border_track,
    _is_tapped_coil,
    _is_valid_gnd_element,
    _line_hits_mask,
    _line_ink_fraction,
    _max_zero_run,
    _measure_continuous_arm_halfwidths,
    _normalize_xyc_list,
    _strip_bezel_frames,
    _vg_border_tracks,
)
from .wire_repair import detect_dotted_dashed_outlines


# ---------------------------------------------------------------------------
# Unified Plug-In Cost Field (Stage 1 Analytical & Stage 3 Neural)
# ---------------------------------------------------------------------------

_INF_COST: float = 1e4
_BODY_COST: float = 1e5
_HALO_COST: float = 25.0
_OCR_BRIDGE_COST: float = 3.5


@dataclass
class WireCostField:
    """Lattice-resolution soft traversal costs and topology priors for Wire Tracer V2.

    Stage 1 constructs this analytically via `build_analytical_wire_cost_field(...)`.
    Stage 3 drops in neural predictions from `wire_field.onnx` with the exact same
    core fields (`cost_h`, `cost_v`, `cost_d`, `p_junc`, `p_cross`, `ink_support`,
    `text_mask_lat`, `comp_body_lat`, `origin_hw`, `stride`).
    """

    cost_h: np.ndarray            # (lh, lw) float32
    cost_v: np.ndarray            # (lh, lw) float32
    cost_d: np.ndarray            # (lh, lw) float32
    p_junc: np.ndarray            # (lh, lw) float32 in [0, 1]
    p_cross: np.ndarray           # (lh, lw) float32 in [0, 1]
    ink_support: np.ndarray       # (lh, lw) float32 in [0, 1]
    text_mask_lat: np.ndarray     # (lh, lw) bool
    comp_body_lat: np.ndarray     # (lh, lw) bool
    origin_hw: Tuple[int, int]
    stride: int

    # Optional auxiliary fields populated by analytical builder (None for pure-neural callers)
    blocked_lat: Optional[np.ndarray] = None
    seam_h_cost: Optional[np.ndarray] = None
    seam_v_cost: Optional[np.ndarray] = None
    diag_zone_lat: Optional[np.ndarray] = None
    crossing_zones: List[Tuple[int, int, int, int]] = field(default_factory=list)
    junction_priors: List[Tuple[float, float, int, str]] = field(default_factory=list)
    crossing_priors: List[Tuple[float, float, str]] = field(default_factory=list)
    solid_bin: Optional[np.ndarray] = None
    ink_px: Optional[np.ndarray] = None
    raw_dark_px: Optional[np.ndarray] = None
    text_box_px: Optional[np.ndarray] = None
    blocked_px: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.cost_h.shape[0]), int(self.cost_h.shape[1]))


# ---------------------------------------------------------------------------
# Lattice Coordinate & Pooling Helpers
# ---------------------------------------------------------------------------

def compute_lattice_stride(stroke_w: float) -> int:
    """Choose lattice stride in `[2, 4]` matching wire stroke thickness."""
    return max(2, min(4, int(round(float(stroke_w) * 0.85))))


def px_to_lat(x: float, y: float, stride: int, lh: int, lw: int) -> Tuple[int, int]:
    """Map full-resolution pixel `(x, y)` to clamped lattice `(r, c)`."""
    r = int(y) // stride
    c = int(x) // stride
    if r < 0:
        r = 0
    elif r >= lh:
        r = lh - 1
    if c < 0:
        c = 0
    elif c >= lw:
        c = lw - 1
    return r, c


def lat_to_px(r: int, c: int, stride: int, h: int, w: int) -> Tuple[float, float]:
    """Map lattice `(r, c)` to full-resolution pixel block center `(x, y)`."""
    off = 0.5 * (stride - 1)
    x = min(float(w - 1), float(c * stride) + off)
    y = min(float(h - 1), float(r * stride) + off)
    return x, y


def _pad_to_stride(arr: np.ndarray, stride: int, pad_val: Any = 0) -> np.ndarray:
    h, w = arr.shape[:2]
    ph = (stride - (h % stride)) % stride
    pw = (stride - (w % stride)) % stride
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, ph), (0, pw)), mode="constant", constant_values=pad_val)


def _block_max_2d(arr: np.ndarray, stride: int) -> np.ndarray:
    """Fast vectorized `(lh, lw)` block-max downsampling by `stride`."""
    padded = _pad_to_stride(arr, stride, pad_val=0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    return padded.reshape(lh, stride, lw, stride).max(axis=(1, 3))


def _ink_to_cost_and_support(
    ink: np.ndarray,
    *,
    strong_thr: float = 0.72,
    faint_thr: float = 0.24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map neutral ink darkness in `[0, 1]` -> `(cost, support)` arrays.

    - Strong dark ink (`>= strong_thr`): `cost = 1.0`, `support = 1.0`
    - Faint / anti-aliased ink (`faint_thr .. strong_thr`): smooth ramp
      `cost = 8.0 .. 1.0`, `support = 0.25 .. 0.95`
    - Background (`< faint_thr`): `cost = _INF_COST`, `support = 0.0`
    """
    cost = np.full(ink.shape, _INF_COST, dtype=np.float32)
    support = np.zeros(ink.shape, dtype=np.float32)

    strong = ink >= strong_thr
    cost[strong] = 1.0
    support[strong] = 1.0

    faint = (ink >= faint_thr) & (~strong)
    if np.any(faint):
        t = (ink[faint] - faint_thr) / max(1e-4, strong_thr - faint_thr)
        cost[faint] = (8.0 - 7.0 * t).astype(np.float32)
        support[faint] = (0.25 + 0.70 * t).astype(np.float32)
    return cost, support


def _compute_bezel_mask(solid_bin: np.ndarray, comp_body_mask: np.ndarray, stroke_w: float) -> np.ndarray:
    """Detect heavy mechanical bezel frames without mutating `solid_bin`."""
    probe = solid_bin.copy()
    probe[comp_body_mask > 0] = 0
    before = probe > 0
    _strip_bezel_frames(probe, stroke_w)
    return before & (probe == 0)


def _build_text_box_mask(
    h: int,
    w: int,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
) -> np.ndarray:
    """Boolean pixel mask of OCR text boxes (`refdes`/`value`/`part_number`/`other`/`net`)."""
    mask = np.zeros((h, w), dtype=np.bool_)
    if not ocr_tokens:
        return mask
    for tok in ocr_tokens:
        if tok.role not in ("refdes", "value", "part_number", "other", "net"):
            continue
        tx, ty, tw, th = (int(v) for v in tok.bbox)
        # Skip degenerate slivers and giant title-block frames
        if tw < 6 or th < 6 or tw > 260 or th > 160:
            continue
        x0 = max(0, tx)
        y0 = max(0, ty)
        x1 = min(w, tx + tw)
        y1 = min(h, ty + th)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _is_diagonal_element(el: DetectedElement) -> bool:
    """Return True if a diode/zener is oriented diagonally (~45 deg bridge arm)."""
    if (el.annotations or {}).get("diagonal_bridge_diode"):
        return True
    pts = [(float(p["x"]), float(p["y"])) for p in (el.ports or ()) if "x" in p and "y" in p]
    if len(pts) >= 2:
        dx = abs(pts[1][0] - pts[0][0])
        dy = abs(pts[1][1] - pts[0][1])
        if max(dx, dy) >= 10.0 and min(dx, dy) >= 0.35 * max(dx, dy):
            return True
    return False


def _build_diag_zone_mask(
    h: int,
    w: int,
    comp_elements: Sequence[DetectedElement],
    stride: int,
    lh: int,
    lw: int,
) -> np.ndarray:
    """Lattice boolean mask tight around BJT/FET rims and 45-deg tilted diodes.

    Strictly avoids orthogonal H/V diodes, rotary switches, terminal posts, and
    distant neighboring wires/resistors so diagonal edges never short parallel
    orthogonal rails or bypass crossing armpits.
    """
    zone = np.zeros((lh, lw), dtype=np.bool_)
    for el in comp_elements:
        ct = el.comp_type
        if ct in _TRANSISTOR_TYPES:
            pad = max(6, min(14, int(round(0.14 * max(el.bbox[2], el.bbox[3])))))
        elif ct in ("diode", "zener") and _is_diagonal_element(el):
            pad = max(12, min(22, int(round(0.38 * max(el.bbox[2], el.bbox[3])))))
        else:
            continue
        bx, by, bw, bh = el.bbox
        r0, c0 = px_to_lat(bx - pad, by - pad, stride, lh, lw)
        r1, c1 = px_to_lat(bx + bw + pad, by + bh + pad, stride, lh, lw)
        zone[r0 : r1 + 1, c0 : c1 + 1] = True
    return zone


def _detect_hv_crossings_and_junctions(
    solid_bin: np.ndarray,
    dt: np.ndarray,
    dot_bin: Optional[np.ndarray],
    dt_dot: Optional[np.ndarray],
    comp_body_mask: np.ndarray,
    blocked_px: np.ndarray,
    stroke_w: float,
    stride: int,
    y_juncs: Sequence[Tuple[float, float, float]],
    y_cross: Sequence[Tuple[float, float, float]],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, int, str]],
    List[Tuple[float, float, str]],
]:
    """Non-destructive 4-arm crossing & junction prior builder at lattice resolution.

    Combines YOLO `yolo_junctions`/`yolo_crossings` with fast local DT + 4-armpit
    pixel analysis on candidate HxV intersections (without eroding or deleting any
    wires from the tracing graph!).
    """
    h, w = solid_bin.shape[:2]
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride
    p_junc = np.zeros((lh, lw), dtype=np.float32)
    p_cross = np.zeros((lh, lw), dtype=np.float32)
    crossing_zones: List[Tuple[int, int, int, int]] = []
    junction_priors: List[Tuple[float, float, int, str]] = []
    crossing_priors: List[Tuple[float, float, str]] = []

    # Read-only directional axis run extraction SOLELY to enumerate every individual
    # H x V crossing candidate with its true wire half-width (never erodes or removes
    # any pixel from the actual tracing cost field!).
    # Run primary `k_arm` FIRST so thick stubs never fuse long buses past `max_bus_t`,
    # then run a supplementary short-run `k_cand` pass ONLY for short-segment crossings
    # (e.g. 20-35px wires between a dot and a coil tap) not already covered!
    wire_clean = np.where((solid_bin > 0) & (comp_body_mask == 0) & (~blocked_px), 255, 0).astype(np.uint8)
    k_arm = max(
        int(_spx("trace_min_run_floor")),
        min(int(_spx("trace_min_run_cap")), int(round(stroke_w * _sp("trace_min_run_k")))),
    )
    k_cand = max(12, min(20, int(round(stroke_w * 4.5))))
    max_bus_t = max(int(_spx("trace_max_bus_floor")), int(round(stroke_w * _sp("trace_max_bus_k"))))
    int_tol = max(_spx("trace_int_tol_floor"), stroke_w * _sp("trace_int_tol_k"))
    # Candidate tuples: (ix, iy, h_hw, v_hw, hx0, hx1, vy0, vy1)
    cand_pts: List[Tuple[int, int, float, float, float, float, float, float]] = []
    fallback_hw = max(0.8, 0.5 * stroke_w)
    dedup_r2 = float(max(7, int(round(stroke_w * 3.0)))) ** 2

    from bisect import bisect_left, bisect_right

    def _append_axis_candidates(k_len: int, dedup_existing: bool) -> None:
        if h <= k_len or w <= k_len or not np.any(wire_clean):
            return
        h_open = cv2.morphologyEx(
            wire_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        )
        h_open = cv2.morphologyEx(h_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1)))
        v_open = cv2.morphologyEx(
            wire_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
        )
        v_open = cv2.morphologyEx(v_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)))
        h_runs, next_id = _extract_runs_from_axis_mask(h_open, "H", k_len, max_bus_t, [], 0, stroke_w=stroke_w)
        v_runs, _ = _extract_runs_from_axis_mask(v_open, "V", k_len, max_bus_t, [], next_id, stroke_w=stroke_w)

        if not dedup_existing:
            # Also catch edge-hugging thick border bars (e.g. y <= 8 on cropped tiles) so vertical
            # wires terminating into a cropped tile-edge rail are classified as boundary-clipped crossings!
            for edge_y0, edge_y1 in ((0, min(h, 14)), (max(0, h - 14), h)):
                if edge_y1 > edge_y0 and np.any(h_open[edge_y0:edge_y1, :]):
                    n_ec, _, st_e, ce_e = cv2.connectedComponentsWithStats(h_open[edge_y0:edge_y1, :], connectivity=8)
                    for cid in range(1, n_ec):
                        ew = int(st_e[cid, cv2.CC_STAT_WIDTH])
                        eh = int(st_e[cid, cv2.CC_STAT_HEIGHT])
                        if ew >= k_len and eh <= max_bus_t:
                            ex0 = float(st_e[cid, cv2.CC_STAT_LEFT])
                            eyc = float(edge_y0) + float(ce_e[cid][1])
                            if not any(abs(hs.y1 - eyc) <= 4.0 and min(hs.x2, ex0 + ew) > max(hs.x1, ex0) for hs in h_runs):
                                h_runs.append(TraceSegment(-1, "H", ex0, eyc, ex0 + ew - 1.0, eyc, max(0.5, 0.5 * eh)))

        v_runs.sort(key=lambda seg: seg.x1)
        v_xs = [seg.x1 for seg in v_runs]
        for hs in h_runs:
            hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            hy = hs.y1
            lo_v = bisect_left(v_xs, hx0 - int_tol)
            hi_v = bisect_right(v_xs, hx1 + int_tol)
            for vs in v_runs[lo_v:hi_v]:
                vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                vx = vs.x1
                if not (vy0 - int_tol <= hy <= vy1 + int_tol):
                    continue
                ix, iy = int(round(vx)), int(round(hy))
                if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
                    continue
                if dedup_existing and any((ix - cx) * (ix - cx) + (iy - cy) * (iy - cy) <= dedup_r2 for cx, cy, *_ in cand_pts):
                    continue
                chk_r = max(2, int(math.ceil(max(hs.hw, vs.hw))) + 1)
                if not np.any(
                    solid_bin[max(0, iy - chk_r) : min(h, iy + chk_r + 1), max(0, ix - chk_r) : min(w, ix + chk_r + 1)] > 0
                ):
                    continue
                cand_pts.append((ix, iy, hs.hw, vs.hw, hx0, hx1, vy0, vy1))

    _append_axis_candidates(k_arm, dedup_existing=False)
    if k_cand < k_arm:
        _append_axis_candidates(k_cand, dedup_existing=True)

    # Add YOLO crossing & junction candidates not already covered
    for pts_src in (y_cross, y_juncs):
        for fx, fy, conf in pts_src:
            if conf < 0.25:
                continue
            ix, iy = int(round(fx)), int(round(fy))
            if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
                continue
            if any((ix - cx) * (ix - cx) + (iy - cy) * (iy - cy) <= dedup_r2 for cx, cy, *_ in cand_pts):
                continue
            cand_pts.append((ix, iy, fallback_hw, fallback_hw, float(ix), float(ix), float(iy), float(iy)))

    search_r = max(4, int(round(stroke_w * 1.6)))
    arm_span = max(7, int(round(stroke_w * 2.5)))

    def _has_arm(
        px: int, py: int, dx0: int, dx1: int, dy0: int, dy1: int, is_h_arm: bool, arm_dir: int, arm_hw: float
    ) -> bool:
        xa, xb = max(0, min(w, px + dx0)), max(0, min(w, px + dx1))
        ya, yb = max(0, min(h, py + dy0)), max(0, min(h, py + dy1))
        if xb <= xa or yb <= ya:
            return False
        axis = 0 if is_h_arm else 1
        if float(np.mean(np.any(solid_bin[ya:yb, xa:xb] > 0, axis=axis))) < 0.55:
            return False
        c_pad = max(2, int(math.ceil(arm_hw)) + 1)
        if is_h_arm:
            cy0, cy1 = max(0, py - c_pad), min(h, py + c_pad + 1)
            cx0 = max(0, min(px, xb - 1)) if arm_dir > 0 else max(0, xa)
            cx1 = min(w, max(px + 1, xb)) if arm_dir > 0 else min(w, px + 1)
        else:
            cx0, cx1 = max(0, px - c_pad), min(w, px + c_pad + 1)
            cy0 = max(0, min(py, yb - 1)) if arm_dir > 0 else max(0, ya)
            cy1 = min(h, max(py + 1, yb)) if arm_dir > 0 else min(h, py + 1)
        if cx1 > cx0 and cy1 > cy0:
            if _max_zero_run(np.any(solid_bin[cy0:cy1, cx0:cx1] > 0, axis=axis)) >= 3:
                return False
        return True

    def _arms_share_track(
        px: int,
        py: int,
        arm_s: int,
        arm_e: int,
        cpad: int,
        is_h: bool,
        dilate_1px: bool = False,
    ) -> bool:
        """Return True iff the two opposing arms share at least one aligned track
        (row for H-arms, column for V-arms) carrying continuous wire ink (>=40% fill).
        Immune to nearby parallel wires or T-branches while rejecting offset double-Ts."""
        span_end = min(arm_e, arm_s + 10)
        if is_h:
            ya, yb = max(0, py - cpad), min(h, py + cpad + 1)
            xa0, xa1 = max(0, px - span_end), max(0, px - arm_s + 1)
            xb0, xb1 = min(w, px + arm_s), min(w, px + span_end + 1)
            if yb <= ya or xa1 <= xa0 or xb1 <= xb0:
                return True
            fa = (solid_bin[ya:yb, xa0:xa1] > 0).mean(axis=1) >= 0.40
            fb = (solid_bin[ya:yb, xb0:xb1] > 0).mean(axis=1) >= 0.40
        else:
            xa, xb = max(0, px - cpad), min(w, px + cpad + 1)
            ya0, ya1 = max(0, py - span_end), max(0, py - arm_s + 1)
            yb0, yb1 = min(h, py + arm_s), min(h, py + span_end + 1)
            if xb <= xa or ya1 <= ya0 or yb1 <= yb0:
                return True
            fa = (solid_bin[ya0:ya1, xa:xb] > 0).mean(axis=0) >= 0.40
            fb = (solid_bin[yb0:yb1, xa:xb] > 0).mean(axis=0) >= 0.40
        if not np.any(fa) or not np.any(fb):
            return True
        if dilate_1px and fb.size >= 2:
            fb_d = fb.copy()
            fb_d[:-1] |= fb[1:]
            fb_d[1:] |= fb[:-1]
            return bool(np.any(fa & fb_d))
        return bool(np.any(fa & fb))

    thin_wire = stroke_w <= 2.2

    # Prioritize main wire crossings (longest min(h_len, v_len)) before tiny stubs
    # so a small stub offset by 2-3px can never claim `visited_peaks` ahead of a true
    # H x V crossing (e.g. thick bus crossed by thin vertical wire)!
    cand_pts.sort(key=lambda t: min(t[5] - t[4], t[7] - t[6]), reverse=True)

    visited_peaks: List[Tuple[int, int]] = []
    for ix, iy, hs_hw, vs_hw, hx0, hx1, vy0, vy1 in cand_pts:
        px, py, r_peak = _find_local_dt_peak(dt, ix, iy, search_r=search_r)
        if r_peak < 0.5:
            continue
        if comp_body_mask[py, px] > 0 or blocked_px[py, px]:
            continue
        if any((px - vx) * (px - vx) + (py - vy) * (py - vy) <= 16 for vx, vy in visited_peaks):
            continue

        cap_h = max(hs_hw + 1.5, 5.5)
        cap_v = max(vs_hw + 1.5, 5.5)
        d_sample = max(9, int(math.ceil(r_peak)) + 5, int(round(max(hs_hw, vs_hw) * 2.2)) + 5)
        h_top, h_bot = _measure_continuous_arm_halfwidths(solid_bin, px, py, True, d_sample, hs_hw)
        v_left, v_right = _measure_continuous_arm_halfwidths(solid_bin, px, py, False, d_sample, vs_hw)
        h_top, h_bot = min(h_top, cap_h), min(h_bot, cap_h)
        v_left, v_right = min(v_left, cap_v), min(v_right, cap_v)
        h_hw = max(0.5, 0.5 * (h_top + h_bot))
        v_hw = max(0.5, 0.5 * (v_left + v_right))

        dot_clear = int(math.ceil(r_peak)) + 2
        arm_s_h = max(4, int(math.ceil(max(v_left, v_right))) + 2, dot_clear)
        arm_s_v = max(4, int(math.ceil(max(h_top, h_bot))) + 2, dot_clear)
        arm_e_h, arm_e_v = arm_s_h + arm_span, arm_s_v + arm_span
        pad_h = max(1, int(math.ceil(max(h_top, h_bot))) + 1)
        pad_v = max(1, int(math.ceil(max(v_left, v_right))) + 1)

        arm_l = (hx0 <= ix - arm_s_h - 1) or _has_arm(px, py, -arm_e_h, -arm_s_h + 1, -pad_h, pad_h + 1, True, -1, h_hw)
        arm_r = (hx1 >= ix + arm_s_h + 1) or _has_arm(px, py, arm_s_h, arm_e_h + 1, -pad_h, pad_h + 1, True, 1, h_hw)
        arm_u = (vy0 <= iy - arm_s_v - 1) or _has_arm(px, py, -pad_v, pad_v + 1, -arm_e_v, -arm_s_v + 1, False, -1, v_hw)
        arm_d = (vy1 >= iy + arm_s_v + 1) or _has_arm(px, py, -pad_v, pad_v + 1, arm_s_v, arm_e_v + 1, False, 1, v_hw)
        n_arms = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)

        boundary_clipped_tee = (n_arms == 3) and (
            ((not arm_u) and py <= max(arm_s_v, 10))
            or ((not arm_d) and py >= h - 1 - max(arm_s_v, 10))
            or ((not arm_l) and px <= max(arm_s_h, 10))
            or ((not arm_r) and px >= w - 1 - max(arm_s_h, 10))
        )

        if n_arms >= 4 or boundary_clipped_tee:
            visited_peaks.append((px, py))
            if dot_bin is not None and dt_dot is not None:
                d_px, d_py, d_rp = _find_local_dt_peak(dt_dot, ix, iy, search_r=search_r)
                if d_rp >= 1.0:
                    d_samp = max(9, int(math.ceil(d_rp)) + 5, int(round(max(hs_hw, vs_hw) * 2.2)) + 5)
                    d_ht, d_hb = _measure_continuous_arm_halfwidths(
                        dot_bin, d_px, d_py, True, d_samp, min(hs_hw, 3.0)
                    )
                    d_vl, d_vr = _measure_continuous_arm_halfwidths(
                        dot_bin, d_px, d_py, False, d_samp, min(vs_hw, 3.0)
                    )
                    d_ht, d_hb = min(d_ht, cap_h), min(d_hb, cap_h)
                    d_vl, d_vr = min(d_vl, cap_v), min(d_vr, cap_v)
                    is_junc, src_tag = _classify_4way_intersection(
                        dot_bin, d_px, d_py, d_rp, d_ht, d_hb, d_vl, d_vr, stroke_w, y_juncs, y_cross
                    )
                else:
                    is_junc, src_tag = _classify_4way_intersection(
                        solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, y_juncs, y_cross
                    )
            else:
                is_junc, src_tag = _classify_4way_intersection(
                    solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, y_juncs, y_cross
                )

            if is_junc:
                jr = max(int(math.ceil(r_peak)) + 1, stride + 1)
                r0, c0 = px_to_lat(px - jr, py - jr, stride, lh, lw)
                r1, c1 = px_to_lat(px + jr, py + jr, stride, lh, lw)
                p_junc[r0 : r1 + 1, c0 : c1 + 1] = 1.0
                junction_priors.append((float(px), float(py), n_arms, src_tag))
            else:
                # Verify opposing arms share an aligned wire track before stamping an
                # insulated 4-way crossing barrier! Two offset T-junctions / Z-jogs have
                # disjoint opposing arms (zero shared row/col) and are NEVER bare crossings.
                arms_aligned = True
                if src_tag != "yolo_crossing":
                    cpad_h = pad_h + 2
                    cpad_v = pad_v + 2
                    if arm_l and arm_r and not _arms_share_track(px, py, arm_s_h, arm_e_h, cpad_h, True, dilate_1px=thin_wire):
                        arms_aligned = False
                    if arms_aligned and arm_u and arm_d and not _arms_share_track(px, py, arm_s_v, arm_e_v, cpad_v, False, dilate_1px=thin_wire):
                        arms_aligned = False
                if not arms_aligned:
                    continue
                # Cover full H & V wire band width + 1 lattice cell margin so H<->V switch
                # cannot leak anywhere inside the crossing intersection!
                rx_z = max(int(math.ceil(max(v_left, v_right))) + stride + 1, stride + 2, 4)
                ry_z = max(int(math.ceil(max(h_top, h_bot))) + stride + 1, stride + 2, 4)
                r0, c0 = px_to_lat(ix - rx_z, iy - ry_z, stride, lh, lw)
                r1, c1 = px_to_lat(ix + rx_z, iy + ry_z, stride, lh, lw)
                p_cross[r0 : r1 + 1, c0 : c1 + 1] = 1.0
                crossing_zones.append((ix, iy, rx_z, ry_z))
                crossing_priors.append((float(ix), float(iy), src_tag))
        elif n_arms == 3:
            visited_peaks.append((px, py))
            # Stamp T-junction only at its single center lattice cell (0.7) so it never
            # wipes out an adjacent bare 4-way crossing zone!
            rt, ct = px_to_lat(px, py, stride, lh, lw)
            p_junc[rt, ct] = max(float(p_junc[rt, ct]), 0.7)
            junction_priors.append((float(px), float(py), 3, "tee"))

    # Any high-confidence YOLO crossing not yet stamped (e.g. slightly faded arm)
    for fx, fy, conf in y_cross:
        if conf < 0.55:
            continue
        ix, iy = int(round(fx)), int(round(fy))
        if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
            continue
        if any(math.hypot(fx - jx, fy - jy) <= max(8.0, stroke_w * 3.5) for jx, jy, _, _ in junction_priors):
            continue
        if any(math.hypot(fx - cx, fy - cy) <= max(8.0, stroke_w * 3.5) for cx, cy, _ in crossing_priors):
            continue
        rx_z = max(int(round(stroke_w * 1.5)) + stride + 1, stride + 2, 4)
        ry_z = rx_z
        r0, c0 = px_to_lat(ix - rx_z, iy - ry_z, stride, lh, lw)
        r1, c1 = px_to_lat(ix + rx_z, iy + ry_z, stride, lh, lw)
        p_cross[r0 : r1 + 1, c0 : c1 + 1] = 1.0
        crossing_zones.append((ix, iy, rx_z, ry_z))
        crossing_priors.append((float(ix), float(iy), "yolo_crossing"))

    # Only confirmed 4-way solid DOT junctions (p_junc >= 0.95) override p_cross;
    # a nearby 3-arm tee (0.7) must NEVER erase a bare 4-way crossing barrier!
    p_cross[p_junc >= 0.95] = 0.0
    p_junc[(p_cross > 0.5) & (p_junc < 0.95)] = 0.0
    return p_junc, p_cross, crossing_zones, junction_priors, crossing_priors


def _compute_seam_costs(
    ink_px: np.ndarray,
    text_mask_lat: np.ndarray,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel-level seam continuity across adjacent lattice cell boundaries.

    Prevents closely spaced parallel wires (separated by >= 1 white pixel right
    on a lattice boundary) from leaking across the seam at `cost = 1.0`.
    """
    padded = _pad_to_stride(ink_px, stride, pad_val=0.0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    ph, pw = padded.shape

    # Horizontal seams between col-block c and c+1 -> shape (lh, lw - 1)
    if lw >= 2:
        col_l_idx = np.arange(1, lw) * stride - 1
        col_r_idx = np.arange(1, lw) * stride
        strip_l = padded[:, col_l_idx]  # (ph, lw - 1)
        strip_r = padded[:, col_r_idx]  # (ph, lw - 1)
        # Allow 8-connected +/-1px vertical skew across seam
        strip_r_dil = strip_r.copy()
        if ph >= 2:
            strip_r_dil[1:, :] = np.maximum(strip_r_dil[1:, :], strip_r[:-1, :])
            strip_r_dil[:-1, :] = np.maximum(strip_r_dil[:-1, :], strip_r[1:, :])
        seam_h_ink = np.minimum(strip_l, strip_r_dil).reshape(lh, stride, lw - 1).max(axis=1)
        seam_h_cost, _ = _ink_to_cost_and_support(seam_h_ink)
        seam_h_cost = np.minimum(seam_h_cost, _HALO_COST)
        in_ocr_h = text_mask_lat[:, :-1] | text_mask_lat[:, 1:]
        seam_h_cost[in_ocr_h] = np.minimum(seam_h_cost[in_ocr_h], _OCR_BRIDGE_COST)
    else:
        seam_h_cost = np.empty((lh, 0), dtype=np.float32)

    # Vertical seams between row-block r and r+1 -> shape (lh - 1, lw)
    if lh >= 2:
        row_t_idx = np.arange(1, lh) * stride - 1
        row_b_idx = np.arange(1, lh) * stride
        strip_t = padded[row_t_idx, :]  # (lh - 1, pw)
        strip_b = padded[row_b_idx, :]  # (lh - 1, pw)
        # Allow 8-connected +/-1px horizontal skew across seam
        strip_b_dil = strip_b.copy()
        if pw >= 2:
            strip_b_dil[:, 1:] = np.maximum(strip_b_dil[:, 1:], strip_b[:, :-1])
            strip_b_dil[:, :-1] = np.maximum(strip_b_dil[:, :-1], strip_b[:, 1:])
        seam_v_ink = np.minimum(strip_t, strip_b_dil).reshape(lh - 1, lw, stride).max(axis=2)
        seam_v_cost, _ = _ink_to_cost_and_support(seam_v_ink)
        seam_v_cost = np.minimum(seam_v_cost, _HALO_COST)
        in_ocr_v = text_mask_lat[:-1, :] | text_mask_lat[1:, :]
        seam_v_cost[in_ocr_v] = np.minimum(seam_v_cost[in_ocr_v], _OCR_BRIDGE_COST)
    else:
        seam_v_cost = np.empty((0, lw), dtype=np.float32)

    return seam_h_cost, seam_v_cost


def build_analytical_wire_cost_field(
    no_text_bin: np.ndarray,
    *,
    stroke_w: float,
    comp_elements: Sequence[DetectedElement],
    comp_body_mask: np.ndarray,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    solid_bin: Optional[np.ndarray] = None,
    dt: Optional[np.ndarray] = None,
    dot_bin: Optional[np.ndarray] = None,
    dt_dot: Optional[np.ndarray] = None,
) -> WireCostField:
    """Build Stage 1's zero-ML analytical `WireCostField` at lattice resolution `(lh, lw)`.

    Key properties:
    - Uses continuous neutral grayscale ink (`gray` chroma-stripped via `color.py`)
      alongside `no_text_bin` — zero destructive `MORPH_OPEN(min_run)` or `<42px`
      OCR-box wire chopping!
    - Strong dark neutral ink: `cost = 1.0`, `ink_support = 1.0`.
    - Faint / anti-aliased gray ink: smooth ramp `cost = 1.0..8.0`, `ink_support = 0.25..0.95`.
    - Inside OCR boxes where text was erased: axis-aligned straight traversal cost `3.5`
      (turn penalty raised in the 2-layer graph) while real un-erased wire ink inside
      OCR boxes keeps `cost = 1.0` and normal corner turns!
    - Narrow white halo (`<= 3.5 * stroke_w` gap): `cost = 25.0`, suppressed in the
      4 armpits of bare crossings to prevent halo corner-cutting.
    - Dotted outlines, magnetic core bars, heavy bezel frames: blocked (`1e4`).
    - Component interior body mask: impassable (`1e5`).
    """
    h, w = no_text_bin.shape[:2]
    stride = compute_lattice_stride(stroke_w)
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride

    if solid_bin is None:
        solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    if dt is None:
        dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)
    if dot_bin is None and bgr is not None:
        dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    # 1. Blocked pixel mask: dotted outlines + core bars + heavy mechanical bezels
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    bezel_px = _compute_bezel_mask(solid_bin, comp_body_mask, stroke_w)
    if np.any(bezel_px):
        blocked_px |= bezel_px

    # Strip clipped border-hugging frame bars running right along the outermost tile crop
    # edge (e.g. 8-12px thick PCB/module border lines at y=0..9) while strictly protecting
    # perpendicular solid wires arriving at the border.
    if stroke_w >= 2.0 and h >= 64 and w >= 64 and np.any(solid_bin):
        edge_band = max(6, min(16, int(round(stroke_w * 3.8))))
        min_bar_w = max(80, int(0.18 * w))
        min_bar_h = max(80, int(0.18 * h))
        perp_k = max(12, int(round(stroke_w * 4.0)))
        for is_top, y0_e, y1_e in ((True, 0, edge_band), (False, h - edge_band, h)):
            outer_strip = solid_bin[0:3, :] if is_top else solid_bin[h - 3 : h, :]
            if float(np.mean(np.any(outer_strip > 0, axis=0))) >= 0.18:
                sub_e = solid_bin[y0_e:y1_e, :]
                h_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((1, min_bar_w), dtype=np.uint8))
                if np.any(h_bar):
                    # Expand vertically across full bar thickness inside edge_band, strictly protecting V wires
                    v_prot_roi = solid_bin[0 : min(h, edge_band + perp_k + 4), :] if is_top else solid_bin[max(0, h - edge_band - perp_k - 4) : h, :]
                    v_prot = cv2.morphologyEx(v_prot_roi, cv2.MORPH_OPEN, np.ones((perp_k, 1), dtype=np.uint8))
                    v_prot_sub = v_prot[:edge_band, :] if is_top else v_prot[-edge_band:, :]
                    bar_dil = cv2.dilate(h_bar, np.ones((edge_band * 2 + 1, 1), dtype=np.uint8))
                    blocked_px[y0_e:y1_e, :] |= (bar_dil > 0) & (sub_e > 0) & (v_prot_sub == 0)
        for is_left, x0_e, x1_e in ((True, 0, edge_band), (False, w - edge_band, w)):
            outer_strip = solid_bin[:, 0:3] if is_left else solid_bin[:, w - 3 : w]
            if float(np.mean(np.any(outer_strip > 0, axis=1))) >= 0.18:
                sub_e = solid_bin[:, x0_e:x1_e]
                v_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((min_bar_h, 1), dtype=np.uint8))
                if np.any(v_bar):
                    h_prot_roi = solid_bin[:, 0 : min(w, edge_band + perp_k + 4)] if is_left else solid_bin[:, max(0, w - edge_band - perp_k - 4) : w]
                    h_prot = cv2.morphologyEx(h_prot_roi, cv2.MORPH_OPEN, np.ones((1, perp_k), dtype=np.uint8))
                    h_prot_sub = h_prot[:, :edge_band] if is_left else h_prot[:, -edge_band:]
                    bar_dil = cv2.dilate(v_bar, np.ones((1, edge_band * 2 + 1), dtype=np.uint8))
                    blocked_px[:, x0_e:x1_e] |= (bar_dil > 0) & (sub_e > 0) & (h_prot_sub == 0)

    # 2. OCR box pixel & lattice masks
    text_box_px = _build_text_box_mask(h, w, ocr_tokens)
    text_mask_lat = _block_max_2d(text_box_px, stride)

    # 3. Continuous neutral grayscale ink map in [0, 1]
    solid_wire = (solid_bin > 0) & (~blocked_px)
    # Remove isolated small floating text/polarity/halftone-stipple specks not touching any
    # component body (never touches any wire connected to a component or >= max_speck_dim).
    if np.any(solid_wire):
        max_speck_dim = max(14, int(round(stroke_w * 5.0)))
        comp_guard = cv2.dilate(comp_body_mask, np.ones((9, 9), dtype=np.uint8)) > 0
        n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(solid_wire.astype(np.uint8), connectivity=8)
        drop_sp: List[int] = []
        for cid in range(1, n_sp):
            sw_c = int(sp_st[cid, cv2.CC_STAT_WIDTH])
            sh_c = int(sp_st[cid, cv2.CC_STAT_HEIGHT])
            if max(sw_c, sh_c) >= max_speck_dim:
                continue
            sx_c = int(sp_st[cid, cv2.CC_STAT_LEFT])
            sy_c = int(sp_st[cid, cv2.CC_STAT_TOP])
            roi_l = sp_lbl[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] == cid
            if not np.any(comp_guard[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] & roi_l):
                drop_sp.append(cid)
        if drop_sp:
            lut = np.zeros(n_sp, dtype=np.bool_)
            lut[drop_sp] = True
            solid_wire = solid_wire & (~lut[sp_lbl])
    # Snapshot speckle-cleaned solid binary (BEFORE OCR remnant thinning, NEVER filling
    # hollow component interiors!) for crossing/junction 4-arm classification.
    solid_despeckled_u8 = np.where(solid_wire | ((solid_bin > 0) & (comp_body_mask > 0)), 255, 0).astype(np.uint8)

    # Softly deprioritize short un-erased glyph fragments inside RefDes/Value/PN OCR boxes
    # (e.g. 'R21' grazing a vertical rail) while keeping ALL genuine straight wire runs
    # (>= 16px, including L3-Q4's 28px L-corner inside 470n!) at full cost=1.0!
    ocr_glyph_remnant_px = np.zeros((h, w), dtype=np.bool_)
    if ocr_tokens and np.any(solid_wire):
        comp_guard_ocr = cv2.dilate(comp_body_mask, np.ones((13, 13), dtype=np.uint8)) > 0
        prot_k = max(16, min(28, int(round(stroke_w * 6.2))))
        for tok in ocr_tokens:
            if tok.role not in ("refdes", "value", "part_number"):
                continue
            tx, ty, tw, th = (int(v) for v in tok.bbox)
            if tw < 12 or th < 12 or tw > 220 or th > 120:
                continue
            ix0, iy0 = max(0, tx + 1), max(0, ty + 1)
            ix1, iy1 = min(w, tx + tw - 1), min(h, ty + th - 1)
            if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
                continue
            if not np.any(solid_wire[iy0:iy1, ix0:ix1]):
                continue
            pad_r = prot_k + 4
            rx0, ry0 = max(0, ix0 - pad_r), max(0, iy0 - pad_r)
            rx1, ry1 = min(w, ix1 + pad_r), min(h, iy1 + pad_r)
            roi = solid_wire[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
            rh, rw = roi.shape
            prot_l = np.zeros_like(roi)
            if rw >= prot_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((1, prot_k), dtype=np.uint8)))
            if rh >= prot_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((prot_k, 1), dtype=np.uint8)))
            prot_l = cv2.dilate(prot_l, np.ones((3, 3), dtype=np.uint8))
            sub_prot = prot_l[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] > 0
            sub_guard = comp_guard_ocr[iy0:iy1, ix0:ix1]
            rem_here = solid_wire[iy0:iy1, ix0:ix1] & (~sub_prot) & (~sub_guard)
            if np.any(rem_here):
                ocr_glyph_remnant_px[iy0:iy1, ix0:ix1] |= rem_here
        if np.any(ocr_glyph_remnant_px):
            solid_wire = solid_wire & (~ocr_glyph_remnant_px)

    ink_px = solid_wire.astype(np.float32)
    raw_dark_px: Optional[np.ndarray] = None

    if gray is not None and gray.shape[:2] == (h, w):
        g_sub = gray[:: max(1, h // 256), :: max(1, w // 256)]
        bg_lum = float(np.clip(np.percentile(g_sub, 85), 180.0, 255.0))
        ink_lum = float(np.clip(np.percentile(g_sub, 2), 0.0, min(110.0, bg_lum - 60.0)))
        denom = max(40.0, bg_lum - ink_lum)
        raw_dark_px = np.clip((bg_lum - gray.astype(np.float32)) / denom, 0.0, 1.0)
        if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w):
            is_colored = non_neutral_ink_mask(bgr, sensitivity="default", gray=gray)
            if np.any(is_colored):
                raw_dark_px[is_colored] = 0.0
        raw_dark_px[blocked_px] = 0.0

        text_erased_guard = (
            cv2.dilate(text_box_px.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
            if np.any(text_box_px)
            else text_box_px
        )

        # Recover pitch-black neutral wires accidentally erased by Layer 2 outside any
        # OCR box (e.g. a small U-wire between two resistors & a junction dot that looked
        # glyph-like to morphological text erasure) ONLY when the erased dark component
        # bridges >= 2 separate anchors (component bodies or solid wires), so isolated
        # un-OCR'd text glyphs are never resurrected!
        dark_erased = (solid_bin == 0) & (~blocked_px) & (~text_erased_guard) & (comp_body_mask == 0) & (raw_dark_px >= 0.72)
        if np.any(dark_erased):
            n_de, de_lbl, de_st, _ = cv2.connectedComponentsWithStats(dark_erased.astype(np.uint8), connectivity=8)
            if n_de > 1:
                sw_dil = cv2.dilate(solid_wire.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
                cb_dil = cv2.dilate((comp_body_mask > 0).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
                keep_de = np.zeros(n_de, dtype=np.bool_)
                for cid in range(1, n_de):
                    dw = int(de_st[cid, cv2.CC_STAT_WIDTH])
                    dh = int(de_st[cid, cv2.CC_STAT_HEIGHT])
                    area_d = int(de_st[cid, cv2.CC_STAT_AREA])
                    if area_d < 8 or max(dw, dh) > 220:
                        continue
                    dx_c = int(de_st[cid, cv2.CC_STAT_LEFT])
                    dy_c = int(de_st[cid, cv2.CC_STAT_TOP])
                    roi_d = de_lbl[dy_c : dy_c + dh, dx_c : dx_c + dw] == cid
                    touches_sw = bool(np.any(sw_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                    touches_cb = bool(np.any(cb_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                    if touches_sw and touches_cb:
                        keep_de[cid] = True
                if np.any(keep_de):
                    rec_mask = keep_de[de_lbl]
                    ink_px[rec_mask] = np.maximum(ink_px[rec_mask], 0.85)

        # Recover moderately dark faint / anti-aliased gray wire strokes outside OCR boxes
        # (raw_dark in [0.42, 0.72), scaled to 0.30..0.54 so they stay soft-bridge Pass-2
        # edges and NEVER let blurry scan halos or gray shading bands short in Pass 1!).
        faint_cand = (solid_bin == 0) & (~blocked_px) & (~text_erased_guard) & (raw_dark_px >= 0.42) & (raw_dark_px < 0.72)
        if np.any(faint_cand):
            supp_cnt = cv2.boxFilter(
                ((raw_dark_px >= 0.42) & (~blocked_px)).astype(np.uint8),
                ddepth=cv2.CV_16S,
                ksize=(3, 3),
                normalize=False,
            )
            faint_keep = faint_cand & (supp_cnt >= 2)
            ink_px[faint_keep] = np.maximum(ink_px[faint_keep], (raw_dark_px[faint_keep] * 0.75).astype(np.float32))

    # Clear component interiors from ink_px for clean seam & lattice pooling
    comp_body_px = comp_body_mask > 0
    ink_px_outside_body = ink_px.copy()
    ink_px_outside_body[comp_body_px] = 0.0

    # 4. Pool masks & ink to lattice resolution (lh, lw)
    comp_body_lat = _block_max_2d(comp_body_px, stride)
    # A lattice cell is blocked only if it carries blocked ink and NO non-blocked solid wire
    blocked_lat = _block_max_2d(blocked_px, stride) & (~_block_max_2d(solid_wire, stride))
    ink_lat = _block_max_2d(ink_px_outside_body, stride)
    base_cost, ink_support = _ink_to_cost_and_support(ink_lat)

    cost_h = base_cost.copy()
    cost_v = base_cost.copy()
    cost_d = np.full((lh, lw), _INF_COST, dtype=np.float32)

    # 5. OCR text-box axis-aligned straight bridge cost (3.5) where text was erased
    ocr_erased = text_mask_lat & (ink_lat < 0.40) & (~comp_body_lat) & (~blocked_lat)
    cost_h[ocr_erased] = np.minimum(cost_h[ocr_erased], _OCR_BRIDGE_COST)
    cost_v[ocr_erased] = np.minimum(cost_v[ocr_erased], _OCR_BRIDGE_COST)

    # 6. Narrow white halo (bridges tiny sub-stroke scan gaps <= 3.5 * stroke_w)
    halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(stride)))))
    has_ink_lat = (ink_lat >= 0.25).astype(np.uint8)
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
    halo_lat = (cv2.dilate(has_ink_lat, k_halo) > 0) & (ink_lat < 0.24) & (~text_mask_lat) & (~comp_body_lat) & (~blocked_lat)
    cost_h[halo_lat] = np.minimum(cost_h[halo_lat], _HALO_COST)
    cost_v[halo_lat] = np.minimum(cost_v[halo_lat], _HALO_COST)

    # 7. Crossing & junction priors (YOLO + local 4-arm DT/armpit analysis).
    # Pass `solid_despeckled_u8` (floating halftone stipple specks removed, hollow
    # component ink preserved!) so stipple dots grazing an L-corner NEVER fake 4-way
    # arms while every real dot/crossing stays exact!
    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    dt_wire = cv2.distanceTransform(solid_despeckled_u8, cv2.DIST_L2, 5)
    p_junc, p_cross, crossing_zones, junction_priors, crossing_priors = _detect_hv_crossings_and_junctions(
        solid_bin=solid_despeckled_u8,
        dt=dt_wire,
        dot_bin=dot_bin,
        dt_dot=dt_dot,
        comp_body_mask=comp_body_mask,
        blocked_px=blocked_px,
        stroke_w=stroke_w,
        stride=stride,
        y_juncs=y_juncs,
        y_cross=y_cross,
    )

    # Suppress white halo in the 4 armpits of every bare crossing so no path can
    # cut the corner through white space around a bare 4-way crossing!
    if crossing_zones:
        armpit_pad = max(8, int(round(4.0 * stroke_w)))
        for cx_z, cy_z, rx_z, ry_z in crossing_zones:
            r0, c0 = px_to_lat(cx_z - rx_z - armpit_pad, cy_z - ry_z - armpit_pad, stride, lh, lw)
            r1, c1 = px_to_lat(cx_z + rx_z + armpit_pad, cy_z + ry_z + armpit_pad, stride, lh, lw)
            sub_halo = (ink_support[r0 : r1 + 1, c0 : c1 + 1] < 0.20) & (~text_mask_lat[r0 : r1 + 1, c0 : c1 + 1])
            cost_h[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST
            cost_v[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST

    # 8. Diagonal traversal costs STRICTLY inside tight BJT/FET & tilted-diode rim zones
    #    requiring strong solid ink (>= 0.70, never blurry scan halos or armpit smudges!)
    diag_zone_lat = _build_diag_zone_mask(h, w, comp_elements, stride, lh, lw)
    diag_ok = (~comp_body_lat) & (~blocked_lat) & (~text_mask_lat) & (p_cross <= 0.5)
    in_rim_ink = diag_zone_lat & diag_ok & (ink_lat >= 0.70)
    cost_d[in_rim_ink] = base_cost[in_rim_ink]

    # 9. Pixel-level seam continuity costs across lattice cell boundaries
    seam_h_cost, seam_v_cost = _compute_seam_costs(ink_px_outside_body, text_mask_lat, stride)

    # 10. Enforce hard barriers for blocked cells & component interiors
    cost_h[blocked_lat] = _INF_COST
    cost_v[blocked_lat] = _INF_COST
    cost_d[blocked_lat] = _INF_COST
    ink_support[blocked_lat] = 0.0

    cost_h[comp_body_lat] = _BODY_COST
    cost_v[comp_body_lat] = _BODY_COST
    cost_d[comp_body_lat] = _BODY_COST
    ink_support[comp_body_lat] = 0.0

    return WireCostField(
        cost_h=cost_h,
        cost_v=cost_v,
        cost_d=cost_d,
        p_junc=p_junc,
        p_cross=p_cross,
        ink_support=ink_support,
        text_mask_lat=text_mask_lat,
        comp_body_lat=comp_body_lat,
        origin_hw=(h, w),
        stride=stride,
        blocked_lat=blocked_lat,
        seam_h_cost=seam_h_cost,
        seam_v_cost=seam_v_cost,
        diag_zone_lat=diag_zone_lat,
        crossing_zones=crossing_zones,
        junction_priors=junction_priors,
        crossing_priors=crossing_priors,
        solid_bin=solid_bin,
        ink_px=ink_px,
        raw_dark_px=raw_dark_px,
        text_box_px=text_box_px,
        blocked_px=blocked_px,
    )


__all__ = [
    "GraphTraceResult",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "WireCostField",
    "_CroppedMask",
    "_DIR_VECS",
    "_IntUnionFind",
    "_MaskLike",
    "_POLARIZED_2PIN_TYPES",
    "_SYMMETRIC_2PIN_TYPES",
    "_TRANSISTOR_TYPES",
    "_VISION_PIN_TO_LTSPICE",
    "_best_nearby_conf",
    "_build_component_body_masks",
    "_build_dot_ink_mask",
    "_build_gnd_seed_mask",
    "_classify_4way_intersection",
    "_fill_small_pinholes",
    "_find_local_dt_peak",
    "_gnd_anchor_px",
    "_infer_2pin_is_horiz",
    "_is_3pin_crystal",
    "_is_global_rail_flag_name",
    "_is_on_border_track",
    "_is_tapped_coil",
    "_is_valid_gnd_element",
    "_line_hits_mask",
    "_line_ink_fraction",
    "_max_zero_run",
    "_measure_continuous_arm_halfwidths",
    "_normalize_xyc_list",
    "_strip_bezel_frames",
    "_vg_border_tracks",
    "build_analytical_wire_cost_field",
    "compute_lattice_stride",
    "detect_dotted_dashed_outlines",
    "lat_to_px",
    "px_to_lat",
]
