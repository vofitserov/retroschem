"""
Coupled Magnetic Grouping & Core-Bar Pixel Detection.

Implements image-space coupled coil grouping and core-style classification:
  1. **Coupled Winding Clustering (`detect_and_annotate_magnetic_groups`)**:
     Clusters independent `ind` windings sharing primary axis (`"V"` or `"H"`),
     overlapping axial span (>= 40% of shorter winding, or coaxial split-secondary
     windings sharing a core opposite a common primary), and lateral separation
     within transformer-coupling range — boosted by enclosing Layer-1 dashed shield
     boxes, shared `T*`/`L*`/`IT*`/`F*` RefDes tokens, and inter-winding core ink,
     while strictly blocking grouping across intervening non-inductor components.
  2. **Gap-Strip Core Style Classification (`classify_core_bar_strip`)**:
     Samples the clean black-ink strip strictly between adjacent coupled columns
     (excluding winding bodies and text) to distinguish:
       - `"iron"`:        1–3 continuous parallel solid strokes
       - `"ferrite"`:     dashed / segmented parallel stroke(s)
       - `"tuning_slug"`: diagonal tuning arrow crossing the core gap
       - `"air"`:         blank / negligible ink
     Also returns an isolated `core_bar_mask` so wire tracing never mistakes core
     bars for electrical wires shorting primary to secondary.
  3. **Grid Alignment, Core Obstacles & Spine Taps (re-exported from `.magnetic_layout`)**:
     Re-exports `align_magnetic_groups_on_grid`, `get_magnetic_core_obstacles`, and
     `attach_extra_ind_spine_taps` so all existing callers remain backward-compatible.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.geometry import UnionFind
from backend.recognition.core.types import Element

from .diode_verifier import extract_clean_black_ink
from .magnetic_layout import (
    _attach_extra_ind_spine_taps,
    _check_outward_tap_against_trace,
    _ensure_outward_tap_clearance_px,
    _ind_axis_and_bulge,
    _ind_end_pins_world,
    _ind_has_tap_on_world_side,
    _origin_for_ind_coords,
    align_magnetic_groups_on_grid,
    attach_extra_ind_spine_taps,
    get_magnetic_core_obstacles,
)


VALID_CORE_TYPES: frozenset[str] = frozenset({"iron", "ferrite", "tuning_slug", "air"})
_MAG_REFDES_RE = re.compile(r"^(?:T|IT|L|IF|XF|TR|F)\d+[A-Z]?$", re.IGNORECASE)


@dataclass
class MagneticGroupInfo:
    """Detected coupled magnetic group in working image pixel space."""

    group_id: str
    member_indices: List[int]
    axis: str  # "V" or "H"
    core_type: str  # "iron" | "ferrite" | "tuning_slug" | "air"
    coupling_k: float
    core_corridors_px: List[Tuple[int, int, int, int]] = field(default_factory=list)
    shield_enclosed: bool = False
    shared_refdes: Optional[str] = None


@dataclass
class MagneticGroupingResult:
    """Output of image-space magnetic grouping & core-bar pixel detection."""

    groups: List[MagneticGroupInfo] = field(default_factory=list)
    core_bar_mask: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Internal Geometry & Booster Helpers
# ---------------------------------------------------------------------------


def _winding_span(el: Element, axis: str) -> Tuple[float, float, float, float]:
    """Return `(ax0, ax1, lat0, lat1)` in image pixel coords for `el` along `axis`."""
    bx, by, bw, bh = el.bbox
    if axis == "V":
        return float(by), float(by + bh), float(bx), float(bx + bw)
    return float(bx), float(bx + bw), float(by), float(by + bh)


def _extract_dashed_shield_boxes(
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]],
) -> List[Tuple[float, float, float, float]]:
    """
    Reconstruct rectangular dashed RF/IF shield boxes `(x0, y0, x1, y1)` from Layer-1
    `dotted_tracks` `[(orient, coord, s0, s1), ...]`.
    """
    if not dotted_tracks:
        return []
    h_tracks: List[Tuple[float, float, float]] = []
    v_tracks: List[Tuple[float, float, float]] = []
    for item in dotted_tracks:
        if len(item) < 4:
            continue
        orient = str(item[0]).upper()
        coord, s0, s1 = float(item[1]), float(item[2]), float(item[3])
        lo, hi = (s0, s1) if s0 <= s1 else (s1, s0)
        if hi - lo < 28.0:
            continue
        if orient == "H":
            h_tracks.append((coord, lo, hi))
        elif orient == "V":
            v_tracks.append((coord, lo, hi))

    boxes: List[Tuple[float, float, float, float]] = []
    tol = 22.0
    max_dim = 680.0
    min_dim = 42.0

    # Pair vertical tracks forming left & right shield walls with >= 1 connecting H track
    v_tracks.sort(key=lambda t: t[0])
    for i in range(len(v_tracks)):
        x0, vy0_a, vy1_a = v_tracks[i]
        for j in range(i + 1, len(v_tracks)):
            x1, vy0_b, vy1_b = v_tracks[j]
            w_box = x1 - x0
            if w_box < min_dim or w_box > max_dim:
                continue
            ov_y0 = max(vy0_a, vy0_b)
            ov_y1 = min(vy1_a, vy1_b)
            h_box = ov_y1 - ov_y0
            if h_box < min_dim or h_box > max_dim:
                continue
            y0 = min(vy0_a, vy0_b)
            y1 = max(vy1_a, vy1_b)
            if (y1 - y0) > max_dim:
                continue
            has_top = any(
                abs(hy - y0) <= tol and hx0 <= x0 + tol and hx1 >= x1 - tol
                for hy, hx0, hx1 in h_tracks
            )
            has_bot = any(
                abs(hy - y1) <= tol and hx0 <= x0 + tol and hx1 >= x1 - tol
                for hy, hx0, hx1 in h_tracks
            )
            if has_top or has_bot:
                boxes.append((x0, y0, x1, y1))

    # Also pair horizontal tracks forming top & bottom shield walls with >= 1 connecting V track
    h_tracks.sort(key=lambda t: t[0])
    for i in range(len(h_tracks)):
        y0, hx0_a, hx1_a = h_tracks[i]
        for j in range(i + 1, len(h_tracks)):
            y1, hx0_b, hx1_b = h_tracks[j]
            h_box = y1 - y0
            if h_box < min_dim or h_box > max_dim:
                continue
            ov_x0 = max(hx0_a, hx0_b)
            ov_x1 = min(hx1_a, hx1_b)
            if ov_x1 - ov_x0 < min_dim or ov_x1 - ov_x0 > max_dim:
                continue
            x0 = min(hx0_a, hx0_b)
            x1 = max(hx1_a, hx1_b)
            if (x1 - x0) > max_dim:
                continue
            has_left = any(
                abs(vx - x0) <= tol and vy0 <= y0 + tol and vy1 >= y1 - tol
                for vx, vy0, vy1 in v_tracks
            )
            has_right = any(
                abs(vx - x1) <= tol and vy0 <= y0 + tol and vy1 >= y1 - tol
                for vx, vy0, vy1 in v_tracks
            )
            if has_left or has_right:
                boxes.append((x0, y0, x1, y1))

    return boxes


def _point_in_box(x: float, y: float, box: Tuple[float, float, float, float], pad: float = 6.0) -> bool:
    return (box[0] - pad) <= x <= (box[2] + pad) and (box[1] - pad) <= y <= (box[3] + pad)


def _share_shield_box(
    el_a: Element,
    el_b: Element,
    shield_boxes: Sequence[Tuple[float, float, float, float]],
) -> bool:
    for sb in shield_boxes:
        if _point_in_box(el_a.cx, el_a.cy, sb) and _point_in_box(el_b.cx, el_b.cy, sb):
            return True
    return False


def _shared_magnetic_refdes(
    el_a: Element,
    el_b: Element,
    ocr_tokens: Optional[Sequence[Any]],
) -> Optional[str]:
    """Return a shared `T*`/`IT*`/`L*`/`F*` RefDes if both windings clearly share one."""
    ra = (el_a.refdes or "").strip().upper()
    rb = (el_b.refdes or "").strip().upper()
    if ra and rb and ra == rb and _MAG_REFDES_RE.match(ra):
        return ra
    if not ocr_tokens:
        return None
    mx = 0.5 * (el_a.cx + el_b.cx)
    my = 0.5 * (el_a.cy + el_b.cy)
    pair_x0 = min(el_a.bbox[0], el_b.bbox[0])
    pair_y0 = min(el_a.bbox[1], el_b.bbox[1])
    pair_x1 = max(el_a.bbox[0] + el_a.bbox[2], el_b.bbox[0] + el_b.bbox[2])
    pair_y1 = max(el_a.bbox[1] + el_a.bbox[3], el_b.bbox[1] + el_b.bbox[3])
    pair_span = max(40.0, float(max(pair_x1 - pair_x0, pair_y1 - pair_y0)))
    best_txt: Optional[str] = None
    best_d = max(55.0, 0.70 * pair_span)
    for tok in ocr_tokens:
        txt = str(getattr(tok, "text", "") or "").strip().upper()
        if not _MAG_REFDES_RE.match(txt):
            continue
        if not txt.startswith(("T", "IT", "F", "IF", "XF")):
            continue
        tcx = float(getattr(tok, "cx", 0.0))
        tcy = float(getattr(tok, "cy", 0.0))
        dx_b = max(pair_x0 - tcx, 0.0, tcx - pair_x1)
        dy_b = max(pair_y0 - tcy, 0.0, tcy - pair_y1)
        d_box = math.hypot(dx_b, dy_b)
        if d_box <= best_d and math.hypot(tcx - mx, tcy - my) <= max(85.0, 1.05 * pair_span):
            best_d = d_box
            best_txt = txt
    return best_txt


def _has_intervening_component(
    el_a: Element,
    el_b: Element,
    axis: str,
    other_elements: Sequence[Element],
) -> bool:
    """Return True if a non-inductor component sits inside the gap strictly between `el_a` and `el_b`."""
    ax0_a, ax1_a, lat0_a, lat1_a = _winding_span(el_a, axis)
    ax0_b, ax1_b, lat0_b, lat1_b = _winding_span(el_b, axis)
    g_lat0 = min(lat1_a, lat1_b)
    g_lat1 = max(lat0_a, lat0_b)
    if g_lat1 - g_lat0 < 6.0:
        return False
    g_ax0 = min(ax0_a, ax0_b)
    g_ax1 = max(ax1_a, ax1_b)
    for other in other_elements:
        if other is el_a or other is el_b:
            continue
        if other.comp_type in ("ind", "ind_tapped", "gnd", "ext_port"):
            continue
        ocx, ocy = float(other.cx), float(other.cy)
        o_lat = ocx if axis == "V" else ocy
        o_ax = ocy if axis == "V" else ocx
        if (g_lat0 + 2.0) <= o_lat <= (g_lat1 - 2.0) and (g_ax0 - 4.0) <= o_ax <= (g_ax1 + 4.0):
            return True
    return False


# ---------------------------------------------------------------------------
# Gap-Strip Core-Bar Pixel Detection (`iron` / `ferrite` / `tuning_slug` / `air`)
# ---------------------------------------------------------------------------


def _detect_diagonal_arrow_in_gap(
    roi_bin: np.ndarray,
    gx0: int,
    gx1: int,
    gy0: int,
    gy1: int,
    sw: float,
) -> bool:
    """
    Detect a continuous diagonal tuning-slug arrow shaft (~35°–55° or -35°–-55°)
    crossing strictly through the inter-winding gap `[gx0:gx1, gy0:gy1]` in canonical
    vertical coordinates.

    Requires unbroken contiguous diagonal ink (max gap <= 2px) spanning >= 18px total
    with clean flanking whitespace on BOTH perpendicular sides of the shaft — never
    false-firing on twin solid iron bars or closely-spaced facing helical coil loops!
    """
    rh, rw = roi_bin.shape[:2]
    gw = gx1 - gx0
    gh = gy1 - gy0
    if gw < 5 or gh < 20:
        return False
    mid_x = 0.5 * (gx0 + gx1)
    reach = max(14, min(int(round(0.42 * gh)), max(18, int(round(gw * 1.10)))))
    min_arm_run = max(9, int(round(0.55 * reach)))
    half_r = max(1, int(round(0.45 * sw)))

    def _has_ink(xf: float, yf: float) -> bool:
        ix, iy = int(round(xf)), int(round(yf))
        x0 = max(0, ix - half_r)
        x1 = min(rw, ix + half_r + 1)
        y0 = max(0, iy - half_r)
        y1 = min(rh, iy + half_r + 1)
        return x1 > x0 and y1 > y0 and bool(np.any(roi_bin[y0:y1, x0:x1] > 0))

    def _contiguous_arm_len(cx_s: float, cy_s: float, ux: float, uy: float) -> int:
        run = 0
        gap = 0
        for s in range(1, reach + 1):
            if _has_ink(cx_s + s * ux, cy_s + s * uy):
                run = s
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
        return run

    y_lo = max(2, int(round(gy0 + 0.20 * gh)))
    y_hi = min(rh - 3, int(round(gy1 - 0.20 * gh)))
    step_y = max(2, int(round(sw)))

    for cy in range(y_lo, y_hi + 1, step_y):
        if not _has_ink(mid_x, float(cy)):
            continue
        for ang_deg in (45.0, -45.0, 35.0, -35.0, 55.0, -55.0):
            rad = math.radians(ang_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            pos_run = _contiguous_arm_len(mid_x, float(cy), ux, uy)
            if pos_run < min_arm_run:
                continue
            neg_run = _contiguous_arm_len(mid_x, float(cy), -ux, -uy)
            if neg_run < min_arm_run:
                continue
            if (pos_run + neg_run) < max(20, int(round(1.25 * reach))):
                continue
            if ((pos_run + neg_run) * abs(ux)) < max(12.0, min(20.0, 0.70 * gw + 6.0)):
                continue

            px, py = -uy, ux
            flank_lo = max(3, int(round(1.8 * sw)))
            flank_hi = max(flank_lo + 2, int(round(3.4 * sw)))
            flank_ok = True
            for sgn in (-1.0, 1.0):
                f_tot = 0
                f_hit = 0
                for s in range(-neg_run + 2, pos_run - 1, 2):
                    for d in range(flank_lo, flank_hi + 1):
                        fx = int(round(mid_x + s * ux + sgn * d * px))
                        fy = int(round(cy + s * uy + sgn * d * py))
                        if 0 <= fx < rw and 0 <= fy < rh:
                            f_tot += 1
                            if roi_bin[fy, fx] > 0:
                                f_hit += 1
                if f_tot > 0 and (float(f_hit) / float(f_tot)) > 0.28:
                    flank_ok = False
                    break
            if flank_ok:
                return True
    return False


def _classify_single_core_band(
    mask_bool: np.ndarray,
    col_cov: np.ndarray,
    s_c: int,
    e_c: int,
    gh: int,
    gw: int,
    max_bar_w: int,
    gap_min_px: int,
) -> Tuple[Optional[str], float]:
    """Classify one contiguous vertical stroke band in the core gap as `'iron'`, `'ferrite'`, or None."""
    if int(e_c - s_c) > max(max_bar_w, int(round(0.70 * gw))):
        peak_c = int(s_c + np.argmax(col_cov[s_c:e_c]))
        r0 = max(int(s_c), peak_c - 1)
        r1 = min(int(e_c), peak_c + 2)
        row_ink = mask_bool[:, r0:r1].any(axis=1)
    else:
        row_ink = mask_bool[:, s_c:e_c].any(axis=1)

    ys = np.flatnonzero(row_ink)
    if ys.size < max(6, int(round(0.16 * gh))):
        return None, 0.0
    y_top, y_bot = int(ys[0]), int(ys[-1])
    span = y_bot - y_top + 1
    span_frac = float(span) / float(gh)
    if span_frac < 0.32:
        return None, 0.0

    sub_rows = row_ink[y_top : y_bot + 1]
    r_edges = np.diff(np.concatenate([[0], sub_rows.astype(np.uint8), [0]]))
    r_starts = np.flatnonzero(r_edges == 1)
    r_ends = np.flatnonzero(r_edges == -1)
    run_lens = [int(re_ - rs_) for rs_, re_ in zip(r_starts, r_ends) if (re_ - rs_) >= 2]
    white_gaps = [
        int(r_starts[k + 1] - r_ends[k])
        for k in range(len(r_starts) - 1)
        if (r_starts[k + 1] - r_ends[k]) >= gap_min_px
    ]
    fill_in_span = float(sub_rows.mean())
    max_run_frac = float(max(run_lens) if run_lens else 0) / float(max(1, span))

    if len(run_lens) >= 3 and len(white_gaps) >= 2 and fill_in_span <= 0.80 and max_run_frac <= 0.55:
        return "ferrite", span_frac
    if len(run_lens) == 2 and len(white_gaps) >= 1 and fill_in_span <= 0.70 and max_run_frac <= 0.52:
        return "ferrite", span_frac
    if max_run_frac >= 0.68 or (fill_in_span >= 0.78 and len(white_gaps) <= 1):
        return "iron", span_frac
    if len(white_gaps) >= 2 and fill_in_span <= 0.72:
        return "ferrite", span_frac
    if fill_in_span >= 0.50:
        return "iron", span_frac
    return None, span_frac


def _analyze_vertical_core_bands(
    gap_mask: np.ndarray,
    sw: float,
    dotted_gap: Optional[np.ndarray] = None,
) -> Tuple[str, float]:
    """
    Analyze isolated vertical core-bar ink in a canonical vertical gap strip
    `gap_mask` (shape `[H_gap, W_gap]`, uint8 0/255).

    Returns `(core_type, confidence_score)` where `core_type in {"iron", "ferrite", "air"}`.
    """
    gh, gw = gap_mask.shape[:2]
    if gh < 10 or gw < 2:
        return "air", 0.0

    dotted_cov = 0.0
    if dotted_gap is not None and dotted_gap.shape == gap_mask.shape and np.any(dotted_gap > 0):
        d_col = (dotted_gap > 0).mean(axis=0)
        dotted_cov = float(d_col.max()) if d_col.size else 0.0

    mask_bool = gap_mask > 0
    col_cov = mask_bool.mean(axis=0)
    max_col_cov = float(col_cov.max()) if col_cov.size else 0.0
    tot_fill = float(mask_bool.mean())

    if (max_col_cov < 0.14 or tot_fill < 0.015) and dotted_cov < 0.18:
        return "air", 0.0

    active = col_cov >= 0.12
    edges = np.diff(np.concatenate([[0], active.astype(np.uint8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    max_bar_w = max(8, int(round(3.6 * sw)))
    gap_min_px = max(2, int(round(0.85 * sw)))

    iron_votes = 0
    ferrite_votes = 0
    best_span_frac = 0.0

    for s_c, e_c in zip(starts, ends):
        vote, span_frac = _classify_single_core_band(
            mask_bool, col_cov, int(s_c), int(e_c), gh, gw, max_bar_w, gap_min_px
        )
        best_span_frac = max(best_span_frac, span_frac)
        if vote == "ferrite":
            ferrite_votes += 1
        elif vote == "iron":
            iron_votes += 1

    if ferrite_votes > 0 and iron_votes == 0:
        return "ferrite", best_span_frac
    if iron_votes > 0 and ferrite_votes == 0:
        if dotted_cov >= 0.25 and max_col_cov < 0.65:
            return "ferrite", max(best_span_frac, dotted_cov)
        return "iron", best_span_frac
    if iron_votes > 0 and ferrite_votes > 0:
        return ("ferrite" if dotted_cov >= 0.20 else "iron"), best_span_frac
    if dotted_cov >= 0.22:
        return "ferrite", dotted_cov
    return "air", 0.0


def _extract_isolated_gap_core_mask(
    roi_combined: np.ndarray,
    left_wall_roi: int,
    right_wall_roi: int,
    cor_y0: int,
    cor_y1: int,
    max_cc_h: int,
    stroke_w: float,
) -> Tuple[np.ndarray, List[int]]:
    """Isolate connected components bounded strictly inside the inter-winding corridor."""
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(roi_combined, connectivity=8)
    isolated_roi = np.zeros_like(roi_combined)
    isolated_cids: List[int] = []

    for cid in range(1, n_cc):
        cx0, cy0, cw, ch, area = [int(v) for v in cc_stats[cid]]
        if area < 4:
            continue
        if cx0 <= left_wall_roi or (cx0 + cw) >= right_wall_roi:
            continue
        if ch > max_cc_h:
            continue
        if (cy0 + ch) < cor_y0 or cy0 > cor_y1:
            continue
        if cw > max(10, int(round(2.5 * stroke_w))) and ch <= max(5, int(round(2.2 * stroke_w))):
            continue
        isolated_cids.append(cid)
        isolated_roi[cc_lbl == cid] = 255
    return isolated_roi, isolated_cids


def _prepare_core_gap_roi(
    work_ink: np.ndarray,
    work_dot: Optional[np.ndarray],
    ba: Tuple[int, int, int, int],
    bb: Tuple[int, int, int, int],
) -> Optional[
    Tuple[
        np.ndarray,
        Optional[np.ndarray],
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        int,
        float,
        float,
        float,
        float,
    ]
]:
    """Compute canonical vertical ROI & gap corridor around two left-to-right ordered windings."""
    ih, iw = work_ink.shape[:2]
    ax0, ay0, aw, ah = ba
    bx0, by0, bw, bh = bb
    a_cx, b_cx = ax0 + 0.5 * aw, bx0 + 0.5 * bw

    ov_y0 = max(0, int(round(max(ay0, by0))))
    ov_y1 = min(ih, int(round(min(ay0 + ah, by0 + bh))))
    if ov_y1 - ov_y0 < 10:
        ov_y0 = max(0, int(round(min(ay0, by0))))
        ov_y1 = min(ih, int(round(max(ay0 + ah, by0 + bh))))
    if ov_y1 - ov_y0 < 10:
        return None

    pad_x = max(8, int(round(0.25 * max(aw, bw))))
    pad_y = max(8, int(round(0.15 * max(ah, bh))))
    rx0 = max(0, int(round(ax0)) - pad_x)
    rx1 = min(iw, int(round(bx0 + bw)) + pad_x)
    ry0 = max(0, int(round(min(ay0, by0))) - pad_y)
    ry1 = min(ih, int(round(max(ay0 + ah, by0 + bh))) + pad_y)
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return None

    roi_ink = (work_ink[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    roi_dot = (work_dot[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255 if work_dot is not None else None
    roi_combined = cv2.bitwise_or(roi_ink, roi_dot) if roi_dot is not None else roi_ink

    raw_gap_x0, raw_gap_x1 = float(ax0 + aw), float(bx0)
    cor_x0 = max(int(round(a_cx + 0.15 * aw)), int(round(raw_gap_x0 - min(6.0, 0.22 * aw)))) - rx0
    cor_x1 = min(int(round(b_cx - 0.15 * bw)), int(round(raw_gap_x1 + min(6.0, 0.22 * bw)))) - rx0
    cor_y0 = max(0, ov_y0 - ry0)
    cor_y1 = min(ry1 - ry0, ov_y1 - ry0)
    if cor_x1 <= cor_x0 + 1 or cor_y1 <= cor_y0 + 8:
        return None
    return (
        roi_combined,
        roi_dot,
        rx0,
        rx1,
        ry0,
        ry1,
        cor_x0,
        cor_x1,
        cor_y0,
        cor_y1,
        a_cx,
        b_cx,
        raw_gap_x0,
        raw_gap_x1,
    )


def classify_core_bar_strip(
    clean_ink: np.ndarray,
    bbox_a: Tuple[int, int, int, int],
    bbox_b: Tuple[int, int, int, int],
    *,
    axis: str = "V",
    stroke_w: float = 2.0,
    dotted_mask: Optional[np.ndarray] = None,
) -> Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int]]:
    """
    Classify the magnetic core ink strictly between two parallel overlapping windings
    `bbox_a` and `bbox_b` (`(x, y, w, h)`) along `axis` (`"V"` or `"H"`).

    Returns `(core_type, isolated_core_mask_global, gap_corridor_xyxy)` where:
      - `core_type` is `"iron"`, `"ferrite"`, `"tuning_slug"`, or `"air"`.
      - `isolated_core_mask_global` is a uint8 mask (same shape as `clean_ink`, 0/255)
        covering ONLY isolated core-bar pixels strictly inside the gap (or `None` if `"air"`).
      - `gap_corridor_xyxy` is `(x0, y0, x1, y1)` of the sampled gap in global coords.
    """
    if clean_ink is None or clean_ink.size == 0:
        return "air", None, (0, 0, 0, 0)

    is_h = axis.upper() == "H"
    if is_h:
        work_ink = clean_ink.T
        work_dot = dotted_mask.T if (dotted_mask is not None and dotted_mask.shape == clean_ink.shape) else None
        ba = (bbox_a[1], bbox_a[0], bbox_a[3], bbox_a[2])
        bb = (bbox_b[1], bbox_b[0], bbox_b[3], bbox_b[2])
    else:
        work_ink = clean_ink
        work_dot = dotted_mask if (dotted_mask is not None and dotted_mask.shape == clean_ink.shape) else None
        ba, bb = bbox_a, bbox_b

    if (ba[0] + 0.5 * ba[2]) > (bb[0] + 0.5 * bb[2]):
        ba, bb = bb, ba

    prepared = _prepare_core_gap_roi(work_ink, work_dot, ba, bb)
    if prepared is None:
        return "air", None, (0, 0, 0, 0)
    (
        roi_combined,
        roi_dot,
        rx0,
        rx1,
        ry0,
        ry1,
        cor_x0,
        cor_x1,
        cor_y0,
        cor_y1,
        a_cx,
        b_cx,
        raw_gap_x0,
        raw_gap_x1,
    ) = prepared

    isolated_roi, isolated_cids = _extract_isolated_gap_core_mask(
        roi_combined,
        int(round(a_cx)) - rx0,
        int(round(b_cx)) - rx0,
        cor_y0,
        cor_y1,
        int(round(max(ba[3], bb[3]) * 1.45)) + 16,
        stroke_w,
    )
    gap_iso = isolated_roi[cor_y0:cor_y1, cor_x0:cor_x1]
    gap_dot = roi_dot[cor_y0:cor_y1, cor_x0:cor_x1] if roi_dot is not None else None

    has_diag_arrow = _detect_diagonal_arrow_in_gap(roi_combined, cor_x0, cor_x1, cor_y0, cor_y1, stroke_w)
    core_type, _score = _analyze_vertical_core_bands(gap_iso, stroke_w, dotted_gap=gap_dot)

    if core_type == "air" and (raw_gap_x1 - raw_gap_x0) >= 5:
        strict_x0 = max(0, int(round(raw_gap_x0 + 1)) - rx0)
        strict_x1 = min(rx1 - rx0, int(round(raw_gap_x1 - 1)) - rx0)
        if strict_x1 - strict_x0 >= 3:
            strict_sub = roi_combined[cor_y0:cor_y1, strict_x0:strict_x1]
            strict_dot = roi_dot[cor_y0:cor_y1, strict_x0:strict_x1] if roi_dot is not None else None
            core_type, _score = _analyze_vertical_core_bands(strict_sub, stroke_w, dotted_gap=strict_dot)

    if has_diag_arrow:
        core_type = "tuning_slug"

    global_mask: Optional[np.ndarray] = None
    if core_type != "air" and isolated_cids:
        work_mask = np.zeros_like(work_ink, dtype=np.uint8)
        work_mask[ry0:ry1, rx0:rx1] = isolated_roi
        global_mask = work_mask.T.copy() if is_h else work_mask

    gx0_w, gy0_w, gx1_w, gy1_w = rx0 + cor_x0, ry0 + cor_y0, rx0 + cor_x1, ry0 + cor_y1
    corridor_global = (gy0_w, gx0_w, gy1_w, gx1_w) if is_h else (gx0_w, gy0_w, gx1_w, gy1_w)
    return core_type, global_mask, corridor_global


# ---------------------------------------------------------------------------
# Public API 1: Image-Space Coupled Magnetic Grouping & Core Detection
# ---------------------------------------------------------------------------


def _build_ind_winding_info(
    elements: Sequence[Element],
    ind_indices: Sequence[int],
) -> Dict[int, Dict[str, Any]]:
    """Precompute axis, bulge sign, axial span, and lateral span for each inductor element."""
    info: Dict[int, Dict[str, Any]] = {}
    for idx in ind_indices:
        el = elements[idx]
        axis, bulge = _ind_axis_and_bulge(el)
        ax0, ax1, lat0, lat1 = _winding_span(el, axis)
        info[idx] = {
            "el": el,
            "axis": axis,
            "bulge": bulge,
            "ax0": ax0,
            "ax1": ax1,
            "ax_len": max(1.0, ax1 - ax0),
            "lat0": lat0,
            "lat1": lat1,
            "lat_w": max(1.0, lat1 - lat0),
            "lat_mid": 0.5 * (lat0 + lat1),
        }
    return info


def _evaluate_parallel_winding_pair(
    fa: Dict[str, Any],
    fb: Dict[str, Any],
    elements: Sequence[Element],
    shield_boxes: Sequence[Tuple[float, float, float, float]],
    ocr_tokens: Optional[Sequence[Any]],
    clean_ink: Optional[np.ndarray],
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
) -> Optional[Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int], bool, Optional[str]]]:
    """Evaluate whether two parallel windings couple; returns core/booster metadata or None."""
    if fa["axis"] != fb["axis"]:
        return None
    axis = fa["axis"]
    el_a, el_b = fa["el"], fb["el"]
    left_f, right_f = (fa, fb) if fa["lat_mid"] <= fb["lat_mid"] else (fb, fa)

    min_ax = min(fa["ax_len"], fb["ax_len"])
    max_ax = max(fa["ax_len"], fb["ax_len"])
    mean_w = 0.5 * (fa["lat_w"] + fb["lat_w"])
    ov_ax = max(0.0, min(fa["ax1"], fb["ax1"]) - max(fa["ax0"], fb["ax0"]))
    if (ov_ax / max(1.0, min_ax)) < 0.40:
        return None

    lat_cdist = right_f["lat_mid"] - left_f["lat_mid"]
    lat_gap = max(0.0, right_f["lat0"] - left_f["lat1"])
    if lat_cdist < 0.45 * min(fa["lat_w"], fb["lat_w"]):
        return None
    if lat_gap > max(56.0, 2.25 * mean_w) or lat_gap > 1.20 * max_ax:
        return None
    if _has_intervening_component(el_a, el_b, axis, elements):
        return None

    in_shield = _share_shield_box(el_a, el_b, shield_boxes)
    shared_ref = _shared_magnetic_refdes(el_a, el_b, ocr_tokens)
    are_facing_in = left_f["bulge"] == 1 and right_f["bulge"] == -1
    are_back_to_back = left_f["bulge"] == -1 and right_f["bulge"] == 1

    core_type = "air"
    core_mask_pair: Optional[np.ndarray] = None
    corridor = (0, 0, 0, 0)
    if clean_ink is not None:
        core_type, core_mask_pair, corridor = classify_core_bar_strip(
            clean_ink,
            el_a.bbox,
            el_b.bbox,
            axis=axis,
            stroke_w=stroke_w,
            dotted_mask=dotted_mask,
        )
    boosted = in_shield or bool(shared_ref) or (core_type != "air")

    coupled = False
    if are_facing_in:
        max_g = max(48.0, 2.10 * mean_w) if boosted else max(36.0, 1.45 * mean_w)
        max_g_ax = (1.15 if boosted else 0.85) * max_ax
        coupled = lat_gap <= max_g and lat_gap <= max_g_ax
    elif are_back_to_back:
        max_g = max(42.0, 1.75 * mean_w) if boosted else max(24.0, 0.90 * mean_w)
        coupled = boosted and lat_gap <= max_g and lat_gap <= 0.95 * max_ax
    else:
        coupled = boosted and lat_gap <= max(44.0, 1.80 * mean_w) and lat_gap <= 0.85 * max_ax

    if not coupled:
        return None
    return core_type, core_mask_pair, corridor, in_shield, shared_ref


def _cluster_parallel_windings(
    ind_indices: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    elements: Sequence[Element],
    shield_boxes: Sequence[Tuple[float, float, float, float]],
    ocr_tokens: Optional[Sequence[Any]],
    clean_ink: Optional[np.ndarray],
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
    uf: UnionFind[int],
) -> Tuple[
    Set[int],
    Dict[Tuple[int, int], Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int]]],
    Dict[Tuple[int, int], bool],
    Dict[Tuple[int, int], Optional[str]],
]:
    """Pass 1: cluster parallel overlapping windings and record per-pair core & booster data."""
    parallel_coupled: Set[int] = set()
    pair_core_info: Dict[Tuple[int, int], Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int]]] = {}
    pair_shield: Dict[Tuple[int, int], bool] = {}
    pair_refdes: Dict[Tuple[int, int], Optional[str]] = {}

    for pos_a in range(len(ind_indices)):
        ia = ind_indices[pos_a]
        fa = info[ia]
        for pos_b in range(pos_a + 1, len(ind_indices)):
            ib = ind_indices[pos_b]
            fb = info[ib]
            res = _evaluate_parallel_winding_pair(
                fa, fb, elements, shield_boxes, ocr_tokens, clean_ink, dotted_mask, stroke_w
            )
            if res is None:
                continue
            core_type, core_mask_pair, corridor, in_shield, shared_ref = res
            uf.union(ia, ib)
            parallel_coupled.add(ia)
            parallel_coupled.add(ib)
            key = (min(ia, ib), max(ia, ib))
            pair_core_info[key] = (core_type, core_mask_pair, corridor)
            pair_shield[key] = in_shield
            pair_refdes[key] = shared_ref
    return parallel_coupled, pair_core_info, pair_shield, pair_refdes


def _has_intervening_axial_component(
    fa: Dict[str, Any],
    fb: Dict[str, Any],
    elements: Sequence[Element],
) -> bool:
    """Return True if a non-inductor component sits inside the axial gap between stacked coils."""
    ax_g0 = min(fa["ax1"], fb["ax1"])
    ax_g1 = max(fa["ax0"], fb["ax0"])
    lat_lo = min(fa["lat0"], fb["lat0"])
    lat_hi = max(fa["lat1"], fb["lat1"])
    for other in elements:
        if other is fa["el"] or other is fb["el"]:
            continue
        if other.comp_type in ("ind", "ind_tapped", "gnd", "ext_port"):
            continue
        o_ax = float(other.cy) if fa["axis"] == "V" else float(other.cx)
        o_lat = float(other.cx) if fa["axis"] == "V" else float(other.cy)
        if (ax_g0 + 2.0) <= o_ax <= (ax_g1 - 2.0) and (lat_lo - 4.0) <= o_lat <= (lat_hi + 4.0):
            return True
    return False


def _cluster_coaxial_split_windings(
    ind_indices: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    elements: Sequence[Element],
    shield_boxes: Sequence[Tuple[float, float, float, float]],
    ocr_tokens: Optional[Sequence[Any]],
    parallel_coupled: Set[int],
    uf: UnionFind[int],
) -> None:
    """Pass 2: merge coaxial stacked split-secondary/primary windings adjacent to coupled coils."""
    for pos_a in range(len(ind_indices)):
        ia = ind_indices[pos_a]
        fa = info[ia]
        for pos_b in range(pos_a + 1, len(ind_indices)):
            ib = ind_indices[pos_b]
            fb = info[ib]
            if fa["axis"] != fb["axis"]:
                continue
            if ia not in parallel_coupled and ib not in parallel_coupled:
                continue
            if uf.find(ia) == uf.find(ib):
                continue
            mean_w = 0.5 * (fa["lat_w"] + fb["lat_w"])
            if abs(fa["lat_mid"] - fb["lat_mid"]) > max(14.0, 0.55 * mean_w):
                continue
            if fa["bulge"] != fb["bulge"]:
                continue
            ax_gap = max(0.0, max(fa["ax0"], fb["ax0"]) - min(fa["ax1"], fb["ax1"]))
            min_ax = min(fa["ax_len"], fb["ax_len"])
            in_shield = _share_shield_box(fa["el"], fb["el"], shield_boxes)
            shared_ref = _shared_magnetic_refdes(fa["el"], fb["el"], ocr_tokens)
            max_ax_gap = (
                max(48.0, 0.75 * min_ax)
                if (in_shield or shared_ref)
                else min(45.0, max(24.0, 0.55 * min_ax))
            )
            if ax_gap > max_ax_gap or _has_intervening_axial_component(fa, fb, elements):
                continue
            uf.union(ia, ib)


def _annotate_magnetic_group_members(
    elements: Sequence[Element],
    members: Sequence[int],
    axis: str,
    gid: str,
    best_core: str,
    coupling_k: float,
) -> None:
    """Write magnetic group metadata onto each member's `coil` and `vector_evidence`."""
    for idx in members:
        el = elements[idx]
        coil = el.ensure_coil()
        coil.magnetic_group_id = gid
        coil.core_type = best_core
        coil.magnetic_axis = axis
        coil.coupling_k = coupling_k
        if el.vector_evidence is not None:
            el.vector_evidence["magnetic_group_id"] = gid
            el.vector_evidence["core_type"] = best_core
            el.vector_evidence["magnetic_axis"] = axis
            el.vector_evidence["coupling_k"] = coupling_k


def _build_magnetic_group_results(
    elements: Sequence[Element],
    raw_groups: List[List[int]],
    info: Dict[int, Dict[str, Any]],
    clean_ink: Optional[np.ndarray],
    pair_core_info: Dict[Tuple[int, int], Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int]]],
    pair_shield: Dict[Tuple[int, int], bool],
    pair_refdes: Dict[Tuple[int, int], Optional[str]],
) -> MagneticGroupingResult:
    """Sort coupled groups deterministically, annotate members, and assemble global core mask."""
    raw_groups.sort(key=lambda ms: (min(elements[i].cy for i in ms), min(elements[i].cx for i in ms)))

    combined_core_mask: Optional[np.ndarray] = (
        np.zeros_like(clean_ink, dtype=np.uint8) if clean_ink is not None else None
    )
    groups_out: List[MagneticGroupInfo] = []
    core_priority = {"air": 0, "iron": 1, "ferrite": 2, "tuning_slug": 3}

    for g_num, members in enumerate(raw_groups, start=1):
        gid = f"MG{g_num}"
        axis = info[members[0]]["axis"]

        best_core = "air"
        corridors: List[Tuple[int, int, int, int]] = []
        any_shield = False
        grp_ref: Optional[str] = None

        for a_i in range(len(members)):
            for b_i in range(a_i + 1, len(members)):
                key = (min(members[a_i], members[b_i]), max(members[a_i], members[b_i]))
                if key in pair_core_info:
                    ct, cmask, corr = pair_core_info[key]
                    if core_priority.get(ct, 0) > core_priority.get(best_core, 0):
                        best_core = ct
                    if corr != (0, 0, 0, 0):
                        corridors.append(corr)
                    if cmask is not None and combined_core_mask is not None:
                        combined_core_mask = cv2.bitwise_or(combined_core_mask, cmask)
                if pair_shield.get(key):
                    any_shield = True
                if grp_ref is None and pair_refdes.get(key):
                    grp_ref = pair_refdes[key]

        coupling_k = 0.95 if best_core == "air" else 0.99
        _annotate_magnetic_group_members(elements, members, axis, gid, best_core, coupling_k)
        _ensure_outward_tap_clearance_px(elements, members, info, axis)

        groups_out.append(
            MagneticGroupInfo(
                group_id=gid,
                member_indices=sorted(members),
                axis=axis,
                core_type=best_core,
                coupling_k=coupling_k,
                core_corridors_px=corridors,
                shield_enclosed=any_shield,
                shared_refdes=grp_ref,
            )
        )

    if combined_core_mask is not None and not np.any(combined_core_mask):
        combined_core_mask = None
    return MagneticGroupingResult(groups=groups_out, core_bar_mask=combined_core_mask)


def detect_and_annotate_magnetic_groups(
    elements: Sequence[Element],
    *,
    binary: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    ocr_tokens: Optional[Sequence[Any]] = None,
    bgr: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
) -> MagneticGroupingResult:
    """
    Cluster coupled `ind` windings in working image coordinates, classify their
    magnetic core style (`"iron"`, `"ferrite"`, `"tuning_slug"`, `"air"`) from
    gap-strip ink pixels, annotate all grouped `Element`s in place with:
      - `magnetic_group_id`
      - `core_type`
      - `magnetic_axis` (`"V"` or `"H"`)
      - `coupling_k` (`0.99` for iron/ferrite/tuning_slug, `0.95` for air)
    and return a `MagneticGroupingResult` with isolated `core_bar_mask` for wire tracing.
    """
    ind_indices = [i for i, el in enumerate(elements) if el.comp_type in ("ind", "ind_tapped")]
    if len(ind_indices) < 2:
        return MagneticGroupingResult()

    clean_ink: Optional[np.ndarray] = None
    if binary is not None and binary.size > 0:
        clean_ink = extract_clean_black_ink(binary, bgr=bgr)
        if clean_ink.size == 0:
            clean_ink = (binary > 0).astype(np.uint8) * 255

    shield_boxes = _extract_dashed_shield_boxes(dotted_tracks)
    info = _build_ind_winding_info(elements, ind_indices)

    uf: UnionFind[int] = UnionFind()
    for idx in ind_indices:
        uf.add(idx)

    parallel_coupled, pair_core_info, pair_shield, pair_refdes = _cluster_parallel_windings(
        ind_indices, info, elements, shield_boxes, ocr_tokens, clean_ink, dotted_mask, stroke_w, uf
    )
    if parallel_coupled:
        _cluster_coaxial_split_windings(
            ind_indices, info, elements, shield_boxes, ocr_tokens, parallel_coupled, uf
        )

    by_root: Dict[int, List[int]] = defaultdict(list)
    for idx in ind_indices:
        by_root[uf.find(idx)].append(idx)
    raw_groups = [members for members in by_root.values() if len(members) >= 2]
    if not raw_groups:
        return MagneticGroupingResult()

    return _build_magnetic_group_results(
        elements, raw_groups, info, clean_ink, pair_core_info, pair_shield, pair_refdes
    )


__all__ = [
    "MagneticGroupInfo",
    "MagneticGroupingResult",
    "VALID_CORE_TYPES",
    "_attach_extra_ind_spine_taps",
    "_check_outward_tap_against_trace",
    "_ensure_outward_tap_clearance_px",
    "_extract_dashed_shield_boxes",
    "_ind_axis_and_bulge",
    "_ind_end_pins_world",
    "_ind_has_tap_on_world_side",
    "_origin_for_ind_coords",
    "align_magnetic_groups_on_grid",
    "attach_extra_ind_spine_taps",
    "classify_core_bar_strip",
    "detect_and_annotate_magnetic_groups",
    "get_magnetic_core_obstacles",
]
