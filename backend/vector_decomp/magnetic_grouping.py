"""
Coupled Magnetic Grouping, Core-Bar Pixel Detection & Shared-Axis Grid Alignment.

Implements Phase 4.2 of the Independent Coil-Winding Decomposition architecture:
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
  3. **Shared-Axis Snapping & Outward Tap Clearance (`align_magnetic_groups_on_grid`)**:
     Snaps coupled windings onto a shared H or V axis on the 16-unit schematic grid
     BEFORE wire routing, normalizes canonical lateral spacing (`48u` or `64u`),
     preserves facing orientations (`R0 <-> R180`, `R90 <-> R270`), ensures outward
     tap clearance away from the core gap, and emits core-corridor wire obstacles
     (`get_magnetic_core_obstacles`) so zero wires cross through magnetic cores.
"""

from __future__ import annotations

import copy
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element, Pin

from ..models import ComponentModel
from ..vintage_library import (
    GRID_SIZE,
    build_tapped_ind_custom_pins,
    get_world_pins,
    snap_to_grid,
    transform_point,
    transform_side,
)
from .diode_verifier import extract_clean_black_ink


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

def _ind_axis_and_bulge(el: Element) -> Tuple[str, int]:
    """
    Return `(axis, bulge_sign)` for an `ind` element:
      - `"V"` (`R0`/`R180`): `bulge_sign = +1` (`R0`, +x right), `-1` (`R180`, -x left)
      - `"H"` (`R90`/`R270`): `bulge_sign = +1` (`R90`, +y down), `-1` (`R270`, -y up)
    """
    rot = str(el.rotation or "R0").upper()
    if rot in ("R90", "M90"):
        return "H", 1
    if rot in ("R270", "M270"):
        return "H", -1
    if rot in ("R180", "M180"):
        return "V", -1
    if rot in ("R0", "M0"):
        return "V", 1
    ann_ax = str((el.coil.winding_axis if el.coil is not None else None) or "").upper()
    if ann_ax == "H":
        return "H", 1
    if ann_ax == "V":
        return "V", 1
    return ("H", 1) if el.bbox[2] > el.bbox[3] * 1.15 else ("V", 1)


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
    h_tracks: List[Tuple[float, float, float]] = []  # (y, x0, x1)
    v_tracks: List[Tuple[float, float, float]] = []  # (x, y0, y1)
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
        # Only treat `T*`/`IT*`/`F*` (transformer / IF can prefixes) as shared-pair tokens
        # when checking unassociated OCR tokens (avoid grouping two nearby `L101`/`L102` chokes).
        if not txt.startswith(("T", "IT", "F", "IF", "XF")):
            continue
        tcx = float(getattr(tok, "cx", 0.0))
        tcy = float(getattr(tok, "cy", 0.0))
        # Distance from token center to the pair's bounding box
        dx_b = max(pair_x0 - tcx, 0.0, tcx - pair_x1)
        dy_b = max(pair_y0 - tcy, 0.0, tcy - pair_y1)
        d_box = math.hypot(dx_b, dy_b)
        if d_box <= best_d:
            # Prefer tokens roughly centered over/under/inside the pair rather than off to one side
            if math.hypot(tcx - mx, tcy - my) <= max(85.0, 1.05 * pair_span):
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

    # Reject if the seed center point sits strictly inside a continuous vertical core bar
    # with no diagonal departure outside the bar's x-corridor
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
            # Must span cleanly across a substantial lateral distance (never a thin vertical bar)
            if ((pos_run + neg_run) * abs(ux)) < max(12.0, min(20.0, 0.70 * gw + 6.0)):
                continue

            # Both perpendicular flanking corridors along the diagonal must be clean white
            # (strictly rejects twin solid bars or closely-spaced facing helical loops!)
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

    # 1. Layer-1 dotted/dashed mask inside the gap directly flags dashed ferrite core bars
    dotted_cov = 0.0
    if dotted_gap is not None and dotted_gap.shape == gap_mask.shape and np.any(dotted_gap > 0):
        d_col = (dotted_gap > 0).mean(axis=0)
        dotted_cov = float(d_col.max()) if d_col.size else 0.0

    mask_bool = gap_mask > 0
    col_cov = mask_bool.mean(axis=0)
    max_col_cov = float(col_cov.max()) if col_cov.size else 0.0
    tot_fill = float(mask_bool.mean())

    if max_col_cov < 0.14 and dotted_cov < 0.18:
        return "air", 0.0
    if tot_fill < 0.015 and dotted_cov < 0.18:
        return "air", 0.0

    # Group contiguous inked columns (`col_cov >= 0.12`) into vertical stroke bands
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
        band_w = int(e_c - s_c)
        if band_w > max(max_bar_w, int(round(0.70 * gw))):
            # Too wide to be a thin core bar (e.g. thick clutter) — inspect peak column only
            peak_c = int(s_c + np.argmax(col_cov[s_c:e_c]))
            r0 = max(int(s_c), peak_c - 1)
            r1 = min(int(e_c), peak_c + 2)
            row_ink = mask_bool[:, r0:r1].any(axis=1)
        else:
            row_ink = mask_bool[:, s_c:e_c].any(axis=1)

        ys = np.flatnonzero(row_ink)
        if ys.size < max(6, int(round(0.16 * gh))):
            continue
        y_top, y_bot = int(ys[0]), int(ys[-1])
        span = y_bot - y_top + 1
        span_frac = float(span) / float(gh)
        if span_frac < 0.32:
            continue
        best_span_frac = max(best_span_frac, span_frac)

        sub_rows = row_ink[y_top : y_bot + 1]
        # Measure contiguous ink runs and white gaps along this vertical stroke band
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
        max_run = max(run_lens) if run_lens else 0
        max_run_frac = float(max_run) / float(max(1, span))

        # Segmented / dashed stroke (`ferrite`): >= 3 dashes (or 2 clear short dashes with wide gap)
        if len(run_lens) >= 3 and len(white_gaps) >= 2 and fill_in_span <= 0.80 and max_run_frac <= 0.55:
            ferrite_votes += 1
        elif len(run_lens) == 2 and len(white_gaps) >= 1 and fill_in_span <= 0.70 and max_run_frac <= 0.52:
            ferrite_votes += 1
        elif max_run_frac >= 0.68 or (fill_in_span >= 0.78 and len(white_gaps) <= 1):
            iron_votes += 1
        elif len(white_gaps) >= 2 and fill_in_span <= 0.72:
            ferrite_votes += 1
        elif fill_in_span >= 0.50:
            iron_votes += 1

    if ferrite_votes > 0 and iron_votes == 0:
        return "ferrite", best_span_frac
    if iron_votes > 0 and ferrite_votes == 0:
        # Check if Layer-1 dotted mask flagged most of this band as dashed
        if dotted_cov >= 0.25 and max_col_cov < 0.65:
            return "ferrite", max(best_span_frac, dotted_cov)
        return "iron", best_span_frac
    if iron_votes > 0 and ferrite_votes > 0:
        return ("ferrite" if dotted_cov >= 0.20 else "iron"), best_span_frac
    if dotted_cov >= 0.22:
        return "ferrite", dotted_cov
    return "air", 0.0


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

    is_h = (axis.upper() == "H")
    if is_h:
        work_ink = clean_ink.T
        work_dot = dotted_mask.T if (dotted_mask is not None and dotted_mask.shape == clean_ink.shape) else None
        ba = (bbox_a[1], bbox_a[0], bbox_a[3], bbox_a[2])
        bb = (bbox_b[1], bbox_b[0], bbox_b[3], bbox_b[2])
    else:
        work_ink = clean_ink
        work_dot = dotted_mask if (dotted_mask is not None and dotted_mask.shape == clean_ink.shape) else None
        ba = bbox_a
        bb = bbox_b

    # Order left-to-right in canonical vertical frame
    if (ba[0] + 0.5 * ba[2]) > (bb[0] + 0.5 * bb[2]):
        ba, bb = bb, ba

    ih, iw = work_ink.shape[:2]
    ax0, ay0, aw, ah = ba
    bx0, by0, bw, bh = bb
    a_cx = ax0 + 0.5 * aw
    b_cx = bx0 + 0.5 * bw

    ov_y0 = max(0, int(round(max(ay0, by0))))
    ov_y1 = min(ih, int(round(min(ay0 + ah, by0 + bh))))
    if ov_y1 - ov_y0 < 10:
        # Fallback to union if windings are slightly staggered vertically
        ov_y0 = max(0, int(round(min(ay0, by0))))
        ov_y1 = min(ih, int(round(max(ay0 + ah, by0 + bh))))
    if ov_y1 - ov_y0 < 10:
        return "air", None, (0, 0, 0, 0)

    # Local ROI spanning both windings so connected-component analysis separates
    # winding loops + external wires cleanly from isolated core bars in the gap!
    pad_x = max(8, int(round(0.25 * max(aw, bw))))
    pad_y = max(8, int(round(0.15 * max(ah, bh))))
    rx0 = max(0, int(round(ax0)) - pad_x)
    rx1 = min(iw, int(round(bx0 + bw)) + pad_x)
    ry0 = max(0, int(round(min(ay0, by0))) - pad_y)
    ry1 = min(ih, int(round(max(ay0 + ah, by0 + bh))) + pad_y)
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return "air", None, (0, 0, 0, 0)

    roi_ink = (work_ink[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    # Include Layer-1 dotted ink in the gap if orig_binary didn't already have it
    if work_dot is not None:
        roi_dot = (work_dot[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
        roi_combined = cv2.bitwise_or(roi_ink, roi_dot)
    else:
        roi_dot = None
        roi_combined = roi_ink

    # Define the inner gap corridor in ROI coordinates:
    # Allow up to `min(6px, 0.22 * w)` inward from tight YOLO bbox edges ONLY for
    # CCs disconnected from the winding bodies (catches tight boxes overlapping core bars!).
    raw_gap_x0 = ax0 + aw
    raw_gap_x1 = bx0
    inward_a = min(6.0, 0.22 * aw)
    inward_b = min(6.0, 0.22 * bw)
    cor_x0 = max(int(round(a_cx + 0.15 * aw)), int(round(raw_gap_x0 - inward_a))) - rx0
    cor_x1 = min(int(round(b_cx - 0.15 * bw)), int(round(raw_gap_x1 + inward_b))) - rx0
    cor_y0 = max(0, ov_y0 - ry0)
    cor_y1 = min(ry1 - ry0, ov_y1 - ry0)

    if cor_x1 <= cor_x0 + 1 or cor_y1 <= cor_y0 + 8:
        return "air", None, (0, 0, 0, 0)

    # Isolate CCs strictly bounded inside the inter-winding corridor (never touching
    # outer winding halves or extending far into external circuit wires!)
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(roi_combined, connectivity=8)
    left_wall_roi = int(round(a_cx)) - rx0
    right_wall_roi = int(round(b_cx)) - rx0
    max_cc_h = int(round(max(ah, bh) * 1.45)) + 16
    isolated_roi = np.zeros_like(roi_combined)
    isolated_cids: List[int] = []

    for cid in range(1, n_cc):
        cx0, cy0, cw, ch, area = [int(v) for v in cc_stats[cid]]
        if area < 4:
            continue
        # Must NOT enter the outer half of either winding (prevents erasing coils or cross wires)
        if cx0 <= left_wall_roi or (cx0 + cw) >= right_wall_roi:
            continue
        # Must NOT run far outside the transformer vertically (prevents erasing long vertical bus wires!)
        if ch > max_cc_h:
            continue
        # Must intersect the vertical overlap corridor
        if (cy0 + ch) < cor_y0 or cy0 > cor_y1:
            continue
        # Reject purely horizontal connecting wires bridging left-to-right across the gap
        if cw > max(10, int(round(2.5 * stroke_w))) and ch <= max(5, int(round(2.2 * stroke_w))):
            continue
        isolated_cids.append(cid)
        isolated_roi[cc_lbl == cid] = 255

    gap_iso = isolated_roi[cor_y0:cor_y1, cor_x0:cor_x1]
    gap_dot = roi_dot[cor_y0:cor_y1, cor_x0:cor_x1] if roi_dot is not None else None

    # Check for diagonal tuning-slug arrow crossing the gap (checked on `roi_combined`
    # because diagonal arrows may touch a coil loop or core bar!)
    has_diag_arrow = _detect_diagonal_arrow_in_gap(
        roi_combined, cor_x0, cor_x1, cor_y0, cor_y1, stroke_w
    )

    core_type, _score = _analyze_vertical_core_bands(gap_iso, stroke_w, dotted_gap=gap_dot)

    # Fallback: if isolated CC mask was empty (e.g. core bar bled 1px onto a coil arc)
    # AND there is a clear inter-bbox gap >= 5px, inspect the strict clear gap directly!
    if core_type == "air" and (raw_gap_x1 - raw_gap_x0) >= 5:
        strict_x0 = max(0, int(round(raw_gap_x0 + 1)) - rx0)
        strict_x1 = min(rx1 - rx0, int(round(raw_gap_x1 - 1)) - rx0)
        if strict_x1 - strict_x0 >= 3:
            strict_sub = roi_combined[cor_y0:cor_y1, strict_x0:strict_x1]
            strict_dot = roi_dot[cor_y0:cor_y1, strict_x0:strict_x1] if roi_dot is not None else None
            core_type, _score = _analyze_vertical_core_bands(strict_sub, stroke_w, dotted_gap=strict_dot)

    if has_diag_arrow:
        core_type = "tuning_slug"

    # Build global isolated core-bar mask strictly for non-air cores so wire tracing
    # never treats core bars as electrical wires shorting primary to secondary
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

    # Precompute per-ind geometry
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

    # Union-Find over `ind_indices`
    parent: Dict[int, int] = {i: i for i in ind_indices}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Track pairwise core results & which windings have a parallel coupled partner
    parallel_coupled: Set[int] = set()
    pair_core_info: Dict[Tuple[int, int], Tuple[str, Optional[np.ndarray], Tuple[int, int, int, int]]] = {}
    pair_shield: Dict[Tuple[int, int], bool] = {}
    pair_refdes: Dict[Tuple[int, int], Optional[str]] = {}

    # Pass 1: Parallel overlapping windings (same primary axis, >= 40% axial overlap)
    for pos_a in range(len(ind_indices)):
        ia = ind_indices[pos_a]
        fa = info[ia]
        for pos_b in range(pos_a + 1, len(ind_indices)):
            ib = ind_indices[pos_b]
            fb = info[ib]
            if fa["axis"] != fb["axis"]:
                continue
            axis = fa["axis"]
            el_a, el_b = fa["el"], fb["el"]

            # Order laterally left-to-right (V) or top-to-bottom (H)
            if fa["lat_mid"] <= fb["lat_mid"]:
                left_f, right_f = fa, fb
            else:
                left_f, right_f = fb, fa

            min_ax = min(fa["ax_len"], fb["ax_len"])
            max_ax = max(fa["ax_len"], fb["ax_len"])
            mean_w = 0.5 * (fa["lat_w"] + fb["lat_w"])
            ov_ax = max(0.0, min(fa["ax1"], fb["ax1"]) - max(fa["ax0"], fb["ax0"]))
            ov_frac = ov_ax / max(1.0, min_ax)
            if ov_frac < 0.40:
                continue

            lat_cdist = right_f["lat_mid"] - left_f["lat_mid"]
            lat_gap = max(0.0, right_f["lat0"] - left_f["lat1"])
            # Must be laterally side-by-side (not coaxial)
            if lat_cdist < 0.45 * min(fa["lat_w"], fb["lat_w"]):
                continue

            # Hard upper distance cap before doing any pixel work
            hard_max_gap = max(56.0, 2.25 * mean_w)
            if lat_gap > hard_max_gap or lat_gap > 1.20 * max_ax:
                continue

            # Reject if an unrelated component sits strictly inside the gap between them
            if _has_intervening_component(el_a, el_b, axis, elements):
                continue

            in_shield = _share_shield_box(el_a, el_b, shield_boxes)
            shared_ref = _shared_magnetic_refdes(el_a, el_b, ocr_tokens)
            # Facing loops: left bulges right (+1) & right bulges left (-1)
            are_facing_in = (left_f["bulge"] == 1 and right_f["bulge"] == -1)
            are_back_to_back = (left_f["bulge"] == -1 and right_f["bulge"] == 1)

            # Sample core-bar pixels in the gap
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
            has_core_ink = core_type != "air"
            boosted = in_shield or bool(shared_ref) or has_core_ink

            coupled = False
            if are_facing_in:
                max_g = max(48.0, 2.10 * mean_w) if boosted else max(36.0, 1.45 * mean_w)
                max_g_ax = (1.15 if boosted else 0.85) * max_ax
                if lat_gap <= max_g and lat_gap <= max_g_ax:
                    coupled = True
            elif are_back_to_back:
                max_g = max(42.0, 1.75 * mean_w) if boosted else max(24.0, 0.90 * mean_w)
                if boosted and lat_gap <= max_g and lat_gap <= 0.95 * max_ax:
                    coupled = True
            else:
                # Same bulge direction (e.g. middle winding in a 3-winding transformer):
                # require physical core ink, enclosing shield box, or shared transformer RefDes
                if boosted and lat_gap <= max(44.0, 1.80 * mean_w) and lat_gap <= 0.85 * max_ax:
                    coupled = True

            if coupled:
                _union(ia, ib)
                parallel_coupled.add(ia)
                parallel_coupled.add(ib)
                key = (min(ia, ib), max(ia, ib))
                pair_core_info[key] = (core_type, core_mask_pair, corridor)
                pair_shield[key] = in_shield
                pair_refdes[key] = shared_ref

    # Pass 2: Coaxial split-secondary / split-primary windings immediately stacked along
    # the same column adjacent to an already parallel-coupled winding (e.g. Pioneer T7!)
    if parallel_coupled:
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
                if _find(ia) == _find(ib):
                    continue
                # Coaxial: nearly identical lateral center AND same rotation/bulge direction
                mean_w = 0.5 * (fa["lat_w"] + fb["lat_w"])
                if abs(fa["lat_mid"] - fb["lat_mid"]) > max(14.0, 0.55 * mean_w):
                    continue
                if fa["bulge"] != fb["bulge"]:
                    continue
                # Tight axial gap (e.g. <= 0.55 * shorter winding length and <= 48px)
                ax_gap = max(0.0, max(fa["ax0"], fb["ax0"]) - min(fa["ax1"], fb["ax1"]))
                min_ax = min(fa["ax_len"], fb["ax_len"])
                in_shield = _share_shield_box(fa["el"], fb["el"], shield_boxes)
                shared_ref = _shared_magnetic_refdes(fa["el"], fb["el"], ocr_tokens)
                max_ax_gap = max(48.0, 0.75 * min_ax) if (in_shield or shared_ref) else min(45.0, max(24.0, 0.55 * min_ax))
                if ax_gap > max_ax_gap:
                    continue
                # Ensure no non-inductor component sits inside the axial gap between stacked coils
                ax_g0 = min(fa["ax1"], fb["ax1"])
                ax_g1 = max(fa["ax0"], fb["ax0"])
                lat_lo = min(fa["lat0"], fb["lat0"])
                lat_hi = max(fa["lat1"], fb["lat1"])
                blocked_ax = False
                for other in elements:
                    if other is fa["el"] or other is fb["el"] or other.comp_type in ("ind", "ind_tapped", "gnd", "ext_port"):
                        continue
                    o_ax = float(other.cy) if fa["axis"] == "V" else float(other.cx)
                    o_lat = float(other.cx) if fa["axis"] == "V" else float(other.cy)
                    if (ax_g0 + 2.0) <= o_ax <= (ax_g1 - 2.0) and (lat_lo - 4.0) <= o_lat <= (lat_hi + 4.0):
                        blocked_ax = True
                        break
                if blocked_ax:
                    continue
                _union(ia, ib)

    # Assemble connected components of size >= 2
    by_root: Dict[int, List[int]] = defaultdict(list)
    for idx in ind_indices:
        by_root[_find(idx)].append(idx)

    raw_groups = [members for members in by_root.values() if len(members) >= 2]
    if not raw_groups:
        return MagneticGroupingResult()

    # Deterministic top-to-bottom, left-to-right group numbering (`MG1`, `MG2`, ...)
    raw_groups.sort(
        key=lambda ms: (
            min(elements[i].cy for i in ms),
            min(elements[i].cx for i in ms),
        )
    )

    combined_core_mask: Optional[np.ndarray] = None
    if clean_ink is not None:
        combined_core_mask = np.zeros_like(clean_ink, dtype=np.uint8)

    groups_out: List[MagneticGroupInfo] = []
    # Core type priority when a 3+-winding group has multiple gaps:
    # tuning_slug > ferrite > iron > air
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

        # Annotate every member element in place (both typed `coil` and `vector_evidence`)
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

        # Outward tap clearance check for ambiguous on-spine taps pointing into the core gap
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


def _ensure_outward_tap_clearance_px(
    elements: Sequence[Element],
    members: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    axis: str,
) -> None:
    """
    If a grouped winding carries a middle tap whose NN keypoint was ambiguous (right on
    the spine, `|lat_px| <= 3.5`) AND defaulted onto the side facing INTO the core gap
    between adjacent coupled columns, flip its local exit side outward away from the core.
    """
    lat_mids = [info[i]["lat_mid"] for i in members]
    grp_lat_min = min(lat_mids)
    grp_lat_max = max(lat_mids)
    if grp_lat_max - grp_lat_min < 8.0:
        return

    for idx in members:
        el = elements[idx]
        taps = el.coil.coil_taps if el.coil is not None else None
        if not taps:
            continue
        rot = str(el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        my_lat = info[idx]["lat_mid"]
        has_pos_nbr = any((info[o]["lat_mid"] - my_lat) > max(12.0, 0.50 * info[idx]["lat_w"]) for o in members if o != idx)
        has_neg_nbr = any((my_lat - info[o]["lat_mid"]) > max(12.0, 0.50 * info[idx]["lat_w"]) for o in members if o != idx)
        if has_pos_nbr == has_neg_nbr:
            # Middle column (both sides have neighbors) or single column -> leave tap side intact
            continue
        # Outward world cardinal direction away from the coupled neighbor(s)
        if axis == "V":
            out_world = "L" if has_pos_nbr else "R"
        else:
            out_world = "T" if has_pos_nbr else "B"

        changed = False
        for tap in taps:
            lat_px = abs(float(tap.get("lat_px", 99.0)))
            if lat_px > 3.5:
                continue
            cur_local = str(tap.get("side", "R")).upper()
            cur_world = transform_side(cur_local, rot)
            if cur_world != out_world:
                new_local = "L" if cur_local == "R" else "R"
                if transform_side(new_local, rot) == out_world:
                    tap["side"] = new_local
                    tap["world_side"] = out_world
                    changed = True
                    tname = str(tap.get("name", ""))
                    for p in el.pins:
                        if p.is_middle_tap and str(p.name or "") == tname:
                            p.side = out_world
                            p.lead_exit_dir = out_world
                            p.local_side = new_local
        if changed and el.vector_evidence is not None:
            el.vector_evidence["coil_taps"] = [dict(t) for t in taps]


# ---------------------------------------------------------------------------
# Public API 2: Shared-Axis Snapping & Canonical Grid Alignment (Before Routing!)
# ---------------------------------------------------------------------------

def _ind_end_pins_world(comp: ComponentModel) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Return `((p1_x, p1_y), (p2_x, p2_y))` for pins '1' and '2' of an `ind` component."""
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    p1 = next((p for p in wpins if str(p.get("name")) == "1"), wpins[0] if wpins else {"x": comp.x, "y": comp.y})
    p2 = next((p for p in wpins if str(p.get("name")) == "2"), wpins[1] if len(wpins) > 1 else p1)
    return (int(p1["x"]), int(p1["y"])), (int(p2["x"]), int(p2["y"]))


def _origin_for_ind_coords(
    comp: ComponentModel,
    axis: str,
    target_spine: int,
    target_ax0: int,
) -> Tuple[int, int]:
    """
    Compute grid-snapped `(comp.x, comp.y)` so an `ind` component's spine lies on
    `target_spine` (`x` for V, `y` for H) and its axial minimum pin (`min(p1, p2)`)
    lies at `target_ax0` (`y` for V, `x` for H).
    """
    p1, p2 = _ind_end_pins_world(comp)
    if axis == "V":
        cur_spine = p1[0]
        cur_ax0 = min(p1[1], p2[1])
        return int(comp.x + (target_spine - cur_spine)), int(comp.y + (target_ax0 - cur_ax0))
    cur_spine = p1[1]
    cur_ax0 = min(p1[0], p2[0])
    return int(comp.x + (target_ax0 - cur_ax0)), int(comp.y + (target_spine - cur_spine))


def _ind_has_tap_on_world_side(comp: ComponentModel, world_side: str) -> bool:
    """Return True if `comp` has any middle tap pin exiting on `world_side` (`L|R|T|B`)."""
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    for wp in wpins:
        nm = str(wp.get("name", "")).upper()
        if nm.startswith("TAP") or nm == "CT":
            if str(wp.get("side", "")).upper() == world_side:
                return True
    return False


def _check_outward_tap_against_trace(
    al: Any,
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    pa: Dict[str, str],
    inward_world_side: str,
    outward_world_side: str,
) -> None:
    """
    Verify whether a middle tap facing INTO the core gap actually has its traced wire
    exiting outward; if so, flip its local exit side outward and rebuild `custom_pins`
    so the tap wire never crosses through the core bar!
    """
    taps = (comp.annotations or {}).get("coil_taps") or (
        el.coil.coil_taps if el.coil is not None else None
    )
    if not taps:
        return
    rot = str(comp.rotation or el.rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        return

    axis = "H" if rot in ("R90", "R270") else "V"
    touches = al.trace.comp_touches.get(c_idx, [])
    updated = False

    for idx_t, tap in enumerate(taps):
        cur_local = str(tap.get("side", "R")).upper()
        cur_world = transform_side(cur_local, rot)
        if cur_world != inward_world_side:
            continue

        # Find traced segments for this tap's net and see which side of the coil they go toward
        pin_nm = "TAP" if len(taps) == 1 else f"TAP{idx_t + 1}"
        tnet = pa.get(pin_nm)
        tap_x = float(tap.get("x", el.cx))
        tap_y = float(tap.get("y", el.cy))
        goes_outward = False
        goes_inward = False

        if tnet:
            perp_segs = al.net_h_segs.get(tnet, ()) if axis == "V" else al.net_v_segs.get(tnet, ())
            for seg, _ in perp_segs:
                if axis == "V":
                    seg_y = 0.5 * (seg.y1 + seg.y2)
                    if abs(seg_y - tap_y) > max(18.0, 0.25 * el.bbox[3]):
                        continue
                    x_lo, x_hi = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
                    if x_lo < el.bbox[0] - 4.0 and x_hi <= el.bbox[0] + el.bbox[2] + 8.0:
                        if outward_world_side == "L":
                            goes_outward = True
                        else:
                            goes_inward = True
                    elif x_hi > el.bbox[0] + el.bbox[2] + 4.0 and x_lo >= el.bbox[0] - 8.0:
                        if outward_world_side == "R":
                            goes_outward = True
                        else:
                            goes_inward = True
                else:
                    seg_x = 0.5 * (seg.x1 + seg.x2)
                    if abs(seg_x - tap_x) > max(18.0, 0.25 * el.bbox[2]):
                        continue
                    y_lo, y_hi = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
                    if y_lo < el.bbox[1] - 4.0 and y_hi <= el.bbox[1] + el.bbox[3] + 8.0:
                        if outward_world_side == "T":
                            goes_outward = True
                        else:
                            goes_inward = True
                    elif y_hi > el.bbox[1] + el.bbox[3] + 4.0 and y_lo >= el.bbox[1] - 8.0:
                        if outward_world_side == "B":
                            goes_outward = True
                        else:
                            goes_inward = True

        # Also check rim touches for this net if segment check didn't fire
        if (not goes_outward) and (not goes_inward) and tnet:
            for t in touches:
                if t.net_name != tnet:
                    continue
                if axis == "V":
                    if t.x < el.cx - 3.0:
                        goes_outward |= (outward_world_side == "L")
                    elif t.x > el.cx + 3.0:
                        goes_outward |= (outward_world_side == "R")
                else:
                    if t.y < el.cy - 3.0:
                        goes_outward |= (outward_world_side == "T")
                    elif t.y > el.cy + 3.0:
                        goes_outward |= (outward_world_side == "B")

        if goes_outward and not goes_inward:
            new_local = "L" if cur_local == "R" else "R"
            if transform_side(new_local, rot) == outward_world_side:
                tap["side"] = new_local
                tap["world_side"] = outward_world_side
                updated = True

    if updated:
        cpins, cbbox = build_tapped_ind_custom_pins(taps)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        if comp.annotations is not None:
            comp.annotations["coil_taps"] = [dict(t) for t in taps]
        el.ensure_coil().coil_taps = [dict(t) for t in taps]


def align_magnetic_groups_on_grid(
    al: Any,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Set[int]:
    """
    Snap every coupled magnetic group (`magnetic_group_id`) onto a
    shared H or V axis with canonical lateral spacing (`48u` or `64u`) BEFORE wire
    projection, while respecting locked IC obstacles and foreign pins.

    Returns the set of component indices aligned & locked as magnetic group members.
    """
    groups: Dict[str, List[int]] = defaultdict(list)
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type not in ("ind", "ind_tapped"):
            continue
        el_gid = el.coil.magnetic_group_id if el.coil is not None else None
        gid = str(
            (comp.annotations or {}).get("magnetic_group_id")
            or el_gid
            or ""
        ).strip()
        if gid:
            groups[gid].append(c_idx)

    locked_indices: Set[int] = set()
    for gid, member_idxs in groups.items():
        if len(member_idxs) < 2:
            continue

        # Determine group axis
        axis = ""
        for idx in member_idxs:
            el_i = comp_elements[idx]
            el_ax = el_i.coil.magnetic_axis if el_i.coil is not None else None
            ax = str(
                (components[idx].annotations or {}).get("magnetic_axis")
                or el_ax
                or ""
            ).upper()
            if ax in ("V", "H"):
                axis = ax
                break
        if not axis:
            axis, _ = _ind_axis_and_bulge(comp_elements[member_idxs[0]])

        # Partition members into coaxial columns using image-space lateral coordinates
        member_items: List[Dict[str, Any]] = []
        mean_lat_w = float(
            np.mean([
                comp_elements[i].bbox[2] if axis == "V" else comp_elements[i].bbox[3]
                for i in member_idxs
            ])
        )
        for idx in member_idxs:
            el = comp_elements[idx]
            comp = components[idx]
            _, bulge = _ind_axis_and_bulge(el)
            p1, p2 = _ind_end_pins_world(comp)
            cur_spine = p1[0] if axis == "V" else p1[1]
            cur_ax0 = min(p1[1], p2[1]) if axis == "V" else min(p1[0], p2[0])
            member_items.append({
                "idx": idx,
                "el": el,
                "comp": comp,
                "bulge": bulge,
                "img_lat": float(el.cx if axis == "V" else el.cy),
                "img_ax0": float(el.bbox[1] if axis == "V" else el.bbox[0]),
                "img_ax1": float((el.bbox[1] + el.bbox[3]) if axis == "V" else (el.bbox[0] + el.bbox[2])),
                "cur_spine": cur_spine,
                "cur_ax0": cur_ax0,
            })

        member_items.sort(key=lambda it: it["img_lat"])
        col_tol = max(16.0, 0.60 * mean_lat_w)
        columns: List[List[Dict[str, Any]]] = []
        for it in member_items:
            if columns and abs(it["img_lat"] - float(np.mean([m["img_lat"] for m in columns[-1]]))) <= col_tol:
                columns[-1].append(it)
            else:
                columns.append([it])

        for col in columns:
            col.sort(key=lambda it: it["img_ax0"])

        # Step A: Outward tap clearance check using traced wire segments
        if len(columns) >= 2:
            for ci, col in enumerate(columns):
                has_pos = ci < len(columns) - 1
                has_neg = ci > 0
                if has_pos == has_neg:
                    continue
                if axis == "V":
                    in_side = "R" if has_pos else "L"
                    out_side = "L" if has_pos else "R"
                else:
                    in_side = "B" if has_pos else "T"
                    out_side = "T" if has_pos else "B"
                for it in col:
                    pa = comp_pin_tnet.get(it["comp"].id, {})
                    _check_outward_tap_against_trace(
                        al, it["idx"], it["el"], it["comp"], pa, in_side, out_side
                    )

        # Step B: Compute target axial coordinates (`target_ax0`) per member
        max_col_len = max(len(col) for col in columns)
        if max_col_len == 1:
            # All columns have 1 winding -> align EVERY winding onto ONE shared axial start!
            ax0_vals = [col[0]["cur_ax0"] for col in columns]
            shared_ax0 = snap_to_grid(float(np.median(ax0_vals)))
            for col in columns:
                col[0]["target_ax0"] = shared_ax0
        else:
            # Split-secondary / multi-winding stacked column(s):
            # 1. Lay out each stacked column without vertical/horizontal overlap (>= 96u pitch)
            stacked_spans: List[Tuple[int, int, float, float]] = []
            for col in columns:
                if len(col) >= 2:
                    base_ax0 = snap_to_grid(col[0]["cur_ax0"])
                    col[0]["target_ax0"] = base_ax0
                    prev_ax0 = base_ax0
                    for k in range(1, len(col)):
                        # Preserve natural step >= 96u (80u span + 16u clean gap), capped at 112u
                        nat_step = snap_to_grid(col[k]["cur_ax0"] - col[k - 1]["cur_ax0"])
                        step = max(96, min(112, nat_step))
                        col[k]["target_ax0"] = prev_ax0 + step
                        prev_ax0 = col[k]["target_ax0"]
                    stacked_spans.append((
                        col[0]["target_ax0"],
                        col[-1]["target_ax0"] + 80,
                        col[0]["img_ax0"],
                        col[-1]["img_ax1"],
                    ))

            # 2. Align each single-winding column symmetrically (or proportionally) to stacked span
            ref_top, ref_bot, ref_img0, ref_img1 = stacked_spans[0]
            ref_img_span = max(1.0, ref_img1 - ref_img0)
            ref_sch_span = max(80.0, float(ref_bot - ref_top))
            for col in columns:
                if len(col) == 1:
                    it = col[0]
                    it_img_mid = 0.5 * (it["img_ax0"] + it["img_ax1"])
                    rel_frac = (it_img_mid - ref_img0) / ref_img_span
                    # If nearly centered in image space (0.38..0.62), snap symmetrically to midpoint;
                    # if aligned with top winding (rel_frac < 0.38), align tops cleanly!
                    if 0.38 <= rel_frac <= 0.62:
                        sym_ax0 = snap_to_grid(0.5 * (ref_top + ref_bot) - 40.0)
                    elif rel_frac < 0.38:
                        sym_ax0 = ref_top
                    else:
                        sym_ax0 = ref_bot - 80
                    it["target_ax0"] = max(ref_top, min(ref_bot - 80, sym_ax0))

        # Step C: Compute target lateral spine coordinate per column (`48u` or `64u` canonical spacing)
        col_nat_spines = [snap_to_grid(float(np.median([it["cur_spine"] for it in col]))) for col in columns]
        col_target_spines: List[int] = [col_nat_spines[0]]

        for ci in range(len(columns) - 1):
            col_a = columns[ci]
            col_b = columns[ci + 1]
            nat_sep = col_nat_spines[ci + 1] - col_nat_spines[ci]

            # Check whether an inward-facing tap sits inside this gap
            in_a_side = "R" if axis == "V" else "B"
            in_b_side = "L" if axis == "V" else "T"
            has_inward_tap = any(_ind_has_tap_on_world_side(it["comp"], in_a_side) for it in col_a) or any(
                _ind_has_tap_on_world_side(it["comp"], in_b_side) for it in col_b
            )
            if has_inward_tap:
                sep = 80 if nat_sep >= 72 else 64
            else:
                # Canonical crisp spacing: 48u (28u body gap) for compact coils, 64u for wide transformers
                sep = 48 if nat_sep <= 56 else 64
            col_target_spines.append(col_target_spines[-1] + sep)

        # Recenter columns around the group's natural lateral midpoint so total displacement is minimal
        nat_mid = 0.5 * (col_nat_spines[0] + col_nat_spines[-1])
        tgt_mid = 0.5 * (col_target_spines[0] + col_target_spines[-1])
        lat_shift = snap_to_grid(nat_mid - tgt_mid)
        col_target_spines = [s + lat_shift for s in col_target_spines]

        # Compute base per-member target `(dx, dy)` shifts
        base_shifts: Dict[int, Tuple[int, int]] = {}
        for col, sp in zip(columns, col_target_spines):
            for it in col:
                comp = it["comp"]
                nx, ny = _origin_for_ind_coords(comp, axis, sp, int(it["target_ax0"]))
                base_shifts[it["idx"]] = (nx - int(comp.x), ny - int(comp.y))

        # Step D: Rigid whole-group collision check (try small rigid offsets if a member hits a locked pin/IC)
        def _group_shift_is_safe(g_dx: int, g_dy: int) -> bool:
            seen_group_pts: Dict[Tuple[int, int], str] = {}
            for it in member_items:
                idx = it["idx"]
                comp = it["comp"]
                pa = comp_pin_tnet.get(comp.id, {})
                bdx, bdy = base_shifts[idx]
                cdx, cdy = bdx + g_dx, bdy + g_dy
                if not al.is_safe_shift(comp, cdx, cdy, pa):
                    return False
                wpins = get_world_pins(comp.type, comp.x + cdx, comp.y + cdy, comp.rotation, custom_pins=comp.custom_pins)
                for wp in wpins:
                    pt = (int(wp["x"]), int(wp["y"]))
                    my_net = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                    if pt in seen_group_pts and seen_group_pts[pt] != my_net:
                        return False
                    seen_group_pts[pt] = my_net
            return True

        chosen_rigid: Optional[Tuple[int, int]] = None
        for cand_g in (
            (0, 0),
            (16, 0), (-16, 0), (0, 16), (0, -16),
            (32, 0), (-32, 0), (0, 32), (0, -32),
            (16, 16), (-16, 16), (16, -16), (-16, -16),
        ):
            if _group_shift_is_safe(cand_g[0], cand_g[1]):
                chosen_rigid = cand_g
                break

        if chosen_rigid is not None:
            gdx, gdy = chosen_rigid
            for it in member_items:
                idx = it["idx"]
                comp = it["comp"]
                bdx, bdy = base_shifts[idx]
                comp.x = int(comp.x + bdx + gdx)
                comp.y = int(comp.y + bdy + gdy)

        for it in member_items:
            al.lock_comp_pins(it["comp"])
            locked_indices.add(it["idx"])

    return locked_indices


# ---------------------------------------------------------------------------
# Public API 3: Core-Corridor Wire Obstacles (Zero Core Wire Crossings!)
# ---------------------------------------------------------------------------

def get_magnetic_core_obstacles(
    components: Sequence[ComponentModel],
) -> List[Tuple[int, int, int, int, Optional[str], Optional[int]]]:
    """
    Build rectangular obstacle boxes strictly inside the magnetic core gap between
    coupled `ind` columns so orthogonal wire projection & reconnection route around
    iron/ferrite/tuning_slug/air transformer cores with ZERO core wire crossings.

    Skips any gap rectangle that strictly contains a component pin (e.g. a rare
    inward-facing tap pin) so no genuine pin is ever blocked.
    """
    groups: Dict[str, List[ComponentModel]] = defaultdict(list)
    all_pin_pts: Set[Tuple[int, int]] = set()
    for comp in components:
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            all_pin_pts.add((int(wp["x"]), int(wp["y"])))
        if comp.type not in ("ind", "ind_tapped"):
            continue
        gid = str((comp.annotations or {}).get("magnetic_group_id") or "").strip()
        if gid:
            groups[gid].append(comp)

    obstacles: List[Tuple[int, int, int, int, Optional[str], Optional[int]]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        axis = ""
        for c in members:
            ax = str((c.annotations or {}).get("magnetic_axis") or "").upper()
            if ax in ("V", "H"):
                axis = ax
                break
        if not axis:
            h_cnt = sum(1 for c in members if str(c.rotation or "R0").upper() in ("R90", "R270", "M90", "M270"))
            axis = "H" if h_cnt * 2 > len(members) else "V"

        items: List[Dict[str, float]] = []
        for c in members:
            corners = [
                transform_point(16, 24, c.rotation),
                transform_point(26, 24, c.rotation),
                transform_point(16, 88, c.rotation),
                transform_point(26, 88, c.rotation),
            ]
            xs = [float(c.x) + pt[0] for pt in corners]
            ys = [float(c.y) + pt[1] for pt in corners]
            wx0, wx1, wy0, wy1 = min(xs), max(xs), min(ys), max(ys)
            if axis == "V":
                items.append({"perp0": wx0, "perp1": wx1, "perp_mid": 0.5 * (wx0 + wx1), "ax0": wy0, "ax1": wy1})
            else:
                items.append({"perp0": wy0, "perp1": wy1, "perp_mid": 0.5 * (wy0 + wy1), "ax0": wx0, "ax1": wx1})
        items.sort(key=lambda it: it["perp_mid"])

        cols: List[Dict[str, float]] = []
        for it in items:
            if cols and abs(it["perp_mid"] - cols[-1]["perp_mid"]) <= 12.0:
                last = cols[-1]
                last["perp0"] = min(last["perp0"], it["perp0"])
                last["perp1"] = max(last["perp1"], it["perp1"])
                last["perp_mid"] = 0.5 * (last["perp0"] + last["perp1"])
                last["ax0"] = min(last["ax0"], it["ax0"])
                last["ax1"] = max(last["ax1"], it["ax1"])
            else:
                cols.append(dict(it))

        for i in range(len(cols) - 1):
            ca, cb = cols[i], cols[i + 1]
            ov0 = int(math.ceil(max(ca["ax0"], cb["ax0"])))
            ov1 = int(math.floor(min(ca["ax1"], cb["ax1"])))
            p0 = int(math.ceil(ca["perp1"]))
            p1 = int(math.floor(cb["perp0"]))
            if ov1 - ov0 < 8 or p1 - p0 < 6:
                continue
            if axis == "V":
                ix0, iy0, ix1, iy1 = p0, ov0, p1, ov1
            else:
                ix0, iy0, ix1, iy1 = ov0, p0, ov1, p1
            # Never block any real pin sitting strictly inside the gap
            if any(ix0 < px < ix1 and iy0 < py < iy1 for px, py in all_pin_pts):
                continue
            obstacles.append((ix0, iy0, ix1, iy1, None, None))

    return obstacles


def _attach_extra_ind_spine_taps(
    trace: Any,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
) -> int:
    """
    Rare 5+ pin coil fallback (3+ middle taps beyond NN's 4-keypoint `(p0, p1, tap1, tap2)`
    capacity): when a 4-pin `ind` (already carrying `tap1` & `tap2`) has an additional traced
    wire terminating perpendicularly on its interior spine between `p0` and `p1` away from
    existing taps, attach it as `TAP3+` (with computed fractional `t` and local `"L"`/`"R"` side),
    rebuild `custom_pins`/`custom_bbox`, and bind its `PinTouch` before schematic projection.
    """
    from ..recognition.wires.schema import PinTouch

    if not trace.traced_segments or not comp_elements:
        return 0

    attached_total = 0
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if el.comp_type != "ind" or comp.type != "ind":
            continue
        existing_taps = list((el.coil.coil_taps if el.coil is not None else None) or [])
        if len(existing_taps) < 2:
            # 2-pin and 3-pin coils are already within NN's 4-kpt capacity; only fire for 5+ pin fallback
            continue

        rot = str(comp.rotation or el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        is_horiz = rot in ("R90", "R270")
        perp_orient = "V" if is_horiz else "H"

        bx, by, bw, bh = el.bbox
        coil_thick = float(max(6, bh if is_horiz else bw))
        coil_len = float(max(12, bw if is_horiz else bh))

        # Locate end leads p0 -> p1
        p0_pin = next((p for p in el.pins if str(p.name or "").lower() in ("p0", "1") and p.x is not None and p.y is not None), None)
        p1_pin = next((p for p in el.pins if str(p.name or "").lower() in ("p1", "2") and p.x is not None and p.y is not None), None)
        if p0_pin is not None and p1_pin is not None:
            p0 = (float(p0_pin.x), float(p0_pin.y))
            p1 = (float(p1_pin.x), float(p1_pin.y))
        else:
            ux_r, uy_r = transform_point(0, 1, rot)
            p0 = (el.cx - 0.5 * coil_len * ux_r, el.cy - 0.5 * coil_len * uy_r)
            p1 = (el.cx + 0.5 * coil_len * ux_r, el.cy + 0.5 * coil_len * uy_r)

        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        span = math.hypot(dx, dy)
        if span < 12.0:
            continue
        ux, uy = dx / span, dy / span
        bx_n, by_n = uy, -ux  # Canonical local "R" bulge normal across R0/R90/R180/R270

        # Nets already claimed by explicit keypoints on this coil
        touches = trace.comp_touches.get(c_idx, [])
        claimed_nets: Set[str] = {
            t.net_name for t in touches if t.from_keypoint and t.net_name
        }
        # Existing tap fractions & coordinates
        ex_tap_info: List[Tuple[float, str, float, float]] = []
        for et in existing_taps:
            et_t = float(et.get("t", et.get("tap_fraction", 0.5)))
            et_side = str(et.get("side", "R")).upper()
            et_x = float(et.get("x", p0[0] + et_t * dx))
            et_y = float(et.get("y", p0[1] + et_t * dy))
            ex_tap_info.append((et_t, et_side, et_x, et_y))

        wall_tol = max(12.0, 0.42 * coil_thick)
        min_seg_len = max(10.0, 0.30 * coil_thick)
        min_end_clear = max(8.0, 0.10 * span)

        # Gather all perpendicular segments approaching either side of the coil body
        approaches: List[Dict[str, Any]] = []
        for seg in trace.traced_segments:
            if seg.orient != perp_orient or not seg.net_name:
                continue
            if perp_orient == "H":
                seg_len = abs(seg.x2 - seg.x1)
                if seg_len < min_seg_len:
                    continue
                sy = 0.5 * (seg.y1 + seg.y2)
                if sy < by or sy > by + bh:
                    continue
                x_lo, x_hi = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
                # Skip single continuous pass-through wire crossing both sides
                if x_lo < bx - 4.0 and x_hi > bx + bw + 4.0:
                    continue
                if x_lo < bx - 4.0 and (bx - wall_tol) <= x_hi <= (bx + 0.70 * bw):
                    near_pt, far_pt = (x_hi, sy), (x_lo, sy)
                    wall_gap = max(0.0, bx - x_hi)
                elif x_hi > bx + bw + 4.0 and (bx + 0.30 * bw) <= x_lo <= (bx + bw + wall_tol):
                    near_pt, far_pt = (x_lo, sy), (x_hi, sy)
                    wall_gap = max(0.0, x_lo - (bx + bw))
                else:
                    continue
            else:
                seg_len = abs(seg.y2 - seg.y1)
                if seg_len < min_seg_len:
                    continue
                sx = 0.5 * (seg.x1 + seg.x2)
                if sx < bx or sx > bx + bw:
                    continue
                y_lo, y_hi = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
                if y_lo < by - 4.0 and y_hi > by + bh + 4.0:
                    continue
                if y_lo < by - 4.0 and (by - wall_tol) <= y_hi <= (by + 0.70 * bh):
                    near_pt, far_pt = (sx, y_hi), (sx, y_lo)
                    wall_gap = max(0.0, by - y_hi)
                elif y_hi > by + bh + 4.0 and (by + 0.30 * bh) <= y_lo <= (by + bh + wall_tol):
                    near_pt, far_pt = (sx, y_lo), (sx, y_hi)
                    wall_gap = max(0.0, y_lo - (by + bh))
                else:
                    continue

            t_raw = ((near_pt[0] - p0[0]) * ux + (near_pt[1] - p0[1]) * uy) / span
            if not (0.12 <= t_raw <= 0.88):
                continue
            if (
                math.hypot(near_pt[0] - p0[0], near_pt[1] - p0[1]) < min_end_clear
                or math.hypot(near_pt[0] - p1[0], near_pt[1] - p1[1]) < min_end_clear
            ):
                continue
            out_x, out_y = far_pt[0] - near_pt[0], far_pt[1] - near_pt[1]
            local_side = "R" if (out_x * bx_n + out_y * by_n) > 0.0 else "L"
            approaches.append({
                "seg": seg,
                "net_name": seg.net_name,
                "near_pt": near_pt,
                "t_raw": t_raw,
                "t": max(0.10, min(0.90, t_raw)),
                "local_side": local_side,
                "world_side": transform_side(local_side, rot),
                "wall_gap": wall_gap,
                "seg_len": seg_len,
            })

        if not approaches:
            continue

        # Filter out pass-through wires split across the body mask (same net exiting both sides at same t)
        new_cands: List[Dict[str, Any]] = []
        seen_nets: Set[str] = set(claimed_nets)
        for cand in sorted(approaches, key=lambda a: (a["wall_gap"], -a["seg_len"])):
            net_nm = cand["net_name"]
            if net_nm in seen_nets:
                continue
            is_pass_through = any(
                other is not cand
                and other["net_name"] == net_nm
                and other["local_side"] != cand["local_side"]
                and abs(other["t_raw"] - cand["t_raw"]) <= 0.07
                for other in approaches
            )
            if is_pass_through:
                continue
            # Ensure clear separation from every existing tap
            nx, ny = cand["near_pt"]
            too_close = False
            for et_t, et_side, et_x, et_y in ex_tap_info:
                if et_side == cand["local_side"] and abs(cand["t_raw"] - et_t) < 0.08:
                    too_close = True
                    break
                if math.hypot(nx - et_x, ny - et_y) < min_end_clear:
                    too_close = True
                    break
            if too_close:
                continue
            seen_nets.add(net_nm)
            ex_tap_info.append((cand["t_raw"], cand["local_side"], nx, ny))
            new_cands.append(cand)
            if len(existing_taps) + len(new_cands) >= 4:
                break

        if not new_cands:
            continue

        # Merge existing taps + new spine taps in monotonic axial order p0 -> p1
        combined: List[Dict[str, Any]] = []
        for idx_e, et in enumerate(existing_taps):
            entry = dict(et)
            entry["_orig_name"] = str(et.get("name") or f"tap{idx_e + 1}")
            entry["_is_new"] = False
            combined.append(entry)
        for cand in new_cands:
            nx, ny = cand["near_pt"]
            combined.append({
                "name": "",
                "t": round(float(cand["t"]), 3),
                "side": cand["local_side"],
                "world_side": cand["world_side"],
                "x": round(float(nx), 1),
                "y": round(float(ny), 1),
                "conf": 0.85,
                "source": "spine_wire_fallback",
                "_orig_name": None,
                "_is_new": True,
                "_net_name": cand["net_name"],
            })

        combined.sort(key=lambda item: float(item.get("t", 0.5)))

        # Build rename map for any existing taps whose axial index shifted
        rename_map: Dict[str, str] = {}
        final_taps: List[Dict[str, Any]] = []
        for idx_f, item in enumerate(combined):
            new_name = f"tap{idx_f + 1}"
            orig_nm = item.get("_orig_name")
            if orig_nm and orig_nm != new_name:
                rename_map[orig_nm] = new_name
            item["name"] = new_name
            final_taps.append({
                k: v for k, v in item.items() if not k.startswith("_")
            })

        # Update existing tap pin names & append new spine-fallback pin(s)
        new_pins: List[Pin] = []
        for p in el.pins:
            p_copy = copy.deepcopy(p)
            pn = str(p_copy.name or "")
            if pn in rename_map:
                p_copy.name = rename_map[pn]
            new_pins.append(p_copy)
        for item in combined:
            if item.get("_is_new"):
                new_pins.append(
                    Pin(
                        name=item["name"],
                        x=float(item["x"]),
                        y=float(item["y"]),
                        conf=float(item["conf"]),
                        side=item["world_side"],
                        lead_exit_dir=item["world_side"],
                        local_side=item["side"],
                        tap_fraction=float(item["t"]),
                        is_middle_tap=True,
                        source="spine_wire_fallback",
                    )
                )
        el.pins = new_pins

        # Sync existing PinTouches & add new PinTouch(es) for spine-fallback tap(s)
        if rename_map:
            for t_obj in touches:
                if t_obj.port_name in rename_map:
                    t_obj.port_name = rename_map[t_obj.port_name]
        for item in combined:
            if item.get("_is_new"):
                net_nm = str(item["_net_name"])
                touches.append(
                    PinTouch(
                        x=float(item["x"]),
                        y=float(item["y"]),
                        net_name=net_nm,
                        port_name=str(item["name"]),
                        side=str(item["world_side"]),
                        dist=0,
                        from_keypoint=True,
                    )
                )
                trace.net_to_comp_indices.setdefault(net_nm, set()).add(c_idx)
        trace.comp_touches[c_idx] = touches

        # Update coil metadata & rebuild custom_pins / custom_bbox for 5+ pin rendering & SPICE
        cpins, cbbox = build_tapped_ind_custom_pins(final_taps)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        coil = el.ensure_coil()
        coil.is_tapped_coil = True
        coil.has_center_tap = True
        coil.coil_taps = [dict(t) for t in final_taps]
        if comp.annotations is None:
            comp.annotations = {}
        for tgt_ann in (comp.annotations, el.vector_evidence):
            if tgt_ann is not None:
                tgt_ann["is_tapped_coil"] = True
                tgt_ann["has_center_tap"] = True
                tgt_ann["coil_taps"] = [dict(t) for t in final_taps]

        attached_total += len(new_cands)

    return attached_total


attach_extra_ind_spine_taps = _attach_extra_ind_spine_taps

