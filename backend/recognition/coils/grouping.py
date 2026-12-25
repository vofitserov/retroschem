"""Stage 5 coupled magnetic grouping and inter-winding core-bar pixel detection.

Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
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
  3. **Winding Orientation & Pixel-Space Outward Tap Clearance**:
     Provides `_ind_axis_and_bulge` and `_ensure_outward_tap_clearance_px` directly
     (Rank-0 module with zero dependency on `.layout`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.color import extract_clean_black_ink
from backend.common.geometry import UnionFind
from backend.recognition.core.types import Element
from backend.vintage_library import transform_side


VALID_CORE_TYPES: frozenset[str] = frozenset({"iron", "ferrite", "tuning_slug", "air"})
_MAG_REFDES_RE = re.compile(r"^(?:T|IT|L|IF|XF|TR|F)\d+[A-Z]?$", re.IGNORECASE)


def _ind_axis_and_bulge(el: Element) -> Tuple[str, int]:
    """Resolve an inductor element's primary winding axis and arc bulge direction sign.

    Stage: Stage 5/6 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `el` inductor `Element` with `rotation`, optional `coil.winding_axis`, and `work_px` `bbox`.
    Outputs: `(axis, bulge_sign)` where `axis` is `'V'` or `'H'` and `bulge_sign` is `+1` or `-1`.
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


def _ensure_outward_tap_clearance_px(
    elements: Sequence[Element],
    members: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    axis: str,
) -> None:
    """Flip ambiguous spine-centered middle taps outward away from the inter-winding core gap.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements` sequence, group `members` indices, precomputed `info` map (`work_px`), and group `axis`.
    Outputs: None; updates `el.coil.coil_taps`, `el.pins`, and `el.vector_evidence` in place.
    """
    lat_mids = [info[i]["lat_mid"] for i in members]
    if max(lat_mids) - min(lat_mids) < 8.0:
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
        lat_thresh = max(12.0, 0.50 * info[idx]["lat_w"])
        has_pos_nbr = any((info[o]["lat_mid"] - my_lat) > lat_thresh for o in members if o != idx)
        has_neg_nbr = any((my_lat - info[o]["lat_mid"]) > lat_thresh for o in members if o != idx)
        if has_pos_nbr == has_neg_nbr:
            continue
        out_world = ("L" if has_pos_nbr else "R") if axis == "V" else ("T" if has_pos_nbr else "B")

        changed = False
        for tap in taps:
            if abs(float(tap.get("lat_px", 99.0))) > 3.5:
                continue
            cur_local = str(tap.get("side", "R")).upper()
            if transform_side(cur_local, rot) == out_world:
                continue
            new_local = "L" if cur_local == "R" else "R"
            if transform_side(new_local, rot) != out_world:
                continue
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
    """Extract axial and lateral pixel intervals of an inductor's bounding box along `axis`.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `el` `Element` (`work_px`) and `axis` (`'V'` or `'H'`).
    Outputs: `(ax0, ax1, lat0, lat1)` floats in `work_px`.
    """
    bx, by, bw, bh = el.bbox
    if axis == "V":
        return float(by), float(by + bh), float(bx), float(bx + bw)
    return float(bx), float(bx + bw), float(by), float(by + bh)


def _pair_parallel_tracks(
    primary_tracks: Sequence[Tuple[float, float, float]],
    cross_tracks: Sequence[Tuple[float, float, float]],
    *,
    primary_is_v: bool,
    tol: float = 22.0,
    min_dim: float = 42.0,
    max_dim: float = 680.0,
) -> List[Tuple[float, float, float, float]]:
    """Pair opposite parallel dashed tracks bridged by a perpendicular end track into shield boxes.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `primary_tracks` and `cross_tracks` `(coord, s0, s1)` in `work_px`, `primary_is_v`, `tol`, `min_dim`, and `max_dim`.
    Outputs: List of `(x0, y0, x1, y1)` rectangular shield boxes in `work_px`.
    """
    ordered = sorted(primary_tracks, key=lambda t: t[0])
    boxes: List[Tuple[float, float, float, float]] = []
    for i, (c0, s0_a, s1_a) in enumerate(ordered):
        for c1, s0_b, s1_b in ordered[i + 1 :]:
            span_c = c1 - c0
            if span_c < min_dim or span_c > max_dim:
                continue
            ov = min(s1_a, s1_b) - max(s0_a, s0_b)
            if ov < min_dim or ov > max_dim:
                continue
            p0, p1 = min(s0_a, s0_b), max(s1_a, s1_b)
            if (p1 - p0) > max_dim:
                continue
            has_end = any(
                (abs(cc - p0) <= tol or abs(cc - p1) <= tol)
                and cs0 <= c0 + tol
                and cs1 >= c1 - tol
                for cc, cs0, cs1 in cross_tracks
            )
            if has_end:
                boxes.append((c0, p0, c1, p1) if primary_is_v else (p0, c0, p1, c1))
    return boxes


def _extract_dashed_shield_boxes(
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]],
) -> List[Tuple[float, float, float, float]]:
    """Reconstruct rectangular dashed RF/IF shield boxes from Layer-1 dotted/dashed outline tracks.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: Optional `dotted_tracks` sequence of `(orient, coord, s0, s1)` in `work_px`.
    Outputs: List of `(x0, y0, x1, y1)` shield box tuples in `work_px`.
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

    boxes = _pair_parallel_tracks(v_tracks, h_tracks, primary_is_v=True)
    boxes.extend(_pair_parallel_tracks(h_tracks, v_tracks, primary_is_v=False))
    return boxes


def _point_in_box(x: float, y: float, box: Tuple[float, float, float, float], pad: float = 6.0) -> bool:
    """Check whether a point falls inside an `(x0, y0, x1, y1)` box inflated by `pad`.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: Point `(x, y)`, `box` `(x0, y0, x1, y1)`, and `pad` in `work_px`.
    Outputs: `True` if `(x, y)` lies inside the padded box, else `False`.
    """
    return (box[0] - pad) <= x <= (box[2] + pad) and (box[1] - pad) <= y <= (box[3] + pad)


def _share_shield_box(
    el_a: Element,
    el_b: Element,
    shield_boxes: Sequence[Tuple[float, float, float, float]],
) -> bool:
    """Check whether two inductor element centers lie inside the same reconstructed dashed shield box.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `el_a`, `el_b` `Element`s and `shield_boxes` `(x0, y0, x1, y1)` in `work_px`.
    Outputs: `True` if both centers fall inside at least one common shield box, else `False`.
    """
    for sb in shield_boxes:
        if _point_in_box(el_a.cx, el_a.cy, sb) and _point_in_box(el_b.cx, el_b.cy, sb):
            return True
    return False


def _shared_magnetic_refdes(
    el_a: Element,
    el_b: Element,
    ocr_tokens: Optional[Sequence[Any]],
) -> Optional[str]:
    """Find a shared magnetic RefDes (`T*`/`IT*`/`L*`/`F*`) owned by or adjacent to a winding pair.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `el_a`, `el_b` `Element`s and optional `ocr_tokens` in `work_px`.
    Outputs: Shared uppercase magnetic RefDes string if matched, else `None`.
    """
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


def _has_non_ind_in_rect(
    elements: Sequence[Element],
    exclude: Tuple[Element, Element],
    axis: str,
    ax_lo: float,
    ax_hi: float,
    lat_lo: float,
    lat_hi: float,
) -> bool:
    """Check whether any intervening non-inductor component center blocks coupling between two windings.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements` sequence, excluded pair `exclude`, `axis`, and `[ax_lo, ax_hi] x [lat_lo, lat_hi]` in `work_px`.
    Outputs: `True` if another non-inductor/GND/port element center lies inside the rectangle, else `False`.
    """
    el_a, el_b = exclude
    is_v = axis == "V"
    for other in elements:
        if other is el_a or other is el_b:
            continue
        if other.comp_type in ("ind", "ind_tapped", "gnd", "ext_port"):
            continue
        o_ax = float(other.cy) if is_v else float(other.cx)
        o_lat = float(other.cx) if is_v else float(other.cy)
        if ax_lo <= o_ax <= ax_hi and lat_lo <= o_lat <= lat_hi:
            return True
    return False


# ---------------------------------------------------------------------------
# Gap-Strip Core-Bar Pixel Detection (`iron` / `ferrite` / `tuning_slug` / `air`)
# ---------------------------------------------------------------------------


def _has_patch_ink(roi_bin: np.ndarray, xf: float, yf: float, half_r: int) -> bool:
    """Check whether any foreground pixel sits within a square patch around `(xf, yf)`.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `roi_bin` uint8 crop mask, floating coords `(xf, yf)`, and integer `half_r` in crop px.
    Outputs: `True` if the clipped patch contains nonzero ink, else `False`.
    """
    rh, rw = roi_bin.shape[:2]
    ix, iy = int(round(xf)), int(round(yf))
    x0, x1 = max(0, ix - half_r), min(rw, ix + half_r + 1)
    y0, y1 = max(0, iy - half_r), min(rh, iy + half_r + 1)
    return x1 > x0 and y1 > y0 and bool(np.any(roi_bin[y0:y1, x0:x1] > 0))


def _ray_arm_run(
    roi_bin: np.ndarray,
    cx_s: float,
    cy_s: float,
    ux: float,
    uy: float,
    reach: int,
    half_r: int,
) -> int:
    """Measure contiguous foreground ink reach along a ray allowing small breaks up to 2px.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `roi_bin` crop mask, start `(cx_s, cy_s)`, unit dir `(ux, uy)`, `reach` steps, and `half_r` in crop px.
    Outputs: Maximum step distance (`int`) reached before encountering a > 2px empty gap.
    """
    run = 0
    gap = 0
    for s in range(1, reach + 1):
        if _has_patch_ink(roi_bin, cx_s + s * ux, cy_s + s * uy, half_r):
            run = s
            gap = 0
        else:
            gap += 1
            if gap > 2:
                break
    return run


def _diagonal_flanks_clear(
    roi_bin: np.ndarray,
    cx: float,
    cy: float,
    ux: float,
    uy: float,
    neg_run: int,
    pos_run: int,
    flank_lo: int,
    flank_hi: int,
) -> bool:
    """Verify clean flanking whitespace on both perpendicular sides of a candidate diagonal arrow shaft.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `roi_bin` crop mask, midpoint `(cx, cy)`, unit dir `(ux, uy)`, arm lengths `neg_run`/`pos_run`, and flank offsets `flank_lo`/`flank_hi` in px.
    Outputs: `True` if both perpendicular flank bands contain <= 28% ink, else `False`.
    """
    rh, rw = roi_bin.shape[:2]
    s_vals = np.arange(-neg_run + 2, pos_run - 1, 2, dtype=np.float64)
    d_vals = np.arange(flank_lo, flank_hi + 1, dtype=np.float64)
    if s_vals.size == 0 or d_vals.size == 0:
        return True
    px, py = -uy, ux
    for sgn in (-1.0, 1.0):
        fx = np.rint(cx + s_vals[:, None] * ux + sgn * d_vals[None, :] * px).astype(np.int32)
        fy = np.rint(cy + s_vals[:, None] * uy + sgn * d_vals[None, :] * py).astype(np.int32)
        valid = (fx >= 0) & (fx < rw) & (fy >= 0) & (fy < rh)
        f_tot = int(valid.sum())
        if f_tot > 0 and float(np.count_nonzero(roi_bin[fy[valid], fx[valid]] > 0)) / float(f_tot) > 0.28:
            return False
    return True


def _detect_diagonal_arrow_in_gap(
    roi_bin: np.ndarray,
    gx0: int,
    gx1: int,
    gy0: int,
    gy1: int,
    sw: float,
) -> bool:
    """Detect a continuous diagonal tuning-slug arrow shaft crossing an inter-winding gap corridor.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `roi_bin` canonical vertical crop mask, gap bounds `(gx0, gx1, gy0, gy1)`, and stroke width `sw` in px.
    Outputs: `True` if an unbroken ~35°–55° diagonal shaft with clear flanks crosses the gap, else `False`.
    """
    rh, _ = roi_bin.shape[:2]
    gw, gh = gx1 - gx0, gy1 - gy0
    if gw < 5 or gh < 20:
        return False
    mid_x = 0.5 * (gx0 + gx1)
    reach = max(14, min(int(round(0.42 * gh)), max(18, int(round(gw * 1.10)))))
    min_arm_run = max(9, int(round(0.55 * reach)))
    min_total_run = max(20, int(round(1.25 * reach)))
    min_horiz_span = max(12.0, min(20.0, 0.70 * gw + 6.0))
    half_r = max(1, int(round(0.45 * sw)))
    flank_lo = max(3, int(round(1.8 * sw)))
    flank_hi = max(flank_lo + 2, int(round(3.4 * sw)))

    y_lo = max(2, int(round(gy0 + 0.20 * gh)))
    y_hi = min(rh - 3, int(round(gy1 - 0.20 * gh)))
    step_y = max(2, int(round(sw)))
    angle_dirs = tuple((math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (45.0, -45.0, 35.0, -35.0, 55.0, -55.0))

    for cy in range(y_lo, y_hi + 1, step_y):
        if not _has_patch_ink(roi_bin, mid_x, float(cy), half_r):
            continue
        for ux, uy in angle_dirs:
            pos_run = _ray_arm_run(roi_bin, mid_x, float(cy), ux, uy, reach, half_r)
            if pos_run < min_arm_run:
                continue
            neg_run = _ray_arm_run(roi_bin, mid_x, float(cy), -ux, -uy, reach, half_r)
            if neg_run < min_arm_run or (pos_run + neg_run) < min_total_run:
                continue
            if ((pos_run + neg_run) * abs(ux)) < min_horiz_span:
                continue
            if _diagonal_flanks_clear(roi_bin, mid_x, float(cy), ux, uy, neg_run, pos_run, flank_lo, flank_hi):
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
    """Classify one contiguous vertical stroke band inside a core gap as solid iron or dashed ferrite.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `mask_bool` gap ink mask, `col_cov` per-column coverage, band `[s_c, e_c]`, gap `(gh, gw)`, `max_bar_w`, and `gap_min_px` in px.
    Outputs: `(vote, span_frac)` where `vote` is `'iron'`, `'ferrite'`, or `None`.
    """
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
    """Analyze vertical ink bands in a canonical inter-winding gap strip to classify iron, ferrite, or air.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `gap_mask` uint8 crop (`[H_gap, W_gap]`), stroke width `sw` in px, and optional `dotted_gap` mask.
    Outputs: `(core_type, confidence_score)` with `core_type` in `{'iron', 'ferrite', 'air'}`.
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
    """Isolate connected components bounded strictly inside the inter-winding gap corridor.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `roi_combined` uint8 mask, wall x-bounds `left_wall_roi`/`right_wall_roi`, corridor `[cor_y0, cor_y1]`, `max_cc_h`, and `stroke_w` in crop px.
    Outputs: `(isolated_roi, isolated_cids)` excluding winding-touching blobs and thin horizontal jumpers.
    """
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
    """Compute the canonical vertical ROI crop and inter-winding corridor between two ordered windings.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `work_ink`, optional `work_dot`, and left-to-right ordered winding bboxes `ba`, `bb` `(x, y, w, h)` in canonical vertical `work_px`.
    Outputs: 14-tuple of combined/dotted ROI crops, ROI bounds, corridor bounds, and winding x-geometry, or `None` if degenerate.
    """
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
    """Classify inter-winding magnetic core ink between two parallel windings and isolate its pixel mask.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `clean_ink` (`work_px`), `bbox_a`/`bbox_b` `(x, y, w, h)`, `axis` (`'V'`/`'H'`), `stroke_w`, and optional `dotted_mask`.
    Outputs: `(core_type, global_core_mask_or_None, gap_corridor_xyxy)` with `core_type` in `{'iron', 'ferrite', 'tuning_slug', 'air'}`.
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
    """Precompute axis, bulge sign, axial span, and lateral span geometry for all inductor elements.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements` sequence and `ind_indices` of inductor elements in `work_px`.
    Outputs: Dict mapping each element index to its winding geometry dict (`axis`, `bulge`, spans, `lat_mid`).
    """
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
    """Evaluate whether two parallel overlapping windings couple magnetically and classify their core gap.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: Winding dicts `fa`/`fb`, `elements`, `shield_boxes`, `ocr_tokens`, `clean_ink`, `dotted_mask`, and `stroke_w` in `work_px`.
    Outputs: `(core_type, core_mask_pair, corridor, in_shield, shared_ref)` if coupled, else `None`.
    """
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
    g_lat0, g_lat1 = min(fa["lat1"], fb["lat1"]), max(fa["lat0"], fb["lat0"])
    if g_lat1 - g_lat0 >= 6.0 and _has_non_ind_in_rect(
        elements,
        (el_a, el_b),
        axis,
        min(fa["ax0"], fb["ax0"]) - 4.0,
        max(fa["ax1"], fb["ax1"]) + 4.0,
        g_lat0 + 2.0,
        g_lat1 - 2.0,
    ):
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
    """Pass 1: cluster coupled parallel overlapping windings in `uf` and record per-pair core/booster data.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `ind_indices`, `info`, `elements`, `shield_boxes`, `ocr_tokens`, `clean_ink`, `dotted_mask`, `stroke_w` (`work_px`), and mutable `uf`.
    Outputs: `(parallel_coupled, pair_core_info, pair_shield, pair_refdes)`; unions coupled pairs into `uf` in place.
    """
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


def _cluster_coaxial_split_windings(
    ind_indices: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    elements: Sequence[Element],
    shield_boxes: Sequence[Tuple[float, float, float, float]],
    ocr_tokens: Optional[Sequence[Any]],
    parallel_coupled: Set[int],
    uf: UnionFind[int],
) -> None:
    """Pass 2: union coaxial stacked split-secondary/primary windings adjacent to coupled coils.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `ind_indices`, `info`, `elements`, `shield_boxes`, `ocr_tokens` (`work_px`), `parallel_coupled`, and mutable `uf`.
    Outputs: None; merges unobstructed coaxial same-bulge split windings into `uf` in place.
    """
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
            if ax_gap > max_ax_gap or _has_non_ind_in_rect(
                elements,
                (fa["el"], fb["el"]),
                fa["axis"],
                min(fa["ax1"], fb["ax1"]) + 2.0,
                max(fa["ax0"], fb["ax0"]) - 2.0,
                min(fa["lat0"], fb["lat0"]) - 4.0,
                max(fa["lat1"], fb["lat1"]) + 4.0,
            ):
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
    """Write magnetic group ID, core style, axis, and coupling coefficient onto member elements in place.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements` sequence, group `members` indices, `axis`, `gid`, `best_core`, and `coupling_k`.
    Outputs: None; populates `el.coil` and `el.vector_evidence` fields for every member in place.
    """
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
    """Sort coupled groups deterministically, annotate members, and assemble the combined core-bar mask.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements`, `raw_groups`, `info`, `clean_ink` (`work_px`), and pair metadata dicts (`pair_core_info`, `pair_shield`, `pair_refdes`).
    Outputs: `MagneticGroupingResult` with sorted `MagneticGroupInfo`s and global `core_bar_mask`; annotates elements and taps in place.
    """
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
    """Cluster coupled inductor windings in `work_px`, classify core styles, and annotate grouped elements.

    Stage: Stage 5 (Coils — Coupled Magnetic Grouping & Core Detection).
    Inputs: `elements` sequence plus optional `binary`, `dotted_mask`, `dotted_tracks`, `ocr_tokens`, `bgr`, and `stroke_w` in `work_px`.
    Outputs: `MagneticGroupingResult` containing `groups` and isolated `core_bar_mask`; mutates grouped elements in place.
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
    "_ensure_outward_tap_clearance_px",
    "_extract_dashed_shield_boxes",
    "_ind_axis_and_bulge",
    "classify_core_bar_strip",
    "detect_and_annotate_magnetic_groups",
]
