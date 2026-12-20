"""
Dotted/dashed non-wire outline suppression and Pass-2 targeted disconnected-wire
& unconnected-pin repair for vintage analog schematics.

Public API:
  - DottedDashedResult
  - build_dotted_dashed_outline_mask(binary, *, stroke_w=None, vg=None, exclude_mask=None, return_details=False)
  - detect_dotted_dashed_outlines(binary, *, stroke_w=None, vg=None, exclude_mask=None) -> DottedDashedResult
  - RepairedWireSegment, RepairedPinLink, WireRepairResult
  - repair_disconnected_wires_and_pins(traced_segments, comp_elements, comp_touches, *, gray, binary, ...)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from .schema import AnnotatedTextToken, DetectedElement, VecSegment, VectorGraph


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class DottedDashedResult:
    """Result of dotted, short/medium/bold dashed, and dash-dot outline detection."""

    mask: np.ndarray  # uint8 (H, W), 255 = dotted/dashed outline ink only (preserves crossing wires)
    border_segments: List[VecSegment] = field(default_factory=list)
    tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)  # (orient, coord, lo, hi)
    erase_spans: List[Tuple[int, int, int, int]] = field(default_factory=list)  # (x1, y1, x2, y2)
    counts_by_kind: Dict[str, int] = field(
        default_factory=lambda: {"dotted": 0, "dashed": 0, "dash_dot": 0}
    )


@dataclass
class RepairedWireSegment:
    """Additional orthogonal wire segment recovered in Pass-2 targeted re-detection."""

    orient: str  # "H" | "V"
    x1: float
    y1: float
    x2: float
    y2: float
    hw: float
    connects_seg_ids: Tuple[int, ...] = ()
    reason: str = "faint_gap_bridge"
    ink_support: float = 0.0


@dataclass
class RepairedPinLink:
    """Recovered electrical connection for a component pin that was unconnected in Pass 1."""

    comp_idx: int
    x: float
    y: float
    seg_id: Optional[int]
    repaired_seg_idx: Optional[int] = None
    port_name: Optional[str] = None
    side: Optional[str] = None
    dist: int = 0
    from_keypoint: bool = True


@dataclass
class WireRepairResult:
    """Output of Pass-2 targeted disconnected-wire & unconnected-pin repair."""

    added_segments: List[RepairedWireSegment] = field(default_factory=list)
    segment_unions: List[Tuple[int, int]] = field(default_factory=list)
    reconnected_pin_links: List[RepairedPinLink] = field(default_factory=list)
    floating_seg_ids: List[int] = field(default_factory=list)
    unconnected_pins_before: int = 0
    repaired_floating_wires: int = 0
    reconnected_pins: int = 0
    stats: Dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal Helpers: Stroke Width Estimation & 2D Stipple Guard
# ---------------------------------------------------------------------------

def _estimate_stroke_width(binary: np.ndarray) -> float:
    """Fast robust stroke-width estimate from distance transform on foreground ink."""
    if binary is None or binary.size == 0 or not np.any(binary > 0):
        return 1.8
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    dt = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
    nz = dt[dt > 0]
    if nz.size == 0:
        return 1.8
    # Distance-transform values on ink strokes peak near half stroke width; 65th percentile tracks centerline well
    p65 = float(np.percentile(nz, 65))
    return max(1.0, min(6.0, 2.0 * p65 - 0.6))


def _find_2d_stipple_dot_ids(
    tiny_ids: List[int],
    tiny_pts: List[Tuple[float, float]],
    radius: float = 26.0,
) -> Set[int]:
    """
    Identify tiny dot CCs belonging to a 2D halftone stipple shading cloud
    (>= 4 tiny dots within `radius` spanning >= 7px in BOTH X and Y) so 2D stipple
    is never mistaken for a 1D dotted enclosure line.
    """
    if len(tiny_ids) < 6:
        return set()
    cell = radius
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, (cx, cy) in enumerate(tiny_pts):
        grid[(int(cx // cell), int(cy // cell))].append(idx)

    stipple_ids: Set[int] = set()
    r2 = radius * radius
    for idx, (cx, cy) in enumerate(tiny_pts):
        gx, gy = int(cx // cell), int(cy // cell)
        nbr_xs = [cx]
        nbr_ys = [cy]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if j == idx:
                        continue
                    nx, ny = tiny_pts[j]
                    if (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy) <= r2:
                        nbr_xs.append(nx)
                        nbr_ys.append(ny)
        if len(nbr_xs) >= 4 and (max(nbr_xs) - min(nbr_xs)) >= 7.0 and (max(nbr_ys) - min(nbr_ys)) >= 7.0:
            stipple_ids.add(tiny_ids[idx])
    return stipple_ids


def _rle_bool(arr: np.ndarray) -> List[Tuple[bool, int, int, int]]:
    """Fast run-length encoding of a 1D boolean array -> [(val, start, end_excl, length), ...]."""
    n = int(arr.shape[0])
    if n == 0:
        return []
    changes = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [n]))
    vals = arr[starts]
    return [
        (bool(v), int(s), int(e), int(e - s))
        for v, s, e in zip(vals, starts, ends)
    ]


# ---------------------------------------------------------------------------
# Part 1: Dotted, Short/Medium/Bold Dashed & Dash-Dot Outline Suppression
# ---------------------------------------------------------------------------

def _collect_candidate_tracks(
    bin_u8: np.ndarray,
    stroke_w: float,
    vg: Optional[VectorGraph],
    exclude_mask: Optional[np.ndarray],
) -> Tuple[
    Dict[str, List[Tuple[int, float]]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Set[int],
]:
    """
    Discover candidate H and V track coordinates + estimated dash thickness from:
      1. Isolated compact dot CCs (1D dotted lines, excluding 2D stipple clouds)
      2. Isolated bar-like dash CCs (short/medium/bold dashed lines)
      3. Directional morphological-open runs (catches dashes crossed by solid wires!)
      4. Existing VectorGraph dashed rects / border_segments (if provided)

    Returns (tracks_by_orient, cc_labels, cc_stats, cc_centroids, stipple_cc_ids)
    where tracks_by_orient[orient] is a list of (coord_int, est_dash_thickness).
    """
    h, w = bin_u8.shape
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)

    max_dot_dim = max(9, int(round(stroke_w * 2.6)))
    max_dash_t = max(20, int(round(stroke_w * 4.4)))
    max_dash_len = max(130, int(round(stroke_w * 30.0)))
    max_stipple_dim = max(5, int(round(stroke_w * 1.9)))
    max_stipple_area = max(14, max_stipple_dim * max_stipple_dim)

    # 1. Identify tiny dots & filter out 2D halftone stipple clouds
    tiny_ids: List[int] = []
    tiny_pts: List[Tuple[float, float]] = []
    dot_cands: List[Tuple[float, float, int, int, int]] = []  # (cx, cy, bw, bh, cc_id)
    h_dash_seeds: List[Tuple[float, float]] = []  # (coord_y, thickness)
    v_dash_seeds: List[Tuple[float, float]] = []  # (coord_x, thickness)

    for i in range(1, n_lbl):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx = float(centroids[i][0])
        cy = float(centroids[i][1])

        if exclude_mask is not None:
            ix = max(0, min(w - 1, int(round(cx))))
            iy = max(0, min(h - 1, int(round(cy))))
            if exclude_mask[iy, ix] > 0:
                continue

        if (
            area <= max_stipple_area
            and bw <= max_stipple_dim
            and bh <= max_stipple_dim
            and (area / float(max(1, bw * bh))) >= 0.35
        ):
            tiny_ids.append(i)
            tiny_pts.append((cx, cy))

        # Dot candidate (1D dotted line dot or dash-dot floating dot)
        if 1 <= bw <= max_dot_dim and 1 <= bh <= max_dot_dim and 2 <= area <= max_dot_dim * max_dot_dim:
            aspect_d = max(bw, bh) / float(max(1, min(bw, bh)))
            fill_d = area / float(max(1, bw * bh))
            if aspect_d <= 2.4 and fill_d >= 0.35:
                dot_cands.append((cx, cy, bw, bh, i))

        # Horizontal dash CC candidate (allow longer dashes up to 360px for dash-dot PCB borders)
        if 6 <= bw <= max(360, max_dash_len) and 1 <= bh <= max_dash_t:
            fill_h = area / float(max(1, bw * bh))
            if bw >= max(1.55 * bh, bh + 2) and fill_h >= 0.48:
                h_dash_seeds.append((cy, float(bh)))

        # Vertical dash CC candidate
        if 6 <= bh <= max(360, max_dash_len) and 1 <= bw <= max_dash_t:
            fill_v = area / float(max(1, bw * bh))
            if bh >= max(1.55 * bw, bw + 2) and fill_v >= 0.48:
                v_dash_seeds.append((cx, float(bw)))

    stipple_ids = _find_2d_stipple_dot_ids(tiny_ids, tiny_pts, radius=max(26.0, stroke_w * 7.5))

    # Cluster non-stipple dot CCs along H and V
    dot_h_seeds: List[Tuple[float, float]] = []
    dot_v_seeds: List[Tuple[float, float]] = []
    for cx, cy, bw, bh, cid in dot_cands:
        if cid in stipple_ids:
            continue
        dot_h_seeds.append((cy, float(bh)))
        dot_v_seeds.append((cx, float(bw)))

    # 2. Directional morphological-open runs catch dashes even when crossing wires fuse them!
    open_len = max(8, min(14, int(round(stroke_w * 3.0))))
    h_open = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_len, 1)))
    v_open = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, open_len)))

    nh, _, sh, ch = cv2.connectedComponentsWithStats(h_open, connectivity=8)
    for i in range(1, nh):
        bw = int(sh[i, cv2.CC_STAT_WIDTH])
        bh = int(sh[i, cv2.CC_STAT_HEIGHT])
        area = int(sh[i, cv2.CC_STAT_AREA])
        if open_len <= bw <= max(420, max_dash_len) and 1 <= bh <= max_dash_t:
            avg_t = area / float(max(1, bw))
            if avg_t <= max_dash_t and bw >= max(1.55 * avg_t, avg_t + 2.0):
                h_dash_seeds.append((float(ch[i][1]), max(1.0, avg_t)))

    nv, _, sv, cv_c = cv2.connectedComponentsWithStats(v_open, connectivity=8)
    for i in range(1, nv):
        bw = int(sv[i, cv2.CC_STAT_WIDTH])
        bh = int(sv[i, cv2.CC_STAT_HEIGHT])
        area = int(sv[i, cv2.CC_STAT_AREA])
        if open_len <= bh <= max(420, max_dash_len) and 1 <= bw <= max_dash_t:
            avg_t = area / float(max(1, bh))
            if avg_t <= max_dash_t and bh >= max(1.55 * avg_t, avg_t + 2.0):
                v_dash_seeds.append((float(cv_c[i][0]), max(1.0, avg_t)))

    # 3. Include existing VectorGraph dashed rects / border_segments as hints
    if vg is not None:
        for bs in getattr(vg, "border_segments", []) or []:
            if bs.orient == "H":
                h_dash_seeds.append((0.5 * (bs.y1 + bs.y2), max(stroke_w, bs.width)))
            elif bs.orient == "V":
                v_dash_seeds.append((0.5 * (bs.x1 + bs.x2), max(stroke_w, bs.width)))
        for r in getattr(vg, "rects", []) or []:
            if getattr(r, "is_dashed", False):
                h_dash_seeds.append((float(r.y), stroke_w))
                h_dash_seeds.append((float(r.y + r.h), stroke_w))
                v_dash_seeds.append((float(r.x), stroke_w))
                v_dash_seeds.append((float(r.x + r.w), stroke_w))

    track_tol = max(3.5, stroke_w * 1.35)

    def _cluster_coords(
        dash_seeds: List[Tuple[float, float]],
        dot_seeds: List[Tuple[float, float]],
        axis_max: int,
    ) -> List[Tuple[int, float]]:
        out: List[Tuple[int, float]] = []
        # Cluster dash seeds (need >= 2 seeds on a track, or >= 1 seed if very wide dash-dot hint)
        if dash_seeds:
            ds = sorted(dash_seeds, key=lambda x: x[0])
            cur: List[Tuple[float, float]] = [ds[0]]
            for item in ds[1:]:
                if abs(item[0] - cur[0][0]) <= track_tol:
                    cur.append(item)
                else:
                    if len(cur) >= 2:
                        c_med = int(round(float(np.median([p[0] for p in cur]))))
                        t_med = float(np.median([p[1] for p in cur]))
                        if 0 <= c_med < axis_max:
                            out.append((c_med, t_med))
                    cur = [item]
            if len(cur) >= 2:
                c_med = int(round(float(np.median([p[0] for p in cur]))))
                t_med = float(np.median([p[1] for p in cur]))
                if 0 <= c_med < axis_max:
                    out.append((c_med, t_med))

        # Cluster dot seeds (need >= 4 collinear dots on a track)
        if len(dot_seeds) >= 4:
            dts = sorted(dot_seeds, key=lambda x: x[0])
            cur_d: List[Tuple[float, float]] = [dts[0]]
            for item in dts[1:]:
                if abs(item[0] - cur_d[0][0]) <= track_tol:
                    cur_d.append(item)
                else:
                    if len(cur_d) >= 4:
                        c_med = int(round(float(np.median([p[0] for p in cur_d]))))
                        t_med = float(np.median([p[1] for p in cur_d]))
                        if 0 <= c_med < axis_max:
                            out.append((c_med, t_med))
                    cur_d = [item]
            if len(cur_d) >= 4:
                c_med = int(round(float(np.median([p[0] for p in cur_d]))))
                t_med = float(np.median([p[1] for p in cur_d]))
                if 0 <= c_med < axis_max:
                    out.append((c_med, t_med))

        # Deduplicate merged tracks within track_tol
        out.sort(key=lambda x: x[0])
        dedup: List[Tuple[int, float]] = []
        for coord_i, t_est in out:
            if not dedup or abs(coord_i - dedup[-1][0]) > max(2, int(round(track_tol * 0.85))):
                dedup.append((coord_i, t_est))
            else:
                # Keep larger thickness estimate if two overlapping tracks merge
                prev_c, prev_t = dedup[-1]
                dedup[-1] = (prev_c, max(prev_t, t_est))
        return dedup

    tracks_by_orient = {
        "H": _cluster_coords(h_dash_seeds, dot_h_seeds, h),
        "V": _cluster_coords(v_dash_seeds, dot_v_seeds, w),
    }
    return tracks_by_orient, labels, stats, centroids, stipple_ids


def build_dotted_dashed_outline_mask(
    binary: np.ndarray,
    *,
    stroke_w: Optional[float] = None,
    vg: Optional[VectorGraph] = None,
    exclude_mask: Optional[np.ndarray] = None,
    return_details: bool = False,
) -> Union[np.ndarray, DottedDashedResult]:
    """
    Detect ALL periodic collinear non-wire annotation outlines in white-on-black
    `binary` ink and return a binary mask (255 = dotted/dashed outline ink only)
    that STRICTLY preserves crossing perpendicular solid wires and real circuit
    symbols (resistors, capacitors, inductors, transistors, grounds, solid wires).

    Detects:
      1. Dotted lines (`· · · · ·`): >= 4 collinear small isolated dots along H/V
         with quasi-periodic gaps and duty cycle < 0.78.
      2. Short/medium/bold dashed lines (`- - - - -`, `━━ ━━ ━━`): >= 3 collinear
         floating dashes (6..130px) along H/V with uniform thickness, free dash
         endpoints, clean gaps, and periodic duty cycle < 0.78.
      3. Dash-dot-dash lines (`— · — · —`, `━━ ━ ━━`): alternating long dash +
         floating short dot/dash + long dash along H/V module/PCB border tracks.
      4. Curved short corner-cap dashes closing rounded dual-transistor dashed
         capsules (e.g. `2SA798`) attached to confirmed parallel H/V dashed walls.

    When `return_details=True`, returns a `DottedDashedResult` containing `mask`,
    `border_segments`, `tracks`, `erase_spans`, and `counts_by_kind`.
    """
    if binary is None or binary.size == 0:
        empty = np.zeros((0, 0), dtype=np.uint8)
        if return_details:
            return DottedDashedResult(mask=empty)
        return empty

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    if not np.any(bin_u8):
        if return_details:
            return DottedDashedResult(mask=mask)
        return mask

    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0) else _estimate_stroke_width(bin_u8)
    sw = max(1.0, min(6.0, sw))

    excl = (exclude_mask > 0) if (exclude_mask is not None and exclude_mask.shape == (h, w)) else None
    cand_tracks, cc_labels, cc_stats, cc_cents, stipple_ids = _collect_candidate_tracks(
        bin_u8, sw, vg, exclude_mask if excl is not None else None
    )

    # Build a 2D-stipple-free analysis binary so halftone shading bands right beside bold
    # module dashed borders (e.g. Toshiba `FRONT END BLOCK` pink stipple) never fool
    # perpendicular clearance checks, while never adding stipple dots to `mask`.
    if stipple_ids:
        stipple_lut = np.zeros(int(cc_stats.shape[0]), dtype=np.bool_)
        for sid_st in stipple_ids:
            if 0 < sid_st < stipple_lut.shape[0]:
                stipple_lut[sid_st] = True
        bin_work = bin_u8.copy()
        bin_work[stipple_lut[cc_labels]] = 0
    else:
        bin_work = bin_u8

    border_segments: List[VecSegment] = []
    confirmed_tracks: List[Tuple[str, float, float, float]] = []
    confirmed_dashed_tracks: List[Tuple[str, float, float, float, float]] = []  # (orient, coord, lo, hi, dash_t)
    erase_spans: List[Tuple[int, int, int, int]] = []
    counts_by_kind: Dict[str, int] = {"dotted": 0, "dashed": 0, "dash_dot": 0}

    max_dot_dim = max(9, int(round(sw * 2.6)))
    min_dot_gap = max(3, int(round(sw * 0.9)))
    max_dot_gap = max(30, int(round(sw * 8.5)))
    min_dash_gap = max(4, int(round(sw * 0.95)))
    max_dash_gap = max(45, int(round(sw * 10.5)))
    max_dash_len = max(130, int(round(sw * 30.0)))

    for orient in ("H", "V"):
        axis_len = w if orient == "H" else h
        perp_len = h if orient == "H" else w

        for coord, est_t in cand_tracks[orient]:
            dash_t = max(1.5, min(float(max(20, int(round(sw * 4.4)))), est_t))
            # Core band captures the dash body; clear_off probes just outside the dash on BOTH sides
            half_t = max(2, int(math.ceil(dash_t * 0.58)))
            clear_off = max(half_t + 3, int(round(dash_t * 0.85)) + 3)
            clear_band = 2
            paint_half = max(half_t + 1, int(math.ceil(dash_t * 0.65)) + 1)

            p_lo = max(0, coord - half_t)
            p_hi = min(perp_len, coord + half_t + 1)
            sa_lo = max(0, coord - clear_off - clear_band)
            sa_hi = max(0, coord - clear_off + 1)
            sb_lo = min(perp_len, coord + clear_off)
            sb_hi = min(perp_len, coord + clear_off + clear_band + 1)

            if orient == "H":
                band_core = bin_work[p_lo:p_hi, :] > 0
                core_ink = np.any(band_core, axis=0)
                core_thick = np.sum(band_core, axis=0)
                side_a = np.any(bin_work[sa_lo:sa_hi, :] > 0, axis=0) if sa_hi > sa_lo else np.zeros(axis_len, dtype=np.bool_)
                side_b = np.any(bin_work[sb_lo:sb_hi, :] > 0, axis=0) if sb_hi > sb_lo else np.zeros(axis_len, dtype=np.bool_)
            else:
                band_core = bin_work[:, p_lo:p_hi] > 0
                core_ink = np.any(band_core, axis=1)
                core_thick = np.sum(band_core, axis=1)
                side_a = np.any(bin_work[:, sa_lo:sa_hi] > 0, axis=1) if sa_hi > sa_lo else np.zeros(axis_len, dtype=np.bool_)
                side_b = np.any(bin_work[:, sb_lo:sb_hi] > 0, axis=1) if sb_hi > sb_lo else np.zeros(axis_len, dtype=np.bool_)

            # Crossing-wire indicator: perpendicular solid ink extends on BOTH sides of the track
            # (or deeply on one side as a T-attached wire entering a shield box).
            perp_both = side_a & side_b
            perp_any = side_a | side_b

            runs = _rle_bool(core_ink)
            if len(runs) < 5:
                continue

            # Track already-claimed run spans on this track so a line isn't double-counted
            claimed_runs: Set[int] = set()

            def _run_excluded(r0: int, r1: int) -> bool:
                if excl is None:
                    return False
                mid = (r0 + r1) // 2
                if orient == "H":
                    return bool(excl[coord, max(0, min(w - 1, mid))])
                return bool(excl[max(0, min(h - 1, mid)), coord])

            def _is_floating_dot_run(r0: int, r1: int) -> bool:
                """Verify short dot run is strictly floating (no perpendicular bar/wire/letter)."""
                rlen = r1 - r0
                if rlen < 1 or rlen > max_dot_dim or _run_excluded(r0, r1):
                    return False
                a0 = max(0, r0 - 1)
                a1 = min(axis_len, r1 + 1)
                if np.any(perp_any[a0:a1]):
                    # Allow tiny stray 1px noise only if <= 15% of padded span
                    if float(np.mean(perp_any[a0:a1])) > 0.15:
                        return False
                # Verify the 2D CC at the dot center is actually a compact dot (not a tall pin or letter!)
                mid = (r0 + r1) // 2
                if orient == "H":
                    patch_lbl = cc_labels[p_lo:p_hi, max(0, r0):min(w, r1)]
                else:
                    patch_lbl = cc_labels[max(0, r0):min(h, r1), p_lo:p_hi]
                nz_l = patch_lbl[patch_lbl > 0]
                if nz_l.size == 0:
                    return False
                cid = int(nz_l[0])
                if cid in stipple_ids:
                    return False
                cbw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                cbh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                c_perp = cbh if orient == "H" else cbw
                c_para = cbw if orient == "H" else cbh
                if c_perp > max_dot_dim or c_para > max_dot_dim:
                    return False
                return True

            def _dash_run_metrics(r0: int, r1: int) -> Tuple[bool, float, bool, bool]:
                """
                Evaluate whether run [r0, r1) is a valid thin floating dash.
                Returns (is_valid_dash, est_thickness, left_tip_free, right_tip_free).
                """
                rlen = r1 - r0
                if rlen < 6 or rlen > max_dash_len or _run_excluded(r0, r1):
                    return False, 0.0, False, False

                # Fraction of columns with perpendicular spill outside clear_off
                spill_frac = float(np.mean(perp_any[r0:r1]))
                if spill_frac > 0.40:
                    return False, 0.0, False, False

                # Measure thickness ONLY on clean (non-crossing) columns of the dash
                clean_mask = ~perp_any[r0:r1]
                clean_cnt = int(np.sum(clean_mask))
                if clean_cnt < max(4, int(round(rlen * 0.52))):
                    return False, 0.0, False, False
                clean_thicks = core_thick[r0:r1][clean_mask]
                med_t = float(np.median(clean_thicks))
                if med_t <= 0.0 or med_t > max(20.0, sw * 4.4):
                    return False, 0.0, False, False

                # Enforce elongated bar geometry (rejects letters, resistor teeth, thick square pads)
                min_aspect = 1.40 if rlen < 12 else (1.90 if med_t >= 6.0 else 1.55)
                if rlen < max(min_aspect * med_t, med_t + 2.0):
                    return False, 0.0, False, False

                # Check dash ink continuity & low variance of thickness on clean portion
                if float(np.percentile(clean_thicks, 90)) > max(med_t * 2.2, med_t + 4.0):
                    return False, 0.0, False, False

                # 2D glyph guard: if this run belongs to a compact isolated CC (like digits '2', '3', '5'
                # in a vertical voltage table), reject if the 2D CC itself is wide/non-elongated!
                if orient == "H":
                    patch_l = cc_labels[p_lo:p_hi, r0:r1]
                else:
                    patch_l = cc_labels[r0:r1, p_lo:p_hi]
                nz_l = patch_l[patch_l > 0]
                if nz_l.size > 0:
                    cid = int(nz_l[len(nz_l) // 2])
                    cbw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
                    cbh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                    c_para = cbw if orient == "H" else cbh
                    c_perp = cbh if orient == "H" else cbw
                    # Only apply to small isolated CCs (not dashes fused to a long crossing wire!)
                    # Digits ('2','3','5','6','8') have high bbox fill (>=0.48) and compact aspect (<1.60),
                    # whereas thin L-corner shield dashes have low fill (<0.42).
                    if max(cbw, cbh) <= max(48, rlen + 12) and c_para <= rlen + 6:
                        c_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
                        c_fill = c_area / float(max(1, cbw * cbh))
                        if (
                            c_perp > max(med_t * 1.65, med_t + 4.0)
                            and (c_para / float(max(1, c_perp))) < 1.60
                            and c_fill >= 0.48
                        ):
                            return False, 0.0, False, False

                # Free-tip check at both ends of the dash (protects series capacitor plates & wire tees!)
                l0, l1 = max(0, r0 - 2), min(axis_len, r0 + 3)
                e0, e1 = max(0, r1 - 3), min(axis_len, r1 + 2)
                left_free = not bool(np.any(perp_any[l0:l1]))
                right_free = not bool(np.any(perp_any[e0:e1]))
                return True, med_t, left_free, right_free

            def _gap_box_is_clean(g0: int, g1: int) -> bool:
                """Verify gap between two dashes/dots has no dense symbol body sitting inside it."""
                if g1 - g0 < 3:
                    return False
                ga = g0 + 1
                gb = g1 - 1
                if gb <= ga:
                    return True
                # Check wider perpendicular corridor [coord - clear_off .. coord + clear_off]
                y0_g = max(0, coord - clear_off)
                y1_g = min(perp_len, coord + clear_off + 1)
                if orient == "H":
                    patch = bin_work[y0_g:y1_g, ga:gb]
                else:
                    patch = bin_work[ga:gb, y0_g:y1_g]
                if patch.size == 0:
                    return True
                # Genuine white gap between dashes has < 18% stray ink (allows distant unrelated label corners)
                return float(np.mean(patch > 0)) <= 0.18

            def _paint_run_preserving_crossings(r0: int, r1: int, local_half: int) -> None:
                """
                Paint dash/dot ink in [r0, r1) into `mask` ONLY on foreground pixels and
                STRICTLY preserving any perpendicular crossing solid wire corridor!
                """
                pa = max(0, coord - local_half)
                pb = min(perp_len, coord + local_half + 1)
                cross_pad = max(2, int(round(sw * 0.90)))

                # Identify columns inside [r0, r1) where a perpendicular stroke crosses OR enters solidly
                # Check extended perpendicular reach (clear_off + 2) to distinguish real crossing wires from noise
                ext_off = clear_off + 2
                ea_lo = max(0, coord - ext_off - 2)
                ea_hi = max(0, coord - clear_off + 1)
                eb_lo = min(perp_len, coord + clear_off)
                eb_hi = min(perp_len, coord + ext_off + 3)

                if orient == "H":
                    ca = np.any(bin_work[ea_lo:ea_hi, r0:r1] > 0, axis=0) if ea_hi > ea_lo else np.zeros(r1 - r0, dtype=np.bool_)
                    cb = np.any(bin_work[eb_lo:eb_hi, r0:r1] > 0, axis=0) if eb_hi > eb_lo else np.zeros(r1 - r0, dtype=np.bool_)
                else:
                    ca = np.any(bin_work[r0:r1, ea_lo:ea_hi] > 0, axis=1) if ea_hi > ea_lo else np.zeros(r1 - r0, dtype=np.bool_)
                    cb = np.any(bin_work[r0:r1, eb_lo:eb_hi] > 0, axis=1) if eb_hi > eb_lo else np.zeros(r1 - r0, dtype=np.bool_)

                # Protect columns where ink continues on BOTH sides (crossing wire) OR solidly into a T-lead
                crossing = ca & cb
                keep_col = np.zeros(r1 - r0, dtype=np.bool_)
                if np.any(crossing):
                    for ci in np.flatnonzero(crossing):
                        k0 = max(0, int(ci) - cross_pad)
                        k1 = min(r1 - r0, int(ci) + cross_pad + 1)
                        keep_col[k0:k1] = True

                # Paint safe non-crossing sub-intervals
                paint_cols = ~keep_col
                if not np.any(paint_cols):
                    return
                if orient == "H":
                    sub_bin = bin_u8[pa:pb, r0:r1] > 0
                    mask[pa:pb, r0:r1][sub_bin & paint_cols[np.newaxis, :]] = 255
                else:
                    sub_bin = bin_u8[r0:r1, pa:pb] > 0
                    mask[r0:r1, pa:pb][sub_bin & paint_cols[:, np.newaxis]] = 255

                # Record clean erase spans for non-crossing segments (used by vectorizer sym_only masking)
                for is_p, s0, s1, slen in _rle_bool(paint_cols):
                    if is_p and slen >= 1:
                        if orient == "H":
                            erase_spans.append((r0 + s0, coord, r0 + s1, coord))
                        else:
                            erase_spans.append((coord, r0 + s0, coord, r0 + s1))

            def _record_track(kind: str, span_lo: int, span_hi: int, run_indices: Sequence[int], local_t: float) -> None:
                counts_by_kind[kind] += 1
                confirmed_tracks.append((orient, float(coord), float(span_lo), float(span_hi)))
                if kind in ("dashed", "dotted"):
                    confirmed_dashed_tracks.append((orient, float(coord), float(span_lo), float(span_hi), local_t))
                if orient == "H":
                    border_segments.append(
                        VecSegment(
                            id=0,
                            x1=float(span_lo),
                            y1=float(coord),
                            x2=float(span_hi),
                            y2=float(coord),
                            length=round(float(span_hi - span_lo), 2),
                            angle_deg=0.0,
                            width=round(local_t, 2),
                            orient="H",
                            role="border",
                        )
                    )
                else:
                    border_segments.append(
                        VecSegment(
                            id=0,
                            x1=float(coord),
                            y1=float(span_lo),
                            x2=float(coord),
                            y2=float(span_hi),
                            length=round(float(span_hi - span_lo), 2),
                            angle_deg=90.0,
                            width=round(local_t, 2),
                            orient="V",
                            role="border",
                        )
                    )
                local_half = max(2, int(math.ceil(local_t * 0.65)) + 1)
                for ri in run_indices:
                    claimed_runs.add(ri)
                    r_ink, r0, r1, _ = runs[ri]
                    if r_ink:
                        _paint_run_preserving_crossings(r0, r1, local_half)

            # ------------------------------------------------------------------
            # Detector 1: Dash-Dot-Dash (`— · — · —` and `━━ ━ ━━`)
            # ------------------------------------------------------------------
            motifs: List[Tuple[int, int, int, int, int]] = []  # (dash1_idx, dot_idx, dash2_idx, lo, hi)
            max_dd_short = max(28, int(round(max(sw, dash_t * 0.5) * 6.0)))
            max_dd_gap = max(44, int(round(max(sw, dash_t * 0.5) * 9.0)))
            for k in range(2, len(runs) - 2):
                is_ink, d0, d1, d_len = runs[k]
                if not is_ink or not (2 <= d_len <= max_dd_short):
                    continue
                g1_ink, g1_0, g1_1, g1_len = runs[k - 1]
                g2_ink, g2_0, g2_1, g2_len = runs[k + 1]
                if g1_ink or g2_ink:
                    continue
                if not (3 <= g1_len <= max_dd_gap and 3 <= g2_len <= max_dd_gap):
                    continue
                r1_ink, r1_0, r1_1, r1_len = runs[k - 2]
                r2_ink, r2_0, r2_1, r2_len = runs[k + 2]
                if not r1_ink or not r2_ink:
                    continue
                if r1_len < 18 or r2_len < 18:
                    continue
                if d_len > 0.52 * min(r1_len, r2_len):
                    continue
                # Middle short dot/dash MUST be strictly floating (clear on both perpendicular sides)
                a0 = max(0, d0 - 1)
                a1 = min(axis_len, d1 + 1)
                if float(np.mean(perp_any[a0:a1])) > 0.18:
                    continue
                # Flanking long dashes must not be giant solid symbol blocks
                if float(np.mean(perp_any[r1_0:r1_1])) > 0.42 or float(np.mean(perp_any[r2_0:r2_1])) > 0.42:
                    continue
                if not (_gap_box_is_clean(g1_0, g1_1) and _gap_box_is_clean(g2_0, g2_1)):
                    continue
                motifs.append((k - 2, k, k + 2, r1_0, r2_1))

            if motifs:
                dd_chains: List[List[Tuple[int, int, int, int, int]]] = [[motifs[0]]]
                for mf in motifs[1:]:
                    if mf[3] <= dd_chains[-1][-1][4] + 320:
                        dd_chains[-1].append(mf)
                    else:
                        dd_chains.append([mf])

                for ch in dd_chains:
                    n_m = len(ch)
                    c_lo = ch[0][3]
                    c_hi = ch[-1][4]
                    near_edge = (c_lo <= 90) or (c_hi >= axis_len - 90)
                    if n_m < 2:
                        if not near_edge:
                            continue
                        if min(runs[ch[0][0]][3], runs[ch[0][2]][3]) < 32:
                            continue

                    # Expand chain ends by adjacent dashes/dots separated by standard dash-dot gap
                    r_lo = ch[0][0]
                    r_hi = ch[-1][2]
                    max_ext_gap = max(44, int(round(max(sw, dash_t * 0.5) * 9.0)))
                    max_dd_ext_len = max(420, max_dash_len)
                    while r_lo >= 2:
                        g_ink, g0, g1, g_len = runs[r_lo - 1]
                        p_ink, p0, p1, p_len = runs[r_lo - 2]
                        if (not g_ink) and 3 <= g_len <= max_ext_gap and p_ink and (2 <= p_len <= max_dd_ext_len):
                            if float(np.mean(perp_any[p0:p1])) > (0.20 if p_len <= max_dd_short else 0.42):
                                break
                            r_lo -= 2
                        else:
                            break
                    while r_hi + 2 < len(runs):
                        g_ink, g0, g1, g_len = runs[r_hi + 1]
                        n_ink, n0, n1, n_len = runs[r_hi + 2]
                        if (not g_ink) and 3 <= g_len <= max_ext_gap and n_ink and (2 <= n_len <= max_dd_ext_len):
                            if float(np.mean(perp_any[n0:n1])) > (0.20 if n_len <= max_dd_short else 0.42):
                                break
                            r_hi += 2
                        else:
                            break

                    ink_ris = [ri for ri in range(r_lo, r_hi + 1) if runs[ri][0]]
                    if len(ink_ris) >= 3:
                        # Measure actual dash thickness on clean portions
                        clean_ts = [
                            float(np.median(core_thick[runs[ri][1]:runs[ri][2]][~perp_any[runs[ri][1]:runs[ri][2]]]))
                            for ri in ink_ris
                            if np.any(~perp_any[runs[ri][1]:runs[ri][2]])
                        ]
                        loc_t = float(np.median(clean_ts)) if clean_ts else dash_t
                        _record_track("dash_dot", runs[r_lo][1], runs[r_hi][2], ink_ris, loc_t)

            # ------------------------------------------------------------------
            # Detector 2: Pure Dotted Lines (`· · · · ·`)
            # ------------------------------------------------------------------
            dot_run_idxs = [
                ri
                for ri, (is_ink, r0, r1, _) in enumerate(runs)
                if is_ink and ri not in claimed_runs and _is_floating_dot_run(r0, r1)
            ]
            if len(dot_run_idxs) >= 4:
                # Group consecutive dot runs separated by quasi-periodic gaps (no non-dot ink in between)
                dot_groups: List[List[int]] = [[dot_run_idxs[0]]]
                for ri in dot_run_idxs[1:]:
                    prev_ri = dot_groups[-1][-1]
                    if ri == prev_ri + 2:
                        g_ink, g0, g1, g_len = runs[prev_ri + 1]
                        if (not g_ink) and min_dot_gap <= g_len <= max_dot_gap and _gap_box_is_clean(g0, g1):
                            dot_groups[-1].append(ri)
                            continue
                    dot_groups.append([ri])

                for grp in dot_groups:
                    if len(grp) < 4:
                        continue
                    dot_lens = [runs[ri][3] for ri in grp]
                    gap_lens = [runs[grp[j] + 1][3] for j in range(len(grp) - 1)]
                    med_dot = float(np.median(dot_lens))
                    med_gap = float(np.median(gap_lens))
                    if med_gap < min_dot_gap:
                        continue
                    # Duty cycle strictly < 0.78
                    periodic_duty = med_dot / max(1.0, med_dot + med_gap)
                    total_span = runs[grp[-1]][2] - runs[grp[0]][1]
                    total_duty = sum(dot_lens) / float(max(1, total_span))
                    if periodic_duty >= 0.78 or total_duty >= 0.78:
                        continue
                    # Quasi-periodic spacing consistency & uniform dot size
                    in_band_gaps = sum(
                        1 for g in gap_lens
                        if (0.45 * med_gap <= g <= 1.85 * med_gap) or abs(g - med_gap) <= 4.0
                    )
                    if in_band_gaps / float(len(gap_lens)) < 0.70:
                        continue
                    if max(dot_lens) > max(3.0 * min(dot_lens), min(dot_lens) + 5):
                        continue
                    # Text-table guard: reject vertical columns of colons (`:`) or decimal points (`.`)
                    # flanked closely on BOTH perpendicular sides by digits/letters!
                    flank_reach = min(24, max(12, int(round(sw * 4.5))))
                    flanked_both = 0
                    for ri in grp:
                        _, dr0, dr1, _ = runs[ri]
                        d_a0 = max(0, coord - clear_off - flank_reach)
                        d_a1 = max(0, coord - clear_off)
                        d_b0 = min(perp_len, coord + clear_off + 1)
                        d_b1 = min(perp_len, coord + clear_off + flank_reach + 1)
                        if orient == "H":
                            fa = bin_u8[d_a0:d_a1, max(0, dr0 - 2):min(w, dr1 + 2)]
                            fb = bin_u8[d_b0:d_b1, max(0, dr0 - 2):min(w, dr1 + 2)]
                        else:
                            fa = bin_u8[max(0, dr0 - 2):min(h, dr1 + 2), d_a0:d_a1]
                            fb = bin_u8[max(0, dr0 - 2):min(h, dr1 + 2), d_b0:d_b1]
                        if fa.size > 0 and fb.size > 0 and np.any(fa > 0) and np.any(fb > 0):
                            flanked_both += 1
                    if flanked_both / float(len(grp)) >= 0.65:
                        continue
                    # Estimate thickness on dots
                    dot_ts = [float(np.max(core_thick[runs[ri][1]:runs[ri][2]])) for ri in grp]
                    loc_t = float(np.median(dot_ts)) if dot_ts else sw
                    _record_track("dotted", runs[grp[0]][1], runs[grp[-1]][2], grp, loc_t)

            # ------------------------------------------------------------------
            # Detector 3: Short / Medium / Bold Dashed Lines (`- - - - -`, `━━ ━━ ━━`)
            # ------------------------------------------------------------------
            dash_info: Dict[int, Tuple[float, bool, bool]] = {}
            dash_run_idxs: List[int] = []
            for ri, (is_ink, r0, r1, _) in enumerate(runs):
                if (not is_ink) or (ri in claimed_runs):
                    continue
                ok, loc_t, l_free, r_free = _dash_run_metrics(r0, r1)
                if ok:
                    dash_info[ri] = (loc_t, l_free, r_free)
                    dash_run_idxs.append(ri)

            if len(dash_run_idxs) >= 3:
                dash_groups: List[List[int]] = [[dash_run_idxs[0]]]
                for ri in dash_run_idxs[1:]:
                    prev_ri = dash_groups[-1][-1]
                    if ri == prev_ri + 2:
                        g_ink, g0, g1, g_len = runs[prev_ri + 1]
                        if (not g_ink) and min_dash_gap <= g_len <= max_dash_gap and _gap_box_is_clean(g0, g1):
                            dash_groups[-1].append(ri)
                            continue
                    elif ri == prev_ri + 4:
                        # Allow chaining collinear shield-can dashes across a single interrupting
                        # hollow terminal circle / crossing wire (e.g. Pioneer SX-626 T5 shield wall!)
                        # WITHOUT adding the interrupting circle itself to `grp`!
                        g1_ink, g1a, g1b, g1_len = runs[prev_ri + 1]
                        ob_ink, ob_a, ob_b, ob_len = runs[prev_ri + 2]
                        g2_ink, g2a, g2b, g2_len = runs[prev_ri + 3]
                        if (
                            (not g1_ink)
                            and ob_ink
                            and (not g2_ink)
                            and min_dash_gap <= g1_len <= max_dash_gap
                            and min_dash_gap <= g2_len <= max_dash_gap
                            and 4 <= ob_len <= max(46, int(round(sw * 13.0)))
                            and _gap_box_is_clean(g1a, g1b)
                            and _gap_box_is_clean(g2a, g2b)
                        ):
                            dash_groups[-1].append(ri)
                            continue
                    dash_groups.append([ri])

                for grp in dash_groups:
                    if len(grp) < 3:
                        continue
                    d_lens = [runs[ri][3] for ri in grp]
                    d_ts = [dash_info[ri][0] for ri in grp]
                    # Only include true adjacent dash-to-dash gaps (skip obstacle-bridged hops)
                    g_lens = [
                        runs[grp[j] + 1][3]
                        for j in range(len(grp) - 1)
                        if grp[j + 1] == grp[j] + 2
                    ]
                    if not g_lens:
                        # All hops crossed terminal circles: use flanking clean gaps adjacent to dashes
                        g_lens = [runs[grp[j] + 1][3] for j in range(len(grp) - 1)]

                    med_d = float(np.median(d_lens))
                    med_g = float(np.median(g_lens))
                    med_t = float(np.median(d_ts))

                    # 1. Strict periodic duty cycle guard (< 0.78 normally; up to < 0.85 ONLY for
                    #    strictly uniform periodic IF-transformer shield-can dashes with >= 3 clean
                    #    dashes & consistent gaps >= 5px, e.g. Pioneer SX-626 T5 30px-dash / 8px-gap!)
                    periodic_duty = med_d / max(1.0, med_d + med_g)
                    is_uniform_shield = (
                        len(grp) >= 3
                        and med_g >= 5.0
                        and max(d_lens) <= max(1.75 * min(d_lens), min(d_lens) + 14)
                        and all((0.50 * med_g <= gl <= 1.75 * med_g) or abs(gl - med_g) <= 4.0 for gl in g_lens)
                    )
                    max_duty = 0.85 if is_uniform_shield else 0.78
                    if periodic_duty >= max_duty or periodic_duty < 0.16:
                        continue

                    # 2. Uniform stroke thickness across the dashed run
                    if max(d_ts) / max(1.0, min(d_ts)) > 2.35:
                        continue

                    # 3. Dash length & gap periodicity checks
                    # Allow first/last dashes to be slightly shorter (corners/tile-edge clips)
                    interior_d = d_lens[1:-1] if len(d_lens) >= 4 else d_lens
                    med_int_d = float(np.median(interior_d))
                    in_band_d = sum(
                        1 for dl in d_lens
                        if (0.42 * med_int_d <= dl <= 2.15 * med_int_d) or abs(dl - med_int_d) <= 6.0
                    )
                    if in_band_d / float(len(d_lens)) < 0.66:
                        continue

                    in_band_g = sum(
                        1 for gl in g_lens
                        if (0.42 * med_g <= gl <= 2.15 * med_g) or abs(gl - med_g) <= 6.0
                    )
                    if in_band_g / float(len(g_lens)) < 0.66:
                        continue
                    if med_g > max(2.2 * med_d, med_d + 20.0):
                        continue

                    # 4. Free-endpoint invariant (100% rejects series capacitor plates & wire T-stubs!)
                    # Interior dashes on a real dashed line have free tips; corner dashes have >=1 free tip
                    free_tips = 0
                    total_tips = 2 * len(grp)
                    for ri in grp:
                        _, lf, rf = dash_info[ri]
                        if lf:
                            free_tips += 1
                        if rf:
                            free_tips += 1
                    if free_tips / float(max(1, total_tips)) < 0.62:
                        continue

                    # Also check gap-boundary perpendicular bars: for series capacitors, BOTH sides
                    # of every gap have perpendicular bars! Reject if >= 50% of gaps are flanked by bars.
                    bar_flanked_gaps = 0
                    adj_pairs = 0
                    for j in range(len(grp) - 1):
                        if grp[j + 1] != grp[j] + 2:
                            continue
                        adj_pairs += 1
                        _, _, prev_rf = dash_info[grp[j]]
                        _, next_lf, _ = dash_info[grp[j + 1]]
                        if (not prev_rf) and (not next_lf):
                            bar_flanked_gaps += 1
                    if bar_flanked_gaps > 0 and adj_pairs > 0 and bar_flanked_gaps >= 0.5 * adj_pairs:
                        continue

                    # Expand by 1 corner dash at each end if it's a valid short L-corner arm
                    ext_grp = list(grp)
                    first_ri = ext_grp[0]
                    if first_ri >= 2 and (first_ri - 2) not in claimed_runs:
                        g_ink, g0, g1, g_len = runs[first_ri - 1]
                        p_ink, p0, p1, p_len = runs[first_ri - 2]
                        if (
                            (not g_ink)
                            and min_dash_gap <= g_len <= max(max_dash_gap, int(round(med_g * 2.0)))
                            and p_ink
                            and 4 <= p_len <= max(int(round(med_d * 1.6)), 24)
                            and _gap_box_is_clean(g0, g1)
                            and float(np.mean(perp_any[p0:p1])) <= 0.45
                        ):
                            ext_grp.insert(0, first_ri - 2)
                    last_ri = ext_grp[-1]
                    if last_ri + 2 < len(runs) and (last_ri + 2) not in claimed_runs:
                        g_ink, g0, g1, g_len = runs[last_ri + 1]
                        n_ink, n0, n1, n_len = runs[last_ri + 2]
                        if (
                            (not g_ink)
                            and min_dash_gap <= g_len <= max(max_dash_gap, int(round(med_g * 2.0)))
                            and n_ink
                            and 4 <= n_len <= max(int(round(med_d * 1.6)), 24)
                            and _gap_box_is_clean(g0, g1)
                            and float(np.mean(perp_any[n0:n1])) <= 0.45
                        ):
                            ext_grp.append(last_ri + 2)

                    _record_track("dashed", runs[ext_grp[0]][1], runs[ext_grp[-1]][2], ext_grp, med_t)

    # ------------------------------------------------------------------
    # Detector 4: Curved end-cap dashes closing rounded dashed capsules
    # (e.g. dual-transistor `2SA798` dashed oval with parallel top/bottom H dashes)
    # ------------------------------------------------------------------
    h_dashed = [t for t in confirmed_dashed_tracks if t[0] == "H"]
    if len(h_dashed) >= 2:
        for i in range(len(h_dashed)):
            _, y1, x1a, x1b, t1 = h_dashed[i]
            for j in range(i + 1, len(h_dashed)):
                _, y2, x2a, x2b, t2 = h_dashed[j]
                sep = abs(y2 - y1)
                if not (24.0 <= sep <= 160.0):
                    continue
                if abs(x1a - x2a) > 36.0 or abs(x1b - x2b) > 36.0:
                    continue
                ym = 0.5 * (y1 + y2)
                cap_r = 0.5 * sep
                lx = 0.5 * (x1a + x2a)
                rx = 0.5 * (x1b + x2b)
                # Inspect tiny isolated curved-dash CCs lying right along the left/right semicircle caps
                for side_x, side_sign in ((lx, -1.0), (rx, 1.0)):
                    cap_cids: List[int] = []
                    x0_b = max(0, int(math.floor(side_x - cap_r - 12)))
                    x1_b = min(w, int(math.ceil(side_x + cap_r + 12)))
                    y0_b = max(0, int(math.floor(min(y1, y2) - 6)))
                    y1_b = min(h, int(math.ceil(max(y1, y2) + 6)))
                    roi_lbl = cc_labels[y0_b:y1_b, x0_b:x1_b]
                    for cid in np.unique(roi_lbl):
                        cid_i = int(cid)
                        if cid_i <= 0 or cid_i in stipple_ids:
                            continue
                        cbw = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                        cbh = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                        carea = int(cc_stats[cid_i, cv2.CC_STAT_AREA])
                        if max(cbw, cbh) > max(26, int(round(sw * 7.0))) or carea > max(180, int(round(sw * sw * 16))):
                            continue
                        cx_c = float(cc_cents[cid_i][0])
                        cy_c = float(cc_cents[cid_i][1])
                        if side_sign < 0 and cx_c > side_x + 4.0:
                            continue
                        if side_sign > 0 and cx_c < side_x - 4.0:
                            continue
                        d_arc = math.hypot(cx_c - side_x, cy_c - ym)
                        if abs(d_arc - cap_r) <= max(10.0, cap_r * 0.35):
                            cap_cids.append(cid_i)
                    if len(cap_cids) >= 2:
                        for cid_i in cap_cids:
                            bx = int(cc_stats[cid_i, cv2.CC_STAT_LEFT])
                            by = int(cc_stats[cid_i, cv2.CC_STAT_TOP])
                            bw_c = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                            bh_c = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                            sub = cc_labels[by:by + bh_c, bx:bx + bw_c] == cid_i
                            mask[by:by + bh_c, bx:bx + bw_c][sub] = 255

    # ------------------------------------------------------------------
    # Detector 5: Rectangular IF-transformer / shield-can dashed side & bottom wall completion
    # When a crisp horizontal dashed shield-can cap `('H', y0, xa, xb)` is confirmed (e.g.
    # Pioneer SX-626 T5 top dashed wall), mask collinear isolated vertical dash CCs descending/
    # ascending directly from corners `xa` & `xb` (which often break into 2-dash fragments around
    # hollow terminal posts) plus any matching opposite horizontal dashed closure wall!
    # ------------------------------------------------------------------
    max_dash_w_s = max(9, int(round(sw * 2.8)))
    min_dash_l_s = max(10, int(round(sw * 2.8)))
    max_dash_l_s = max(56, int(round(sw * 14.0)))
    for _, y_cap, xa_cap, xb_cap, _ in h_dashed:
        cap_span = xb_cap - xa_cap
        if not (56.0 <= cap_span <= 380.0):
            continue
        for dy_sign in (+1, -1):
            y_search_a = int(round(y_cap + 6)) if dy_sign > 0 else max(0, int(round(y_cap - 380)))
            y_search_b = min(h, int(round(y_cap + 380))) if dy_sign > 0 else max(0, int(round(y_cap - 6)))
            if y_search_b - y_search_a < 40:
                continue
            side_hits: List[List[int]] = [[], []]
            side_ys: List[float] = []
            for s_idx, x_corner in enumerate((xa_cap, xb_cap)):
                xc0 = max(0, int(round(x_corner - 14)))
                xc1 = min(w, int(round(x_corner + 15)))
                if xc1 <= xc0:
                    continue
                roi_l = cc_labels[y_search_a:y_search_b, xc0:xc1]
                for cid in np.unique(roi_l):
                    cid_i = int(cid)
                    if cid_i <= 0 or cid_i in stipple_ids:
                        continue
                    bx_c = int(cc_stats[cid_i, cv2.CC_STAT_LEFT])
                    by_c = int(cc_stats[cid_i, cv2.CC_STAT_TOP])
                    bw_c = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                    bh_c = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                    if exclude_mask is not None and np.any(exclude_mask[by_c : by_c + bh_c, bx_c : bx_c + bw_c] > 0):
                        continue
                    if not (min_dash_l_s <= bh_c <= max_dash_l_s and bw_c <= max_dash_w_s):
                        continue
                    if float(bh_c) / float(max(1, bw_c)) < 2.2:
                        continue
                    cc_x = float(cc_cents[cid_i][0])
                    if abs(cc_x - x_corner) > 12.0:
                        continue
                    side_hits[s_idx].append(cid_i)
                    side_ys.append(float(by_c + bh_c) if dy_sign > 0 else float(by_c))
            # Require genuine vertical dashes on BOTH left & right shield-can walls (>=2 on one, >=1 on other)
            if max(len(side_hits[0]), len(side_hits[1])) >= 2 and min(len(side_hits[0]), len(side_hits[1])) >= 1:
                for lst in side_hits:
                    for cid_i in lst:
                        bx_c = int(cc_stats[cid_i, cv2.CC_STAT_LEFT])
                        by_c = int(cc_stats[cid_i, cv2.CC_STAT_TOP])
                        bw_c = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                        bh_c = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                        sub = cc_labels[by_c : by_c + bh_c, bx_c : bx_c + bw_c] == cid_i
                        mask[by_c : by_c + bh_c, bx_c : bx_c + bw_c][sub] = 255
                # Also mask matching opposite horizontal closure dashes (bottom/top of shield can)
                if side_ys:
                    y_far = max(side_ys) if dy_sign > 0 else min(side_ys)
                    yb0 = max(0, int(round(y_far - 18)))
                    yb1 = min(h, int(round(y_far + 42 if dy_sign > 0 else y_far + 18)))
                    xb0 = max(0, int(round(xa_cap - 10)))
                    xb1 = min(w, int(round(xb_cap + 10)))
                    if yb1 > yb0 and xb1 > xb0:
                        bot_cids: List[int] = []
                        for cid in np.unique(cc_labels[yb0:yb1, xb0:xb1]):
                            cid_i = int(cid)
                            if cid_i <= 0 or cid_i in stipple_ids:
                                continue
                            bx_c = int(cc_stats[cid_i, cv2.CC_STAT_LEFT])
                            by_c = int(cc_stats[cid_i, cv2.CC_STAT_TOP])
                            bw_c = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                            bh_c = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                            if exclude_mask is not None and np.any(exclude_mask[by_c : by_c + bh_c, bx_c : bx_c + bw_c] > 0):
                                continue
                            if min_dash_l_s <= bw_c <= max_dash_l_s and bh_c <= max_dash_w_s and float(bw_c) / float(max(1, bh_c)) >= 2.2:
                                bot_cids.append(cid_i)
                        if len(bot_cids) >= 2:
                            for cid_i in bot_cids:
                                bx_c = int(cc_stats[cid_i, cv2.CC_STAT_LEFT])
                                by_c = int(cc_stats[cid_i, cv2.CC_STAT_TOP])
                                bw_c = int(cc_stats[cid_i, cv2.CC_STAT_WIDTH])
                                bh_c = int(cc_stats[cid_i, cv2.CC_STAT_HEIGHT])
                                sub = cc_labels[by_c : by_c + bh_c, bx_c : bx_c + bw_c] == cid_i
                                mask[by_c : by_c + bh_c, bx_c : bx_c + bw_c][sub] = 255

    # Assign clean sequential IDs to border_segments
    for idx, bs in enumerate(border_segments):
        bs.id = idx

    if return_details:
        return DottedDashedResult(
            mask=mask,
            border_segments=border_segments,
            tracks=confirmed_tracks,
            erase_spans=erase_spans,
            counts_by_kind=counts_by_kind,
        )
    return mask


def detect_dotted_dashed_outlines(
    binary: np.ndarray,
    *,
    stroke_w: Optional[float] = None,
    vg: Optional[VectorGraph] = None,
    exclude_mask: Optional[np.ndarray] = None,
) -> DottedDashedResult:
    """Convenience wrapper returning the full `DottedDashedResult`."""
    res = build_dotted_dashed_outline_mask(
        binary,
        stroke_w=stroke_w,
        vg=vg,
        exclude_mask=exclude_mask,
        return_details=True,
    )
    assert isinstance(res, DottedDashedResult)
    return res


# ---------------------------------------------------------------------------
# Part 2: Disconnected-Line Detection & Pass-2 Targeted Local Line Re-Detection
# ---------------------------------------------------------------------------

def _extract_local_soft_ink(
    gray: Optional[np.ndarray],
    binary: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    dotted_mask: Optional[np.ndarray],
    text_mask: Optional[np.ndarray],
) -> np.ndarray:
    """
    Re-binarize a small local patch `[y0:y1, x0:x1]` using a softer contrast
    threshold on native `gray` to recover faint/anti-aliased/compressed wires
    missed by Pass-1 binarization, while explicitly masking out `dotted_mask`
    and `text_mask`.
    """
    sub_bin = (binary[y0:y1, x0:x1] > 0)
    soft = sub_bin.copy()

    if gray is not None and gray.shape[:2] == binary.shape[:2]:
        patch_g = gray[y0:y1, x0:x1]
        if patch_g.size > 0:
            g_f = patch_g.astype(np.float32)
            bg_val = float(np.percentile(g_f, 82))
            # Estimate paper noise floor from brightest half of pixels
            bright = g_f[g_f >= float(np.percentile(g_f, 50))]
            noise_std = float(np.std(bright)) if bright.size > 8 else 2.0

            # Global-local paper contrast (catches faint gray lines ~180..235 on 255 paper)
            global_thresh = max(14.0, min(30.0, 0.095 * bg_val), 3.4 * noise_std)
            dark_global = (bg_val - g_f) >= global_thresh

            # Local morphological background subtraction (catches faint lines in slightly shaded bands)
            k_sz = 15
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            local_bg = cv2.morphologyEx(patch_g, cv2.MORPH_CLOSE, kern).astype(np.float32)
            local_thresh = max(13.0, min(26.0, 0.085 * bg_val), 3.2 * noise_std)
            dark_local = (local_bg - g_f) >= local_thresh

            soft |= (dark_global | dark_local)

    if dotted_mask is not None and dotted_mask.shape[:2] == binary.shape[:2]:
        dm = dotted_mask[y0:y1, x0:x1] > 0
        if np.any(dm):
            dm_d = cv2.dilate(dm.astype(np.uint8) * 255, np.ones((3, 3), dtype=np.uint8)) > 0
            soft[dm_d] = False

    if text_mask is not None and text_mask.shape[:2] == binary.shape[:2]:
        tm = text_mask[y0:y1, x0:x1] > 0
        if np.any(tm):
            soft[tm] = False

    return soft


def _build_text_exclusion_mask(
    shape: Tuple[int, int],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    binary: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Build a tight text-stroke exclusion mask from OCR tokens so Pass-2 never
    fabricates fake wires through text letters, while keeping long wires that
    merely graze a token bbox edge intact.
    """
    if not ocr_tokens:
        return None
    h, w = shape
    tmask = np.zeros((h, w), dtype=np.uint8)
    any_box = False
    for tok in ocr_tokens:
        bx, by, bw, bh = tok.bbox
        if bw < 6 or bh < 6:
            continue
        # Inset by 1px so adjacent parallel wires grazing the bbox aren't masked
        x0 = max(0, bx + 1)
        y0 = max(0, by + 1)
        x1 = min(w, bx + bw - 1)
        y1 = min(h, by + bh - 1)
        if x1 > x0 and y1 > y0:
            tmask[y0:y1, x0:x1] = 255
            any_box = True
    return tmask if any_box else None


def _segment_endpoints_and_axis(seg: Any) -> Tuple[str, float, float, float, float]:
    """Return (orient, coord, lo, hi, hw) for a TraceSegment-like object."""
    orient = str(seg.orient)
    hw = float(getattr(seg, "hw", 1.5) or 1.5)
    if orient == "H":
        return "H", 0.5 * (float(seg.y1) + float(seg.y2)), min(float(seg.x1), float(seg.x2)), max(float(seg.x1), float(seg.x2)), hw
    return "V", 0.5 * (float(seg.x1) + float(seg.x2)), min(float(seg.y1), float(seg.y2)), max(float(seg.y1), float(seg.y2)), hw


def _bridge_crosses_foreign_segment(
    orient: str,
    coord: float,
    a: float,
    b: float,
    allowed_nets: Set[Any],
    all_segs: Sequence[Tuple[int, str, float, float, float, Any]],
    *,
    cross_tol: float = 3.0,
    end_margin: float = 2.0,
) -> bool:
    """
    Strictly check whether an orthogonal bridge segment `(orient, coord, a..b)`
    intersects or runs onto ANY existing wire segment belonging to a net NOT in
    `allowed_nets`. Guarantees zero accidental cross-net shorts!
    """
    lo, hi = min(a, b), max(a, b)
    if hi - lo <= 1.0:
        return False
    inner_lo = lo + end_margin
    inner_hi = hi - end_margin
    if inner_hi <= inner_lo:
        inner_lo, inner_hi = lo, hi

    for _, s_orient, s_coord, s_lo, s_hi, s_net in all_segs:
        if s_net in allowed_nets:
            continue
        if s_orient == orient:
            # Parallel collinear foreign segment overlap
            if abs(s_coord - coord) <= cross_tol + 1.5:
                if min(hi, s_hi) >= max(lo, s_lo) - 1.5:
                    return True
        else:
            # Perpendicular foreign wire crossing through the bridge corridor
            if inner_lo - cross_tol <= s_coord <= inner_hi + cross_tol:
                if s_lo - cross_tol <= coord <= s_hi + cross_tol:
                    return True
    return False


def _bridge_hits_mask(
    mask: Optional[np.ndarray],
    orient: str,
    coord: float,
    a: float,
    b: float,
    *,
    pad: int = 1,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
) -> bool:
    """Check whether orthogonal segment `(orient, coord, a..b)` hits a binary mask."""
    if mask is None:
        return False
    h, w = mask.shape[:2]
    if a <= b:
        lo = a + trim_start
        hi = b - trim_end
    else:
        lo = b + trim_end
        hi = a - trim_start
    if hi <= lo:
        return False
    ci = int(round(coord))
    if orient == "H":
        y0 = max(0, ci - pad)
        y1 = min(h, ci + pad + 1)
        x0 = max(0, int(math.floor(lo)))
        x1 = min(w, int(math.ceil(hi)) + 1)
        if x1 <= x0 or y1 <= y0:
            return False
        return bool(np.any(mask[y0:y1, x0:x1] > 0))
    else:
        x0 = max(0, ci - pad)
        x1 = min(w, ci + pad + 1)
        y0 = max(0, int(math.floor(lo)))
        y1 = min(h, int(math.ceil(hi)) + 1)
        if x1 <= x0 or y1 <= y0:
            return False
        return bool(np.any(mask[y0:y1, x0:x1] > 0))


def _measure_corridor_soft_ink(
    soft_patch: np.ndarray,
    patch_x0: int,
    patch_y0: int,
    orient: str,
    coord: float,
    a: float,
    b: float,
    *,
    half_band: int = 2,
    flank_off: int = 5,
) -> Tuple[float, int, float]:
    """
    Sample soft-threshold ink along `(orient, coord, a..b)` inside `soft_patch`.
    Returns:
      - ink_frac: fraction of axis steps having ink within `±half_band`
      - max_blank_run: longest contiguous empty-pixel run along the bridge
      - flank_density: fraction of ink in perpendicular flanks (rejects dark blobs/text blocks)
    """
    ph, pw = soft_patch.shape[:2]
    lo = int(round(min(a, b)))
    hi = int(round(max(a, b)))
    if hi <= lo:
        return 1.0, 0, 0.0

    if orient == "H":
        ly = int(round(coord)) - patch_y0
        lx0 = max(0, lo - patch_x0)
        lx1 = min(pw, hi - patch_x0 + 1)
        if lx1 <= lx0 or ly < 0 or ly >= ph:
            return 0.0, hi - lo, 0.0
        y0 = max(0, ly - half_band)
        y1 = min(ph, ly + half_band + 1)
        line_hits = np.any(soft_patch[y0:y1, lx0:lx1], axis=0)
        # Flank check
        fa0, fa1 = max(0, ly - flank_off - 2), max(0, ly - flank_off + 1)
        fb0, fb1 = min(ph, ly + flank_off), min(ph, ly + flank_off + 3)
        flank_a = float(np.mean(soft_patch[fa0:fa1, lx0:lx1])) if fa1 > fa0 else 0.0
        flank_b = float(np.mean(soft_patch[fb0:fb1, lx0:lx1])) if fb1 > fb0 else 0.0
        flank_density = 0.5 * (flank_a + flank_b)
    else:
        lx = int(round(coord)) - patch_x0
        ly0 = max(0, lo - patch_y0)
        ly1 = min(ph, hi - patch_y0 + 1)
        if ly1 <= ly0 or lx < 0 or lx >= pw:
            return 0.0, hi - lo, 0.0
        x0 = max(0, lx - half_band)
        x1 = min(pw, lx + half_band + 1)
        line_hits = np.any(soft_patch[ly0:ly1, x0:x1], axis=1)
        fa0, fa1 = max(0, lx - flank_off - 2), max(0, lx - flank_off + 1)
        fb0, fb1 = min(pw, lx + flank_off), min(pw, lx + flank_off + 3)
        flank_a = float(np.mean(soft_patch[ly0:ly1, fa0:fa1])) if fa1 > fa0 else 0.0
        flank_b = float(np.mean(soft_patch[ly0:ly1, fb0:fb1])) if fb1 > fb0 else 0.0
        flank_density = 0.5 * (flank_a + flank_b)

    if line_hits.size == 0:
        return 0.0, hi - lo, 0.0

    ink_frac = float(np.mean(line_hits))
    max_blank = 0
    for is_ink, _, _, rlen in _rle_bool(line_hits):
        if (not is_ink) and rlen > max_blank:
            max_blank = rlen
    return ink_frac, max_blank, flank_density


def _has_parallel_cap_plates(
    binary: np.ndarray,
    orient: str,
    coord: float,
    a: float,
    b: float,
    stroke_w: float,
) -> bool:
    """Guard against bridging across an unmasked capacitor's two parallel plates."""
    h, w = binary.shape[:2]
    lo, hi = min(a, b), max(a, b)
    if hi - lo > 20.0:
        return False
    arm_ext = max(6, int(round(stroke_w * 3.0)))
    ci = int(round(coord))
    both_flanks = 0
    for end_pos in (int(round(lo)), int(round(hi))):
        if orient == "H":
            x0, x1 = max(0, end_pos - 2), min(w, end_pos + 3)
            up = binary[max(0, ci - arm_ext):max(0, ci - 2), x0:x1]
            dn = binary[min(h, ci + 3):min(h, ci + arm_ext + 1), x0:x1]
        else:
            y0, y1 = max(0, end_pos - 2), min(h, end_pos + 3)
            up = binary[y0:y1, max(0, ci - arm_ext):max(0, ci - 2)]
            dn = binary[y0:y1, min(w, ci + 3):min(w, ci + arm_ext + 1)]
        if up.size > 0 and dn.size > 0 and float(np.mean(up > 0)) > 0.35 and float(np.mean(dn > 0)) > 0.35:
            both_flanks += 1
    return both_flanks >= 2


def _normalize_comp_touches(
    comp_touches: Mapping[int, Sequence[Any]],
) -> Dict[int, List[Tuple[float, float, Any, Optional[str]]]]:
    """Accept either raw_touches tuples or PinTouch objects cleanly."""
    out: Dict[int, List[Tuple[float, float, Any, Optional[str]]]] = defaultdict(list)
    for c_idx, tlist in (comp_touches or {}).items():
        for t in tlist:
            if isinstance(t, (tuple, list)) and len(t) >= 3:
                pname = t[3] if len(t) >= 4 else None
                out[int(c_idx)].append((float(t[0]), float(t[1]), t[2], pname))
            elif hasattr(t, "x") and hasattr(t, "y"):
                nid = getattr(t, "net_name", None)
                pname = getattr(t, "port_name", None)
                out[int(c_idx)].append((float(t.x), float(t.y), nid, pname))
    return out


def repair_disconnected_wires_and_pins(
    traced_segments: Sequence[Any],
    comp_elements: Sequence[DetectedElement],
    comp_touches: Mapping[int, Sequence[Any]],
    *,
    gray: Optional[np.ndarray],
    binary: np.ndarray,
    dotted_mask: Optional[np.ndarray] = None,
    comp_body_mask: Optional[np.ndarray] = None,
    el_masks: Optional[Sequence[np.ndarray]] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    external_ports: Optional[Sequence[Any]] = None,
    seg_net_map: Optional[Mapping[int, Any]] = None,
    stroke_w: float = 1.8,
    max_gap_px: float = 60.0,
) -> WireRepairResult:
    """
    Pass-2 targeted local line re-detection & safe gap-bridging for:
      (a) Floating / disconnected wire segments (0 attached pins & 0 ports/labels),
      (b) Dead-end wire tips hovering within `<= max_gap_px` of a target wire or pin,
      (c) Unconnected component pins (2-pin, 3-pin, or multi-pin ICs missed in Pass 1).

    Re-binarizes ONLY tight local patches around floating tips and unconnected pins
    using a softer contrast threshold on native `gray` (explicitly masking out
    `dotted_mask` and OCR text boxes), and strictly refuses to bridge across any
    foreign wire segment or through any component body.
    """
    res = WireRepairResult()
    if binary is None or binary.size == 0:
        return res

    h, w = binary.shape[:2]
    sw = max(1.0, float(stroke_w))
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    text_mask = _build_text_exclusion_mask((h, w), ocr_tokens, bin_u8)

    # Normalize existing segments -> (seg_id, orient, coord, lo, hi, net_id)
    seg_records: List[Tuple[int, str, float, float, float, Any]] = []
    seg_hw: Dict[int, float] = {}
    seg_by_id: Dict[int, Tuple[str, float, float, float, Any]] = {}
    for seg in traced_segments:
        sid = int(seg.id)
        orient, coord, lo, hi, hw = _segment_endpoints_and_axis(seg)
        if seg_net_map is not None and sid in seg_net_map:
            nid = seg_net_map[sid]
        else:
            nid = getattr(seg, "net_name", "") or f"__seg_{sid}"
        seg_records.append((sid, orient, coord, lo, hi, nid))
        seg_hw[sid] = hw
        seg_by_id[sid] = (orient, coord, lo, hi, nid)

    touches_norm = _normalize_comp_touches(comp_touches)

    # Build set of anchored nets (nets connected to >=1 component pin or external port or GND)
    anchored_nets: Set[Any] = {"0"}
    for c_idx, tlist in touches_norm.items():
        for _, _, nid, _ in tlist:
            if nid is not None and nid != "":
                anchored_nets.add(nid)
    if external_ports:
        for ep in external_ports:
            ex = float(ep["cx"]) if isinstance(ep, dict) else float(ep.x)
            ey = float(ep["cy"]) if isinstance(ep, dict) else float(ep.y)
            for sid, orient, coord, lo, hi, nid in seg_records:
                if orient == "H":
                    d = math.hypot(ex - min(max(ex, lo), hi), ey - coord)
                else:
                    d = math.hypot(ex - coord, ey - min(max(ey, lo), hi))
                if d <= 36.0:
                    anchored_nets.add(nid)

    # Identify floating segments (0 attached pins and 0 ports/labels)
    floating_seg_ids: Set[int] = set()
    for sid, orient, coord, lo, hi, nid in seg_records:
        if nid not in anchored_nets:
            floating_seg_ids.add(sid)
    res.floating_seg_ids = sorted(floating_seg_ids)

    # 1. Identify unconnected component pins
    # Each entry: (comp_idx, px, py, dx, dy, pname, pside, from_kp)
    unconnected_pins: List[Tuple[int, float, float, float, float, Optional[str], Optional[str], bool]] = []
    dir_vecs = {"L": (-1.0, 0.0), "R": (1.0, 0.0), "T": (0.0, -1.0), "B": (0.0, 1.0)}

    for c_idx, el in enumerate(comp_elements):
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        tlist = touches_norm.get(c_idx, [])
        touched_pnames = {tp[3] for tp in tlist if tp[3]}

        # Collect expected pins
        cand_ports: List[Dict[str, Any]] = []
        if el.ports:
            for p in el.ports:
                if "x" in p and "y" in p:
                    if p.get("connected") is False:
                        continue
                    cand_ports.append(p)
        else:
            # Synthesize default 2-pin axial ports when ports are absent
            if el.comp_type in ("res", "cap", "polcap", "ind", "diode", "zener", "voltage", "current"):
                if bw >= bh:
                    cand_ports = [
                        {"name": "p0", "side": "L", "x": float(bx), "y": float(el.cy)},
                        {"name": "p1", "side": "R", "x": float(bx + bw), "y": float(el.cy)},
                    ]
                else:
                    cand_ports = [
                        {"name": "p0", "side": "T", "x": float(el.cx), "y": float(by)},
                        {"name": "p1", "side": "B", "x": float(el.cx), "y": float(by + bh)},
                    ]

        # Compute tight pin-match radius (smaller on multi-pin ICs to avoid adjacent-pin masking)
        is_multi_pin = (el.comp_type in ("ic", "opamp", "opamp2") and len(cand_ports) >= 4)
        if is_multi_pin:
            match_r = max(8.0, min(14.0, sw * 3.2))
        else:
            match_r = max(12.0, min(22.0, 0.30 * max(float(bw), float(bh))))

        for p in cand_ports:
            px, py = float(p["x"]), float(p["y"])
            pname = p.get("name")
            pside = p.get("side")
            is_kp = p.get("source") in ("vision", "ic_pin_extractor")

            already_hit = False
            if pname and pname in touched_pnames:
                already_hit = True
            else:
                for tx, ty, _, _ in tlist:
                    if math.hypot(tx - px, ty - py) <= match_r:
                        already_hit = True
                        break
            if already_hit:
                continue

            if pside in dir_vecs:
                dx, dy = dir_vecs[pside]
            else:
                vx, vy = px - el.cx, py - el.cy
                if abs(vx) >= abs(vy):
                    dx, dy = (1.0 if vx >= 0 else -1.0), 0.0
                else:
                    dx, dy = 0.0, (1.0 if vy >= 0 else -1.0)
            unconnected_pins.append((c_idx, px, py, dx, dy, pname, pside, is_kp))

    res.unconnected_pins_before = len(unconnected_pins)

    # Helper to check component body mask excluding own component (when starting/ending at a pin)
    def _foreign_body_hit(
        orient: str,
        coord: float,
        a: float,
        b: float,
        own_c_idxs: Set[int],
        trim_start: float = 0.0,
        trim_end: float = 0.0,
    ) -> bool:
        if el_masks is not None and len(el_masks) == len(comp_elements):
            lo_b, hi_b = min(a, b), max(a, b)
            for oc_idx, el in enumerate(comp_elements):
                if oc_idx in own_c_idxs:
                    continue
                ebx, eby, ebw, ebh = el.bbox
                # Quick bbox reject
                if orient == "H":
                    if coord < eby - 3 or coord > eby + ebh + 3 or hi_b < ebx - 3 or lo_b > ebx + ebw + 3:
                        continue
                else:
                    if coord < ebx - 3 or coord > ebx + ebw + 3 or hi_b < eby - 3 or lo_b > eby + ebh + 3:
                        continue
                if _bridge_hits_mask(el_masks[oc_idx], orient, coord, a, b, pad=0, trim_start=trim_start, trim_end=trim_end):
                    return True
            return False
        return _bridge_hits_mask(
            comp_body_mask,
            orient,
            coord,
            a,
            b,
            pad=0,
            trim_start=max(trim_start, 6.0 if own_c_idxs else 0.0),
            trim_end=max(trim_end, 6.0 if own_c_idxs else 0.0),
        )

    # Track already-repaired pins & bridged floating segments
    repaired_pin_keys: Set[Tuple[int, Optional[str], int, int]] = set()
    repaired_floating_set: Set[int] = set()
    added_union_pairs: Set[Tuple[int, int]] = set()

    # Keep dynamic list of all active segments (existing + newly added) for foreign-crossing checks
    dynamic_segs: List[Tuple[int, str, float, float, float, Any]] = list(seg_records)
    next_virt_id = -1

    half_band = max(2, int(round(sw * 1.1)))
    flank_off = max(5, int(round(sw * 2.4)) + 1)
    lat_tol = max(6.0, sw * 2.5)
    pad_roi = max(24, int(round(max_gap_px * 0.35)))

    def _is_bare_4way_crossing(
        soft_patch: np.ndarray,
        rx0: int,
        ry0: int,
        orient: str,
        coord: float,
        cross_pos: float,
        out_dir: float,
        perp_lo: float,
        perp_hi: float,
    ) -> bool:
        """
        Return True if approaching a perpendicular wire `s_perp` (which continues on
        BOTH sides of `coord`) would create a forbidden bare 4-way crossing because
        wire ink continues straight past `cross_pos` WITHOUT a solid junction dot.
        """
        if not (perp_lo < coord - max(4.0, sw * 1.5) and perp_hi > coord + max(4.0, sw * 1.5)):
            return False  # L-corner at endpoint of s_perp is fine
        far_a = cross_pos + out_dir * max(4.0, sw * 1.6)
        far_b = cross_pos + out_dir * max(14.0, sw * 4.5)
        far_ink, _, _ = _measure_corridor_soft_ink(
            soft_patch, rx0, ry0, orient, coord, far_a, far_b, half_band=half_band, flank_off=flank_off
        )
        if far_ink < 0.45:
            return False  # Wire cleanly terminates in a T-junction on s_perp!
        # Ink continues straight through s_perp — only allow union if a SOLID junction dot sits at the crossing!
        cx_i = int(round(cross_pos if orient == "H" else coord))
        cy_i = int(round(coord if orient == "H" else cross_pos))
        dot_r = max(3, int(round(sw * 1.25)) + 1)
        x0_d, x1_d = max(0, cx_i - dot_r), min(w, cx_i + dot_r + 1)
        y0_d, y1_d = max(0, cy_i - dot_r), min(h, cy_i + dot_r + 1)
        if x1_d <= x0_d or y1_d <= y0_d:
            return True
        # Check diagonal corners at (±dot_r_in, ±dot_r_in): a bare '+' has empty diagonals, a solid dot fills them!
        diag_off = max(2, int(round(sw * 0.95)) + 1)
        diag_hits = 0
        for ddx, ddy in ((-diag_off, -diag_off), (-diag_off, diag_off), (diag_off, -diag_off), (diag_off, diag_off)):
            px_d, py_d = cx_i + ddx, cy_i + ddy
            if 0 <= px_d < w and 0 <= py_d < h and bin_u8[py_d, px_d] > 0:
                diag_hits += 1
        return diag_hits < 3

    def _can_accept_bridge_ink(
        soft_patch: np.ndarray,
        rx0: int,
        ry0: int,
        orient: str,
        coord: float,
        a: float,
        b: float,
        *,
        is_both_anchored_diff_nets: bool,
        allow_small_white_gap: bool,
    ) -> Tuple[bool, float]:
        gap = abs(b - a)
        if gap <= 2.0:
            return True, 1.0
        ink_f, max_blank, flank_d = _measure_corridor_soft_ink(
            soft_patch, rx0, ry0, orient, coord, a, b, half_band=half_band, flank_off=flank_off
        )
        # Reject solid dark blocks / dense text strips
        if flank_d > 0.52 and gap > 14.0:
            return False, ink_f

        if is_both_anchored_diff_nets:
            # Strictest guard: ONLY join two already-anchored distinct nets if unbroken faint wire ink exists!
            if ink_f >= 0.84 and max_blank <= max(3, int(round(sw * 1.5))):
                return True, ink_f
            return False, ink_f

        # Normal faint/broken wire recovery for floating tips & unconnected pins
        if gap <= 12.0:
            if ink_f >= 0.50:
                return True, ink_f
            if allow_small_white_gap and not _has_parallel_cap_plates(bin_u8, orient, coord, a, b, sw):
                return True, max(ink_f, 0.35)
            return False, ink_f

        if gap <= 18.0 and allow_small_white_gap and ink_f >= 0.28:
            if not _has_parallel_cap_plates(bin_u8, orient, coord, a, b, sw):
                return True, ink_f

        # Medium/long faint gap (12..max_gap_px): requires clear soft-threshold wire continuity!
        if ink_f >= 0.70 and max_blank <= max(8, int(round(gap * 0.28))):
            return True, ink_f
        return False, ink_f

    # ------------------------------------------------------------------
    # Pass 2A: Reconnect Unconnected Component Pins -> Nearest Wire Segment
    # (straight collinear ray AND 1-bend orthogonal faint-lead trace!)
    # ------------------------------------------------------------------
    for c_idx, px, py, dx, dy, pname, pside, is_kp in unconnected_pins:
        pkey = (c_idx, pname, int(round(px)), int(round(py)))
        if pkey in repaired_pin_keys:
            continue

        orient = "H" if abs(dx) > 0.5 else "V"
        coord = py if orient == "H" else px
        start_pos = px if orient == "H" else py
        step_dir = 1.0 if (dx if orient == "H" else dy) >= 0 else -1.0
        comp_nets = {tp[2] for tp in touches_norm.get(c_idx, []) if tp[2] is not None}

        # Find nearest wire segment along the pin's outward ray within max_gap_px
        best_cand: Optional[Tuple[float, int, float, float, Any]] = None  # (dist, seg_id, target_coord, target_pos, target_net)
        for sid, s_orient, s_coord, s_lo, s_hi, s_net in seg_records:
            if s_orient == orient:
                # Collinear wire segment
                if abs(s_coord - coord) > lat_tol:
                    continue
                if step_dir > 0:
                    if s_hi < start_pos - 4.0:
                        continue
                    t_pos = max(start_pos, s_lo)
                    d_along = t_pos - start_pos
                else:
                    if s_lo > start_pos + 4.0:
                        continue
                    t_pos = min(start_pos, s_hi)
                    d_along = start_pos - t_pos
                if 0.0 <= d_along <= max_gap_px:
                    score = d_along + 0.5 * abs(s_coord - coord)
                    if best_cand is None or score < best_cand[0]:
                        best_cand = (score, sid, s_coord, t_pos, s_net)
            else:
                # Perpendicular wire segment right across the ray!
                if not (s_lo - lat_tol <= coord <= s_hi + lat_tol):
                    continue
                d_along = (s_coord - start_pos) * step_dir
                if 0.0 <= d_along <= max_gap_px:
                    score = d_along + 1.5
                    if best_cand is None or score < best_cand[0]:
                        best_cand = (score, sid, coord, s_coord, s_net)

        if best_cand is not None:
            _, sid, tgt_coord, tgt_pos, tgt_net = best_cand
            use_coord = tgt_coord if abs(tgt_coord - coord) <= lat_tol else coord
            # Strict safety checks: no dotted_mask, no foreign component body, no foreign wire crossing
            if _bridge_hits_mask(dotted_mask, orient, use_coord, start_pos, tgt_pos, pad=0, trim_start=2.0, trim_end=2.0):
                best_cand = None
            elif _foreign_body_hit(orient, use_coord, start_pos, tgt_pos, {c_idx}, trim_start=4.0, trim_end=2.0):
                best_cand = None
            elif _bridge_crosses_foreign_segment(
                orient, use_coord, start_pos, tgt_pos, {tgt_net}, dynamic_segs, cross_tol=max(2.5, sw)
            ):
                best_cand = None

            if best_cand is not None:
                rx0 = max(0, int(math.floor(min(px, tgt_pos if orient == "H" else use_coord))) - pad_roi)
                rx1 = min(w, int(math.ceil(max(px, tgt_pos if orient == "H" else use_coord))) + pad_roi)
                ry0 = max(0, int(math.floor(min(py, use_coord if orient == "H" else tgt_pos))) - pad_roi)
                ry1 = min(h, int(math.ceil(max(py, use_coord if orient == "H" else tgt_pos))) + pad_roi)
                soft_patch = _extract_local_soft_ink(gray, bin_u8, rx0, ry0, rx1, ry1, dotted_mask, text_mask)

                # Refuse to short onto a perpendicular wire if faint ink continues straight across (bare 4-way crossing!)
                t_orient, _, t_lo, t_hi, _ = seg_by_id[sid]
                if t_orient != orient and _is_bare_4way_crossing(
                    soft_patch, rx0, ry0, orient, use_coord, tgt_pos, step_dir, t_lo, t_hi
                ):
                    continue

                # Never allow blind white-gap jump onto a net already connected to the SAME 2-pin component!
                same_comp_short = (tgt_net in comp_nets) and len(comp_elements[c_idx].ports) <= 2
                ok_ink, ink_sup = _can_accept_bridge_ink(
                    soft_patch,
                    rx0,
                    ry0,
                    orient,
                    use_coord,
                    start_pos,
                    tgt_pos,
                    is_both_anchored_diff_nets=False,
                    allow_small_white_gap=(not same_comp_short),
                )
                if ok_ink and (not same_comp_short or ink_sup >= 0.80):
                    if abs(tgt_pos - start_pos) >= 3.0:
                        if orient == "H":
                            rseg = RepairedWireSegment(
                                orient="H",
                                x1=min(start_pos, tgt_pos),
                                y1=use_coord,
                                x2=max(start_pos, tgt_pos),
                                y2=use_coord,
                                hw=max(1.0, sw * 0.5),
                                connects_seg_ids=(sid,),
                                reason="unconnected_pin_to_wire",
                                ink_support=round(ink_sup, 3),
                            )
                        else:
                            rseg = RepairedWireSegment(
                                orient="V",
                                x1=use_coord,
                                y1=min(start_pos, tgt_pos),
                                x2=use_coord,
                                y2=max(start_pos, tgt_pos),
                                hw=max(1.0, sw * 0.5),
                                connects_seg_ids=(sid,),
                                reason="unconnected_pin_to_wire",
                                ink_support=round(ink_sup, 3),
                            )
                        r_idx = len(res.added_segments)
                        res.added_segments.append(rseg)
                        dynamic_segs.append(
                            (next_virt_id, orient, use_coord, min(start_pos, tgt_pos), max(start_pos, tgt_pos), tgt_net)
                        )
                        next_virt_id -= 1
                    else:
                        r_idx = None

                    res.reconnected_pin_links.append(
                        RepairedPinLink(
                            comp_idx=c_idx,
                            x=px,
                            y=py,
                            seg_id=sid,
                            repaired_seg_idx=r_idx,
                            port_name=pname,
                            side=pside,
                            dist=int(round(abs(tgt_pos - start_pos))),
                            from_keypoint=is_kp,
                        )
                    )
                    repaired_pin_keys.add(pkey)
                    if sid in floating_seg_ids:
                        repaired_floating_set.add(sid)
                        anchored_nets.add(tgt_net)
                    continue

        # Pass 2A-L: 1-bend orthogonal faint-lead trace from unconnected pin!
        # Walk outward along soft-ink from (px, py) up to max_gap_px, then check perpendicular leg to a wire!
        rx0 = max(0, int(math.floor(px - max_gap_px - 16)))
        rx1 = min(w, int(math.ceil(px + max_gap_px + 16)))
        ry0 = max(0, int(math.floor(py - max_gap_px - 16)))
        ry1 = min(h, int(math.ceil(py + max_gap_px + 16)))
        if rx1 <= rx0 or ry1 <= ry0:
            continue
        soft_patch = _extract_local_soft_ink(gray, bin_u8, rx0, ry0, rx1, ry1, dotted_mask, text_mask)

        # Trace leg 1 along (dx, dy) while continuous soft ink persists
        leg1_end = start_pos
        blank_run = 0
        for step in range(2, int(round(max_gap_px)) + 1):
            pos = start_pos + step_dir * step
            if orient == "H":
                lx = int(round(pos)) - rx0
                ly = int(round(coord)) - ry0
                if lx < 0 or lx >= (rx1 - rx0) or ly < 0 or ly >= (ry1 - ry0):
                    break
                hit = bool(np.any(soft_patch[max(0, ly - half_band):min(ry1 - ry0, ly + half_band + 1), lx]))
            else:
                lx = int(round(coord)) - rx0
                ly = int(round(pos)) - ry0
                if lx < 0 or lx >= (rx1 - rx0) or ly < 0 or ly >= (ry1 - ry0):
                    break
                hit = bool(np.any(soft_patch[ly, max(0, lx - half_band):min(rx1 - rx0, lx + half_band + 1)]))
            if hit:
                leg1_end = pos
                blank_run = 0
            else:
                blank_run += 1
                if blank_run > max(4, int(round(sw * 2.0))):
                    break

        if abs(leg1_end - start_pos) < 8.0:
            continue
        if _bridge_hits_mask(dotted_mask, orient, coord, start_pos, leg1_end, pad=0, trim_start=2.0):
            continue
        if _foreign_body_hit(orient, coord, start_pos, leg1_end, {c_idx}, trim_start=4.0):
            continue

        # Check perpendicular leg 2 from corner (leg1_end, coord) in both +/- directions to an existing wire
        perp_orient = "V" if orient == "H" else "H"
        found_l_bridge = False
        for p_dir in (-1.0, 1.0):
            best_l: Optional[Tuple[float, int, float, Any]] = None
            for sid, s_orient, s_coord, s_lo, s_hi, s_net in seg_records:
                if s_orient == perp_orient:
                    if abs(s_coord - leg1_end) > lat_tol:
                        continue
                    t_p = max(coord, s_lo) if p_dir > 0 else min(coord, s_hi)
                    d_p = (t_p - coord) * p_dir
                else:
                    if not (s_lo - lat_tol <= leg1_end <= s_hi + lat_tol):
                        continue
                    t_p = s_coord
                    d_p = (t_p - coord) * p_dir
                if 4.0 <= d_p <= max_gap_px:
                    if best_l is None or d_p < best_l[0]:
                        best_l = (d_p, sid, t_p, s_net)

            if best_l is None:
                continue
            d_p, sid, tgt_p, tgt_net = best_l
            if _bridge_crosses_foreign_segment(orient, coord, start_pos, leg1_end, {tgt_net}, dynamic_segs, cross_tol=max(2.5, sw)):
                continue
            if _bridge_crosses_foreign_segment(perp_orient, leg1_end, coord, tgt_p, {tgt_net}, dynamic_segs, cross_tol=max(2.5, sw)):
                continue
            if _bridge_hits_mask(dotted_mask, perp_orient, leg1_end, coord, tgt_p, pad=0, trim_end=2.0):
                continue
            if _foreign_body_hit(perp_orient, leg1_end, coord, tgt_p, {c_idx}, trim_end=2.0):
                continue

            ink1, blk1, _ = _measure_corridor_soft_ink(soft_patch, rx0, ry0, orient, coord, start_pos, leg1_end, half_band=half_band, flank_off=flank_off)
            ink2, blk2, flk2 = _measure_corridor_soft_ink(soft_patch, rx0, ry0, perp_orient, leg1_end, coord, tgt_p, half_band=half_band, flank_off=flank_off)
            if ink1 >= 0.78 and ink2 >= 0.78 and blk1 <= 5 and blk2 <= 5 and flk2 <= 0.50:
                # Emit both orthogonal legs
                if orient == "H":
                    seg1 = RepairedWireSegment("H", min(start_pos, leg1_end), coord, max(start_pos, leg1_end), coord, max(1.0, sw * 0.5), (sid,), "unconnected_pin_l_bend", round(ink1, 3))
                    seg2 = RepairedWireSegment("V", leg1_end, min(coord, tgt_p), leg1_end, max(coord, tgt_p), max(1.0, sw * 0.5), (sid,), "unconnected_pin_l_bend", round(ink2, 3))
                else:
                    seg1 = RepairedWireSegment("V", coord, min(start_pos, leg1_end), coord, max(start_pos, leg1_end), max(1.0, sw * 0.5), (sid,), "unconnected_pin_l_bend", round(ink1, 3))
                    seg2 = RepairedWireSegment("H", min(coord, tgt_p), leg1_end, max(coord, tgt_p), leg1_end, max(1.0, sw * 0.5), (sid,), "unconnected_pin_l_bend", round(ink2, 3))
                r_idx = len(res.added_segments)
                res.added_segments.append(seg1)
                res.added_segments.append(seg2)
                dynamic_segs.append((next_virt_id, orient, coord, min(start_pos, leg1_end), max(start_pos, leg1_end), tgt_net))
                next_virt_id -= 1
                dynamic_segs.append((next_virt_id, perp_orient, leg1_end, min(coord, tgt_p), max(coord, tgt_p), tgt_net))
                next_virt_id -= 1
                res.reconnected_pin_links.append(
                    RepairedPinLink(
                        comp_idx=c_idx,
                        x=px,
                        y=py,
                        seg_id=sid,
                        repaired_seg_idx=r_idx,
                        port_name=pname,
                        side=pside,
                        dist=int(round(abs(leg1_end - start_pos) + d_p)),
                        from_keypoint=is_kp,
                    )
                )
                repaired_pin_keys.add(pkey)
                if sid in floating_seg_ids:
                    repaired_floating_set.add(sid)
                    anchored_nets.add(tgt_net)
                found_l_bridge = True
                break
        if found_l_bridge:
            continue

    # ------------------------------------------------------------------
    # Pass 2B: Floating Wire Tips & Dead-End Wire Tips -> Target Wire / Pin
    # ------------------------------------------------------------------
    # Identify dead-end tips on traced segments
    tip_tol = max(6.0, sw * 2.5)
    all_pin_pts: List[Tuple[float, float]] = [
        (float(p["x"]), float(p["y"]))
        for el in comp_elements
        for p in el.ports
        if "x" in p and "y" in p
    ]

    dead_tips: List[Tuple[int, str, float, float, float, Any, bool]] = []
    # (seg_id, orient, coord, tip_pos, out_dir, net_id, is_floating)
    for sid, orient, coord, lo, hi, nid in seg_records:
        is_fl = sid in floating_seg_ids
        for tip_pos, out_dir in ((lo, -1.0), (hi, 1.0)):
            tx = tip_pos if orient == "H" else coord
            ty = coord if orient == "H" else tip_pos
            # Check if another segment already connects at this tip
            connected_other = False
            for osid, o_or, o_c, o_lo, o_hi, _ in seg_records:
                if osid == sid:
                    continue
                if o_or == "H":
                    d = math.hypot(tx - min(max(tx, o_lo), o_hi), ty - o_c)
                else:
                    d = math.hypot(tx - o_c, ty - min(max(ty, o_lo), o_hi))
                if d <= tip_tol:
                    connected_other = True
                    break
            if connected_other:
                continue
            # Skip non-floating tips already sitting directly on a component pin
            if (not is_fl) and any(math.hypot(tx - ppx, ty - ppy) <= max(10.0, sw * 3.5) for ppx, ppy in all_pin_pts):
                continue
            dead_tips.append((sid, orient, coord, tip_pos, out_dir, nid, is_fl))

    # Process floating tips first so floating segments anchor cleanly
    dead_tips.sort(key=lambda t: (0 if t[6] else 1, t[0]))

    for sid, orient, coord, tip_pos, out_dir, nid, is_fl in dead_tips:
        # Find nearest collinear OR perpendicular wire segment along out_dir within max_gap_px
        best_tgt: Optional[Tuple[float, int, str, float, float, Any]] = None
        # (score, tgt_sid, tgt_kind, use_coord, tgt_pos, tgt_net)
        for osid, o_or, o_c, o_lo, o_hi, o_net in seg_records:
            if osid == sid or o_net == nid:
                continue
            if o_or == orient:
                if abs(o_c - coord) > lat_tol:
                    continue
                if out_dir > 0:
                    if o_lo < tip_pos - 2.0:
                        continue
                    d_g = o_lo - tip_pos
                    t_pos = o_lo
                else:
                    if o_hi > tip_pos + 2.0:
                        continue
                    d_g = tip_pos - o_hi
                    t_pos = o_hi
                if 1.0 <= d_g <= max_gap_px:
                    sc = d_g + 0.5 * abs(o_c - coord)
                    if best_tgt is None or sc < best_tgt[0]:
                        best_tgt = (sc, osid, "collinear", 0.5 * (coord + o_c), t_pos, o_net)
            else:
                # Perpendicular segment forming L-corner or T-junction
                if not (o_lo - lat_tol <= coord <= o_hi + lat_tol):
                    continue
                d_g = (o_c - tip_pos) * out_dir
                if 1.0 <= d_g <= max_gap_px:
                    sc = d_g + 2.0
                    if best_tgt is None or sc < best_tgt[0]:
                        best_tgt = (sc, osid, "perp", coord, o_c, o_net)

        if best_tgt is None:
            continue

        _, osid, tgt_kind, use_coord, tgt_pos, o_net = best_tgt
        pair_key = (min(sid, osid), max(sid, osid))
        if pair_key in added_union_pairs:
            continue

        both_anchored = (nid in anchored_nets) and (o_net in anchored_nets)
        # Never blindly L-join two different already-anchored nets unless strictly collinear faint break
        if both_anchored and tgt_kind != "collinear":
            continue

        # Strict safety checks
        if _bridge_hits_mask(dotted_mask, orient, use_coord, tip_pos, tgt_pos, pad=0, trim_start=1.5, trim_end=1.5):
            continue
        if _foreign_body_hit(orient, use_coord, tip_pos, tgt_pos, set(), trim_start=1.0, trim_end=1.0):
            continue
        if _bridge_crosses_foreign_segment(
            orient, use_coord, tip_pos, tgt_pos, {nid, o_net}, dynamic_segs, cross_tol=max(2.5, sw)
        ):
            continue

        p_lo_x = min(tip_pos, tgt_pos) if orient == "H" else use_coord
        p_hi_x = max(tip_pos, tgt_pos) if orient == "H" else use_coord
        p_lo_y = use_coord if orient == "H" else min(tip_pos, tgt_pos)
        p_hi_y = use_coord if orient == "H" else max(tip_pos, tgt_pos)
        rx0 = max(0, int(math.floor(p_lo_x)) - pad_roi)
        rx1 = min(w, int(math.ceil(p_hi_x)) + pad_roi)
        ry0 = max(0, int(math.floor(p_lo_y)) - pad_roi)
        ry1 = min(h, int(math.ceil(p_hi_y)) + pad_roi)
        soft_patch = _extract_local_soft_ink(gray, bin_u8, rx0, ry0, rx1, ry1, dotted_mask, text_mask)

        # Refuse to short onto a perpendicular foreign wire at a bare 4-way crossing!
        if tgt_kind == "perp":
            _, _, t_lo, t_hi, _ = seg_by_id[osid]
            if _is_bare_4way_crossing(soft_patch, rx0, ry0, orient, use_coord, tgt_pos, out_dir, t_lo, t_hi):
                continue

        ok_ink, ink_sup = _can_accept_bridge_ink(
            soft_patch,
            rx0,
            ry0,
            orient,
            use_coord,
            tip_pos,
            tgt_pos,
            is_both_anchored_diff_nets=both_anchored,
            allow_small_white_gap=(is_fl or (osid in floating_seg_ids)) and (tgt_kind == "collinear"),
        )
        if not ok_ink:
            continue

        if orient == "H":
            rseg = RepairedWireSegment(
                orient="H",
                x1=min(tip_pos, tgt_pos),
                y1=use_coord,
                x2=max(tip_pos, tgt_pos),
                y2=use_coord,
                hw=max(1.0, 0.5 * (seg_hw.get(sid, sw * 0.5) + seg_hw.get(osid, sw * 0.5))),
                connects_seg_ids=(sid, osid),
                reason="floating_tip_to_wire" if is_fl else "faint_gap_bridge",
                ink_support=round(ink_sup, 3),
            )
        else:
            rseg = RepairedWireSegment(
                orient="V",
                x1=use_coord,
                y1=min(tip_pos, tgt_pos),
                x2=use_coord,
                y2=max(tip_pos, tgt_pos),
                hw=max(1.0, 0.5 * (seg_hw.get(sid, sw * 0.5) + seg_hw.get(osid, sw * 0.5))),
                connects_seg_ids=(sid, osid),
                reason="floating_tip_to_wire" if is_fl else "faint_gap_bridge",
                ink_support=round(ink_sup, 3),
            )

        res.added_segments.append(rseg)
        res.segment_unions.append((sid, osid))
        added_union_pairs.add(pair_key)
        dynamic_segs.append(
            (next_virt_id, orient, use_coord, min(tip_pos, tgt_pos), max(tip_pos, tgt_pos), o_net if is_fl else nid)
        )
        next_virt_id -= 1
        if is_fl:
            repaired_floating_set.add(sid)
        if osid in floating_seg_ids:
            repaired_floating_set.add(osid)

    # ------------------------------------------------------------------
    # Pass 2C: Direct Unconnected-Pin to Unconnected-Pin Faint Wire Recovery
    # (when a faint gray wire between two pins produced ZERO Pass-1 segments)
    # ------------------------------------------------------------------
    rem_pins = [
        p for p in unconnected_pins
        if (p[0], p[5], int(round(p[1])), int(round(p[2]))) not in repaired_pin_keys
    ]
    max_pin_pair_gap = max(max_gap_px, 110.0)
    for i in range(len(rem_pins)):
        c1, x1, y1, dx1, dy1, pn1, ps1, kp1 = rem_pins[i]
        k1 = (c1, pn1, int(round(x1)), int(round(y1)))
        if k1 in repaired_pin_keys:
            continue
        for j in range(i + 1, len(rem_pins)):
            c2, x2, y2, dx2, dy2, pn2, ps2, kp2 = rem_pins[j]
            if c2 == c1:
                continue
            k2 = (c2, pn2, int(round(x2)), int(round(y2)))
            if k2 in repaired_pin_keys:
                continue
            # Check collinear facing pair
            if abs(dx1) > 0.5 and abs(dx2) > 0.5 and (dx1 * dx2 < 0) and abs(y1 - y2) <= lat_tol:
                if (x2 - x1) * dx1 <= 2.0 or abs(x2 - x1) > max_pin_pair_gap:
                    continue
                orient = "H"
                coord = 0.5 * (y1 + y2)
                a_p, b_p = x1, x2
            elif abs(dy1) > 0.5 and abs(dy2) > 0.5 and (dy1 * dy2 < 0) and abs(x1 - x2) <= lat_tol:
                if (y2 - y1) * dy1 <= 2.0 or abs(y2 - y1) > max_pin_pair_gap:
                    continue
                orient = "V"
                coord = 0.5 * (x1 + x2)
                a_p, b_p = y1, y2
            else:
                continue

            if _bridge_hits_mask(dotted_mask, orient, coord, a_p, b_p, pad=0, trim_start=2.0, trim_end=2.0):
                continue
            if _foreign_body_hit(orient, coord, a_p, b_p, {c1, c2}, trim_start=4.0, trim_end=4.0):
                continue
            if _bridge_crosses_foreign_segment(orient, coord, a_p, b_p, set(), dynamic_segs, cross_tol=max(2.5, sw)):
                continue

            rx0 = max(0, int(math.floor(min(x1, x2))) - pad_roi)
            rx1 = min(w, int(math.ceil(max(x1, x2))) + pad_roi)
            ry0 = max(0, int(math.floor(min(y1, y2))) - pad_roi)
            ry1 = min(h, int(math.ceil(max(y1, y2))) + pad_roi)
            soft_patch = _extract_local_soft_ink(gray, bin_u8, rx0, ry0, rx1, ry1, dotted_mask, text_mask)
            ink_f, max_blank, flank_d = _measure_corridor_soft_ink(
                soft_patch, rx0, ry0, orient, coord, a_p, b_p, half_band=half_band, flank_off=flank_off
            )
            if ink_f >= 0.76 and max_blank <= max(6, int(round(abs(b_p - a_p) * 0.22))) and flank_d <= 0.50:
                if orient == "H":
                    rseg = RepairedWireSegment("H", min(a_p, b_p), coord, max(a_p, b_p), coord, max(1.0, sw * 0.5), (), "pin_to_pin_faint_wire", round(ink_f, 3))
                else:
                    rseg = RepairedWireSegment("V", coord, min(a_p, b_p), coord, max(a_p, b_p), max(1.0, sw * 0.5), (), "pin_to_pin_faint_wire", round(ink_f, 3))
                r_idx = len(res.added_segments)
                res.added_segments.append(rseg)
                virt_net = f"__repaired_{r_idx}"
                dynamic_segs.append((next_virt_id, orient, coord, min(a_p, b_p), max(a_p, b_p), virt_net))
                next_virt_id -= 1
                res.reconnected_pin_links.append(
                    RepairedPinLink(c1, x1, y1, None, r_idx, pn1, ps1, 0, kp1)
                )
                res.reconnected_pin_links.append(
                    RepairedPinLink(c2, x2, y2, None, r_idx, pn2, ps2, 0, kp2)
                )
                repaired_pin_keys.add(k1)
                repaired_pin_keys.add(k2)
                break

    res.repaired_floating_wires = len(repaired_floating_set)
    res.reconnected_pins = len(res.reconnected_pin_links)
    res.stats = {
        "floating_segments_before": len(floating_seg_ids),
        "unconnected_pins_before": res.unconnected_pins_before,
        "added_segments": len(res.added_segments),
        "segment_unions": len(res.segment_unions),
        "repaired_floating_wires": res.repaired_floating_wires,
        "reconnected_pins": res.reconnected_pins,
    }
    return res
