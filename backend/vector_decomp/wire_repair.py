"""
Dotted/dashed non-wire outline suppression, wire stroke-width estimation,
and 2D halftone stipple dot detection for vintage analog schematics.

Public API:
  - DottedDashedResult
  - build_dotted_dashed_outline_mask(binary, *, stroke_w=None, vg=None, exclude_mask=None, return_details=False)
  - detect_dotted_dashed_outlines(binary, *, stroke_w=None, vg=None, exclude_mask=None) -> DottedDashedResult
  - estimate_wire_stroke_width(binary) -> float
  - find_2d_stipple_dot_ids(...) -> Set[int]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from ..common.geometry import stroke_width
from .schema import VecSegment, VectorGraph


@dataclass
class DottedDashedResult:
    """Result of dotted, short/medium/bold dashed, and dash-dot outline detection."""

    mask: np.ndarray  # uint8 (H, W), 255 = dotted/dashed outline ink only (preserves crossing wires)
    border_segments: List[VecSegment] = field(default_factory=list)
    tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)  # (orient, coord, lo, hi)
    counts_by_kind: Dict[str, int] = field(
        default_factory=lambda: {"dotted": 0, "dashed": 0, "dash_dot": 0}
    )


def estimate_wire_stroke_width(binary: np.ndarray) -> float:
    """Wire-tuned stroke width (65th percentile of distance transform)."""
    return stroke_width(binary, percentile=65, offset=-0.6, lo=1.0, hi=6.0, default=1.8, mask_size=5)


def find_2d_stipple_dot_ids(
    tiny_ids: Sequence[int],
    tiny_pts: Sequence[Tuple[float, float]],
    radius: float = 26.0,
    *,
    min_neighbors: int = 4,
    min_span: float = 7.0,
    min_total: int = 6,
) -> Set[int]:
    """
    Identify tiny dot CCs belonging to a 2D halftone stipple shading cloud
    (>= `min_neighbors` tiny dots within `radius` spanning >= `min_span` px in BOTH X and Y)
    so 2D stipple is cleanly stripped in preprocessing and never mistaken for a 1D dotted line.
    """
    if len(tiny_ids) < min_total:
        return set()
    from scipy.spatial import cKDTree

    pts = np.asarray(tiny_pts, dtype=np.float32)
    tree = cKDTree(pts)
    nbr_lists = tree.query_ball_point(pts, r=float(radius))
    stipple_ids: Set[int] = set()
    for idx, js in enumerate(nbr_lists):
        if len(js) < min_neighbors:
            continue
        sub = pts[js]
        if (
            float(sub[:, 0].max() - sub[:, 0].min()) >= min_span
            and float(sub[:, 1].max() - sub[:, 1].min()) >= min_span
        ):
            stipple_ids.add(tiny_ids[idx])
    return stipple_ids


_find_2d_stipple_dot_ids = find_2d_stipple_dot_ids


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

    # 3. Include existing VectorGraph border_segments as hints
    if vg is not None:
        for bs in getattr(vg, "border_segments", []) or []:
            if bs.orient == "H":
                h_dash_seeds.append((0.5 * (bs.y1 + bs.y2), max(stroke_w, bs.width)))
            elif bs.orient == "V":
                v_dash_seeds.append((0.5 * (bs.x1 + bs.x2), max(stroke_w, bs.width)))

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
      4. Generic stroke-width-parameterized dashed-contour collinear/endpoint
         closure seeded by confirmed H/V dashed tracks.

    When `return_details=True`, returns a `DottedDashedResult` containing `mask`,
    `border_segments`, `tracks`, and `counts_by_kind`.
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

    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0) else estimate_wire_stroke_width(bin_u8)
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
                if excl is None or r1 <= r0:
                    return False
                mid = (r0 + r1) // 2
                if orient == "H":
                    if excl[coord, max(0, min(w - 1, mid))]:
                        return True
                    sub_e = excl[p_lo:p_hi, max(0, r0):min(w, r1)]
                else:
                    if excl[max(0, min(h - 1, mid)), coord]:
                        return True
                    sub_e = excl[max(0, r0):min(h, r1), p_lo:p_hi]
                if sub_e.size == 0:
                    return False
                col_e = np.any(sub_e, axis=0) if orient == "H" else np.any(sub_e, axis=1)
                if (r1 - r0) <= 12:
                    return bool(np.any(col_e))
                return float(np.mean(col_e)) >= 0.25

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
                # in a vertical voltage table, or tall letters 'F', 'E', 'H', 'C', 'T' in a title banner),
                # reject if the 2D CC itself is wide/non-elongated or spans past clear_off on BOTH sides!
                if orient == "H":
                    patch_l = cc_labels[p_lo:p_hi, r0:r1]
                else:
                    patch_l = cc_labels[r0:r1, p_lo:p_hi]
                nz_l = patch_l[patch_l > 0]
                if nz_l.size > 0:
                    cid = int(nz_l[len(nz_l) // 2])
                    cbx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
                    cby = int(cc_stats[cid, cv2.CC_STAT_TOP])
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
                    # Tall isolated glyph guard (e.g. 'F', 'E', 'H', 'B' middle bar): a compact
                    # isolated CC extending past clear_off on BOTH perpendicular sides of `coord`
                    # is never a floating dash nor an L-corner (which extends on only ONE side).
                    if max(cbw, cbh) <= max(72, rlen + 24) and c_para <= rlen + 8:
                        cc_p0 = cby if orient == "H" else cbx
                        cc_p1 = (cby + cbh) if orient == "H" else (cbx + cbw)
                        if (
                            c_perp > max(med_t * 2.5, med_t + 8.0)
                            and cc_p0 <= coord - clear_off
                            and cc_p1 >= coord + clear_off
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

                # Paint safe non-crossing sub-intervals (strictly never painting inside excl!)
                paint_cols = ~keep_col
                if not np.any(paint_cols):
                    return
                if orient == "H":
                    sub_bin = bin_u8[pa:pb, r0:r1] > 0
                    paint_2d = sub_bin & paint_cols[np.newaxis, :]
                    if excl is not None:
                        paint_2d &= ~excl[pa:pb, r0:r1]
                    mask[pa:pb, r0:r1][paint_2d] = 255
                else:
                    sub_bin = bin_u8[r0:r1, pa:pb] > 0
                    paint_2d = sub_bin & paint_cols[:, np.newaxis]
                    if excl is not None:
                        paint_2d &= ~excl[r0:r1, pa:pb]
                    mask[r0:r1, pa:pb][paint_2d] = 255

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
            motif_thicks: Dict[int, Tuple[float, float, float]] = {}  # dot_idx -> (t1, td, t2)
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
                if _run_excluded(r1_0, r1_1) or _run_excluded(d0, d1) or _run_excluded(r2_0, r2_1):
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
                # Measure clean stroke thicknesses and reject noise speckles / mismatched widths
                c1_m = ~perp_any[r1_0:r1_1]
                cd_m = ~perp_any[d0:d1]
                c2_m = ~perp_any[r2_0:r2_1]
                if not (np.any(c1_m) and np.any(cd_m) and np.any(c2_m)):
                    continue
                t1 = float(np.median(core_thick[r1_0:r1_1][c1_m]))
                td = float(np.median(core_thick[d0:d1][cd_m]))
                t2 = float(np.median(core_thick[r2_0:r2_1][c2_m]))
                if td < max(1.5, 0.58 * min(t1, t2)):
                    continue
                if max(t1, t2) > max(1.85 * min(t1, t2), min(t1, t2) + 4.0):
                    continue
                # 2D CC guard on the middle dot/short-dash: a real dash-dot dot is a floating
                # compact bar/dot, NEVER a curved transistor circle arc or large symbol body!
                patch_d = cc_labels[p_lo:p_hi, d0:d1] if orient == "H" else cc_labels[d0:d1, p_lo:p_hi]
                nz_d = patch_d[patch_d > 0]
                if nz_d.size == 0:
                    continue
                cid_d = int(nz_d[len(nz_d) // 2])
                if cid_d in stipple_ids:
                    continue
                cbw_d = int(cc_stats[cid_d, cv2.CC_STAT_WIDTH])
                cbh_d = int(cc_stats[cid_d, cv2.CC_STAT_HEIGHT])
                c_perp_d = cbh_d if orient == "H" else cbw_d
                c_para_d = cbw_d if orient == "H" else cbh_d
                if c_perp_d > max(td * 2.2, td + 6.0) or c_para_d > d_len + 8:
                    continue
                motifs.append((k - 2, k, k + 2, r1_0, r2_1))
                motif_thicks[k] = (t1, td, t2)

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
                        r1_i, d_i, r2_i = ch[0][0], ch[0][1], ch[0][2]
                        _, r1_0, r1_1, r1_l = runs[r1_i]
                        _, d_0, d_1, d_l = runs[d_i]
                        _, r2_0, r2_1, r2_l = runs[r2_i]
                        if min(r1_l, r2_l) < 32:
                            continue
                        if d_l < max(4, int(round(sw * 1.2))):
                            continue
                        t1_m, td_m, t2_m = motif_thicks[d_i]
                        # Strict stroke-width uniformity across dash-dot-dash
                        if min(t1_m, td_m, t2_m) < 0.72 * max(t1_m, td_m, t2_m):
                            continue
                        # Both flanking dashes must be clean straight strokes (never a curved circle arc!)
                        p1_any = float(np.mean(perp_any[r1_0:r1_1]))
                        p2_any = float(np.mean(perp_any[r2_0:r2_1]))
                        if p1_any > 0.25 or p2_any > 0.25:
                            continue
                        sa1, sb1 = float(np.mean(side_a[r1_0:r1_1])), float(np.mean(side_b[r1_0:r1_1]))
                        sa2, sb2 = float(np.mean(side_a[r2_0:r2_1])), float(np.mean(side_b[r2_0:r2_1]))
                        if (
                            (sa1 > 0.20 and sb1 < 0.05)
                            or (sb1 > 0.20 and sa1 < 0.05)
                            or (sa2 > 0.20 and sb2 < 0.05)
                            or (sb2 > 0.20 and sa2 < 0.05)
                        ):
                            continue
                        ct1 = core_thick[r1_0:r1_1][~perp_any[r1_0:r1_1]]
                        ct2 = core_thick[r2_0:r2_1][~perp_any[r2_0:r2_1]]
                        if (
                            float(np.percentile(ct1, 90)) > max(t1_m * 1.65, t1_m + 3.0)
                            or float(np.percentile(ct2, 90)) > max(t2_m * 1.65, t2_m + 3.0)
                        ):
                            continue
                        # Allow single edge-clipped motif ONLY for bold board dividers
                        # OR strictly symmetric thin dash-dot-dash (dot <= 14px, clean straight flanks).
                        is_bold_divider = min(t1_m, t2_m) >= max(sw * 1.30, sw + 1.2)
                        g1_l = runs[d_i - 1][3]
                        g2_l = runs[d_i + 1][3]
                        is_crisp_edge_dd = (
                            d_l <= 14
                            and p1_any <= 0.12
                            and p2_any <= 0.12
                            and min(r1_l, r2_l) >= 48
                            and abs(g1_l - g2_l) <= max(6, int(round(0.45 * max(g1_l, g2_l))))
                        )
                        if not (is_bold_divider or is_crisp_edge_dd):
                            continue

                    # Expand chain ends by adjacent dashes/dots separated by standard dash-dot gap
                    r_lo = ch[0][0]
                    r_hi = ch[-1][2]
                    max_ext_gap = max(44, int(round(max(sw, dash_t * 0.5) * 9.0)))
                    max_dd_ext_len = max(420, max_dash_len)
                    while r_lo >= 2:
                        g_ink, g0, g1, g_len = runs[r_lo - 1]
                        p_ink, p0, p1, p_len = runs[r_lo - 2]
                        if (
                            (not g_ink)
                            and 3 <= g_len <= max_ext_gap
                            and p_ink
                            and (2 <= p_len <= max_dd_ext_len)
                            and (not _run_excluded(p0, p1))
                        ):
                            if float(np.mean(perp_any[p0:p1])) > (0.20 if p_len <= max_dd_short else 0.42):
                                break
                            r_lo -= 2
                        else:
                            break
                    while r_hi + 2 < len(runs):
                        g_ink, g0, g1, g_len = runs[r_hi + 1]
                        n_ink, n0, n1, n_len = runs[r_hi + 2]
                        if (
                            (not g_ink)
                            and 3 <= g_len <= max_ext_gap
                            and n_ink
                            and (2 <= n_len <= max_dd_ext_len)
                            and (not _run_excluded(n0, n1))
                        ):
                            if float(np.mean(perp_any[n0:n1])) > (0.20 if n_len <= max_dd_short else 0.42):
                                break
                            r_hi += 2
                        else:
                            break

                    ink_ris = [ri for ri in range(r_lo, r_hi + 1) if runs[ri][0] and (not _run_excluded(runs[ri][1], runs[ri][2]))]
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

                    # 5. Clean-floating-dash & comb/GND-bar rejection invariant:
                    #    A genuine dashed outline MUST contain at least one strictly floating dash
                    #    with zero perpendicular ink on either side (`side_a == 0` and `side_b == 0`).
                    #    Rows of aligned GND bars, VFD electrode ticks, parallel capacitor plates,
                    #    and letter tops (`CCT-IF-`) attach perpendicular stems on every single dash
                    #    (`n_clean == 0`), or attach one-sided stems on every interior dash.
                    n_clean_dashes = 0
                    int_sa_only = 0
                    int_sb_only = 0
                    for g_idx, ri in enumerate(grp):
                        _, dr0, dr1, _ = runs[ri]
                        has_a = bool(np.any(side_a[dr0:dr1]))
                        has_b = bool(np.any(side_b[dr0:dr1]))
                        if (not has_a) and (not has_b):
                            n_clean_dashes += 1
                        elif len(grp) >= 4 and 0 < g_idx < len(grp) - 1:
                            if has_a and (not has_b):
                                int_sa_only += 1
                            elif has_b and (not has_a):
                                int_sb_only += 1
                    if n_clean_dashes < 1:
                        continue
                    if len(grp) >= 4:
                        n_int = len(grp) - 2
                        if int_sa_only == n_int or int_sb_only == n_int:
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
                            and (not _run_excluded(p0, p1))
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
                            and (not _run_excluded(n0, n1))
                            and _gap_box_is_clean(g0, g1)
                            and float(np.mean(perp_any[n0:n1])) <= 0.45
                        ):
                            ext_grp.append(last_ri + 2)

                    _record_track("dashed", runs[ext_grp[0]][1], runs[ext_grp[-1]][2], ext_grp, med_t)

    _close_confirmed_dashed_contours(
        mask,
        confirmed_dashed_tracks,
        cc_labels,
        cc_stats,
        cc_cents,
        stipple_ids,
        sw,
        exclude_mask,
    )

    # Assign clean sequential IDs to border_segments
    for idx, bs in enumerate(border_segments):
        bs.id = idx

    if return_details:
        return DottedDashedResult(
            mask=mask,
            border_segments=border_segments,
            tracks=confirmed_tracks,
            counts_by_kind=counts_by_kind,
        )
    return mask


def _close_confirmed_dashed_contours(
    mask: np.ndarray,
    tracks: Sequence[Tuple[str, float, float, float, float]],
    cc_labels: np.ndarray,
    cc_stats: np.ndarray,
    cc_cents: np.ndarray,
    stipple_ids: Set[int],
    sw: float,
    exclude_mask: Optional[np.ndarray],
) -> None:
    """
    Generic stroke-width-parameterized dashed-contour collinear/endpoint closure
    seeded by confirmed H/V dashed tracks (zero fixed template pixel sizes):
    closes perpendicular corner walls and matching opposite walls from both
    endpoints of any confirmed dashed track (axis-symmetric across H & V).
    """
    if not tracks:
        return
    h, w = mask.shape[:2]
    corner_tol = max(3.5 * sw, 10.0)
    min_l = max(2.6 * sw, 8.0)

    def _valid_cc(cid_i: int) -> Optional[Tuple[int, int, int, int]]:
        if cid_i <= 0 or cid_i in stipple_ids:
            return None
        bx, by, bw, bh = (int(cc_stats[cid_i, k]) for k in range(4))
        if exclude_mask is not None and np.any(exclude_mask[by : by + bh, bx : bx + bw] > 0):
            return None
        return bx, by, bw, bh

    def _paint(cids: Sequence[int]) -> None:
        for cid_i in cids:
            bx, by, bw, bh = (int(cc_stats[cid_i, k]) for k in range(4))
            mask[by : by + bh, bx : bx + bw][cc_labels[by : by + bh, bx : bx + bw] == cid_i] = 255

    def _roi_cids(orient: str, a0: int, a1: int, p0: int, p1: int) -> List[int]:
        if a1 <= a0 or p1 <= p0:
            return []
        roi = cc_labels[p0:p1, a0:a1] if orient == "H" else cc_labels[a0:a1, p0:p1]
        return [int(v) for v in np.unique(roi) if int(v) > 0]

    for orient, coord, lo, hi, local_t in tracks:
        axis_len, perp_len = (w, h) if orient == "H" else (h, w)
        span = hi - lo
        if span < max(10.0 * sw, 32.0) or span > 0.75 * float(axis_len):
            continue
        max_t, max_l = max(2.8 * sw, local_t * 1.75, 8.0), max(14.0 * sw, 0.45 * span)
        reach, gap_pad = min(float(perp_len), max(2.2 * span, 20.0 * sw)), max(1.5 * sw, 5.0)
        for sign in (+1, -1):
            p_a = int(round(coord + gap_pad)) if sign > 0 else max(0, int(round(coord - reach)))
            p_b = min(perp_len, int(round(coord + reach))) if sign > 0 else max(0, int(round(coord - gap_pad)))
            if p_b - p_a < max(10.0 * sw, 32.0):
                continue
            side_hits: List[List[int]] = [[], []]
            far_edges: List[float] = []
            for s_idx, corner in enumerate((lo, hi)):
                for cid_i in _roi_cids(orient, max(0, int(corner - corner_tol)), min(axis_len, int(corner + corner_tol) + 1), p_a, p_b):
                    bb = _valid_cc(cid_i)
                    if bb is None:
                        continue
                    bx, by, bw, bh = bb
                    perp_d, para_d = (bh, bw) if orient == "H" else (bw, bh)
                    c_ax = float(cc_cents[cid_i][0 if orient == "H" else 1])
                    if min_l <= perp_d <= max_l and para_d <= max_t and perp_d >= 2.1 * max(1, para_d) and abs(c_ax - corner) <= corner_tol:
                        side_hits[s_idx].append(cid_i)
                        far_edges.append(float((by + bh if sign > 0 else by) if orient == "H" else (bx + bw if sign > 0 else bx)))
            if max(len(side_hits[0]), len(side_hits[1])) >= 2 and min(len(side_hits[0]), len(side_hits[1])) >= 1:
                _paint(side_hits[0] + side_hits[1])
                p_far, band = (max(far_edges) if sign > 0 else min(far_edges)), max(5.0 * sw, 16.0)
                f_a, f_b = max(0, int(p_far - band)), min(perp_len, int(p_far + (2.0 * band if sign > 0 else band)))
                opp = [
                    cid_i
                    for cid_i in _roi_cids(orient, max(0, int(lo - corner_tol)), min(axis_len, int(hi + corner_tol)), f_a, f_b)
                    if (bb := _valid_cc(cid_i)) is not None
                    and min_l <= (bb[2] if orient == "H" else bb[3]) <= max_l
                    and (bb[3] if orient == "H" else bb[2]) <= max_t
                    and (bb[2] if orient == "H" else bb[3]) >= 2.1 * max(1, bb[3] if orient == "H" else bb[2])
                ]
                if len(opp) >= 2:
                    _paint(opp)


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


__all__ = [
    "DottedDashedResult",
    "build_dotted_dashed_outline_mask",
    "detect_dotted_dashed_outlines",
    "estimate_wire_stroke_width",
    "find_2d_stipple_dot_ids",
]
