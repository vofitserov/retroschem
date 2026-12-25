"""Horizontal/vertical stroke run extraction and 4-way crossing vs. junction classification.

Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
Layer 1a of ``backend.recognition.wires``: extracts orthogonal wire centerlines from
``work_px`` opened masks, measures arm half-widths and armpit fill ratios, and produces
``wire_lattice`` junction/crossing priors for analytical and neural cost fields.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import math
from typing import Any, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.scale import param as _sp, px as _spx
from backend.recognition.core.vector_graph import VectorGraph

from .schema import TraceSegment, px_to_lat


# ---------------------------------------------------------------------------
# Basic Run / Border / Point Helpers
# ---------------------------------------------------------------------------


def _max_zero_run(hits: np.ndarray) -> int:
    """Find the longest contiguous run of ``False`` entries in a 1D boolean sample array.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `hits` (1D bool array sampled along a wire arm in ``work_px``).
    Outputs: Integer length of the longest contiguous zero/``False`` gap in ``work_px``.
    """
    max_z = 0
    cur_z = 0
    for h_val in hits:
        if not h_val:
            cur_z += 1
            if cur_z > max_z:
                max_z = cur_z
        else:
            cur_z = 0
    return max_z


def _normalize_xyc_list(items: Optional[Sequence[Any]]) -> List[Tuple[float, float, float]]:
    """Normalize heterogeneous junction or crossing detections into ``(x, y, conf)`` float tuples.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `items` (optional sequence of 2/3-tuples or objects exposing ``.x``, ``.y``, and
        optional ``.confidence``/``.conf`` in ``work_px``).
    Outputs: List of ``(x, y, conf)`` float tuples in ``work_px`` (defaulting `conf` to 1.0).
    """
    out: List[Tuple[float, float, float]] = []
    if not items:
        return out
    for it in items:
        if isinstance(it, (tuple, list)):
            if len(it) >= 3:
                out.append((float(it[0]), float(it[1]), float(it[2])))
            elif len(it) == 2:
                out.append((float(it[0]), float(it[1]), 1.0))
        elif hasattr(it, "x") and hasattr(it, "y"):
            conf = float(getattr(it, "confidence", getattr(it, "conf", 1.0)))
            out.append((float(it.x), float(it.y), conf))
    return out


def _vg_border_tracks(vg: VectorGraph) -> List[Tuple[str, float, float, float]]:
    """Convert ``VectorGraph.border_segments`` into normalized 1D axis tracks for border rejection.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `vg` (Stage 3/4 ``VectorGraph`` holding ``border_segments`` in ``work_px``).
    Outputs: List of ``(orient, coord, start, end)`` tuples in ``work_px`` for H and V borders.
    """
    tracks: List[Tuple[str, float, float, float]] = []
    for bs in getattr(vg, "border_segments", []) or []:
        if bs.orient == "H":
            tracks.append(("H", 0.5 * (bs.y1 + bs.y2), min(bs.x1, bs.x2), max(bs.x1, bs.x2)))
        elif bs.orient == "V":
            tracks.append(("V", 0.5 * (bs.x1 + bs.x2), min(bs.y1, bs.y2), max(bs.y1, bs.y2)))
    return tracks


def _is_on_border_track(
    orient: str,
    coord: float,
    a: float,
    b: float,
    border_tracks: List[Tuple[str, float, float, float]],
    tol: float = 5.5,
) -> bool:
    """Check whether a candidate orthogonal wire run coincides with a known non-wire border track.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `orient` (``"H"`` or ``"V"``), `coord`, `a`, `b` (run position and span in ``work_px``),
        `border_tracks` (list of ``(orient, coord, start, end)`` in ``work_px``), `tol` (``work_px``).
    Outputs: ``True`` if a same-orientation border lies within `tol` and overlaps >= 55% of `[a, b]`.
    """
    seg_len = max(1.0, b - a)
    for bo, bc, ba, bb in border_tracks:
        if bo != orient:
            continue
        if abs(coord - bc) > tol:
            continue
        ov = min(b, bb + 6.0) - max(a, ba - 6.0)
        if ov >= 0.55 * seg_len:
            return True
    return False


# ---------------------------------------------------------------------------
# Axis-Aligned Wire Run Extraction
# ---------------------------------------------------------------------------


def _build_multi_track_col_runs(
    roi: np.ndarray,
    first: np.ndarray,
    last: np.ndarray,
    non_empty: np.ndarray,
    is_single: np.ndarray,
) -> List[List[Tuple[int, int]]]:
    """Compute per-column vertical foreground intervals for a multi-track connected-component ROI.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `roi` (2D bool ``(bh, bw)`` mask in ``work_px``), `first`/`last` (per-column min/max row
        indices), `non_empty` and `is_single` (1D bool masks of length `bw`).
    Outputs: List of length `bw`, each entry holding ``(r_start, r_end)`` inclusive row runs in ROI pixels.
    """
    bh, bw = roi.shape[:2]
    col_runs: List[List[Tuple[int, int]]] = [[] for _ in range(bw)]
    for dx in np.flatnonzero(is_single).tolist():
        col_runs[dx] = [(int(first[dx]), int(last[dx]))]
    multi_dxs = np.flatnonzero(non_empty & (~is_single))
    if multi_dxs.size:
        padded = np.zeros((bh + 2, multi_dxs.size), dtype=np.int8)
        padded[1:-1, :] = roi[:, multi_dxs]
        diffs = np.diff(padded, axis=0)
        for j, dx in enumerate(multi_dxs.tolist()):
            dj = diffs[:, j]
            starts = np.nonzero(dj == 1)[0]
            ends = np.nonzero(dj == -1)[0] - 1
            col_runs[dx] = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist())]
    return col_runs


def _should_drop_axis_run(
    med_h: float,
    yc: float,
    span: int,
    work_h: int,
    stroke_w: float,
    *,
    hairline_len_cap: float,
) -> bool:
    """Determine whether an extracted orthogonal run is a border-hugging edge artifact or short hairline.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `med_h` (median thickness in ``work_px``), `yc` (center coordinate in ``work_px``),
        `span` (run length in ``work_px``), `work_h` (axis height in ``work_px``), `stroke_w` (``work_px``),
        `hairline_len_cap` (max length of 1px residual hairline in ``work_px``).
    Outputs: ``True`` if the run should be discarded as an artifact.
    """
    if stroke_w >= 1.8 and med_h <= 1.5 and (yc <= 1.0 or yc >= float(work_h - 2)):
        return True
    if stroke_w >= 2.2 and (
        yc <= min(3.0, 0.85 * stroke_w) or yc >= float(work_h - 1) - min(3.0, 0.85 * stroke_w)
    ):
        return True
    return stroke_w >= 2.6 and med_h <= 1.05 and span <= hairline_len_cap


def _chain_multi_track_runs(
    col_runs: Sequence[Sequence[Tuple[int, int]]], max_bus_t: int
) -> List[List[Any]]:
    """Split a multi-track connected component into separate parallel wire chains via midpoint tracking.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `col_runs` (per-column ``(r0, r1)`` intervals in ROI ``work_px``), `max_bus_t`
        (maximum bus thickness in ``work_px`` before treating a wide span as a bridge/dot).
    Outputs: List of chain accumulators ``[x0, x1, mids, heights, last_r0, last_r1]`` in ROI ``work_px``.
    """
    active: List[List[Any]] = []
    finished: List[List[Any]] = []

    for dx, runs in enumerate(col_runs):
        used_chain: Set[int] = set()
        next_active: List[List[Any]] = []
        for r0, r1 in runs:
            rh = r1 - r0 + 1
            rmid = 0.5 * (r0 + r1)
            if rh > max_bus_t + 6:
                for ci, ch in enumerate(active):
                    if ch[4] <= r1 and ch[5] >= r0 and ci not in used_chain:
                        ch[1] = dx
                        used_chain.add(ci)
                continue
            best_ci = -1
            best_d = 1e9
            for ci, ch in enumerate(active):
                if ci in used_chain:
                    continue
                if ch[4] <= r1 + 1 and ch[5] >= r0 - 1:
                    d = abs(rmid - 0.5 * (ch[4] + ch[5]))
                    if d < best_d and d <= max(4.0, 0.75 * max(rh, ch[5] - ch[4] + 1)):
                        best_d = d
                        best_ci = ci
            if best_ci >= 0:
                ch = active[best_ci]
                ch[1] = dx
                ch[2].append(rmid)
                ch[3].append(rh)
                ch[4] = r0
                ch[5] = r1
                used_chain.add(best_ci)
            else:
                next_active.append([dx, dx, [rmid], [rh], r0, r1])

        for ci, ch in enumerate(active):
            (next_active if ci in used_chain else finished).append(ch)
        active = next_active

    finished.extend(active)
    return finished


def _append_trace_segment(
    segs: List[TraceSegment], next_id: int, orient: str, a: float, b: float, yc: float, med_h: float
) -> int:
    """Append an axis-aligned ``TraceSegment`` to the list and return the incremented segment ID.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `segs` (target list), `next_id` (int ID), `orient` (``"H"`` or ``"V"``),
        `a`, `b`, `yc`, `med_h` (span endpoints, centerline coordinate, and thickness in ``work_px``).
    Outputs: Next integer segment ID (`next_id + 1`); appends one ``TraceSegment`` to `segs` in-place.
    """
    hw = max(0.5, 0.5 * med_h)
    if orient == "H":
        segs.append(TraceSegment(next_id, "H", a, yc, b, yc, hw))
    else:
        segs.append(TraceSegment(next_id, "V", yc, a, yc, b, hw))
    return next_id + 1


def _extract_runs_from_axis_mask(
    axis_mask: np.ndarray,
    orient: str,
    min_run: int,
    max_bus_t: int,
    border_tracks: List[Tuple[str, float, float, float]],
    next_id: int,
    stroke_w: float = 2.0,
) -> Tuple[List[TraceSegment], int]:
    """Extract clean centerline wire segments from a morphologically opened H or V binary mask.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `axis_mask` (2D ``uint8`` opened mask in ``work_px``), `orient` (``"H"`` or ``"V"``),
        `min_run` and `max_bus_t` (length/thickness limits in ``work_px``), `border_tracks`
        (border tracks to exclude), `next_id` (starting segment ID), `stroke_w` (``work_px``).
    Outputs: ``(segs, next_id)`` where `segs` are ``TraceSegment`` centerlines in ``work_px``.
    """
    segs: List[TraceSegment] = []
    work = axis_mask if orient == "H" else axis_mask.T
    work_h = work.shape[0]
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    hairline_fast_cap = _spx("trace_hairline_max_len")

    for i in range(1, n_lbl):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < min_run:
            continue

        roi = labels[y : y + bh, x : x + bw] == i
        col_sums = roi.sum(axis=0, dtype=np.int32)
        non_empty = col_sums > 0
        empty_cols = int(bw - np.count_nonzero(non_empty))
        first = roi.argmax(axis=0)
        last = (bh - 1) - roi[::-1].argmax(axis=0)
        is_single = non_empty & ((last - first + 1) == col_sums)
        n_single = int(np.count_nonzero(is_single))
        multi_cols = bw - empty_cols - n_single

        # Fast path: clean single-track wire (including thick buses with multiple dots)
        if n_single > 0 and empty_cols == 0 and (multi_cols <= max(4, int(0.14 * bw))):
            single_hs = col_sums[is_single]
            med_h = float(np.median(single_hs))
            if med_h <= max_bus_t:
                single_mids = 0.5 * (first[is_single] + last[is_single])
                good_mids = single_mids[single_hs <= max(med_h * 1.65, med_h + 3.0)]
                yc = float(y) + (float(np.median(good_mids)) if good_mids.size else 0.5 * (bh - 1))
                a, b = float(x), float(x + bw - 1)
                if not _should_drop_axis_run(med_h, yc, bw, work_h, stroke_w, hairline_len_cap=hairline_fast_cap):
                    if not _is_on_border_track(orient, yc, a, b, border_tracks):
                        next_id = _append_trace_segment(segs, next_id, orient, a, b, yc, med_h)
            continue

        col_runs = _build_multi_track_col_runs(roi, first, last, non_empty, is_single)
        for ch in _chain_multi_track_runs(col_runs, max_bus_t):
            span = ch[1] - ch[0] + 1
            if span < min_run or not ch[3]:
                continue
            med_h = float(np.median(ch[3]))
            if med_h > max_bus_t:
                continue
            yc = float(y) + float(np.median(ch[2]))
            a, b = float(x + ch[0]), float(x + ch[1])
            if _should_drop_axis_run(med_h, yc, span, work_h, stroke_w, hairline_len_cap=80):
                continue
            if _is_on_border_track(orient, yc, a, b, border_tracks):
                continue
            next_id = _append_trace_segment(segs, next_id, orient, a, b, yc, med_h)

    return segs, next_id


# ---------------------------------------------------------------------------
# Crossing vs. Junction Geometry & Classification
# ---------------------------------------------------------------------------


def _measure_continuous_arm_halfwidths(
    solid_bin: np.ndarray, px: int, py: int, is_horiz: bool, d_sample: int, fallback_hw: float
) -> Tuple[float, float]:
    """Measure negative- and positive-side ink half-widths of a wire arm outside an intersection.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` ink mask in ``work_px``), `px`, `py` (peak center in ``work_px``),
        `is_horiz` (arm orientation), `d_sample` (sample offset in ``work_px``), `fallback_hw` (``work_px``).
    Outputs: ``(neg_hw, pos_hw)`` minimum half-widths in ``work_px`` across valid probes, or fallback pair.
    """
    h, w = solid_bin.shape
    max_scan = min(14, max(5, int(math.ceil(fallback_hw)) + 5))
    neg_vals: List[float] = []
    pos_vals: List[float] = []

    for sign in (-1, 1):
        for off in (d_sample, d_sample + 3):
            if is_horiz:
                xx = px + sign * off
                if xx < 0 or xx >= w or solid_bin[py, xx] == 0:
                    continue
                up = 0
                while up < max_scan and py - up - 1 >= 0 and solid_bin[py - up - 1, xx] > 0:
                    up += 1
                dn = 0
                while dn < max_scan and py + dn + 1 < h and solid_bin[py + dn + 1, xx] > 0:
                    dn += 1
                neg_vals.append(float(up))
                pos_vals.append(float(dn))
            else:
                yy = py + sign * off
                if yy < 0 or yy >= h or solid_bin[yy, px] == 0:
                    continue
                lt = 0
                while lt < max_scan and px - lt - 1 >= 0 and solid_bin[yy, px - lt - 1] > 0:
                    lt += 1
                rt = 0
                while rt < max_scan and px + rt + 1 < w and solid_bin[yy, px + rt + 1] > 0:
                    rt += 1
                neg_vals.append(float(lt))
                pos_vals.append(float(rt))

    if neg_vals and pos_vals:
        return min(neg_vals), min(pos_vals)
    return fallback_hw, fallback_hw


def _find_local_dt_peak(
    dt: np.ndarray, ix: int, iy: int, search_r: int = 5
) -> Tuple[int, int, float]:
    """Locate the local Euclidean distance-transform maximum within a square neighborhood.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `dt` (2D ``float32`` distance transform in ``work_px``), `ix`, `iy` (seed point in ``work_px``),
        `search_r` (half-window radius in ``work_px``).
    Outputs: ``(peak_x, peak_y, r_peak)`` coordinates and radius value in ``work_px``.
    """
    h, w = dt.shape
    x0, x1 = max(0, ix - search_r), min(w, ix + search_r + 1)
    y0, y1 = max(0, iy - search_r), min(h, iy + search_r + 1)
    patch = dt[y0:y1, x0:x1]
    if patch.size == 0:
        return ix, iy, 0.0
    flat_idx = int(np.argmax(patch))
    py_rel, px_rel = divmod(flat_idx, patch.shape[1])
    return x0 + px_rel, y0 + py_rel, float(patch[py_rel, px_rel])


def _best_nearby_conf(
    pts: Sequence[Tuple[float, float, float]], x: float, y: float, radius: float
) -> float:
    """Return the highest detection confidence among ``(px, py, conf)`` points within ``radius``.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `pts` (sequence of ``(px, py, conf)`` in ``work_px``), `x`, `y` (query point in ``work_px``),
        `radius` (Euclidean match radius in ``work_px``).
    Outputs: Maximum confidence float in ``[0.0, 1.0]`` (0.0 if no points fall within `radius`).
    """
    best = 0.0
    r2 = radius * radius
    for px, py, conf in pts:
        dx = px - x
        dy = py - y
        if dx * dx + dy * dy <= r2 and conf > best:
            best = conf
    return best


def _measure_armpit_fills(
    solid_bin: np.ndarray,
    px: int,
    py: int,
    h_top: float,
    h_bot: float,
    v_left: float,
    v_right: float,
) -> List[float]:
    """Measure ink fill fractions in the four 2x2 diagonal armpits just outside a 4-way cross.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` ink mask in ``work_px``), `px`, `py` (peak center in ``work_px``),
        `h_top`, `h_bot`, `v_left`, `v_right` (measured arm half-widths in ``work_px``).
    Outputs: 4-element list of foreground fill ratios in ``[0.0, 1.0]`` for TL, TR, BL, BR quadrants.
    """
    h, w = solid_bin.shape
    clr = 2
    ox_l = max(2, int(math.ceil(v_left)) + clr)
    ox_r = max(2, int(math.ceil(v_right)) + clr)
    oy_t = max(2, int(math.ceil(h_top)) + clr)
    oy_b = max(2, int(math.ceil(h_bot)) + clr)
    bs = 2
    quads = (
        solid_bin[
            max(0, py - oy_t - bs + 1) : max(0, py - oy_t + 1),
            max(0, px - ox_l - bs + 1) : max(0, px - ox_l + 1),
        ],
        solid_bin[
            max(0, py - oy_t - bs + 1) : max(0, py - oy_t + 1),
            min(w, px + ox_r) : min(w, px + ox_r + bs),
        ],
        solid_bin[
            min(h, py + oy_b) : min(h, py + oy_b + bs),
            max(0, px - ox_l - bs + 1) : max(0, px - ox_l + 1),
        ],
        solid_bin[
            min(h, py + oy_b) : min(h, py + oy_b + bs),
            min(w, px + ox_r) : min(w, px + ox_r + bs),
        ],
    )
    return [float(np.mean(q > 0)) if q.size > 0 else 0.0 for q in quads]


def _classify_4way_intersection(
    solid_bin: np.ndarray,
    px: int,
    py: int,
    r_peak: float,
    h_top: float,
    h_bot: float,
    v_left: float,
    v_right: float,
    stroke_w: float,
    yolo_juncs: Sequence[Tuple[float, float, float]],
    yolo_crossings: Sequence[Tuple[float, float, float]],
) -> Tuple[bool, str]:
    """Classify a verified 4-arm intersection as a solid-dot electrical junction or insulated crossing.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` in ``work_px``), `px`, `py`, `r_peak` (DT peak in ``work_px``),
        arm half-widths (`h_top`, `h_bot`, `v_left`, `v_right`), `stroke_w` (``work_px``), and
        `yolo_juncs`/`yolo_crossings` ``(x, y, conf)`` priors in ``work_px``.
    Outputs: ``(is_junction, source_tag)`` where `source_tag` is one of ``"dot_img"``, ``"dot_yolo"``,
        ``"yolo_crossing"``, or ``"bare_img"``.
    """
    h_eff = 0.5 * (h_top + h_bot) + 0.5
    v_eff = 0.5 * (v_left + v_right) + 0.5
    dt_excess = r_peak - math.hypot(h_eff, v_eff)

    armpit_fills = _measure_armpit_fills(solid_bin, px, py, h_top, h_bot, v_left, v_right)
    armpit_hits = sum(1 for f in armpit_fills if f >= 0.48)
    strong_armpits = sum(1 for f in armpit_fills if f >= 0.72)
    max_armpit = max(armpit_fills) if armpit_fills else 0.0
    armpit_sum = sum(armpit_fills)
    is_med_thick = stroke_w >= 2.0
    has_solid_armpit_support = (
        (not is_med_thick)
        or strong_armpits >= 2
        or armpit_sum >= 2.6
        or (max_armpit >= 0.99 and armpit_hits >= 3 and dt_excess >= max(2.2, 0.70 * stroke_w))
    )

    match_r = max(_spx("trace_match_r_floor"), stroke_w * _sp("trace_match_r_k"))
    j_conf = _best_nearby_conf(yolo_juncs, float(px), float(py), match_r)
    c_conf = _best_nearby_conf(yolo_crossings, float(px), float(py), match_r)

    strong_dt_thr = max(1.25, 0.42 * stroke_w)
    if dt_excess >= strong_dt_thr and armpit_hits >= 3 and has_solid_armpit_support:
        if (
            c_conf >= _sp("xing_c_conf_hi")
            and j_conf < _sp("xing_j_conf_lo")
            and armpit_hits < 4
            and dt_excess < max(2.2, 0.70 * stroke_w)
        ):
            return False, "yolo_crossing"
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    if (
        dt_excess >= max(2.2, 0.75 * stroke_w)
        and armpit_hits >= 2
        and has_solid_armpit_support
        and c_conf < _sp("xing_c_conf_thick")
    ):
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    mod_dt_thr = max(0.85, 0.28 * stroke_w)
    if dt_excess >= mod_dt_thr and armpit_hits >= 2 and has_solid_armpit_support:
        if j_conf >= 0.30 and not (c_conf > j_conf + 0.25):
            return True, "dot_yolo"

    if stroke_w < 1.8 and armpit_hits >= 3 and dt_excess >= 0.65 and c_conf < 0.65:
        return True, "dot_img"

    if (
        j_conf >= _sp("xing_j_conf_min")
        and j_conf > c_conf + _sp("xing_j_margin")
        and dt_excess >= max(0.85, 0.28 * stroke_w)
        and armpit_hits >= 2
        and has_solid_armpit_support
    ):
        return True, "dot_yolo"

    return False, "yolo_crossing" if c_conf >= 0.30 else "bare_img"


def _has_continuous_arm(
    solid_bin: np.ndarray,
    px: int,
    py: int,
    dx0: int,
    dx1: int,
    dy0: int,
    dy1: int,
    is_h_arm: bool,
    arm_dir: int,
    arm_hw: float,
) -> bool:
    """Verify that a continuous wire arm extends outward from ``(px, py)`` without a >=3px break.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` in ``work_px``), `px`, `py` (center in ``work_px``),
        relative probe box ``(dx0, dx1, dy0, dy1)`` in ``work_px``, `is_h_arm` (bool),
        `arm_dir` (-1 or +1), and `arm_hw` (arm half-width in ``work_px``).
    Outputs: ``True`` if probe coverage >= 55% and no contiguous gap >= 3 ``work_px`` breaks the arm.
    """
    h, w = solid_bin.shape[:2]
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
    solid_bin: np.ndarray,
    px: int,
    py: int,
    arm_s: int,
    arm_e: int,
    cpad: int,
    is_h: bool,
    dilate_1px: bool = False,
) -> bool:
    """Check whether opposing arms of a crossing share a collinear row/column track to reject offset double-Ts.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` in ``work_px``), `px`, `py` (peak center in ``work_px``),
        `arm_s`, `arm_e` (radial probe start/end in ``work_px``), `cpad` (transverse pad in ``work_px``),
        `is_h` (axis flag), `dilate_1px` (allow 1px track drift on thin strokes).
    Outputs: ``True`` if at least one shared track has >= 40% ink fill on both opposing sides.
    """
    h, w = solid_bin.shape[:2]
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


def _append_axis_intersection_candidates(
    wire_clean: np.ndarray,
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    k_len: int,
    max_bus_t: int,
    int_tol: float,
    stroke_w: float,
    cand_pts: List[Tuple[int, int, float, float, float, float, float, float]],
) -> None:
    """Extract H and V wire runs and append their pairwise ``work_px`` intersections as candidates.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `wire_clean`, `solid_bin`, `comp_body_mask` (2D ``uint8`` in ``work_px``), `k_len`,
        `max_bus_t`, `int_tol`, `stroke_w` (``work_px`` thresholds), and `cand_pts` accumulator list.
    Outputs: None; appends ``(ix, iy, h_hw, v_hw, hx0, hx1, vy0, vy1)`` tuples to `cand_pts` in-place.
    """
    h, w = wire_clean.shape[:2]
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

    for edge_y0, edge_y1 in ((0, min(h, 14)), (max(0, h - 14), h)):
        if edge_y1 > edge_y0 and np.any(h_open[edge_y0:edge_y1, :]):
            n_ec, _, st_e, ce_e = cv2.connectedComponentsWithStats(h_open[edge_y0:edge_y1, :], connectivity=8)
            for cid in range(1, n_ec):
                ew = int(st_e[cid, cv2.CC_STAT_WIDTH])
                eh = int(st_e[cid, cv2.CC_STAT_HEIGHT])
                if ew >= k_len and eh <= max_bus_t:
                    ex0 = float(st_e[cid, cv2.CC_STAT_LEFT])
                    eyc = float(edge_y0) + float(ce_e[cid][1])
                    if not any(
                        abs(hs.y1 - eyc) <= 4.0 and min(hs.x2, ex0 + ew) > max(hs.x1, ex0) for hs in h_runs
                    ):
                        h_runs.append(
                            TraceSegment(-1, "H", ex0, eyc, ex0 + ew - 1.0, eyc, max(0.5, 0.5 * eh))
                        )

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
            chk_r = max(2, int(math.ceil(max(hs.hw, vs.hw))) + 1)
            if not np.any(
                solid_bin[
                    max(0, iy - chk_r) : min(h, iy + chk_r + 1), max(0, ix - chk_r) : min(w, ix + chk_r + 1)
                ]
                > 0
            ):
                continue
            cand_pts.append((ix, iy, hs.hw, vs.hw, hx0, hx1, vy0, vy1))


def _collect_crossing_candidates(
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    blocked_px: np.ndarray,
    stroke_w: float,
    y_juncs: Sequence[Tuple[float, float, float]],
    y_cross: Sequence[Tuple[float, float, float]],
) -> List[Tuple[int, int, float, float, float, float, float, float]]:
    """Gather and deduplicate HxV geometric and YOLO crossing/junction candidates sorted by arm length.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin`, `comp_body_mask`, `blocked_px` (2D ``work_px`` masks), `stroke_w` (``work_px``),
        `y_juncs`, `y_cross` (``(x, y, conf)`` sequences in ``work_px``).
    Outputs: Sorted list of ``(ix, iy, h_hw, v_hw, hx0, hx1, vy0, vy1)`` candidates in ``work_px``.
    """
    h, w = solid_bin.shape[:2]
    wire_clean = np.where((solid_bin > 0) & (comp_body_mask == 0) & (~blocked_px), 255, 0).astype(np.uint8)
    k_arm = max(
        int(_spx("trace_min_run_floor")),
        min(int(_spx("trace_min_run_cap")), int(round(stroke_w * _sp("trace_min_run_k")))),
    )
    max_bus_t = max(int(_spx("trace_max_bus_floor")), int(round(stroke_w * _sp("trace_max_bus_k"))))
    int_tol = max(_spx("trace_int_tol_floor"), stroke_w * _sp("trace_int_tol_k"))
    fallback_hw = max(0.8, 0.5 * stroke_w)
    dedup_r2 = float(max(7, int(round(stroke_w * 3.0)))) ** 2

    cand_pts: List[Tuple[int, int, float, float, float, float, float, float]] = []
    _append_axis_intersection_candidates(
        wire_clean, solid_bin, comp_body_mask, k_arm, max_bus_t, int_tol, stroke_w, cand_pts
    )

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

    cand_pts.sort(key=lambda t: min(t[5] - t[4], t[7] - t[6]), reverse=True)
    return cand_pts


def _probe_intersection_arms(
    solid_bin: np.ndarray,
    px: int,
    py: int,
    ix: int,
    iy: int,
    r_peak: float,
    hs_hw: float,
    vs_hw: float,
    hx0: float,
    hx1: float,
    vy0: float,
    vy1: float,
    stroke_w: float,
    arm_span: int,
) -> Tuple[
    float, float, float, float,
    int, int, int, int, int, int,
    bool, bool, bool, bool, int, bool,
]:
    """Measure arm half-widths and test ink continuity along all four cardinal arms of a candidate intersection.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin` (2D ``uint8`` in ``work_px``), peak `(px, py)` and raw `(ix, iy)` in ``work_px``,
        `r_peak`, run half-widths/spans (`hs_hw`, `vs_hw`, `hx0`, `hx1`, `vy0`, `vy1`), `stroke_w`, `arm_span`.
    Outputs: 16-tuple of arm half-widths, probe bounds/pads, L/R/U/D booleans, `n_arms`, and
        `boundary_clipped_tee` flag.
    """
    h, w = solid_bin.shape[:2]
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

    fat_dot = r_peak >= max(3.5, stroke_w * 1.6)
    arm_l = (
        (hx0 <= (px - arm_s_h - 1 if fat_dot else ix - arm_s_h - 1))
        or _has_continuous_arm(solid_bin, px, py, -arm_e_h, -arm_s_h + 1, -pad_h, pad_h + 1, True, -1, h_hw)
    )
    arm_r = (
        (hx1 >= (px + arm_s_h + 1 if fat_dot else ix + arm_s_h + 1))
        or _has_continuous_arm(solid_bin, px, py, arm_s_h, arm_e_h + 1, -pad_h, pad_h + 1, True, 1, h_hw)
    )
    arm_u = (
        (vy0 <= (py - arm_s_v - 1 if fat_dot else iy - arm_s_v - 1))
        or _has_continuous_arm(solid_bin, px, py, -pad_v, pad_v + 1, -arm_e_v, -arm_s_v + 1, False, -1, v_hw)
    )
    arm_d = (
        (vy1 >= (py + arm_s_v + 1 if fat_dot else iy + arm_s_v + 1))
        or _has_continuous_arm(solid_bin, px, py, -pad_v, pad_v + 1, arm_s_v, arm_e_v + 1, False, 1, v_hw)
    )
    n_arms = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)
    boundary_clipped_tee = (n_arms == 3) and (
        ((not arm_u) and py <= max(arm_s_v, 10))
        or ((not arm_d) and py >= h - 1 - max(arm_s_v, 10))
        or ((not arm_l) and px <= max(arm_s_h, 10))
        or ((not arm_r) and px >= w - 1 - max(arm_s_h, 10))
    )
    return (
        h_top, h_bot, v_left, v_right,
        arm_s_h, arm_s_v, arm_e_h, arm_e_v, pad_h, pad_v,
        arm_l, arm_r, arm_u, arm_d, n_arms, boundary_clipped_tee,
    )


def _detect_hv_crossings_and_junctions(
    solid_bin: np.ndarray,
    dt: np.ndarray,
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
    """Detect and classify 3-arm tees and 4-arm crossings/junctions into lattice-resolution prior maps.

    Algorithm stage: Stage 5 (Wire Tracing — H/V Graph).
    Inputs: `solid_bin`, `dt`, `comp_body_mask`, `blocked_px` (2D ``work_px`` arrays), `stroke_w`
        (``work_px``), `stride` (px per lattice cell), `y_juncs`/`y_cross` (``(x, y, conf)`` in ``work_px``).
    Outputs: ``(p_junc, p_cross, crossing_zones, junction_priors, crossing_priors)`` with ``(lh, lw)``
        ``wire_lattice`` probability maps and ``work_px`` zone/prior coordinate lists.
    """
    h, w = solid_bin.shape[:2]
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride
    p_junc = np.zeros((lh, lw), dtype=np.float32)
    p_cross = np.zeros((lh, lw), dtype=np.float32)
    crossing_zones: List[Tuple[int, int, int, int]] = []
    junction_priors: List[Tuple[float, float, int, str]] = []
    crossing_priors: List[Tuple[float, float, str]] = []

    cand_pts = _collect_crossing_candidates(solid_bin, comp_body_mask, blocked_px, stroke_w, y_juncs, y_cross)
    search_r = max(4, int(round(stroke_w * 1.6)))
    arm_span = max(7, int(round(stroke_w * 2.5)))
    thin_wire = stroke_w <= 2.2
    visited_peaks: List[Tuple[int, int]] = []

    for ix, iy, hs_hw, vs_hw, hx0, hx1, vy0, vy1 in cand_pts:
        px, py, r_peak = _find_local_dt_peak(dt, ix, iy, search_r=search_r)
        if r_peak < 0.5 or comp_body_mask[py, px] > 0 or blocked_px[py, px]:
            continue
        if any((px - vx) * (px - vx) + (py - vy) * (py - vy) <= 16 for vx, vy in visited_peaks):
            continue

        (
            h_top, h_bot, v_left, v_right,
            arm_s_h, arm_s_v, arm_e_h, arm_e_v, pad_h, pad_v,
            arm_l, arm_r, arm_u, arm_d, n_arms, boundary_clipped_tee,
        ) = _probe_intersection_arms(
            solid_bin, px, py, ix, iy, r_peak, hs_hw, vs_hw, hx0, hx1, vy0, vy1, stroke_w, arm_span
        )

        if n_arms >= 4 or boundary_clipped_tee:
            visited_peaks.append((px, py))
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
                if src_tag != "yolo_crossing" and (
                    (arm_l and arm_r and not _arms_share_track(
                        solid_bin, px, py, arm_s_h, arm_e_h, pad_h + 2, True, dilate_1px=thin_wire
                    ))
                    or (arm_u and arm_d and not _arms_share_track(
                        solid_bin, px, py, arm_s_v, arm_e_v, pad_v + 2, False, dilate_1px=thin_wire
                    ))
                ):
                    continue
                rx_z = max(int(math.ceil(max(v_left, v_right))) + stride + 1, stride + 2, 4)
                ry_z = max(int(math.ceil(max(h_top, h_bot))) + stride + 1, stride + 2, 4)
                r0, c0 = px_to_lat(ix - rx_z, iy - ry_z, stride, lh, lw)
                r1, c1 = px_to_lat(ix + rx_z, iy + ry_z, stride, lh, lw)
                p_cross[r0 : r1 + 1, c0 : c1 + 1] = 1.0
                crossing_zones.append((ix, iy, rx_z, ry_z))
                crossing_priors.append((float(ix), float(iy), src_tag))
        elif n_arms == 3:
            visited_peaks.append((px, py))
            rt, ct = px_to_lat(px, py, stride, lh, lw)
            p_junc[rt, ct] = max(float(p_junc[rt, ct]), 0.7)
            junction_priors.append((float(px), float(py), 3, "tee"))

    p_cross[p_junc >= 0.95] = 0.0
    p_junc[(p_cross > 0.5) & (p_junc < 0.95)] = 0.0
    return p_junc, p_cross, crossing_zones, junction_priors, crossing_priors


__all__ = [
    "_best_nearby_conf",
    "_classify_4way_intersection",
    "_detect_hv_crossings_and_junctions",
    "_extract_runs_from_axis_mask",
    "_find_local_dt_peak",
    "_is_on_border_track",
    "_max_zero_run",
    "_measure_continuous_arm_halfwidths",
    "_normalize_xyc_list",
    "_vg_border_tracks",
]
