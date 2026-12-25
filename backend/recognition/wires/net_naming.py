"""Stage 5 polyline simplification, segment coalescing, net naming, and topology emission.

Converts ``wire_lattice`` paths into centerline-snapped ``work_px`` ``TraceSegment``s,
attaches net flags and unifies global power/ground rails, promotes border-exiting leads,
assigns deterministic SPICE net names, prunes unanchored wires, and emits junctions,
crossings, and pin-touch maps. Layer 2 of ``backend.recognition.wires``: depends strictly
on ``schema`` and ``body_masks``.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.geometry import point_to_segment_dist
from backend.recognition.core.types import Element

from .body_masks import _line_hits_mask
from .schema import (
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    _IntUnionFind,
    _SolveState,
    _TRANSISTOR_TYPES,
    _Terminal,
    _TraceEnv,
    lat_to_px,
)


# ---------------------------------------------------------------------------
# Rail / Ground Flag Name Classification
# ---------------------------------------------------------------------------


def _is_global_rail_flag_name(name: str, is_ground: bool) -> bool:
    """Classify whether a net flag names a global power/ground rail that legitimately unifies nets.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``name`` (``str`` net flag text), ``is_ground`` (``bool`` ground indicator).
    Outputs: ``True`` for ground flags, canonical rail names (``0``, ``GND``, ``VCC``, ``VDD``,
        ``VEE``, ``VSS``, ``B+``, etc.), or signed voltages (``[+-]<num>V``); ``False`` for
        unsigned DC bias annotations (e.g. ``6.3V``) and local signal labels.
    """
    if is_ground:
        return True
    s = name.strip().upper()
    if s in {"0", "GND", "AGND", "DGND", "EARTH", "COM", "VCC", "VDD", "VEE", "VSS", "V+", "V-", "B+"}:
        return True
    if re.fullmatch(r"[+-]\d+(?:\.\d+)?V", s):
        return True
    return False


# ---------------------------------------------------------------------------
# Orthogonal Polyline Simplification, Centerline Snapping & Coalescing
# ---------------------------------------------------------------------------


def _snap_run_centerline(
    solid_bin: Optional[np.ndarray],
    orient: str,
    coord_est: float,
    a: float,
    b: float,
    stride: int,
    h: int,
    w: int,
) -> float:
    """Snap an H run's y-coordinate or V run's x-coordinate to the median ink stroke centerline.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``solid_bin`` (``Optional[np.ndarray]`` ``(H, W)`` binary ink mask in ``work_px``),
        ``orient`` (``"H"`` or ``"V"``), ``coord_est`` (``float`` transverse estimate in
        ``work_px``), ``a``/``b`` (``float`` run span in ``work_px``), ``stride``, ``h``, ``w``
        (``int`` in ``work_px``).
    Outputs: Snapped ``float`` centerline coordinate within ``+-(stride + 1)`` px, or
        ``coord_est`` when fewer than 2 valid stroke slices are sampled.
    """
    if solid_bin is None or abs(b - a) < 2.0:
        return coord_est
    lo = max(0, int(round(min(a, b))))
    hi = min((w - 1) if orient == "H" else (h - 1), int(round(max(a, b))))
    if hi <= lo:
        return coord_est
    rad = stride + 1
    ci = int(round(coord_est))
    step = max(1, (hi - lo) // 24)
    mids: List[float] = []
    if orient == "H":
        y0, y1 = max(0, ci - rad), min(h, ci + rad + 1)
        if y1 <= y0:
            return coord_est
        for x in range(lo, hi + 1, step):
            ys = np.nonzero(solid_bin[y0:y1, x] > 0)[0]
            if ys.size > 0 and ys.size <= rad * 2:
                mids.append(float(y0) + 0.5 * float(ys[0] + ys[-1]))
    else:
        x0, x1 = max(0, ci - rad), min(w, ci + rad + 1)
        if x1 <= x0:
            return coord_est
        for y in range(lo, hi + 1, step):
            xs = np.nonzero(solid_bin[y, x0:x1] > 0)[0]
            if xs.size > 0 and xs.size <= rad * 2:
                mids.append(float(x0) + 0.5 * float(xs[0] + xs[-1]))
    if len(mids) >= 2:
        return float(np.median(mids))
    return coord_est


def _path_to_orthogonal_segments(
    rcl_path: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> List[Tuple[str, float, float, float, float]]:
    """Convert a lattice ``(r, c, layer)`` path into centerline-snapped orthogonal wire segments.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``rcl_path`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``cf``
        (``WireCostField``), ``comp_body_mask`` (``np.ndarray`` ``(H, W)`` body mask in
        ``work_px``), ``stroke_w`` (``float`` in ``work_px``).
    Outputs: ``List[Tuple[str, float, float, float, float]]`` of normalized
        ``("H"|"V", x1, y1, x2, y2)`` segments (length ``>= 1.0`` px) in ``work_px``.
    """
    if len(rcl_path) < 2:
        return []
    h, w = cf.origin_hw
    stride = cf.stride
    solid_bin = cf.solid_bin

    pts: List[Tuple[int, int]] = [(rcl_path[0][0], rcl_path[0][1])]
    for r, c, _ in rcl_path[1:]:
        if r != pts[-1][0] or c != pts[-1][1]:
            pts.append((r, c))
    if len(pts) < 2:
        return []

    runs: List[List[Any]] = []
    for k in range(len(pts) - 1):
        dr = pts[k + 1][0] - pts[k][0]
        dc = pts[k + 1][1] - pts[k][1]
        ax = "H" if dr == 0 else ("V" if dc == 0 else "D")
        if runs and runs[-1][0] == ax:
            runs[-1][2] = k + 1
        else:
            runs.append([ax, k, k + 1])

    merged_runs: List[List[Any]] = []
    i = 0
    while i < len(runs):
        if (
            merged_runs
            and i + 1 < len(runs)
            and runs[i][0] in ("H", "V")
            and merged_runs[-1][0] in ("H", "V")
            and runs[i + 1][0] == merged_runs[-1][0]
            and runs[i][0] != merged_runs[-1][0]
            and (runs[i][2] - runs[i][1]) <= 1
        ):
            p_prev0, p_prev1 = pts[merged_runs[-1][1]], pts[merged_runs[-1][2]]
            p_next0, p_next1 = pts[runs[i + 1][1]], pts[runs[i + 1][2]]
            if merged_runs[-1][0] == "H":
                same_dir = (p_prev1[1] - p_prev0[1]) * (p_next1[1] - p_next0[1]) > 0
            else:
                same_dir = (p_prev1[0] - p_prev0[0]) * (p_next1[0] - p_next0[0]) > 0
            if same_dir:
                merged_runs[-1][2] = runs[i + 1][2]
                i += 2
                continue
        merged_runs.append(list(runs[i]))
        i += 1

    raw_segs: List[List[Any]] = []
    for ax, i0, i1 in merged_runs:
        x0, y0 = lat_to_px(pts[i0][0], pts[i0][1], stride, h, w)
        x1, y1 = lat_to_px(pts[i1][0], pts[i1][1], stride, h, w)
        if ax == "H":
            ym = _snap_run_centerline(solid_bin, "H", 0.5 * (y0 + y1), x0, x1, stride, h, w)
            if abs(x1 - x0) >= 0.5:
                raw_segs.append(["H", x0, ym, x1, ym])
        elif ax == "V":
            xm = _snap_run_centerline(solid_bin, "V", 0.5 * (x0 + x1), y0, y1, stride, h, w)
            if abs(y1 - y0) >= 0.5:
                raw_segs.append(["V", xm, y0, xm, y1])
        else:
            if abs(x1 - x0) < 0.5 and abs(y1 - y0) < 0.5:
                continue
            if abs(x1 - x0) < 0.5:
                raw_segs.append(["V", x0, y0, x0, y1])
            elif abs(y1 - y0) < 0.5:
                raw_segs.append(["H", x0, y0, x1, y0])
            else:
                hit_hv = _line_hits_mask(comp_body_mask, x0, y0, x1, y0) or _line_hits_mask(
                    comp_body_mask, x1, y0, x1, y1
                )
                hit_vh = _line_hits_mask(comp_body_mask, x0, y0, x0, y1) or _line_hits_mask(
                    comp_body_mask, x0, y1, x1, y1
                )
                if hit_hv and not hit_vh:
                    raw_segs.append(["V", x0, y0, x0, y1])
                    raw_segs.append(["H", x0, y1, x1, y1])
                else:
                    raw_segs.append(["H", x0, y0, x1, y0])
                    raw_segs.append(["V", x1, y0, x1, y1])

    for k in range(len(raw_segs) - 1):
        sa, sb = raw_segs[k], raw_segs[k + 1]
        if sa[0] == "H" and sb[0] == "V":
            sa[3] = sb[1]
            sb[2] = sa[2]
        elif sa[0] == "V" and sb[0] == "H":
            sa[4] = sb[2]
            sb[1] = sa[1]

    out: List[Tuple[str, float, float, float, float]] = []
    for orient, x1, y1, x2, y2 in raw_segs:
        if orient == "H" and abs(x2 - x1) >= 1.0:
            out.append(("H", min(x1, x2), y1, max(x1, x2), y1))
        elif orient == "V" and abs(y2 - y1) >= 1.0:
            out.append(("V", x1, min(y1, y2), x1, max(y1, y2)))
    return out


def _coalesce_net_segments(
    net_raw_segs: Dict[int, List[Tuple[str, float, float, float, float]]],
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> Tuple[List[TraceSegment], Dict[int, int]]:
    """Merge collinear overlapping or near-touching segments per net root into maximal TraceSegments.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``net_raw_segs`` (``Dict[int, List[(orient, x1, y1, x2, y2)]]`` in ``work_px`` keyed
        by net root), ``comp_body_mask`` (``np.ndarray`` ``(H, W)`` in ``work_px``), ``stroke_w``
        (``float`` in ``work_px``).
    Outputs: Tuple ``(trace_segs, seg_to_root)`` of coalesced ``TraceSegment`` instances in
        ``work_px`` (never bridging across ``comp_body_mask``) and segment-ID-to-root lookup.
    """
    coord_tol = max(2.8, stroke_w * 1.3)
    gap_tol = max(3.5, stroke_w * 1.6)
    hw_default = max(0.5, 0.5 * stroke_w)
    trace_segs: List[TraceSegment] = []
    seg_to_root: Dict[int, int] = {}
    next_sid = 0

    for net_root in sorted(net_raw_segs.keys()):
        segs_r = net_raw_segs[net_root]
        for orient in ("H", "V"):
            items: List[Tuple[float, float, float]] = []
            for o, x1, y1, x2, y2 in segs_r:
                if o != orient:
                    continue
                if orient == "H":
                    items.append((y1, min(x1, x2), max(x1, x2)))
                else:
                    items.append((x1, min(y1, y2), max(y1, y2)))
            if not items:
                continue
            items.sort(key=lambda it: (it[0], it[1]))
            clusters: List[List[Tuple[float, float, float]]] = []
            for it in items:
                if clusters and abs(it[0] - clusters[-1][0][0]) <= coord_tol:
                    clusters[-1].append(it)
                else:
                    clusters.append([it])
            for cl in clusters:
                weights = [max(1.0, b - a) for _, a, b in cl]
                total_w = sum(weights)
                coord_c = sum(c * wt for (c, _, _), wt in zip(cl, weights)) / max(1e-6, total_w)
                intervals = sorted((a, b) for _, a, b in cl)
                merged: List[Tuple[float, float]] = [intervals[0]]
                for a, b in intervals[1:]:
                    pa, pb = merged[-1]
                    if a <= pb + gap_tol:
                        if a > pb + 1.0:
                            pts_g = (pb, coord_c, a, coord_c) if orient == "H" else (coord_c, pb, coord_c, a)
                            if _line_hits_mask(comp_body_mask, *pts_g):
                                merged.append((a, b))
                                continue
                        merged[-1] = (pa, max(pb, b))
                    else:
                        merged.append((a, b))
                for a, b in merged:
                    if b - a < 1.5:
                        continue
                    if orient == "H":
                        ts = TraceSegment(
                            next_sid, "H", round(a, 1), round(coord_c, 1), round(b, 1), round(coord_c, 1), hw_default
                        )
                    else:
                        ts = TraceSegment(
                            next_sid, "V", round(coord_c, 1), round(a, 1), round(coord_c, 1), round(b, 1), hw_default
                        )
                    trace_segs.append(ts)
                    seg_to_root[next_sid] = net_root
                    next_sid += 1

    return trace_segs, seg_to_root


def _extract_component_free_segments(
    solid_bin: np.ndarray,
    blocked_px: np.ndarray,
    stroke_w: float,
) -> List[TraceSegment]:
    """Extract horizontal and vertical wire segments via morphological opening for component-free calls.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``solid_bin`` (``np.ndarray`` ``(H, W)`` binary ink mask in ``work_px``),
        ``blocked_px`` (``np.ndarray`` ``(H, W)`` bool exclusion mask), ``stroke_w`` (``float`` px).
    Outputs: ``List[TraceSegment]`` in ``work_px`` with sequential ``N001..`` net names.
    """
    h, w = solid_bin.shape[:2]
    clean = np.where((solid_bin > 0) & (~blocked_px), 255, 0).astype(np.uint8)
    min_run = max(10, int(round(stroke_w * 4.5)))
    hw_default = max(0.5, 0.5 * stroke_w)
    segs: List[TraceSegment] = []
    sid = 0
    if w >= min_run:
        h_m = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((1, min_run), dtype=np.uint8))
        n_cc, _, st, ce = cv2.connectedComponentsWithStats(h_m, connectivity=8)
        for cid in range(1, n_cc):
            x, y, bw, bh = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
            if bw >= min_run:
                yc = float(ce[cid][1])
                segs.append(
                    TraceSegment(sid, "H", float(x), yc, float(x + bw - 1), yc, hw_default, net_name=f"N{sid + 1:03d}")
                )
                sid += 1
    if h >= min_run:
        v_m = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((min_run, 1), dtype=np.uint8))
        n_cc, _, st, ce = cv2.connectedComponentsWithStats(v_m, connectivity=8)
        for cid in range(1, n_cc):
            x, y, bw, bh = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
            if bh >= min_run:
                xc = float(ce[cid][0])
                segs.append(
                    TraceSegment(sid, "V", xc, float(y), xc, float(y + bh - 1), hw_default, net_name=f"N{sid + 1:03d}")
                )
                sid += 1
    return segs


# ---------------------------------------------------------------------------
# Net Flag Attachment, Global Rail Unification & Boundary Port Promotion
# ---------------------------------------------------------------------------


def _nearest_segment(
    trace_segs: Sequence[TraceSegment], px: float, py: float, max_d: float
) -> Optional[TraceSegment]:
    """Find the closest traced wire segment to a pixel coordinate within a distance threshold.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``trace_segs`` (``Sequence[TraceSegment]`` in ``work_px``), ``px``/``py`` (``float``
        query coordinates in ``work_px``), ``max_d`` (``float`` strict distance cutoff in ``work_px``).
    Outputs: Closest ``TraceSegment`` with point-to-segment distance ``< max_d``, or ``None``.
    """
    best_s: Optional[TraceSegment] = None
    best_d = max_d
    for s in trace_segs:
        d_s = point_to_segment_dist(px, py, s.x1, s.y1, s.x2, s.y2)
        if d_s < best_d:
            best_d = d_s
            best_s = s
    return best_s


def _attach_net_flags_and_unify_rails(
    terminals: Sequence[_Terminal],
    flags_list: Sequence[Dict[str, Any]],
    trace_segs: Sequence[TraceSegment],
    seg_to_root: Dict[int, int],
    uf: _IntUnionFind,
    gnd_node_id: int,
) -> Dict[int, int]:
    """Attach seeded and nearby net flags to net roots and unify global power/ground rail flags.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``terminals`` (``Sequence[_Terminal]``), ``flags_list`` (``Sequence[Dict[str, Any]]``
        in ``work_px``), ``trace_segs`` (``Sequence[TraceSegment]``), ``seg_to_root``
        (``Dict[int, int]``), ``uf`` (``_IntUnionFind``), ``gnd_node_id`` (``int`` sentinel root).
    Outputs: ``Dict[int, int]`` mapping flag indices to attached net roots (using a 42 px segment
        fallback); mutates ``uf`` in place to merge global rails sharing a canonical name.
    """
    flag_to_root: Dict[int, int] = {}
    global_name_to_node: Dict[str, int] = {"0": gnd_node_id}

    root_member_cnt: Dict[int, int] = defaultdict(int)
    for t in terminals:
        root_member_cnt[uf.find(t.tid)] += 1
    for t in terminals:
        if t.kind == "flag" and t.flag_idx >= 0 and root_member_cnt[uf.find(t.tid)] >= 2:
            flag_to_root[t.flag_idx] = uf.find(t.tid)

    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_global = _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
        if nf_idx not in flag_to_root:
            near_s = _nearest_segment(trace_segs, fx, fy, 42.0)
            if near_s is not None:
                flag_to_root[nf_idx] = uf.find(seg_to_root[near_s.id])
        if nf_idx in flag_to_root and is_global:
            gkey = "0" if fname == "0" else fname.upper()
            r_f = flag_to_root[nf_idx]
            if gkey in global_name_to_node:
                uf.union(global_name_to_node[gkey], r_f)
            else:
                global_name_to_node[gkey] = r_f

    return flag_to_root


def _promote_boundary_ports(
    trace_segs: Sequence[TraceSegment],
    seg_to_root: Dict[int, int],
    flags_list: Sequence[Dict[str, Any]],
    valid_gnds: Sequence[Element],
    comp_roots: Set[int],
    flag_to_root: Dict[int, int],
    env: _TraceEnv,
    state: _SolveState,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Promote component-anchored wires exiting non-seam borders into ``EXT_{L,R,T,B}n`` port flags.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``trace_segs``, ``seg_to_root``, ``flags_list``, ``valid_gnds``, ``comp_roots``
        (``Set[int]``), ``flag_to_root`` (``Dict[int, int]``), ``env`` (``_TraceEnv``), ``state``
        (``_SolveState``), ``seam_margins_px`` (``Optional[(ml, mt, mr, mb)]`` in ``work_px``).
    Outputs: ``List[Dict[str, Any]]`` of deduplicated promoted ``boundary_wire`` flag dicts in
        ``work_px``; mutates ``flag_to_root`` in place with each promoted flag's net root.
    """
    h, w = env.origin_hw
    terminals = state.terminals
    uf = state.uf
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    edge_tol = max(12.0, min(28.0, 0.025 * min(w, h)))
    existing_pts: List[Tuple[float, float]] = [(float(nf["cx"]), float(nf["cy"])) for nf in flags_list]
    existing_pts.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    pin_pts = [(t.x, t.y) for t in terminals if t.kind in ("pin", "ext_port")]
    side_counters: Dict[str, int] = defaultdict(int)
    used_names: Set[str] = {str(nf.get("name", "")).strip().upper() for nf in flags_list}

    cands: List[Tuple[str, float, float, int]] = []
    for s in trace_segs:
        r_s = uf.find(seg_to_root[s.id])
        if r_s not in comp_roots or math.hypot(s.x2 - s.x1, s.y2 - s.y1) < 14.0:
            continue
        if s.orient == "H":
            x_lo, x_hi = min(s.x1, s.x2), max(s.x1, s.x2)
            sy = 0.5 * (s.y1 + s.y2)
            if ml == 0 and x_lo <= edge_tol:
                cands.append(("L", x_lo, sy, r_s))
            if mr == 0 and x_hi >= (w - 1) - edge_tol:
                cands.append(("R", x_hi, sy, r_s))
        else:
            y_lo, y_hi = min(s.y1, s.y2), max(s.y1, s.y2)
            sx = 0.5 * (s.x1 + s.x2)
            if mt == 0 and y_lo <= edge_tol:
                cands.append(("T", sx, y_lo, r_s))
            if mb == 0 and y_hi >= (h - 1) - edge_tol:
                cands.append(("B", sx, y_hi, r_s))

    for t in terminals:
        if t.kind != "border" or not t.border_side:
            continue
        r_t = uf.find(t.tid)
        if r_t not in comp_roots:
            continue
        if (
            (t.border_side == "L" and ml == 0)
            or (t.border_side == "R" and mr == 0)
            or (t.border_side == "T" and mt == 0)
            or (t.border_side == "B" and mb == 0)
        ):
            cands.append((t.border_side, t.x, t.y, r_t))

    promoted: List[Dict[str, Any]] = []
    root_promoted_pts: Dict[int, List[Tuple[str, float, float]]] = defaultdict(list)
    cands.sort(key=lambda it: (it[0], round(it[2], 1), round(it[1], 1)))
    for eside, ex, ey, s_root in cands:
        if any(math.hypot(ex - fx, ey - fy) <= 36.0 for fx, fy in existing_pts):
            continue
        if any(math.hypot(ex - rx, ey - ry) <= 18.0 for rx, ry in pin_pts):
            continue
        if any(
            (pside == eside and math.hypot(ex - px_p, ey - py_p) <= 140.0)
            or math.hypot(ex - px_p, ey - py_p) <= 96.0
            for pside, px_p, py_p in root_promoted_pts.get(s_root, ())
        ):
            continue
        side_counters[eside] += 1
        pname = f"EXT_{eside}{side_counters[eside]}"
        while pname.upper() in used_names:
            side_counters[eside] += 1
            pname = f"EXT_{eside}{side_counters[eside]}"
        used_names.add(pname.upper())
        nf_dict: Dict[str, Any] = {
            "name": pname,
            "cx": round(float(ex), 1),
            "cy": round(float(ey), 1),
            "is_ground": False,
            "is_external_port": True,
            "edge_side": eside,
            "kind": "boundary_wire",
            "auto_boundary": True,
        }
        flag_to_root[len(flags_list) + len(promoted)] = s_root
        promoted.append(nf_dict)
        existing_pts.append((ex, ey))
        root_promoted_pts[s_root].append((eside, ex, ey))
    return promoted


def _border_edge_for_port(
    el: Element,
    pside: str,
    px_p: float,
    py_p: float,
    w: int,
    h: int,
    border_reach: float,
) -> Optional[Tuple[str, float, float]]:
    """Project a near-border component pin perpendicularly onto its facing image edge.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``el`` (``Element`` in ``work_px``), ``pside`` (``str`` uppercase pin side),
        ``px_p``/``py_p`` (``float`` pin coordinates in ``work_px``), ``w``/``h`` (``int`` image
        dimensions), ``border_reach`` (``float`` maximum reach in ``work_px``).
    Outputs: Tuple ``(edge_side, ex, ey)`` in ``work_px`` if the pin faces a border within
        ``border_reach``, otherwise ``None``.
    """
    if pside == "B" and (h - 1 - py_p) <= border_reach:
        return ("B", px_p, float(h - 1))
    if pside == "T" and py_p <= border_reach:
        return ("T", px_p, 0.0)
    if pside == "L" and px_p <= border_reach:
        return ("L", 0.0, py_p)
    if pside == "R" and (w - 1 - px_p) <= border_reach:
        return ("R", float(w - 1), py_p)
    if pside not in ("L", "R", "T", "B"):
        dx_o, dy_o = px_p - float(el.cx), py_p - float(el.cy)
        if abs(dy_o) >= abs(dx_o):
            if dy_o > 0 and (h - 1 - py_p) <= border_reach:
                return ("B", px_p, float(h - 1))
            if dy_o < 0 and py_p <= border_reach:
                return ("T", px_p, 0.0)
        else:
            if dx_o > 0 and (w - 1 - px_p) <= border_reach:
                return ("R", float(w - 1), py_p)
            if dx_o < 0 and px_p <= border_reach:
                return ("L", 0.0, py_p)
    return None


def _promote_border_exiting_leads(
    active_term_ids: Set[int],
    trace_segs: List[TraceSegment],
    seg_to_root: Dict[int, int],
    flags_list: Sequence[Dict[str, Any]],
    promoted_boundary_flags: List[Dict[str, Any]],
    valid_gnds: Sequence[Element],
    flag_to_root: Dict[int, int],
    comp_roots: Set[int],
    env: _TraceEnv,
    state: _SolveState,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Synthesize border segments and ``EXT_{L,R,T,B}n`` ports for unconnected near-border ink leads.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``active_term_ids``, ``trace_segs``, ``seg_to_root``, ``flags_list``,
        ``promoted_boundary_flags``, ``valid_gnds``, ``flag_to_root``, ``comp_roots``, ``env``
        (``_TraceEnv``), ``state`` (``_SolveState``), ``seam_margins_px`` (``Optional[(ml, mt, mr, mb)]``).
    Outputs: ``None``; mutates ``state.terminals``, ``state.uf``, ``active_term_ids``,
        ``comp_roots``, ``trace_segs``, ``seg_to_root``, ``flag_to_root``, and
        ``promoted_boundary_flags`` in place for unobstructed leads with ``ray_cov >= 0.55``.
    """
    comp_elements = env.comp_elements
    el_masks = env.el_masks
    terminals = state.terminals
    uf = state.uf
    solid_bin = env.raw_solid_bin
    comp_body_mask = env.comp_body_mask
    blocked_px = env.cf.blocked_px
    stroke_w = env.stroke_w
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    seam_side = {"L": ml > 0, "T": mt > 0, "R": mr > 0, "B": mb > 0}
    h, w = solid_bin.shape[:2]
    border_reach = max(28.0, min(52.0, 0.045 * float(min(w, h))))
    used_ext_names: Set[str] = {
        str(nf.get("name", "")).strip().upper()
        for nf in (list(flags_list) + list(promoted_boundary_flags))
    }
    ext_pts_existing: List[Tuple[float, float]] = [
        (float(nf["cx"]), float(nf["cy"])) for nf in (list(flags_list) + list(promoted_boundary_flags))
    ]
    ext_pts_existing.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_cnt: Dict[str, int] = defaultdict(int)
    for nf in promoted_boundary_flags:
        es_p = str(nf.get("edge_side") or "")
        if es_p in ("L", "R", "T", "B"):
            side_cnt[es_p] += 1

    solid_u8 = (solid_bin > 0).astype(np.uint8)
    active_by_comp: Dict[int, List[_Terminal]] = defaultdict(list)
    for t in terminals:
        if t.tid in active_term_ids and t.comp_idx >= 0:
            active_by_comp[t.comp_idx].append(t)

    next_sid = max((s.id for s in trace_segs), default=-1) + 1
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type in ("ext_port", "gnd") or not el.pins:
            continue
        cur_active = active_by_comp.get(c_idx, [])
        own_mask = el_masks[c_idx]
        for p in el.pins:
            if p.x is None or p.y is None:
                continue
            pname = p.name
            px_p, py_p = float(p.x), float(p.y)
            if any(
                (pname is not None and t.port_name == pname) or math.hypot(t.x - px_p, t.y - py_p) <= 14.0
                for t in cur_active
            ):
                continue
            pside = str(p.side or "").upper()
            cand_edge = _border_edge_for_port(el, pside, px_p, py_p, w, h, border_reach)
            if cand_edge is None:
                continue
            eside, ex_b, ey_b = cand_edge
            if any(math.hypot(ex_b - fx, ey_b - fy) <= 24.0 for fx, fy in ext_pts_existing):
                continue
            if eside in ("T", "B"):
                ix_c = max(0, min(w - 1, int(round(px_p))))
                ya_r = max(0, int(round(min(py_p, ey_b))))
                yb_r = min(h, int(round(max(py_p, ey_b))) + 1)
                xa_r, xb_r = max(0, ix_c - 3), min(w, ix_c + 4)
                xb0, xb1 = max(0, ix_c - 1), min(w, ix_c + 2)
                if yb_r - ya_r < 2:
                    continue
                sub_body = comp_body_mask[ya_r:yb_r, xb0:xb1] > 0
                if np.any(sub_body) and np.any(sub_body & (own_mask[ya_r:yb_r, xb0:xb1] == 0)):
                    continue
                if blocked_px is not None and float(np.mean(blocked_px[ya_r:yb_r, xa_r:xb_r])) > 0.35:
                    continue
                ray_cov = float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=1).mean())
            else:
                iy_c = max(0, min(h - 1, int(round(py_p))))
                xa_r = max(0, int(round(min(px_p, ex_b))))
                xb_r = min(w, int(round(max(px_p, ex_b))) + 1)
                ya_r, yb_r = max(0, iy_c - 3), min(h, iy_c + 4)
                yb0, yb1 = max(0, iy_c - 1), min(h, iy_c + 2)
                if xb_r - xa_r < 2:
                    continue
                sub_body = comp_body_mask[yb0:yb1, xa_r:xb_r] > 0
                if np.any(sub_body) and np.any(sub_body & (own_mask[yb0:yb1, xa_r:xb_r] == 0)):
                    continue
                if blocked_px is not None and float(np.mean(blocked_px[ya_r:yb_r, xa_r:xb_r])) > 0.35:
                    continue
                ray_cov = float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=0).mean())
            if ray_cov < 0.55:
                continue

            new_tid = len(terminals)
            t_new = _Terminal(
                tid=new_tid,
                kind="pin",
                x=px_p,
                y=py_p,
                seed_cells=[],
                comp_idx=c_idx,
                port_name=pname,
                side=eside,
                dist=0,
                from_keypoint=True,
            )
            terminals.append(t_new)
            uf.add(new_tid)
            active_term_ids.add(new_tid)
            active_by_comp[c_idx].append(t_new)
            comp_roots.add(uf.find(new_tid))

            orient_s = "V" if eside in ("T", "B") else "H"
            trace_segs.append(
                TraceSegment(
                    next_sid,
                    orient_s,
                    round(px_p, 1),
                    round(py_p, 1),
                    round(ex_b, 1),
                    round(ey_b, 1),
                    max(1.0, 0.5 * stroke_w),
                )
            )
            seg_to_root[next_sid] = new_tid
            next_sid += 1

            if seam_side.get(eside):
                continue
            side_cnt[eside] += 1
            ename = f"EXT_{eside}{side_cnt[eside]}"
            while ename.upper() in used_ext_names:
                side_cnt[eside] += 1
                ename = f"EXT_{eside}{side_cnt[eside]}"
            used_ext_names.add(ename.upper())
            flag_to_root[len(flags_list) + len(promoted_boundary_flags)] = new_tid
            promoted_boundary_flags.append(
                {
                    "name": ename,
                    "cx": round(float(ex_b), 1),
                    "cy": round(float(ey_b), 1),
                    "is_ground": False,
                    "is_external_port": True,
                    "edge_side": eside,
                    "kind": "boundary_wire",
                    "auto_boundary": True,
                }
            )
            ext_pts_existing.append((ex_b, ey_b))


# ---------------------------------------------------------------------------
# Deterministic Net Naming, Pruning, Junctions/Crossings & PinTouch Assembly
# ---------------------------------------------------------------------------


def _assign_deterministic_net_names(
    all_flags_list: Sequence[Dict[str, Any]],
    flag_to_root: Dict[int, int],
    trace_segs: Sequence[TraceSegment],
    seg_to_root: Dict[int, int],
    active_term_ids: Set[int],
    state: _SolveState,
    gnd_node_id: int,
) -> Dict[int, str]:
    """Assign deterministic net names (``"0"``, global rails, unique local flags, ``N001..``) to roots.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``all_flags_list`` (``Sequence[Dict[str, Any]]``), ``flag_to_root`` (``Dict[int, int]``),
        ``trace_segs`` (``Sequence[TraceSegment]`` in ``work_px``), ``seg_to_root`` (``Dict[int, int]``),
        ``active_term_ids`` (``Set[int]``), ``state`` (``_SolveState``), ``gnd_node_id`` (``int``).
    Outputs: ``Dict[int, str]`` mapping union-find net roots to assigned net names; mutates
        ``s.net_name`` on every ``TraceSegment`` in place.
    """
    terminals = state.terminals
    uf = state.uf
    root_to_name: Dict[int, str] = {uf.find(gnd_node_id): "0"}
    used_net_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_global_rail_flag_name(fname, bool(nf.get("is_ground"))):
            if fname not in used_net_names:
                root_to_name[r] = fname
                used_net_names.add(fname)

    non_global_counts: Dict[str, int] = defaultdict(int)
    for nf in all_flags_list:
        fn = str(nf["name"]).strip()
        if not _is_global_rail_flag_name(fn, bool(nf.get("is_ground"))):
            non_global_counts[fn.upper()] += 1
    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = str(nf["name"]).strip()
        if (
            r not in root_to_name
            and not _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
            and non_global_counts[fname.upper()] == 1
            and fname not in used_net_names
            and not re.fullmatch(r"\d+(?:\.\d+)?V", fname.upper())
        ):
            root_to_name[r] = fname
            used_net_names.add(fname)

    all_roots_pos: Dict[int, Tuple[float, float]] = {}
    for s in trace_segs:
        r = uf.find(seg_to_root[s.id])
        pt = (min(s.y1, s.y2), min(s.x1, s.x2))
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt
    for t in terminals:
        if t.tid not in active_term_ids:
            continue
        r = uf.find(t.tid)
        pt = (t.y, t.x)
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt

    auto_n = 1
    for r in sorted(all_roots_pos.keys(), key=lambda k: all_roots_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_net_names:
                auto_n += 1
            name = f"N{auto_n:03d}"
            root_to_name[r] = name
            used_net_names.add(name)

    for s in trace_segs:
        s.net_name = root_to_name[uf.find(seg_to_root[s.id])]

    return root_to_name


def _prune_unanchored_segments(
    trace_segs: List[TraceSegment],
    comp_roots: Set[int],
    root_to_name: Dict[int, str],
    uf: _IntUnionFind,
    h: int,
    w: int,
    seam_margins_px: Optional[Tuple[int, int, int, int]],
) -> List[TraceSegment]:
    """Prune unanchored wire segments while preserving multi-seam pass-through corridors on tiles.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``trace_segs`` (``List[TraceSegment]`` in ``work_px``), ``comp_roots`` (``Set[int]``),
        ``root_to_name`` (``Dict[int, str]``), ``uf`` (``_IntUnionFind``), ``h``/``w`` (``int`` in
        ``work_px``), ``seam_margins_px`` (``Optional[(ml, mt, mr, mb)]``).
    Outputs: Filtered ``List[TraceSegment]`` keeping component-anchored nets and nets touching
        at least two active tile seams.
    """
    keep_nets: Set[str] = {root_to_name[uf.find(r)] for r in comp_roots if uf.find(r) in root_to_name}
    if seam_margins_px is not None and any(m > 0 for m in seam_margins_px):
        ml, mt, mr, mb = seam_margins_px
        edge_tol = 36.0
        by_net_all: Dict[str, List[TraceSegment]] = defaultdict(list)
        for s in trace_segs:
            by_net_all[s.net_name].append(s)
        for net_nm, nsegs in by_net_all.items():
            if net_nm in keep_nets:
                continue
            sides: Set[str] = set()
            for s in nsegs:
                for x_p, y_p in ((s.x1, s.y1), (s.x2, s.y2)):
                    if ml > 0 and x_p <= edge_tol:
                        sides.add("L")
                    if mr > 0 and x_p >= w - edge_tol:
                        sides.add("R")
                    if mt > 0 and y_p <= edge_tol:
                        sides.add("T")
                    if mb > 0 and y_p >= h - edge_tol:
                        sides.add("B")
            if len(sides) >= 2:
                keep_nets.add(net_nm)
    return [s for s in trace_segs if s.net_name in keep_nets]


def _emit_junctions_and_crossings(
    trace_segs: Sequence[TraceSegment],
    cf: WireCostField,
    stroke_w: float,
) -> Tuple[List[TracedJunction], List[TracedCrossing]]:
    """Emit deduplicated electrical junctions and insulated crossings on surviving wire segments.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``trace_segs`` (``Sequence[TraceSegment]`` in ``work_px``), ``cf`` (``WireCostField``
        providing ``junction_priors`` and ``crossing_priors`` in ``work_px``), ``stroke_w``
        (``float`` in ``work_px``).
    Outputs: Tuple ``(traced_junctions, traced_crossings)`` containing deduplicated
        ``TracedJunction`` (prior-backed and geometric T/4-way) and ``TracedCrossing`` records.
    """
    tol = max(7.0, stroke_w * 2.8)
    h_segs = [s for s in trace_segs if s.orient == "H"]
    v_segs = [s for s in trace_segs if s.orient == "V"]

    traced_junctions: List[TracedJunction] = []

    def _add_junc(jx: float, jy: float, deg: int, net_nm: str, src: str) -> None:
        """Append a deduplicated ``TracedJunction`` when no existing junction lies within 8.0 px.

        Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
        Inputs: ``jx``/``jy`` (``float`` coords in ``work_px``), ``deg`` (``int`` arm degree),
            ``net_nm`` (``str`` net name), ``src`` (``str`` provenance label).
        Outputs: ``None``; appends a rounded ``TracedJunction`` to ``traced_junctions`` in place.
        """
        if any(math.hypot(jx - tj.x, jy - tj.y) <= 8.0 for tj in traced_junctions):
            return
        traced_junctions.append(
            TracedJunction(x=round(jx, 1), y=round(jy, 1), degree=deg, net_name=net_nm, source=src)
        )

    for jx, jy, deg, src in cf.junction_priors:
        near_h = [s for s in h_segs if point_to_segment_dist(jx, jy, s.x1, s.y1, s.x2, s.y2) <= tol]
        near_v = [s for s in v_segs if point_to_segment_dist(jx, jy, s.x1, s.y1, s.x2, s.y2) <= tol]
        shared_nets = {s.net_name for s in near_h} & {s.net_name for s in near_v}
        if shared_nets:
            _add_junc(jx, jy, deg, sorted(shared_nets)[0], src)

    px_tol = max(4.5, stroke_w * 2.0)
    by_net_h: Dict[str, List[TraceSegment]] = defaultdict(list)
    by_net_v: Dict[str, List[TraceSegment]] = defaultdict(list)
    for s in h_segs:
        by_net_h[s.net_name].append(s)
    for s in v_segs:
        by_net_v[s.net_name].append(s)

    for net_nm, hs_list in by_net_h.items():
        vs_list = by_net_v.get(net_nm)
        if not vs_list:
            continue
        for hs in hs_list:
            hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            hy = hs.y1
            for vs in vs_list:
                vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                vx = vs.x1
                if not (hx0 - px_tol <= vx <= hx1 + px_tol and vy0 - px_tol <= hy <= vy1 + px_tol):
                    continue
                arm_l = vx - hx0 >= px_tol
                arm_r = hx1 - vx >= px_tol
                arm_u = hy - vy0 >= px_tol
                arm_d = vy1 - hy >= px_tol
                deg = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)
                if deg >= 3:
                    _add_junc(vx, hy, deg, net_nm, "dot_img" if deg >= 4 else "tee")

    traced_crossings: List[TracedCrossing] = []
    for cx_p, cy_p, src in cf.crossing_priors:
        best_h = _nearest_segment(h_segs, cx_p, cy_p, tol)
        best_v = _nearest_segment(v_segs, cx_p, cy_p, tol)
        if best_h is None and best_v is None:
            continue
        if any(math.hypot(cx_p - tc.x, cy_p - tc.y) <= 8.0 for tc in traced_crossings):
            continue
        traced_crossings.append(
            TracedCrossing(
                x=round(cx_p, 1),
                y=round(cy_p, 1),
                h_net=best_h.net_name if best_h is not None else "",
                v_net=best_v.net_name if best_v is not None else "",
                source=src,
            )
        )

    return traced_junctions, traced_crossings


def _build_pin_touches_and_nets(
    active_term_ids: Set[int],
    root_to_name: Dict[int, str],
    env: _TraceEnv,
    state: _SolveState,
) -> Tuple[Dict[int, List[PinTouch]], Dict[str, Set[int]], Dict[str, Dict[str, str]]]:
    """Assemble per-component pin touches, net-to-component memberships, and element pin-net maps.

    Algorithm stage: Stage 5 (Wire Tracing — Net Naming).
    Inputs: ``active_term_ids`` (``Set[int]``), ``root_to_name`` (``Dict[int, str]``), ``env``
        (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: 3-tuple ``(comp_touches, net_to_comp_indices, element_pin_nets)`` in ``work_px``
        keyed by component index, net name, and ``element.id``, including rim-projected touches
        for interior transistor keypoints.
    """
    comp_elements = env.comp_elements
    terminals = state.terminals
    uf = state.uf
    cf = env.cf
    stroke_w = env.stroke_w
    h, w = cf.origin_hw
    comp_touches: Dict[int, List[PinTouch]] = {i: [] for i in range(len(comp_elements))}
    net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    element_pin_nets: Dict[str, Dict[str, str]] = {el.id: {} for el in comp_elements}
    dup_touch_r = max(7.0, stroke_w * 2.5)

    pin_terms = [
        t for t in terminals if t.tid in active_term_ids and t.kind in ("pin", "ext_port") and t.comp_idx >= 0
    ]
    pin_terms.sort(key=lambda t: (t.comp_idx, 0 if t.from_keypoint else 1, t.dist))

    tr_kp_ports_by_comp: Dict[int, Set[str]] = defaultdict(set)
    tr_kp_nets_by_comp: Dict[int, Set[str]] = defaultdict(set)
    for t in pin_terms:
        if t.from_keypoint and t.port_name and comp_elements[t.comp_idx].comp_type in _TRANSISTOR_TYPES:
            r_t = uf.find(t.tid)
            if r_t in root_to_name:
                tr_kp_ports_by_comp[t.comp_idx].add(str(t.port_name).upper())
                tr_kp_nets_by_comp[t.comp_idx].add(root_to_name[r_t])

    for t in pin_terms:
        r_t = uf.find(t.tid)
        if r_t not in root_to_name:
            continue
        tnet = root_to_name[r_t]
        tlist = comp_touches[t.comp_idx]
        el_t = comp_elements[t.comp_idx]
        if (
            not t.from_keypoint
            and el_t.comp_type in _TRANSISTOR_TYPES
            and len(tr_kp_ports_by_comp.get(t.comp_idx, ())) >= 3
            and tnet not in tr_kp_nets_by_comp.get(t.comp_idx, ())
        ):
            continue
        if not t.from_keypoint and any(
            pt.net_name == tnet and math.hypot(t.x - pt.x, t.y - pt.y) <= dup_touch_r for pt in tlist
        ):
            continue
        tlist.append(
            PinTouch(
                x=t.x,
                y=t.y,
                net_name=tnet,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
        )
        net_to_comp_indices[tnet].add(t.comp_idx)
        if t.port_name:
            element_pin_nets[el_t.id][t.port_name] = tnet

        if t.from_keypoint and el_t.comp_type in _TRANSISTOR_TYPES and t.seed_cells:
            ring_t = el_t.polarity.body_ring if el_t.polarity is not None else None
            if ring_t is not None and len(ring_t) >= 3 and float(ring_t[2]) > 4.0:
                rcx_t, rcy_t, r_rad_t = float(ring_t[0]), float(ring_t[1]), float(ring_t[2])
                if math.hypot(t.x - rcx_t, t.y - rcy_t) < 0.78 * r_rad_t:
                    sx_e, sy_e = lat_to_px(t.seed_cells[0][0], t.seed_cells[0][1], cf.stride, h, w)
                    dx_e, dy_e = sx_e - rcx_t, sy_e - rcy_t
                    dl_e = math.hypot(dx_e, dy_e)
                    if dl_e >= 0.78 * r_rad_t:
                        rx_proj = rcx_t + (dx_e / dl_e) * r_rad_t
                        ry_proj = rcy_t + (dy_e / dl_e) * r_rad_t
                        if not any(
                            pt.net_name == tnet
                            and math.hypot(pt.x - rcx_t, pt.y - rcy_t) >= 0.78 * r_rad_t
                            and math.hypot(rx_proj - pt.x, ry_proj - pt.y) <= dup_touch_r
                            for pt in tlist
                        ):
                            tlist.append(
                                PinTouch(
                                    x=rx_proj,
                                    y=ry_proj,
                                    net_name=tnet,
                                    port_name=None,
                                    side=t.side,
                                    dist=t.dist,
                                    from_keypoint=False,
                                )
                            )

    return comp_touches, dict(net_to_comp_indices), element_pin_nets


__all__ = [
    "_assign_deterministic_net_names",
    "_attach_net_flags_and_unify_rails",
    "_border_edge_for_port",
    "_build_pin_touches_and_nets",
    "_coalesce_net_segments",
    "_emit_junctions_and_crossings",
    "_extract_component_free_segments",
    "_is_global_rail_flag_name",
    "_nearest_segment",
    "_path_to_orthogonal_segments",
    "_promote_border_exiting_leads",
    "_promote_boundary_ports",
    "_prune_unanchored_segments",
    "_snap_run_centerline",
]
