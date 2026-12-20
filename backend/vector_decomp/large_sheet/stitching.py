"""Step C2: boundary-portal global net stitching of tile traces (O(N) spatial-hashed Union-Find)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..graph_tracer import GraphTraceResult, PinTouch, TraceSegment, TracedCrossing, TracedJunction
from ..schema import DetectedElement
from .common import (
    BoundaryPortal,
    StitchedGlobalTrace,
    TileTraceOutput,
    _UnionFind,
    _build_comp_body_grid,
    _is_large_sheet_global_rail,
    _point_in_any_comp_body,
)

_GLOBAL_GND_ID = 0
_CORE_EDGES = ("CL", "CR", "CT", "CB")
_SEG_BIN_W = 8

# (tile_id, PinTouch, component-center-in-tile-core)
_TileTouch = Tuple[str, PinTouch, bool]
_SegBins = Dict[int, List[Tuple[str, TraceSegment]]]


class _NetRegistry:
    """Maps (tile_id, local_net) to Union-Find ids; local net "0" is the shared global ground."""

    def __init__(self) -> None:
        self.uf = _UnionFind()
        self.uf.add(_GLOBAL_GND_ID)
        self._key_to_id: Dict[Tuple[str, str], int] = {}
        self.root_to_name: Dict[int, str] = {}

    def net_id(self, tile_id: str, local_net: str) -> int:
        if not local_net:
            return -1
        if local_net == "0":
            return _GLOBAL_GND_ID
        key = (tile_id, local_net)
        nid = self._key_to_id.get(key)
        if nid is None:
            nid = len(self._key_to_id) + 1
            self._key_to_id[key] = nid
            self.uf.add(nid)
        return nid

    def canon(self, tile_id: str, local_net: str) -> str:
        nid = self.net_id(tile_id, local_net)
        if nid < 0:
            return ""
        return self.root_to_name.get(self.uf.find(nid), "N999")


def _register_tile_nets(
    tile_outputs: Sequence[TileTraceOutput], reg: _NetRegistry, gnd_by_id: Dict[str, DetectedElement]
) -> Tuple[Dict[str, TileTraceOutput], Set[str], int]:
    """Register every tile-local net (segments, portals, touches); collect valid grounds."""
    tile_by_id: Dict[str, TileTraceOutput] = {}
    valid_gnd_ids: Set[str] = set()
    corridor_seg_count = 0
    for to in tile_outputs:
        tile_by_id[to.tile_id] = to
        if to.corridor_only:
            corridor_seg_count += len(to.trace.traced_segments)
        for s in to.trace.traced_segments:
            if s.net_name:
                reg.net_id(to.tile_id, s.net_name)
        for p in to.portals:
            if p.local_net:
                reg.net_id(to.tile_id, p.local_net)
        for tlist in to.trace.comp_touches.values():
            for t in tlist:
                if t.net_name:
                    reg.net_id(to.tile_id, t.net_name)
        for g in to.trace.valid_gnd_elements:
            if g.id in gnd_by_id:
                valid_gnd_ids.add(g.id)
    return tile_by_id, valid_gnd_ids, corridor_seg_count


def _collect_element_tile_touches(
    tile_outputs: Sequence[TileTraceOutput], el_by_id: Dict[str, DetectedElement]
) -> Dict[str, List[_TileTouch]]:
    el_tile_touches: Dict[str, List[_TileTouch]] = defaultdict(list)
    for to in tile_outputs:
        for local_idx, el_id in enumerate(to.element_id_by_local_idx):
            el = el_by_id.get(el_id)
            if el is None:
                continue
            in_core = (to.core_x0 <= el.cx <= to.core_x1) and (to.core_y0 <= el.cy <= to.core_y1)
            for t in to.trace.comp_touches.get(local_idx, ()):
                if t.net_name:
                    el_tile_touches[el_id].append((to.tile_id, t, in_core))
    return el_tile_touches


def _min_pin_separation(el: DetectedElement) -> float:
    bw, bh = el.bbox[2], el.bbox[3]
    min_pin_sep = max(16.0, 0.45 * max(bw, bh))
    if len(el.ports) >= 2:
        ppts = [(float(p["x"]), float(p["y"])) for p in el.ports if "x" in p and "y" in p]
        if len(ppts) >= 2:
            d_pairs = [
                math.hypot(ppts[i][0] - ppts[j][0], ppts[i][1] - ppts[j][1])
                for i in range(len(ppts))
                for j in range(i + 1, len(ppts))
            ]
            if d_pairs:
                min_pin_sep = max(10.0, min(d_pairs))
    return min_pin_sep


def _stitch_overlapping_pins(
    el_tile_touches: Dict[str, List[_TileTouch]],
    el_by_id: Dict[str, DetectedElement],
    tile_by_id: Dict[str, TileTraceOutput],
    reg: _NetRegistry,
    pin_touch_tol: float,
) -> int:
    """Rule 2: unify tile-local nets touching the same pin of a component unclipped in both tiles."""
    uf = reg.uf
    stitches = 0
    for el_id, recs in el_tile_touches.items():
        el = el_by_id[el_id]
        bx, by, bw, bh = el.bbox
        clean_recs: List[Tuple[str, PinTouch]] = []
        for tid, t, _ in recs:
            to = tile_by_id[tid]
            if bx >= to.x0 + 4 and by >= to.y0 + 4 and (bx + bw) <= to.x1 - 4 and (by + bh) <= to.y1 - 4:
                clean_recs.append((tid, t))
        if len(clean_recs) < 2:
            continue

        min_pin_sep = _min_pin_separation(el)
        max_match_r = min(pin_touch_tol, 0.44 * min_pin_sep)

        for i in range(len(clean_recs)):
            tid_a, ta = clean_recs[i]
            na = reg.net_id(tid_a, ta.net_name)
            for j in range(i + 1, len(clean_recs)):
                tid_b, tb = clean_recs[j]
                if tid_a == tid_b:
                    continue
                nb = reg.net_id(tid_b, tb.net_name)
                if uf.find(na) == uf.find(nb):
                    continue
                dist = math.hypot(ta.x - tb.x, ta.y - tb.y)
                same_named = bool(ta.port_name and tb.port_name and ta.port_name == tb.port_name)
                if (same_named and dist <= max(pin_touch_tol, 0.45 * min_pin_sep)) or (
                    (not ta.port_name or not tb.port_name or ta.port_name == tb.port_name)
                    and dist <= max_match_r
                ):
                    if uf.union(na, nb):
                        stitches += 1
    return stitches


def _stitch_portal_pairs(
    all_portals: Sequence[BoundaryPortal],
    reg: _NetRegistry,
    comp_body_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    portal_tol: float,
    overlap_perp_tol: float,
) -> int:
    """Rule 3a: orientation-matched portal-to-portal stitching via a spatial hash."""
    stitches = 0
    p_cell = max(12.0, portal_tol)
    portal_grid: Dict[Tuple[str, int, int], List[BoundaryPortal]] = defaultdict(list)
    for p in all_portals:
        gx, gy = int(p.x // p_cell), int(p.y // p_cell)
        portal_grid[(p.orient, gx, gy)].append(p)

    for p in all_portals:
        na = reg.net_id(p.tile_id, p.local_net)
        if na < 0:
            continue
        p_is_core = p.edge in _CORE_EDGES
        gx, gy = int(p.x // p_cell), int(p.y // p_cell)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for q in portal_grid.get((p.orient, gx + dx, gy + dy), ()):
                    if q.tile_id <= p.tile_id:
                        continue
                    q_is_core = q.edge in _CORE_EDGES
                    if p.orient == "H":
                        along_diff = abs(p.x - q.x)
                        perp_diff = abs(p.y - q.y)
                    else:
                        along_diff = abs(p.y - q.y)
                        perp_diff = abs(p.x - q.x)

                    if p_is_core or q_is_core:
                        # Keep-Core portals must align tightly on both axes (never jump real gaps)
                        max_along = 2.5
                        max_perp = min(overlap_perp_tol, max(3.0, 0.55 * (p.hw + q.hw) + 1.5))
                    else:
                        # Outer-edge portals must face each other (R<->L for H, B<->T for V)
                        facing = (
                            (p.orient == "H" and {p.edge, q.edge} == {"L", "R"})
                            or (p.orient == "V" and {p.edge, q.edge} == {"T", "B"})
                        )
                        if not facing:
                            continue
                        max_along = portal_tol
                        max_perp = min(overlap_perp_tol, max(3.5, 0.60 * (p.hw + q.hw) + 1.5))

                    if along_diff > max_along or perp_diff > max_perp:
                        continue
                    mx, my = 0.5 * (p.x + q.x), 0.5 * (p.y + q.y)
                    if _point_in_any_comp_body(mx, my, comp_body_grid):
                        continue
                    nb = reg.net_id(q.tile_id, q.local_net)
                    if nb >= 0 and reg.uf.union(na, nb):
                        stitches += 1
    return stitches


def _bin_segments_by_track(tile_outputs: Sequence[TileTraceOutput]) -> Tuple[_SegBins, _SegBins]:
    """Bucket globalized named segments by quantized perpendicular coordinate (8px bins)."""
    h_seg_bins: _SegBins = defaultdict(list)
    v_seg_bins: _SegBins = defaultdict(list)
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            if s.orient == "H":
                h_seg_bins[int(round(s.y1)) // _SEG_BIN_W].append((to.tile_id, s))
            else:
                v_seg_bins[int(round(s.x1)) // _SEG_BIN_W].append((to.tile_id, s))
    return h_seg_bins, v_seg_bins


def _stitch_portals_to_segments(
    all_portals: Sequence[BoundaryPortal],
    h_seg_bins: _SegBins,
    v_seg_bins: _SegBins,
    tile_by_id: Dict[str, TileTraceOutput],
    reg: _NetRegistry,
    comp_body_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    portal_tol: float,
    overlap_perp_tol: float,
) -> int:
    """Rule 3b: a portal landing on another tile's wire in the overlap band.

    Keep-Core portals, or portals landing >= 16px inside the target tile, need strict
    straddling (<= 2px) so intentional gaps between unrelated rails are never jumped;
    the looser `portal_tol` applies only to portals abutting the target's cut edge.
    """
    stitches = 0
    edge_abut_margin = 16.0
    for p in all_portals:
        na = reg.net_id(p.tile_id, p.local_net)
        if na < 0:
            continue
        if _point_in_any_comp_body(p.x, p.y, comp_body_grid):
            continue
        p_is_core = p.edge in _CORE_EDGES
        is_h = p.orient == "H"
        if is_h:
            p_along, p_perp, bins = p.x, p.y, h_seg_bins
        else:
            p_along, p_perp, bins = p.y, p.x, v_seg_bins
        base_bin = int(round(p_perp)) // _SEG_BIN_W
        for b in (base_bin - 1, base_bin, base_bin + 1):
            for seg_tid, s in bins.get(b, ()):
                if seg_tid == p.tile_id:
                    continue
                seg_to = tile_by_id.get(seg_tid)
                if is_h:
                    in_target_interior = (
                        seg_to is not None
                        and (seg_to.x0 + edge_abut_margin) <= p.x <= (seg_to.x1 - edge_abut_margin)
                    )
                else:
                    in_target_interior = (
                        seg_to is not None
                        and (seg_to.y0 + edge_abut_margin) <= p.y <= (seg_to.y1 - edge_abut_margin)
                    )
                if p_is_core or in_target_interior:
                    along_tol = 2.0
                    perp_tol = min(overlap_perp_tol, max(3.0, 0.55 * (p.hw + s.hw) + 1.5))
                else:
                    along_tol = portal_tol
                    perp_tol = min(overlap_perp_tol, max(3.5, 0.60 * (p.hw + s.hw) + 1.5))
                s_perp = s.y1 if is_h else s.x1
                if abs(p_perp - s_perp) > perp_tol:
                    continue
                if is_h:
                    s0, s1 = min(s.x1, s.x2), max(s.x1, s.x2)
                else:
                    s0, s1 = min(s.y1, s.y2), max(s.y1, s.y2)
                if s0 - along_tol <= p_along <= s1 + along_tol:
                    nb = reg.net_id(seg_tid, s.net_name)
                    if nb >= 0 and reg.uf.union(na, nb):
                        stitches += 1
    return stitches


def _stitch_collinear_segments(
    h_seg_bins: _SegBins,
    v_seg_bins: _SegBins,
    reg: _NetRegistry,
    comp_body_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    overlap_perp_tol: float,
) -> int:
    """Rule 3c: same-orientation segments from different tiles overlapping along a shared track."""
    stitches = 0
    for seg_bins, is_h in ((h_seg_bins, True), (v_seg_bins, False)):
        for b_key, items in seg_bins.items():
            # Compare within the same bin and the next bin to avoid boundary misses
            cand_right = items + seg_bins.get(b_key + 1, [])
            n_left = len(items)
            for i in range(n_left):
                tid_a, sa = items[i]
                na = reg.net_id(tid_a, sa.net_name)
                ca = sa.y1 if is_h else sa.x1
                a0, a1 = (min(sa.x1, sa.x2), max(sa.x1, sa.x2)) if is_h else (min(sa.y1, sa.y2), max(sa.y1, sa.y2))
                len_a = max(1.0, a1 - a0)
                for j in range(i + 1, len(cand_right)):
                    tid_b, sb = cand_right[j]
                    if tid_a == tid_b:
                        continue
                    cb = sb.y1 if is_h else sb.x1
                    perp_tol_c = min(overlap_perp_tol, max(3.0, 0.55 * (sa.hw + sb.hw) + 1.5))
                    if abs(ca - cb) > perp_tol_c:
                        continue
                    b0, b1 = (min(sb.x1, sb.x2), max(sb.x1, sb.x2)) if is_h else (min(sb.y1, sb.y2), max(sb.y1, sb.y2))
                    ov = min(a1, b1) - max(a0, b0)
                    min_ov = min(14.0, 0.45 * min(len_a, max(1.0, b1 - b0)))
                    if ov < min_ov:
                        continue
                    mid_ax = 0.5 * (max(a0, b0) + min(a1, b1))
                    mid_p = 0.5 * (ca + cb)
                    mx, my = (mid_ax, mid_p) if is_h else (mid_p, mid_ax)
                    if _point_in_any_comp_body(mx, my, comp_body_grid):
                        continue
                    nb = reg.net_id(tid_b, sb.net_name)
                    if nb >= 0 and reg.uf.union(na, nb):
                        stitches += 1
    return stitches


def _flag_name(nf: Dict[str, Any]) -> str:
    return "0" if nf.get("is_ground") else str(nf["name"]).strip()


def _nearest_segment_net(
    fx: float, fy: float, h_seg_bins: _SegBins, v_seg_bins: _SegBins, reg: _NetRegistry
) -> Optional[int]:
    """Net id of the nearest named segment within 46px (+-6 bins) of a flag anchor."""
    best_nid: Optional[int] = None
    best_d = 46.0
    by_b = int(round(fy)) // _SEG_BIN_W
    for b in range(by_b - 6, by_b + 7):
        for seg_tid, s in h_seg_bins.get(b, ()):
            sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
            px_c = min(max(fx, sx0), sx1)
            d = math.hypot(fx - px_c, fy - s.y1)
            if d < best_d:
                best_d = d
                best_nid = reg.net_id(seg_tid, s.net_name)
    bx_b = int(round(fx)) // _SEG_BIN_W
    for b in range(bx_b - 6, bx_b + 7):
        for seg_tid, s in v_seg_bins.get(b, ()):
            sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
            py_c = min(max(fy, sy0), sy1)
            d = math.hypot(fx - s.x1, fy - py_c)
            if d < best_d:
                best_d = d
                best_nid = reg.net_id(seg_tid, s.net_name)
    return best_nid


def _attach_net_flags(
    flags_list: Sequence[Dict[str, Any]], h_seg_bins: _SegBins, v_seg_bins: _SegBins, reg: _NetRegistry
) -> Dict[int, int]:
    """Rule 4: attach flags to their nearest wire and unify same-named global rails."""
    flag_to_raw_nid: Dict[int, int] = {}
    global_rail_to_nid: Dict[str, int] = {"0": _GLOBAL_GND_ID}
    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = _flag_name(nf)
        is_glob = _is_large_sheet_global_rail(fname, bool(nf.get("is_ground")))
        best_nid = _nearest_segment_net(fx, fy, h_seg_bins, v_seg_bins, reg)
        if best_nid is not None and best_nid >= 0:
            if is_glob:
                gkey = "0" if fname == "0" else fname.upper()
                if gkey in global_rail_to_nid:
                    reg.uf.union(global_rail_to_nid[gkey], best_nid)
                else:
                    global_rail_to_nid[gkey] = best_nid
            flag_to_raw_nid[nf_idx] = best_nid
    return flag_to_raw_nid


def _assign_canonical_names(
    tile_outputs: Sequence[TileTraceOutput],
    flags_list: Sequence[Dict[str, Any]],
    flag_to_raw_nid: Dict[int, int],
    reg: _NetRegistry,
) -> None:
    """Rule 5: ground -> "0", global rails keep their flag name, the rest N001.. in reading order."""
    uf = reg.uf
    root_to_name: Dict[int, str] = {uf.find(_GLOBAL_GND_ID): "0"}
    used_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(flags_list):
        if nf_idx not in flag_to_raw_nid:
            continue
        r = uf.find(flag_to_raw_nid[nf_idx])
        fname = _flag_name(nf)
        if r not in root_to_name and _is_large_sheet_global_rail(fname, bool(nf.get("is_ground"))):
            if fname not in used_names:
                root_to_name[r] = fname
                used_names.add(fname)

    # Order remaining roots deterministically by top-most, left-most coordinate
    root_min_pos: Dict[int, Tuple[float, float]] = {}
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            r = uf.find(reg.net_id(to.tile_id, s.net_name))
            pt = (min(s.y1, s.y2), min(s.x1, s.x2))
            if r not in root_min_pos or pt < root_min_pos[r]:
                root_min_pos[r] = pt
        for tlist in to.trace.comp_touches.values():
            for t in tlist:
                if not t.net_name:
                    continue
                r = uf.find(reg.net_id(to.tile_id, t.net_name))
                pt = (t.y, t.x)
                if r not in root_min_pos or pt < root_min_pos[r]:
                    root_min_pos[r] = pt

    auto_n = 1
    for r in sorted(root_min_pos.keys(), key=lambda k: root_min_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_names:
                auto_n += 1
            nm = f"N{auto_n:03d}"
            root_to_name[r] = nm
            used_names.add(nm)
    reg.root_to_name = root_to_name


def _merge_track_cluster(
    cl: List[Tuple[float, float, float, float]],
    cnet: str,
    is_h: bool,
    comp_body_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    merged_segments: List[TraceSegment],
    seg_id: int,
) -> int:
    """Merge overlapping/near-touching (c, a, b, hw) intervals of one track; returns next seg id."""
    cl.sort(key=lambda it: it[1])
    cur_c_vals = [cl[0][0]]
    cur_a, cur_b, cur_hw = cl[0][1], cl[0][2], cl[0][3]
    for c, a, b, hw in cl[1:]:
        gap = a - cur_b
        can_merge = gap <= 8.0
        if can_merge and gap > 1.0:
            mid_ax = 0.5 * (cur_b + a)
            mid_p = float(np.median(cur_c_vals))
            mx, my = (mid_ax, mid_p) if is_h else (mid_p, mid_ax)
            if _point_in_any_comp_body(mx, my, comp_body_grid):
                can_merge = False
        if can_merge:
            cur_b = max(cur_b, b)
            cur_c_vals.append(c)
            cur_hw = max(cur_hw, hw)
        else:
            mc = float(np.median(cur_c_vals))
            if is_h:
                merged_segments.append(TraceSegment(seg_id, "H", cur_a, mc, cur_b, mc, cur_hw, cnet))
            else:
                merged_segments.append(TraceSegment(seg_id, "V", mc, cur_a, mc, cur_b, cur_hw, cnet))
            seg_id += 1
            cur_c_vals = [c]
            cur_a, cur_b, cur_hw = a, b, hw
    mc = float(np.median(cur_c_vals))
    if is_h:
        merged_segments.append(TraceSegment(seg_id, "H", cur_a, mc, cur_b, mc, cur_hw, cnet))
    else:
        merged_segments.append(TraceSegment(seg_id, "V", mc, cur_a, mc, cur_b, cur_hw, cnet))
    return seg_id + 1


def _merge_collinear_global_segments(
    tile_outputs: Sequence[TileTraceOutput],
    reg: _NetRegistry,
    comp_body_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
) -> List[TraceSegment]:
    """Rule 6a: merge collinear same-net wires across seams (never bridging a component body)."""
    by_net_orient: Dict[Tuple[str, str], List[TraceSegment]] = defaultdict(list)
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            cnet = reg.canon(to.tile_id, s.net_name)
            if cnet:
                by_net_orient[(cnet, s.orient)].append(s)

    merged_segments: List[TraceSegment] = []
    seg_id = 0
    for (cnet, orient), segs in by_net_orient.items():
        is_h = orient == "H"
        items = []
        for s in segs:
            c = s.y1 if is_h else s.x1
            a, b = (min(s.x1, s.x2), max(s.x1, s.x2)) if is_h else (min(s.y1, s.y2), max(s.y1, s.y2))
            items.append((c, a, b, s.hw))
        items.sort(key=lambda it: (it[0], it[1]))

        # Cluster tracks within 4.5px perpendicular distance
        clusters: List[List[Tuple[float, float, float, float]]] = []
        for it in items:
            if not clusters or abs(it[0] - clusters[-1][0][0]) > 4.5:
                clusters.append([it])
            else:
                clusters[-1].append(it)

        for cl in clusters:
            seg_id = _merge_track_cluster(cl, cnet, is_h, comp_body_grid, merged_segments, seg_id)
    return merged_segments


def _dedup_traced_pts(obs: List[Tuple[int, Any]], r: float = 12.0) -> List[Any]:
    grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    out: List[Any] = []
    r2 = r * r
    for _, obj in obs:
        gx, gy = int(obj.x // r), int(obj.y // r)
        dup = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for ox, oy in grid.get((gx + dx, gy + dy), ()):
                    if (obj.x - ox) ** 2 + (obj.y - oy) ** 2 <= r2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            out.append(obj)
            grid[(gx, gy)].append((obj.x, obj.y))
    return out


def _dedup_junctions_and_crossings(
    tile_outputs: Sequence[TileTraceOutput], reg: _NetRegistry
) -> Tuple[List[TracedJunction], List[TracedCrossing]]:
    """Rule 6b: core-prioritized deduplication of junctions and crossings."""
    raw_j_obs: List[Tuple[int, TracedJunction]] = []
    raw_c_obs: List[Tuple[int, TracedCrossing]] = []
    for to in tile_outputs:
        for j in to.trace.traced_junctions:
            in_core = 1 if (to.core_x0 <= j.x <= to.core_x1 and to.core_y0 <= j.y <= to.core_y1) else 0
            raw_j_obs.append(
                (in_core, TracedJunction(j.x, j.y, j.degree, reg.canon(to.tile_id, j.net_name), j.source))
            )
        for c in to.trace.traced_crossings:
            in_core = 1 if (to.core_x0 <= c.x <= to.core_x1 and to.core_y0 <= c.y <= to.core_y1) else 0
            raw_c_obs.append(
                (
                    in_core,
                    TracedCrossing(c.x, c.y, reg.canon(to.tile_id, c.h_net), reg.canon(to.tile_id, c.v_net), c.source),
                )
            )

    raw_j_obs.sort(key=lambda item: item[0], reverse=True)
    raw_c_obs.sort(key=lambda item: item[0], reverse=True)
    return _dedup_traced_pts(raw_j_obs, r=12.0), _dedup_traced_pts(raw_c_obs, r=12.0)


def _merge_two_pin_orientation(
    tile_outputs: Sequence[TileTraceOutput],
    el_by_id: Dict[str, DetectedElement],
    el_idx_by_id: Dict[str, int],
) -> Dict[int, bool]:
    """two_pin_is_horiz per global component, preferring the component's Keep-Core tile."""
    global_two_pin_is_horiz: Dict[int, bool] = {}
    two_pin_core_votes: Dict[str, Tuple[int, bool]] = {}
    for to in tile_outputs:
        for local_idx, el_id in enumerate(to.element_id_by_local_idx):
            if local_idx not in to.trace.two_pin_is_horiz:
                continue
            el = el_by_id.get(el_id)
            if el is None:
                continue
            in_core = 1 if (to.core_x0 <= el.cx <= to.core_x1 and to.core_y0 <= el.cy <= to.core_y1) else 0
            prev = two_pin_core_votes.get(el_id)
            if prev is None or in_core > prev[0]:
                two_pin_core_votes[el_id] = (in_core, to.trace.two_pin_is_horiz[local_idx])
    for el_id, (_, is_h) in two_pin_core_votes.items():
        if el_id in el_idx_by_id:
            global_two_pin_is_horiz[el_idx_by_id[el_id]] = is_h
    return global_two_pin_is_horiz


def _merge_comp_touches(
    comp_elements: Sequence[DetectedElement],
    el_tile_touches: Dict[str, List[_TileTouch]],
    reg: _NetRegistry,
) -> Tuple[Dict[int, List[PinTouch]], Dict[str, Dict[str, str]], Dict[str, Set[int]]]:
    """Rule 6c: merge component pin touches (core tile first, then keypoint, then nearest)."""
    global_comp_touches: Dict[int, List[PinTouch]] = {}
    global_element_pin_nets: Dict[str, Dict[str, str]] = {}
    global_net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    for g_idx, el in enumerate(comp_elements):
        recs = el_tile_touches.get(el.id, [])
        recs_sorted = sorted(
            recs,
            key=lambda item: (
                0 if item[2] else 1,
                0 if item[1].from_keypoint else 1,
                item[1].dist,
            ),
        )
        tlist: List[PinTouch] = []
        pdict: Dict[str, str] = {}
        seen_pin_net: Set[Tuple[Optional[str], str]] = set()
        for tid, t, _ in recs_sorted:
            cnet = reg.canon(tid, t.net_name)
            if not cnet:
                continue
            # Skip redundant touches on the same (port_name, net) or same (x, y, net)
            if t.port_name and (t.port_name, cnet) in seen_pin_net:
                continue
            if any(
                existing.net_name == cnet and math.hypot(existing.x - t.x, existing.y - t.y) <= 10.0
                for existing in tlist
            ):
                continue
            pt_obj = PinTouch(
                x=t.x,
                y=t.y,
                net_name=cnet,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
            tlist.append(pt_obj)
            if t.port_name:
                seen_pin_net.add((t.port_name, cnet))
                pdict.setdefault(t.port_name, cnet)
            global_net_to_comp_indices[cnet].add(g_idx)

        global_comp_touches[g_idx] = tlist
        global_element_pin_nets[el.id] = pdict
    return global_comp_touches, global_element_pin_nets, global_net_to_comp_indices


def stitch_tile_traces(
    tile_outputs: Sequence[TileTraceOutput],
    global_elements: Sequence[DetectedElement],
    net_flags: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    portal_tol: float = 12.0,
    overlap_perp_tol: float = 6.0,
    pin_touch_tol: float = 16.0,
) -> StitchedGlobalTrace:
    """
    Merge tile-local `GraphTraceResult`s into one globally consistent `GraphTraceResult`
    using O(N) spatial-hashed Union-Find:
      1. Unifies all ground ("0") nets across tiles.
      2. Stitches tile-local nets sharing an interior overlapping component pin.
      3. Stitches orientation-matched boundary portals (portal-to-portal AND
         portal-to-segment across overlap bands) without ever shorting crossings.
      4. Stitches collinear overlapping same-orientation wire segments across seams.
      5. Unifies unambiguous global rail flags (+B, -16V, VCC, GND, 0, etc.).
      6. Deduplicates & merges collinear same-net global wires, junctions, crossings,
         and component pin touches (prioritizing each component's Keep-Core tile).
    """
    comp_elements = [el for el in global_elements if el.comp_type != "gnd"]
    gnd_elements = [el for el in global_elements if el.comp_type == "gnd"]
    el_by_id: Dict[str, DetectedElement] = {el.id: el for el in comp_elements}
    el_idx_by_id: Dict[str, int] = {el.id: idx for idx, el in enumerate(comp_elements)}
    gnd_by_id: Dict[str, DetectedElement] = {g.id: g for g in gnd_elements}
    comp_body_grid = _build_comp_body_grid(comp_elements, cell=128)

    reg = _NetRegistry()
    tile_by_id, valid_gnd_ids, corridor_seg_count = _register_tile_nets(tile_outputs, reg, gnd_by_id)

    el_tile_touches = _collect_element_tile_touches(tile_outputs, el_by_id)
    pin_overlap_stitches = _stitch_overlapping_pins(el_tile_touches, el_by_id, tile_by_id, reg, pin_touch_tol)

    all_portals: List[BoundaryPortal] = []
    for to in tile_outputs:
        all_portals.extend(to.portals)
    portal_stitches = _stitch_portal_pairs(all_portals, reg, comp_body_grid, portal_tol, overlap_perp_tol)
    h_seg_bins, v_seg_bins = _bin_segments_by_track(tile_outputs)
    portal_stitches += _stitch_portals_to_segments(
        all_portals, h_seg_bins, v_seg_bins, tile_by_id, reg, comp_body_grid, portal_tol, overlap_perp_tol
    )
    portal_stitches += _stitch_collinear_segments(h_seg_bins, v_seg_bins, reg, comp_body_grid, overlap_perp_tol)

    flags_list = list(net_flags or [])
    flag_to_raw_nid = _attach_net_flags(flags_list, h_seg_bins, v_seg_bins, reg)
    _assign_canonical_names(tile_outputs, flags_list, flag_to_raw_nid, reg)

    merged_segments = _merge_collinear_global_segments(tile_outputs, reg, comp_body_grid)
    global_junctions, global_crossings = _dedup_junctions_and_crossings(tile_outputs, reg)
    global_two_pin_is_horiz = _merge_two_pin_orientation(tile_outputs, el_by_id, el_idx_by_id)
    global_comp_touches, global_element_pin_nets, global_net_to_comp_indices = _merge_comp_touches(
        comp_elements, el_tile_touches, reg
    )

    uf, root_to_name = reg.uf, reg.root_to_name
    global_valid_gnds = [g for g in gnd_elements if g.id in valid_gnd_ids]
    global_flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(raw_nid)]
        for nf_idx, raw_nid in flag_to_raw_nid.items()
        if uf.find(raw_nid) in root_to_name
    }

    global_trace = GraphTraceResult(
        element_pin_nets=global_element_pin_nets,
        comp_touches=global_comp_touches,
        traced_segments=merged_segments,
        traced_junctions=global_junctions,
        traced_crossings=global_crossings,
        valid_gnd_elements=global_valid_gnds,
        comp_elements=comp_elements,
        flag_to_net=global_flag_to_net,
        crossing_zones=[],
        net_to_comp_indices=dict(global_net_to_comp_indices),
        two_pin_is_horiz=global_two_pin_is_horiz,
    )

    return StitchedGlobalTrace(
        trace=global_trace,
        stitched_net_count=len(root_to_name),
        portal_stitches=portal_stitches,
        pin_overlap_stitches=pin_overlap_stitches,
        corridor_segments=corridor_seg_count,
    )
