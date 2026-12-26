"""
Top-Level CAD Schematic Router Orchestrator.

Layer 3 (top) of ``backend.recognition.layout``: orchestrates ``placement``, ``grid_index``,
``astar``, ``planar``, ``cleanup``, and ``labels`` cleanly with zero behavioral change and
full symbol re-exports:
  - ``grid_index``: ``CorridorDistanceField``, ``_ObstacleMap``, and axis-unified 2-layer
    (H/V) ``_RouterOccupancy``.
  - ``astar``: 2-layer H/V obstacle-aware Steiner A* router and bounded PathFinder
    rip-up-and-reroute.
  - ``planar``: planar wire coalescing, axis-unified ``_GridWireIndex``,
    ``enforce_strictly_connected_wires``, and ``_emit_clean_same_net_junctions``.
  - ``cleanup``: conflict-free post-routing micro-elbow & Z-dogleg ``_ElbowStraightener``.
  - ``labels``: ``_LabelEmitter``, ground/flag/split-cluster/custom-pin label emission,
    shared external-port flag matching, and topology-safe net-merging label cleanup.
  - ``router``: global-rail spatial clustering, anchor obstacle nudging, net route-spec
    assembly, zero-short verification, wire-only fallback, ``route_placed_components``,
    and ``project_trace_to_schematic_grid``.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.common.geometry import UnionFind
from backend.models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from backend.netlist import extract_point_to_net
from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.recognition.ic.geometry import IcObstacle, _pt_in_ic_interior
from backend.recognition.wires.net_naming import _is_global_rail_flag_name
from backend.recognition.wires.schema import GraphTraceResult
from backend.vintage_library import GRID_SIZE

from .astar import (
    AStarRouteResult,
    NetRouteSpec,
    _astar_connect_to_terminal,
    _compute_net_bbox_g,
    _pin_exit_penalty,
    _route_single_net_steiner,
    _step_dir_label,
    route_schematic_nets_astar,
)
from .cleanup import (
    _ElbowStraightener,
    _axis_of,
    _index_pin_outward_axes,
    _pt_on_same_net_adj,
)
from .grid_index import (
    CorridorDistanceField,
    GridPt,
    _AXIS_H,
    _AXIS_V,
    _CorridorField,
    _DIR_TO_VEC,
    _OPPOSITE_DIR,
    _ObstacleMap,
    _RouterOccupancy,
    _to_grid,
    _to_sch,
)
from .labels import (
    _LabelEmitter,
    _choose_emit_net_names,
    _collect_ext_port_pin_locs,
    _drop_net_merging_labels,
    _emit_ground_labels,
    _emit_net_flag_labels,
    _fast_indexed_point_to_net,
    _label_floating_custom_pins,
    _label_split_net_clusters,
    _match_flag_to_ext_port,
    _snap_flag_label_point,
)
from .placement import (
    GridPlacementResult,
    SchPt,
    _ProjectedPinIndex,
    _index_projected_pins,
    place_components_on_grid,
)
from .planar import (
    _GridWireIndex,
    _emit_clean_same_net_junctions,
    _merge_1d_intervals,
    _planarize_net_segments,
    _reconstruct_maximal_wires,
    enforce_strictly_connected_wires,
)


# ---------------------------------------------------------------------------
# Spec-Preparation Helpers (Obstacle-Free Anchor Nudging & Global Rail Clustering)
# ---------------------------------------------------------------------------


def _nudge_anchor_off_obstacles(
    pt: SchPt,
    net_name: str,
    pin_coord_to_tnet: Dict[SchPt, str],
    ic_world_boxes: Sequence[IcObstacle],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
    *,
    step: int = GRID_SIZE,
) -> Optional[SchPt]:
    """Shift a non-pin anchor (GND, flag, or seam) off IC interiors and foreign pins onto a nearby clear point.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `pt` (`SchPt`), `net_name` (str), `pin_coord_to_tnet`, `ic_world_boxes`, `corridor_segs`, and `step` (int, default `GRID_SIZE=16`), all in `schematic_grid` (16u).
    Outputs: Obstacle-free `SchPt` in `schematic_grid` (16u), or `None` if no clear candidate exists within `2 * step`.
    """
    def _is_clear(cand: SchPt) -> bool:
        """Check whether a candidate schematic grid point lies outside IC interiors and off foreign-net pins.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
        Inputs: `cand` (`SchPt` in `schematic_grid` 16u).
        Outputs: `bool` (`True` if `cand` is clear for `net_name`, else `False`).
        """
        if _pt_in_ic_interior(cand[0], cand[1], ic_world_boxes):
            return False
        own = pin_coord_to_tnet.get(cand)
        return own is None or own == net_name

    if _is_clear(pt):
        return pt

    best_ep: Optional[SchPt] = None
    best_d = 64.0
    for x1, y1, x2, y2 in corridor_segs:
        for ep in ((x1, y1), (x2, y2)):
            if _is_clear(ep):
                d = math.hypot(ep[0] - pt[0], ep[1] - pt[1])
                if d < best_d:
                    best_d = d
                    best_ep = ep
    if best_ep is not None:
        return best_ep

    for rad in (step, 2 * step):
        for dx, dy in (
            (rad, 0), (-rad, 0), (0, rad), (0, -rad),
            (rad, rad), (-rad, rad), (rad, -rad), (-rad, -rad),
        ):
            cand = (pt[0] + dx, pt[1] + dy)
            if _is_clear(cand):
                return cand
    return None


def _pt_to_orth_seg_dist(px: int, py: int, seg: Tuple[int, int, int, int]) -> float:
    """Compute the Euclidean distance from a point to an orthogonal segment's axis-aligned span.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `px`, `py` (int coordinates) and `seg` (`(x1, y1, x2, y2)` tuple) in `schematic_grid` (16u).
    Outputs: Float Euclidean distance in `schematic_grid` units (`0.0` when `(px, py)` lies on `seg`).
    """
    x1, y1, x2, y2 = seg
    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
    dx = (lo_x - px) if px < lo_x else ((px - hi_x) if px > hi_x else 0)
    dy = (lo_y - py) if py < lo_y else ((py - hi_y) if py > hi_y else 0)
    return math.hypot(dx, dy)


def _corridor_segs_connect(
    seg_a: Tuple[int, int, int, int],
    seg_b: Tuple[int, int, int, int],
) -> bool:
    """Return True if two orthogonal corridor segments touch or bridge a crossing gap along the same track.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `seg_a`, `seg_b` (`(x1, y1, x2, y2)` tuples in `schematic_grid` 16u).
    Outputs: `bool` — merges collinear parallel segments within `16u` laterally / `32u` longitudinally
        and orthogonal segments within `32u`, without merging separate parallel stems `>= 32u` apart.
    """
    ax0, ay0, ax1, ay1 = seg_a
    bx0, by0, bx1, by1 = seg_b
    alo_x, ahi_x = (ax0, ax1) if ax0 <= ax1 else (ax1, ax0)
    alo_y, ahi_y = (ay0, ay1) if ay0 <= ay1 else (ay1, ay0)
    blo_x, bhi_x = (bx0, bx1) if bx0 <= bx1 else (bx1, bx0)
    blo_y, bhi_y = (by0, by1) if by0 <= by1 else (by1, by0)
    a_horiz = alo_y == ahi_y and alo_x < ahi_x
    b_horiz = blo_y == bhi_y and blo_x < bhi_x
    a_vert = alo_x == ahi_x and alo_y < ahi_y
    b_vert = blo_x == bhi_x and blo_y < bhi_y
    if a_horiz and b_horiz:
        return abs(alo_y - blo_y) <= 16 and ahi_x + 32 >= blo_x and bhi_x + 32 >= alo_x
    if a_vert and b_vert:
        return abs(alo_x - blo_x) <= 16 and ahi_y + 32 >= blo_y and bhi_y + 32 >= alo_y
    return ahi_x + 32 >= blo_x and bhi_x + 32 >= alo_x and ahi_y + 32 >= blo_y and bhi_y + 32 >= alo_y


def _build_global_rail_clusters_uf(
    all_pts: Sequence[SchPt],
    anchor_set: Set[SchPt],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
) -> UnionFind[int]:
    """Build a Union-Find grouping connected corridor runs and their local pins/anchors of a global rail.

    Preserves independent local ground/power drops (e.g. separate GND symbols on opposite windings of
    a transformer or adjacent shunt components) instead of merging distinct anchored branches by proximity.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `all_pts` (`Sequence[SchPt]`), `anchor_set` (`Set[SchPt]`), and `corridor_segs` (`Sequence[Tuple[int, int, int, int]]`) in `schematic_grid` (16u).
    Outputs: `UnionFind[int]` over segment indices `0..len(corridor_segs)-1` and point indices `len(corridor_segs)..`.
    """
    n_s, n_p = len(corridor_segs), len(all_pts)
    uf: UnionFind[int] = UnionFind(prefer_min=True)
    for k in range(n_s + n_p):
        uf.add(k)

    # 1. Connect corridor segments that share a corner/tee or bridge a collinear crossing break
    for i in range(n_s):
        seg_i = corridor_segs[i]
        for j in range(i + 1, n_s):
            if _corridor_segs_connect(seg_i, corridor_segs[j]):
                uf.union(i, j)

    # Pre-index anchor indices for nearest-anchor checks
    anchor_indices = [i for i, pt in enumerate(all_pts) if pt in anchor_set]

    # 2. Attach each pin / anchor to touching corridor segments (<= 16u) or its single closest
    #    corridor segment (<= 32u for anchors so GND/flag symbols never grab a distant neighbor
    #    stem; <= 80u for component pins, preferring a strictly closer direct anchor for short stubs).
    for p_i, (px, py) in enumerate(all_pts):
        p_node = n_s + p_i
        is_anchor = all_pts[p_i] in anchor_set
        max_seg_d = 32.0001 if is_anchor else 80.0001
        best_s, best_d = -1, max_seg_d
        touched_direct = False
        for s_i, seg in enumerate(corridor_segs):
            d = _pt_to_orth_seg_dist(px, py, seg)
            if d <= 16.0:
                uf.union(p_node, s_i)
                touched_direct = True
            if d < best_d:
                best_d, best_s = d, s_i
        if not touched_direct and best_s >= 0:
            if (not is_anchor) and anchor_indices:
                best_a_idx = -1
                best_a_d = best_d
                for a_i in anchor_indices:
                    ax, ay = all_pts[a_i]
                    da = math.hypot(px - ax, py - ay)
                    if da < best_a_d:
                        best_a_d, best_a_idx = da, a_i
                if best_a_idx >= 0:
                    uf.union(p_node, n_s + best_a_idx)
                    continue
            uf.union(p_node, best_s)

    # 3a. Connect still-unanchored pins (e.g. short stub directly to a GND symbol with no traced
    #     segment) to their single nearest anchor within <= 96u Manhattan distance. Never merge
    #     anchor-to-anchor or two already-anchored clusters.
    anchored_roots: Set[int] = {uf.find(n_s + a_i) for a_i in anchor_indices}
    for i in range(n_p):
        if all_pts[i] in anchor_set or uf.find(n_s + i) in anchored_roots:
            continue
        px1, py1 = all_pts[i]
        best_a_idx = -1
        best_md = 97
        for a_i in anchor_indices:
            ax, ay = all_pts[a_i]
            md = abs(px1 - ax) + abs(py1 - ay)
            if md < best_md:
                best_md, best_a_idx = md, a_i
        if best_a_idx >= 0:
            uf.union(n_s + i, n_s + best_a_idx)
            anchored_roots.add(uf.find(n_s + i))

    # 3b. Only connect two still-unanchored pins directly within <= 64u Manhattan distance.
    anchored_roots = {uf.find(n_s + a_i) for a_i in anchor_indices}
    for i in range(n_p):
        if all_pts[i] in anchor_set or uf.find(n_s + i) in anchored_roots:
            continue
        px1, py1 = all_pts[i]
        for j in range(i + 1, n_p):
            if all_pts[j] in anchor_set or uf.find(n_s + j) in anchored_roots:
                continue
            px2, py2 = all_pts[j]
            if abs(px1 - px2) + abs(py1 - py2) <= 64:
                uf.union(n_s + i, n_s + j)
    return uf


def _merge_lone_comp_pin_clusters(
    cl_pts: Dict[int, List[SchPt]],
    cl_segs: Dict[int, List[Tuple[int, int, int, int]]],
    comp_pin_set: Set[SchPt],
    anchor_set: Set[SchPt],
) -> None:
    """Fold lone anchorless 1-pin global-rail clusters into the nearest cluster within `160u` Manhattan distance.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `cl_pts` (`Dict[int, List[SchPt]]`), `cl_segs` (`Dict[int, List[Tuple[int, int, int, int]]]`), `comp_pin_set` (`Set[SchPt]`), and `anchor_set` (`Set[SchPt]`) in `schematic_grid` (16u).
    Outputs: `None`; mutates `cl_pts` and `cl_segs` in place.
    """
    roots = [r for r in cl_pts if cl_pts[r]]
    if len(roots) < 2:
        return
    for r in list(roots):
        pts_r = cl_pts.get(r, [])
        if len(pts_r) == 1 and pts_r[0] in comp_pin_set and pts_r[0] not in anchor_set:
            px, py = pts_r[0]
            best_other = None
            best_md = 160
            for o in roots:
                if o == r or not cl_pts.get(o):
                    continue
                md = min(abs(px - qx) + abs(py - qy) for qx, qy in cl_pts[o])
                if md <= best_md:
                    best_md, best_other = md, o
            if best_other is not None:
                cl_pts[best_other].extend(pts_r)
                cl_segs[best_other].extend(cl_segs.get(r, []))
                cl_pts[r] = []


def _split_global_rail_into_spatial_clusters(
    net_name: str,
    comp_pins: Sequence[SchPt],
    anchors: Sequence[SchPt],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
    pin_sides: Dict[SchPt, str],
    ic_pin_pts: Set[SchPt],
) -> List[NetRouteSpec]:
    """Partition a global rail (`"0"` or multi-flag power rail) into local spatially connected `NetRouteSpec` clusters.

    Prevents isolated local ground/power symbols from spawning cross-sheet spider-web wires while
    keeping every physically connected local rail bus routed cleanly.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `net_name` (str), `comp_pins`, `anchors`, `corridor_segs`, `pin_sides`, and `ic_pin_pts` in `schematic_grid` (16u).
    Outputs: `List[NetRouteSpec]` with `is_global_rail=True`, one per routable local cluster.
    """
    all_pts = list(dict.fromkeys(list(comp_pins) + list(anchors)))
    if not all_pts:
        return []
    anchor_set = set(anchors)
    comp_pin_set = set(comp_pins)
    n_s = len(corridor_segs)
    uf = _build_global_rail_clusters_uf(all_pts, anchor_set, corridor_segs)

    cl_pts: Dict[int, List[SchPt]] = defaultdict(list)
    cl_segs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for s_i, seg in enumerate(corridor_segs):
        cl_segs[uf.find(s_i)].append(seg)
    for p_i, pt in enumerate(all_pts):
        cl_pts[uf.find(n_s + p_i)].append(pt)

    _merge_lone_comp_pin_clusters(cl_pts, cl_segs, comp_pin_set, anchor_set)

    specs: List[NetRouteSpec] = []
    for r in sorted(cl_pts.keys()):
        pts_r = list(dict.fromkeys(cl_pts[r]))
        if len(pts_r) < 2:
            continue
        if comp_pin_set and not any(p in comp_pin_set for p in pts_r):
            continue
        specs.append(
            NetRouteSpec(
                net_name=net_name,
                terminals=pts_r,
                corridor_segs=cl_segs.get(r, []),
                pin_sides={p: pin_sides[p] for p in pts_r if p in pin_sides},
                ic_pin_pts={p for p in pts_r if p in ic_pin_pts},
                is_global_rail=True,
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Net Spec Assembly, Zero-Short Verification & Wire-Only Fallback
# ---------------------------------------------------------------------------


def _collect_pin_outward_sides_and_soft_interiors(
    components: Sequence[ComponentModel],
    pins: _ProjectedPinIndex,
    *,
    step: int = GRID_SIZE,
) -> Tuple[Dict[SchPt, str], Set[SchPt], Set[SchPt]]:
    """Return pin outward directions, IC pin points, and soft component interior points from `pins` (re-indexing only if empty).

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `components` (`Sequence[ComponentModel]`), `pins` (`_ProjectedPinIndex`), and `step` (int, default `GRID_SIZE=16`) in `schematic_grid` (16u).
    Outputs: Tuple `(pin_sides, ic_pin_pts, soft_interiors)` in `schematic_grid` (16u).
    """
    if components and not pins.comp_by_pin:
        pins = _index_projected_pins(components, {}, step=step)
    return dict(pins.pin_coord_to_side), set(pins.ic_pin_pts), set(pins.soft_interior_pts)


def _nearest_corridor_endpoint(
    lx: int, ly: int, net_corr: Sequence[Tuple[int, int, int, int]]
) -> Tuple[SchPt, float]:
    """Find the corridor segment endpoint closest to `(lx, ly)` and its Euclidean distance.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `lx`, `ly` (int coordinates) and `net_corr` (non-empty sequence of `(x1, y1, x2, y2)` segments) in `schematic_grid` (16u).
    Outputs: Tuple `(best_ep, distance)` with `best_ep` as `SchPt` and Euclidean `distance` in `schematic_grid` units.
    """
    best_ep = min(
        (ep for x1, y1, x2, y2 in net_corr for ep in ((x1, y1), (x2, y2))),
        key=lambda p: math.hypot(p[0] - lx, p[1] - ly),
    )
    return best_ep, math.hypot(best_ep[0] - lx, best_ep[1] - ly)


def _collect_corridors_and_seam_anchors(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    valid_proj_nets: Set[str],
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]],
) -> Tuple[Dict[str, List[Tuple[int, int, int, int]]], Dict[str, Set[SchPt]], Set[SchPt]]:
    """Group projected traced wire segments into per-net corridors and collect obstacle-free tile-seam anchors.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `components`, `seg_grid_map` (`schematic_grid` 16u), `px_to_sch` (`work_px -> schematic_grid`), `pins`, `ic_world_boxes`, `valid_proj_nets`, and optional `seam_sch_bounds` (`(sx_lo, sy_lo, sx_hi, sy_hi)` in `schematic_grid` 16u).
    Outputs: Tuple `(corridor_by_net, seam_anchors_by_net, all_seam_anchors)` in `schematic_grid` (16u).
    """
    corridor_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    seam_anchors_by_net: Dict[str, Set[SchPt]] = defaultdict(set)
    all_seam_anchors: Set[SchPt] = set()

    for s in trace.traced_segments:
        net_nm = s.net_name
        if not net_nm or (components and net_nm not in valid_proj_nets):
            continue
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if (gx1, gy1) == (gx2, gy2):
            continue
        corridor_by_net[net_nm].append((gx1, gy1, gx2, gy2))
        if seam_sch_bounds is not None:
            sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
            for pt in ((gx1, gy1), (gx2, gy2)):
                if (
                    (sx_lo is not None and pt[0] <= sx_lo)
                    or (sx_hi is not None and pt[0] >= sx_hi)
                    or (sy_lo is not None and pt[1] <= sy_lo)
                    or (sy_hi is not None and pt[1] >= sy_hi)
                ):
                    clr = _nudge_anchor_off_obstacles(
                        pt, net_nm, pins.pin_coord_to_tnet, ic_world_boxes, corridor_by_net[net_nm]
                    )
                    if clr is not None:
                        seam_anchors_by_net[net_nm].add(clr)
                        all_seam_anchors.add(clr)
    return corridor_by_net, seam_anchors_by_net, all_seam_anchors


def _collect_gnd_anchors(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    valid_proj_nets: Set[str],
    corridor_by_net: Dict[str, List[Tuple[int, int, int, int]]],
) -> List[SchPt]:
    """Collect obstacle-free schematic-grid anchor coordinates for all traced ground (`"0"`) symbols.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace` (`valid_gnd_elements` in `work_px`), `components`, `px_to_sch` (`work_px -> schematic_grid` 16u), `pins`, `ic_world_boxes`, `valid_proj_nets`, and `corridor_by_net` (`schematic_grid` 16u).
    Outputs: `List[SchPt]` of obstacle-free GND anchor points in `schematic_grid` (16u).
    """
    gnd_anchors: List[SchPt] = []
    if components and "0" not in valid_proj_nets:
        return gnd_anchors
    gnd_corr = corridor_by_net.get("0", [])
    for g in trace.valid_gnd_elements:
        port = next((p for p in g.pins if p.name == "gnd" or p.side == "T"), None)
        if port is None and g.pins:
            port = g.pins[0]
        raw_pt = (
            px_to_sch(float(port.x), float(port.y))
            if port is not None and port.x is not None and port.y is not None
            else px_to_sch(g.cx, float(g.bbox[1]))
        )
        clr = _nudge_anchor_off_obstacles(raw_pt, "0", pins.pin_coord_to_tnet, ic_world_boxes, gnd_corr)
        if clr is not None:
            gnd_anchors.append(clr)
    return gnd_anchors


def _collect_flag_anchors(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    valid_proj_nets: Set[str],
    corridor_by_net: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Dict[str, List[SchPt]], Set[str]]:
    """Collect obstacle-free routing anchors for external-port and rail/single-pin flags without spurring to floating text.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `components`, `all_net_flags` (`work_px` centroids), `comp_pin_tnet`, `px_to_sch`, `pins`, `ic_world_boxes`, `valid_proj_nets`, and `corridor_by_net` (`schematic_grid` 16u).
    Outputs: Tuple `(flag_anchors_by_net, global_flag_nets)` mapping net names to `List[SchPt]` anchors in `schematic_grid` (16u) and identifying global rail nets.
    """
    ext_port_pin_locs = _collect_ext_port_pin_locs(components, comp_pin_tnet)
    flag_anchors_by_net: Dict[str, List[SchPt]] = defaultdict(list)
    global_flag_nets: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_net_flags):
        target_tnet = trace.flag_to_net.get(nf_idx)
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))

        snapped_to_ext_comp = False
        if is_ext:
            lx, ly, target_tnet, snapped_to_ext_comp = _match_flag_to_ext_port(
                lx, ly, target_tnet, ext_port_pin_locs
            )

        if target_tnet is None or (components and target_tnet not in valid_proj_nets):
            continue
        if is_glob:
            global_flag_nets.add(target_tnet)
        if snapped_to_ext_comp:
            continue

        net_pins = list(dict.fromkeys(pins.tnet_to_pin_coords.get(target_tnet, ())))
        net_corr = corridor_by_net.get(target_tnet, [])
        cand_pt: Optional[SchPt] = None
        if is_ext:
            cand_pt = (lx, ly)
            if net_corr:
                best_ep, best_d = _nearest_corridor_endpoint(lx, ly, net_corr)
                if best_d <= 32.0 and not any(_pt_to_orth_seg_dist(lx, ly, seg) == 0.0 for seg in net_corr):
                    cand_pt = best_ep
        elif is_glob or len(net_pins) == 1:
            if net_corr:
                best_ep, best_d = _nearest_corridor_endpoint(lx, ly, net_corr)
                if best_d <= 96.0:
                    cand_pt = best_ep
            if cand_pt is None and len(net_pins) == 1:
                px0, py0 = net_pins[0]
                if math.hypot(lx - px0, ly - py0) <= 96.0:
                    cand_pt = (lx, ly)

        if cand_pt is not None:
            clr = _nudge_anchor_off_obstacles(
                cand_pt, target_tnet, pins.pin_coord_to_tnet, ic_world_boxes, net_corr
            )
            if clr is not None:
                flag_anchors_by_net[target_tnet].append(clr)

    return flag_anchors_by_net, global_flag_nets


def _build_net_route_specs(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    valid_proj_nets: Set[str],
    pin_sides: Dict[SchPt, str],
    ic_pin_pts: Set[SchPt],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[NetRouteSpec], Set[SchPt]]:
    """Assemble `NetRouteSpec` entries for all routable nets from pins, GND symbols, flags, and tile-seam anchors.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `components`, `all_net_flags`, `comp_pin_tnet`, `seg_grid_map`, `px_to_sch`, `pins`, `ic_world_boxes`, `valid_proj_nets`, `pin_sides`, `ic_pin_pts`, and optional `seam_sch_bounds` (`schematic_grid` 16u).
    Outputs: Tuple `(specs, all_seam_anchors)` containing `List[NetRouteSpec]` and `Set[SchPt]` in `schematic_grid` (16u).
    """
    corridor_by_net, seam_anchors_by_net, all_seam_anchors = _collect_corridors_and_seam_anchors(
        trace, components, seg_grid_map, px_to_sch, pins, ic_world_boxes, valid_proj_nets, seam_sch_bounds
    )
    gnd_anchors = _collect_gnd_anchors(
        trace, components, px_to_sch, pins, ic_world_boxes, valid_proj_nets, corridor_by_net
    )
    flag_anchors_by_net, global_flag_nets = _collect_flag_anchors(
        trace, components, all_net_flags, comp_pin_tnet, px_to_sch, pins, ic_world_boxes, valid_proj_nets, corridor_by_net
    )

    specs: List[NetRouteSpec] = []
    all_net_names = sorted(
        valid_proj_nets | set(pins.tnet_to_pin_coords.keys()) | set(seam_anchors_by_net.keys())
    )
    for net_nm in all_net_names:
        if not net_nm or net_nm.startswith("__NC_"):
            continue
        comp_pins_n = list(dict.fromkeys(pins.tnet_to_pin_coords.get(net_nm, ())))
        extra_anchors: List[SchPt] = list(seam_anchors_by_net.get(net_nm, ()))
        if net_nm == "0":
            extra_anchors.extend(gnd_anchors)
        extra_anchors.extend(flag_anchors_by_net.get(net_nm, ()))
        corr_segs = corridor_by_net.get(net_nm, [])

        is_global = (net_nm == "0") or (net_nm in global_flag_nets and len(set(extra_anchors)) >= 2)
        if is_global:
            specs.extend(
                _split_global_rail_into_spatial_clusters(
                    net_nm, comp_pins_n, extra_anchors, corr_segs, pin_sides, ic_pin_pts
                )
            )
            continue

        terms = list(dict.fromkeys(comp_pins_n + extra_anchors))
        if len(terms) < 2:
            continue
        specs.append(
            NetRouteSpec(
                net_name=net_nm,
                terminals=terms,
                corridor_segs=corr_segs,
                pin_sides={p: pin_sides[p] for p in terms if p in pin_sides},
                ic_pin_pts={p for p in terms if p in ic_pin_pts},
                is_global_rail=False,
            )
        )
    return specs, all_seam_anchors


def _verify_zero_cross_net_shorts(
    components: Sequence[ComponentModel],
    sch_wires: Sequence[WireModel],
    sch_junctions: Sequence[JunctionModel],
    labels: Sequence[NetLabelModel],
    pins: _ProjectedPinIndex,
) -> Dict[str, Set[str]]:
    """Verify the zero-cross-net-short invariant via `extract_point_to_net` across all connected component pins.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `components`, `sch_wires`, `sch_junctions`, `labels`, and `pins` (`_ProjectedPinIndex`) in `schematic_grid` (16u).
    Outputs: `Dict[str, Set[str]]` mapping each offending topology net to its merged traced nets (empty dict when zero shorts exist).
    """
    p2n = extract_point_to_net(components, sch_wires, sch_junctions, labels, include_nc_pins=False)
    topo_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pins.pin_coord_to_tnet.items():
        if not tn.startswith("__NC_"):
            t_net = p2n.get(pt)
            if t_net is not None:
                topo_to_tnets[t_net].add(tn)
    return {k: v for k, v in topo_to_tnets.items() if len(v) > 1}


def _project_wire_only_fallback(
    trace: GraphTraceResult,
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    all_net_flags: Sequence[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Project traced wire segments, ground/flag labels, and same-net junctions when `components` is empty.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `seg_grid_map` (`schematic_grid` 16u), `px_to_sch` (`work_px -> schematic_grid`), `all_net_flags`, and `ocr_tokens`.
    Outputs: Tuple `(sch_wires, sch_junctions, labels)` in `schematic_grid` (16u); may set `assigned_element_id` on `ocr_tokens` in place.
    """
    pins = _ProjectedPinIndex()
    wire_idx = _GridWireIndex()
    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if (gx1, gy1) != (gx2, gy2):
            wire_idx.try_add(gx1, gy1, gx2, gy2, s.net_name or "N001")
    emitter = _LabelEmitter()
    _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace, [], all_net_flags, {}, ocr_tokens, px_to_sch, set(), wire_idx, pins, emitter
    )
    accepted_wires = list(wire_idx.accepted_wires)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, {})
    return sch_wires, sch_junctions, emitter.labels


# ---------------------------------------------------------------------------
# Public Entrypoints: Pure Routing (`route_placed_components`) and Full
# Placement -> Routing Orchestrator (`project_trace_to_schematic_grid`)
# ---------------------------------------------------------------------------


def _cleanup_and_coalesce_routed_wires(
    accepted_wires: List[Tuple[int, int, int, int, str]],
    labels: List[NetLabelModel],
    components: List[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    seam_anchors: Set[SchPt],
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """Prune floating wires, snap `ext_port` stubs and collapse micro-elbows, and keep maximally coalesced net wires.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `accepted_wires`, `labels`, `components`, `comp_pin_tnet`, `pins`, `ic_world_boxes`, and `seam_anchors` in `schematic_grid` (16u).
    Outputs: Cleaned `(accepted_wires, labels)` in `schematic_grid` (16u); may update `ext_port`/label coordinates and `pins` maps in place.
    """
    real_comp_pins: Set[SchPt] = {
        pt for pt, tn in pins.pin_coord_to_tnet.items() if not tn.startswith("__NC_")
    }
    accepted_wires, labels = enforce_strictly_connected_wires(
        accepted_wires,
        comp_pin_points=real_comp_pins,
        labels=labels,
        require_component_anchor=True,
        extra_anchors=seam_anchors or None,
    )
    if accepted_wires and components:
        st = _ElbowStraightener(
            accepted_wires,
            components,
            labels,
            ic_world_boxes,
            pins.two_pin_bodies,
            pins.pin_coord_to_tnet,
            pins=pins,
        )
        changed = st.snap_ext_ports_to_corners(comp_pin_tnet, pins.tnet_to_pin_coords, labels)
        changed = st.collapse_pin_elbows() or changed
        if changed:
            accepted_wires = st.rebuild_wires()
            real_comp_pins = {
                pt for pt, tn in pins.pin_coord_to_tnet.items() if not tn.startswith("__NC_")
            }
            accepted_wires, labels = enforce_strictly_connected_wires(
                accepted_wires,
                comp_pin_points=real_comp_pins,
                labels=labels,
                require_component_anchor=True,
                extra_anchors=seam_anchors or None,
            )
    return accepted_wires, labels


def _finalize_routed_labels_and_verify(
    components: Sequence[ComponentModel],
    accepted_wires: List[Tuple[int, int, int, int, str]],
    sch_wires: List[WireModel],
    sch_junctions: List[JunctionModel],
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Drop shorting labels, label split net clusters and floating custom pins, and re-verify zero cross-net shorts.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `components`, `accepted_wires`, `sch_wires`, `sch_junctions`, `pins` (`_ProjectedPinIndex`), and `emitter` (`_LabelEmitter`) in `schematic_grid` (16u).
    Outputs: `None`; mutates `emitter.labels` in place.
    """
    point_to_net = _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)
    tnet_to_emit_name, safe_idx = _choose_emit_net_names(
        pins.tnet_to_pin_coords, emitter.labels, point_to_net
    )
    _label_split_net_clusters(tnet_to_emit_name, pins.tnet_to_pin_coords, point_to_net, emitter)
    if pins.custom_connected_pin_coords:
        _label_floating_custom_pins(accepted_wires, tnet_to_emit_name, safe_idx, pins, emitter)
    if _verify_zero_cross_net_shorts(components, sch_wires, sch_junctions, emitter.labels, pins):
        _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)


def route_placed_components(
    *,
    trace: GraphTraceResult,
    components: List[ComponentModel],
    placement: GridPlacementResult,
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Run Steiner A* routing, wire cleanup, junction dot emission, and verified net labeling on placed components.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `components` (`schematic_grid` 16u), `placement` (`GridPlacementResult`), `net_flags`, `ocr_tokens`, `px_to_sch` (`work_px -> schematic_grid` 16u), and optional `seam_sch_bounds`.
    Outputs: Tuple `(sch_wires, sch_junctions, labels)` in `schematic_grid` (16u); may snap `ext_port` positions and update `ocr_tokens` assignments in place.
    """
    comp_pin_tnet = placement.comp_pin_tnet
    seg_grid_map = placement.seg_grid_map
    pins = placement.pins
    ic_world_boxes = placement.ic_world_boxes
    valid_proj_nets = placement.valid_proj_nets

    all_net_flags = list(net_flags) + list(getattr(trace, "promoted_boundary_flags", ()) or ())
    if not components:
        return _project_wire_only_fallback(trace, seg_grid_map, px_to_sch, all_net_flags, ocr_tokens)

    pin_sides, ic_pin_pts, soft_interiors = _collect_pin_outward_sides_and_soft_interiors(components, pins)
    net_specs, seam_anchors = _build_net_route_specs(
        trace, components, all_net_flags, comp_pin_tnet, seg_grid_map, px_to_sch,
        pins, ic_world_boxes, valid_proj_nets, pin_sides, ic_pin_pts,
        seam_sch_bounds=seam_sch_bounds,
    )
    route_res = route_schematic_nets_astar(
        net_specs,
        pin_coord_to_tnet=pins.pin_coord_to_tnet,
        ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y,
        v_bodies_by_x=pins.v_bodies_by_x,
        comp_soft_interior_pts=soft_interiors,
        step=GRID_SIZE,
    )

    wire_idx = _GridWireIndex(
        pins_by_y=pins.pins_by_y, pins_by_x=pins.pins_by_x, ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y, v_bodies_by_x=pins.v_bodies_by_x, track_accepted=True,
    )
    for x1, y1, x2, y2, net_nm in route_res.accepted_wires:
        wire_idx.index_existing(x1, y1, x2, y2, net_nm)

    emitter = _LabelEmitter()
    if "0" in valid_proj_nets:
        _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace, components, all_net_flags, comp_pin_tnet, ocr_tokens,
        px_to_sch, valid_proj_nets, wire_idx, pins, emitter,
    )

    accepted_wires, labels = _cleanup_and_coalesce_routed_wires(
        list(wire_idx.accepted_wires), list(emitter.labels),
        components, comp_pin_tnet, pins, ic_world_boxes, seam_anchors,
    )
    emitter.reset(labels)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pins.pin_coord_to_tnet)
    _finalize_routed_labels_and_verify(components, accepted_wires, sch_wires, sch_junctions, pins, emitter)
    return sch_wires, sch_junctions, emitter.labels


def project_trace_to_schematic_grid(
    trace: GraphTraceResult,
    comp_elements: List[Element],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    bind_transistor_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Orchestrate the two-phase Stage 6 schematic pipeline: grid placement followed by corridor-guided A* routing.

    Phase 1 (`place_components_on_grid`) snaps components, orientations, magnetic groups, and pin
    clearances onto the 16-unit grid; Phase 2 (`route_placed_components`) runs 2-layer orthogonal
    Steiner A* routing, PathFinder rip-up, micro-elbow cleanup, junction emission, and zero-short
    label verification.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Router)
    Inputs: `trace`, `comp_elements` (`work_px`), `components` (`schematic_grid` 16u), `net_flags`, `ocr_tokens`, `px_to_sch`, optional `seam_sch_bounds`, and optional `bind_transistor_fn`.
    Outputs: Tuple `(sch_wires, sch_junctions, labels)` in `schematic_grid` (16u); mutates `components` placement/geometry and `ocr_tokens` assignments in place.
    """
    placement = place_components_on_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
        bind_transistor_fn=bind_transistor_fn,
    )
    return route_placed_components(
        trace=trace,
        components=components,
        placement=placement,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
    )


__all__ = [
    "AStarRouteResult",
    "CorridorDistanceField",
    "GridPt",
    "NetRouteSpec",
    "SchPt",
    "_AXIS_H",
    "_AXIS_V",
    "_CorridorField",
    "_DIR_TO_VEC",
    "_ElbowStraightener",
    "_GridWireIndex",
    "_LabelEmitter",
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_astar_connect_to_terminal",
    "_axis_of",
    "_build_global_rail_clusters_uf",
    "_build_net_route_specs",
    "_choose_emit_net_names",
    "_collect_ext_port_pin_locs",
    "_collect_pin_outward_sides_and_soft_interiors",
    "_compute_net_bbox_g",
    "_corridor_segs_connect",
    "_drop_net_merging_labels",
    "_emit_clean_same_net_junctions",
    "_emit_ground_labels",
    "_emit_net_flag_labels",
    "_fast_indexed_point_to_net",
    "_index_pin_outward_axes",
    "_label_floating_custom_pins",
    "_label_split_net_clusters",
    "_match_flag_to_ext_port",
    "_merge_1d_intervals",
    "_merge_lone_comp_pin_clusters",
    "_nudge_anchor_off_obstacles",
    "_pin_exit_penalty",
    "_planarize_net_segments",
    "_project_wire_only_fallback",
    "_pt_on_same_net_adj",
    "_pt_to_orth_seg_dist",
    "_reconstruct_maximal_wires",
    "_route_single_net_steiner",
    "_snap_flag_label_point",
    "_split_global_rail_into_spatial_clusters",
    "_step_dir_label",
    "_to_grid",
    "_to_sch",
    "_verify_zero_cross_net_shorts",
    "enforce_strictly_connected_wires",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_nets_astar",
]
