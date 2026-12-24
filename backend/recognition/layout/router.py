"""
Top-Level CAD Schematic Router Orchestrator.

Layer 3 (top) of ``backend.recognition.layout``: orchestrates ``placement``, ``astar``,
``planar``, and ``labels`` cleanly with zero behavioral change and full symbol re-exports:
  - ``astar``: ``CorridorDistanceField``, 2-layer H/V obstacle-aware Steiner A* router,
    bounded PathFinder rip-up-and-reroute, and spatial global-rail clustering.
  - ``planar``: planar wire coalescing, ``_GridWireIndex``, ``_ElbowStraightener``,
    ``enforce_strictly_connected_wires``, and ``_emit_clean_same_net_junctions``.
  - ``labels``: ``_LabelEmitter``, ground/flag/split-cluster/custom-pin label emission,
    and topology-safe net-merging label cleanup.
  - ``router``: net route-spec assembly, zero-short verification, wire-only fallback,
    ``route_placed_components``, and ``project_trace_to_schematic_grid``.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from backend.netlist import extract_point_to_net
from backend.recognition.core.types import Element
from backend.recognition.wires.net_naming import _is_global_rail_flag_name
from backend.recognition.wires.schema import GraphTraceResult, _TRANSISTOR_TYPES
from backend.recognition.ic.geometry import IcObstacle
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.vintage_library import GRID_SIZE, get_world_pins

from .astar import (
    AStarRouteResult,
    CorridorDistanceField,
    GridPt,
    NetRouteSpec,
    _AXIS_H,
    _AXIS_V,
    _CorridorField,
    _DIR_TO_VEC,
    _OPPOSITE_DIR,
    _ObstacleMap,
    _RouterOccupancy,
    _astar_connect_to_terminal,
    _compute_net_bbox_g,
    _nudge_anchor_off_obstacles,
    _pin_exit_penalty,
    _pt_to_orth_seg_dist,
    _route_single_net_steiner,
    _split_global_rail_into_spatial_clusters,
    _step_dir_label,
    _to_grid,
    _to_sch,
    route_schematic_nets_astar,
)
from .labels import (
    _LabelEmitter,
    _choose_emit_net_names,
    _drop_net_merging_labels,
    _emit_ground_labels,
    _emit_net_flag_labels,
    _fast_indexed_point_to_net,
    _label_floating_custom_pins,
    _label_split_net_clusters,
    _snap_flag_label_point,
)
from .placement import (
    GridPlacementResult,
    SchPt,
    _ProjectedPinIndex,
    place_components_on_grid,
)
from .planar import (
    _ElbowStraightener,
    _GridWireIndex,
    _axis_of,
    _emit_clean_same_net_junctions,
    _index_pin_outward_axes,
    _merge_1d_intervals,
    _planarize_net_segments,
    _pt_on_same_net_adj,
    _reconstruct_maximal_wires,
    enforce_strictly_connected_wires,
)


# ---------------------------------------------------------------------------
# Net Spec Assembly, Zero-Short Verification & Wire-Only Fallback
# ---------------------------------------------------------------------------

def _collect_pin_outward_sides_and_soft_interiors(
    components: Sequence[ComponentModel],
    pins: _ProjectedPinIndex,
    *,
    step: int = GRID_SIZE,
) -> Tuple[Dict[SchPt, str], Set[SchPt], Set[SchPt]]:
    """
    Build exact natural outward exit directions (`L/R/T/B`) for every component pin (ICs,
    op-amps, 2-pin passives, varres, transistors) plus soft interior points inside transistor
    bodies so routed wires avoid slashing through transistor circles.
    """
    pin_sides: Dict[SchPt, str] = dict(pins.pin_coord_to_side)
    ic_pin_pts: Set[SchPt] = set(pins.custom_connected_pin_coords.keys())
    soft_interiors: Set[SchPt] = set()
    all_pin_pts: Set[SchPt] = set(pins.pin_coord_to_tnet.keys())

    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if not wpins:
            continue
        if len(wpins) == 2:
            p0 = (int(wpins[0]["x"]), int(wpins[0]["y"]))
            p1 = (int(wpins[1]["x"]), int(wpins[1]["y"]))
            if p0[1] == p1[1] and p0[0] != p1[0]:
                lo, hi = (p0, p1) if p0[0] < p1[0] else (p1, p0)
                pin_sides.setdefault(lo, "L")
                pin_sides.setdefault(hi, "R")
            elif p0[0] == p1[0] and p0[1] != p1[1]:
                lo, hi = (p0, p1) if p0[1] < p1[1] else (p1, p0)
                pin_sides.setdefault(lo, "T")
                pin_sides.setdefault(hi, "B")
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3 and not comp.custom_pins:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
            pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
            if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
                pa, pb, pc = wmap[pair_nms[0]], wmap[pair_nms[1]], wmap[ctrl_nm]
                if pa[0] == pb[0] and pa[1] != pb[1]:
                    top_p, bot_p = (pa, pb) if pa[1] < pb[1] else (pb, pa)
                    pin_sides[top_p] = "T"
                    pin_sides[bot_p] = "B"
                    pin_sides[pc] = "L" if pc[0] < pa[0] else "R"
                elif pa[1] == pb[1] and pa[0] != pb[0]:
                    lft_p, rgt_p = (pa, pb) if pa[0] < pb[0] else (pb, pa)
                    pin_sides[lft_p] = "L"
                    pin_sides[rgt_p] = "R"
                    pin_sides[pc] = "T" if pc[1] < pa[1] else "B"
                # Add strict interior points of the transistor pin bounding box as soft avoidance cells
                xs = [pa[0], pb[0], pc[0]]
                ys = [pa[1], pb[1], pc[1]]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                for sx in range(x0 + step, x1, step):
                    for sy in range(y0 + step, y1, step):
                        if (sx, sy) not in all_pin_pts:
                            soft_interiors.add((sx, sy))
        elif comp.type == "varres" and len(wpins) >= 3:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            if "1" in wmap and "2" in wmap:
                p1, p2 = wmap["1"], wmap["2"]
                if p1[1] == p2[1] and p1[0] != p2[0]:
                    lo, hi = (p1, p2) if p1[0] < p2[0] else (p2, p1)
                    pin_sides.setdefault(lo, "L")
                    pin_sides.setdefault(hi, "R")
                elif p1[0] == p2[0] and p1[1] != p2[1]:
                    lo, hi = (p1, p2) if p1[1] < p2[1] else (p2, p1)
                    pin_sides.setdefault(lo, "T")
                    pin_sides.setdefault(hi, "B")
                if "W" in wmap:
                    pw = wmap["W"]
                    mx = 0.5 * (p1[0] + p2[0])
                    my = 0.5 * (p1[1] + p2[1])
                    if abs(pw[0] - mx) >= abs(pw[1] - my):
                        pin_sides.setdefault(pw, "R" if pw[0] >= mx else "L")
                    else:
                        pin_sides.setdefault(pw, "B" if pw[1] >= my else "T")
        elif comp.custom_pins:
            for wp in wpins:
                pt = (int(wp["x"]), int(wp["y"]))
                if wp.get("connected", True) is not False:
                    ic_pin_pts.add(pt)

    return pin_sides, ic_pin_pts, soft_interiors


def _nearest_corridor_endpoint(
    lx: int, ly: int, net_corr: Sequence[Tuple[int, int, int, int]]
) -> Tuple[SchPt, float]:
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
    """Group projected corridor segments by net and collect obstacle-free tile-seam anchors."""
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
    """Collect obstacle-free GND ('0') symbol anchor coordinates."""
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
    """Collect external-port & flag anchors while avoiding spurs to floating OCR centroids."""
    ext_port_pin_locs: List[Tuple[int, int, str]] = [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]
    flag_anchors_by_net: Dict[str, List[SchPt]] = defaultdict(list)
    global_flag_nets: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_net_flags):
        target_tnet = trace.flag_to_net.get(nf_idx)
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))

        snapped_to_ext_comp = False
        if is_ext and ext_port_pin_locs:
            near_eps = [
                (math.hypot(ex - lx, ey - ly), ex, ey, enet)
                for ex, ey, enet in ext_port_pin_locs
                if (target_tnet is None or not enet or enet == target_tnet)
                and math.hypot(ex - lx, ey - ly) <= 64.0
            ]
            if near_eps:
                near_eps.sort(key=lambda it: it[0])
                lx, ly = near_eps[0][1], near_eps[0][2]
                if target_tnet is None and near_eps[0][3]:
                    target_tnet = near_eps[0][3]
                snapped_to_ext_comp = True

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
    """
    Assemble `NetRouteSpec`s for all routable nets from component pins, GND symbols,
    external-port / flag anchors, and tile-seam boundary anchors.
    Returns `(specs, seam_anchor_pts)`.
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
    """
    Verify the zero-cross-net-short invariant via `extract_point_to_net`.
    Returns `{topo_net: {tnet_1, tnet_2, ...}}` for any topology net merging >1 distinct
    traced nets (empty dict when zero shorts exist!).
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
    """Clean fallback when `components` is empty (wire-only trace projection)."""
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
    """Prune floating wires, collapse micro-elbows, and planar-coalesce maximal net segments."""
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
            accepted_wires, components, labels, ic_world_boxes, pins.two_pin_bodies, pins.pin_coord_to_tnet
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

    by_net_final: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, wn in accepted_wires:
        if (x1, y1) != (x2, y2):
            by_net_final[wn].append((x1, y1, x2, y2))
    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for pt in set(pins.pin_coord_to_tnet.keys()) | {(int(l.x), int(l.y)) for l in labels} | seam_anchors:
        anc_by_y[pt[1]].append(pt[0])
        anc_by_x[pt[0]].append(pt[1])

    coalesced: List[Tuple[int, int, int, int, str]] = []
    for net_nm, segs in sorted(by_net_final.items()):
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)
        coalesced.extend(_reconstruct_maximal_wires(adj, net_nm))
    return coalesced, labels


def _finalize_routed_labels_and_verify(
    components: Sequence[ComponentModel],
    accepted_wires: List[Tuple[int, int, int, int, str]],
    sch_wires: List[WireModel],
    sch_junctions: List[JunctionModel],
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Drop shorting labels, label split/floating net clusters, and re-verify zero cross-net shorts."""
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
    """
    Pure CAD routing, wire cleanup, junction dot emission, and net label emission operating on
    already-placed components (`placement = place_components_on_grid(...)`).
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
    """
    Topology-Preserving Corridor-Guided Orthogonal A* CAD Layout & Router.

    Orchestrates the strictly separated two-phase layout pipeline:
      1. Placement phase (`place_components_on_grid`): grid-aligned IC/op-amp geometry,
         rare 5+ pin coil spine taps, 2-pin axis + 8-way transistor chirality, wire-track
         snapping preserving magnetic-group alignment, border-component reconciliation,
         pin collision resolution, and overlapping 2-pin body separation.
      2. Pure routing phase (`route_placed_components`): corridor distance field + 2-layer
         (H/V) obstacle-aware orthogonal Steiner A* routing with bounded PathFinder
         rip-up-and-reroute, micro-elbow cleanup, maximal collinear wire coalescing, clean
         same-net degree >= 3 junction dots, GND / external-port / flag label emission, and
         zero-short topology verification.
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
    "_build_net_route_specs",
    "_choose_emit_net_names",
    "_collect_pin_outward_sides_and_soft_interiors",
    "_compute_net_bbox_g",
    "_drop_net_merging_labels",
    "_emit_clean_same_net_junctions",
    "_emit_ground_labels",
    "_emit_net_flag_labels",
    "_fast_indexed_point_to_net",
    "_index_pin_outward_axes",
    "_label_floating_custom_pins",
    "_label_split_net_clusters",
    "_merge_1d_intervals",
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
