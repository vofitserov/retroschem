"""
Deterministic Crossing-Aware Image + Vector Planar Wire Graph Tracer.

Slim orchestrator & backwards-compatible public facade over the 4 cohesive
tracing/layout submodules:
  - `wire_mask.py`: raster mask prep, `_CroppedMask`, component body masking,
    H/V wire run extraction, collinear merging, and HxV crossing classification.
  - `pin_tracer.py`: `_PinProber`, rim walk, Union-Find net tracing, wire repair,
    and border-exit port promotion.
  - `ic_geometry.py`: grid-aligned multi-pin IC/op-amp synthesis & obstacle clipping.
  - `grid_layout.py`: `_GridWireIndex`, `_GridPairRouter`, stub trimming, wire-track
    alignment, `_ElbowStraightener`, grid projection & net labeling.

Also re-exports `_attach_extra_ind_spine_taps` / `attach_extra_ind_spine_taps`
from `magnetic_grouping.py` so every existing import path stays backwards-compatible.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..common.geometry import UnionFind
from ..models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from .grid_layout import (
    _ElbowStraightener,
    _FLIP_180,
    _GridPairRouter,
    _GridWireIndex,
    _LabelEmitter,
    _NetStubTrimmer,
    _ProjectedPinIndex,
    _WireTrackAligner,
    _align_component_orientations_to_trace,
    _align_components_to_wire_tracks,
    _align_ext_ports_to_tracks,
    _align_transistors_to_tracks,
    _align_two_pin_orientation,
    _align_two_pins_to_tracks,
    _anchor_ic_pins_to_tracks,
    _assign_2pin_along_world_axis,
    _assign_3pin_crystal_pins,
    _assign_axial_plus_side_pins,
    _assign_component_pin_nets,
    _assign_custom_ic_pins,
    _assign_named_keypoint_touches,
    _assign_remaining_pins_by_geometry,
    _assign_touches_to_world_pins,
    _axis_of,
    _bind_transistor_pins,
    _build_snapped_wire_tracks,
    _choose_emit_net_names,
    _close_net_cluster_gaps,
    _cluster_bridge_candidates,
    _drop_net_merging_labels,
    _emit_clean_same_net_junctions,
    _emit_ground_labels,
    _emit_net_flag_labels,
    _fast_indexed_point_to_net,
    _index_pin_outward_axes,
    _index_projected_pins,
    _is_anchored_net,
    _label_floating_custom_pins,
    _label_split_net_clusters,
    _merge_1d_intervals,
    _net_wire_clusters,
    _planarize_net_segments,
    _project_pt_to_orth_seg,
    _project_segments_onto_grid,
    _pt_on_same_net_adj,
    _pt_on_same_wires,
    _pt_to_segment_dist,
    _reconnect_projected_net_wires,
    _reconstruct_maximal_wires,
    _resolve_grid_pin_collisions,
    _route_pins_to_net_wires,
    _seam_anchor_points,
    _set_rotation_preserving_pin_midpoint,
    _snap_flag_label_point,
    _straighten_pin_micro_elbows,
    _transistor_track_shift,
    _trim_and_enforce_connected,
    _trim_junction_overshoot_stubs,
    _two_pin_track_shift,
    enforce_strictly_connected_wires,
)
from .ic_geometry import (
    IcObstacle,
    _Box,
    _build_grid_aligned_ic_geometry,
    _choose_edge_step,
    _clip_seg_outside_2pin_bodies,
    _clip_seg_outside_ic_boxes,
    _custom_pins_from_placed,
    _fit_triangle_box,
    _get_ic_world_boxes,
    _grow_ic_box,
    _ic_obstacle_horiz_span,
    _ic_obstacle_vert_span,
    _ic_pins_by_side,
    _place_ic_pins_on_edges,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
    _snap_pins_to_box_edges,
    _snap_pins_to_triangle_walls,
    _spread_edge_coords_on_grid,
    _subtract_open_intervals,
    _triangle_apex_dir,
    build_grid_aligned_ic_geometry,
)
from .magnetic_grouping import (
    _attach_extra_ind_spine_taps,
    attach_extra_ind_spine_taps,
)
from .pin_tracer import (
    _DirectBridge,
    _K5,
    _K9,
    _NBRS8,
    _PinProber,
    _RawTouch,
    _TraceState,
    _annotate_junctions_and_crossings,
    _apply_wire_repair,
    _assign_net_names,
    _attach_net_flags,
    _border_edge_for_port,
    _border_ray_ink_coverage,
    _build_border_px_mask,
    _build_comp_owner_image,
    _build_seg_owner_image,
    _collect_pin_touches,
    _component_net_roots,
    _materialize_direct_bridges,
    _nearest_segment_id,
    _needs_rim_walk,
    _port_probe_directions,
    _probe_all_component_pins,
    _probe_ext_port,
    _probe_keypoint_ports,
    _promote_border_exiting_leads,
    _promote_boundary_edge_ports,
    _prune_unanchored_pixel_segments,
    _recover_transistor_rim_tees,
    _snap_transistor_lead_to_wire,
    _transistor_control_side,
    _transistor_max_step_out,
    _unify_ground_symbols,
    _walk_component_rim,
)
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_mask import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    _CroppedMask,
    _DIR_VECS,
    _IntUnionFind,
    _MaskLike,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _TraceMasks,
    _VISION_PIN_TO_LTSPICE,
    _best_nearby_conf,
    _build_component_body_masks,
    _build_dot_ink_mask,
    _build_gnd_seed_mask,
    _build_trace_masks,
    _build_wire_only_mask,
    _classify_4way_intersection,
    _classify_hv_intersections,
    _expand_plate_edges,
    _extract_runs_from_axis_mask,
    _extract_trace_wire_segments,
    _fill_small_pinholes,
    _find_local_dt_peak,
    _gnd_anchor_px,
    _ic_pin_badges_bounds,
    _infer_2pin_is_horiz,
    _is_3pin_crystal,
    _is_global_rail_flag_name,
    _is_on_border_track,
    _is_tapped_coil,
    _is_valid_gnd_element,
    _line_hits_mask,
    _line_ink_fraction,
    _max_zero_run,
    _measure_continuous_arm_halfwidths,
    _merge_collinear_wire_segments,
    _normalize_xyc_list,
    _paint_axial_body,
    _paint_capacitor_body,
    _paint_crystal_body,
    _paint_ic_box_body,
    _paint_ic_pin_badges,
    _paint_round_body,
    _paint_triangle_body,
    _strip_bezel_frames,
    _strip_floating_text_remnants,
    _triangle_body_polygon,
    _verify_hv_endpoint_gap,
    _vg_border_tracks,
    _vision_pin_points,
)
from .grid_router_v2 import project_trace_to_schematic_grid_v2
from .wire_repair import detect_dotted_dashed_outlines
from .wire_schema import WireCostField, build_analytical_wire_cost_field
from .wire_tracer_v2 import trace_pin_connectivity_v2


def trace_pin_connectivity(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    elements: List[DetectedElement],
    *,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    net_flags: Optional[List[Dict[str, Any]]] = None,
    ocr_tokens: Optional[List[AnnotatedTextToken]] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    promote_boundary_ports: bool = True,
    prune_unanchored_segments: bool = True,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    dotted_counts: Optional[Dict[str, int]] = None,
    tracer_version: Optional[str] = None,
    cost_field: Optional[WireCostField] = None,
) -> GraphTraceResult:
    """
    Deterministic crossing-aware planar wire connectivity tracer operating directly
    in working image coordinates.

    Computes exact Union-Find net equivalence classes across all wire segments,
    short inter-component bridges, grounds, and global rail flags while strictly
    separating insulated 4-way '+' crossings from true junctions.

    Dispatches to Wire Tracer V2 (`trace_pin_connectivity_v2`) when
    `tracer_version="v2"` or `RETROSCHEM_WIRE_TRACER=v2`; defaults to `"v1"`.
    """
    ver = (
        tracer_version.strip().lower()
        if tracer_version is not None
        else os.environ.get("RETROSCHEM_WIRE_TRACER", "v1").strip().lower()
    )
    if ver == "v2":
        return trace_pin_connectivity_v2(
            no_text_bin=no_text_bin,
            vg=vg,
            elements=elements,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            net_flags=net_flags,
            ocr_tokens=ocr_tokens,
            gray=gray,
            bgr=bgr,
            external_ports=external_ports,
            promote_boundary_ports=promote_boundary_ports,
            prune_unanchored_segments=prune_unanchored_segments,
            seam_margins_px=seam_margins_px,
            core_bar_mask=core_bar_mask,
            dotted_mask=dotted_mask,
            dotted_tracks=dotted_tracks,
            dotted_counts=dotted_counts,
            cost_field=cost_field,
            detect_dotted_fn=detect_dotted_dashed_outlines,
        )
    h, w = no_text_bin.shape[:2]
    stroke_w = max(1.0, float(getattr(vg, "avg_stroke_width", 1.8) or 1.8))
    # 1. Ink masks, component bodies, dotted outlines, ground seeds, wire-only ink
    m = _build_trace_masks(
        no_text_bin,
        vg,
        elements,
        gray,
        bgr,
        ocr_tokens,
        stroke_w,
        core_bar_mask=core_bar_mask,
        dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks,
        dotted_counts=dotted_counts,
        detect_dotted_fn=detect_dotted_dashed_outlines,
    )
    solid_bin, comp_elements, valid_gnds = m.solid_bin, m.comp_elements, m.valid_gnds
    comp_body_mask, el_masks, dotted_mask = m.comp_body_mask, m.el_masks, m.dotted_mask
    border_tracks = m.border_tracks

    # 2. Orthogonal wire segments
    trace_segs = _extract_trace_wire_segments(m.wire_only_bin, border_tracks, stroke_w)
    h_segs = [s for s in trace_segs if s.orient == "H"]
    v_segs = [s for s in trace_segs if s.orient == "V"]
    uf = _IntUnionFind()
    for s in trace_segs:
        uf.add(s.id)

    # 3. Collinear merging, H x V classification, transistor rim tees
    _merge_collinear_wire_segments(h_segs, v_segs, solid_bin, comp_body_mask, border_tracks, stroke_w, uf)
    raw_junctions, raw_crossings, crossing_zones = _classify_hv_intersections(
        h_segs, v_segs, solid_bin, m.dt, comp_body_mask, stroke_w,
        _normalize_xyc_list(yolo_junctions), _normalize_xyc_list(yolo_crossings),
        uf, dot_bin=m.dot_bin, dt_dot=m.dt_dot,
    )
    _recover_transistor_rim_tees(
        comp_elements, h_segs, v_segs, m.dot_bin if m.dot_bin is not None else solid_bin, uf, raw_junctions
    )

    # 4. Owner images and pin probing
    seg_owner_img = _build_seg_owner_image(h, w, trace_segs, crossing_zones)
    comp_owner_img = _build_comp_owner_image(h, w, el_masks)
    border_px_mask = _build_border_px_mask(h, w, border_tracks, dotted_mask, seg_owner_img)
    gnd_node_id = len(trace_segs)
    uf.add(gnd_node_id)
    state = _TraceState(uf=uf, next_node_id=gnd_node_id + 1, gnd_node_id=gnd_node_id)
    walkable_bin = (m.wire_only_bin > 0) & (border_px_mask == 0)
    prober = _PinProber(seg_owner_img, comp_owner_img, walkable_bin, m.gnd_seed_mask)

    _unify_ground_symbols(valid_gnds, prober, stroke_w, state)
    _probe_all_component_pins(comp_elements, el_masks, m.two_pin_is_horiz, trace_segs, prober, stroke_w, state)
    _materialize_direct_bridges(state)

    # 5. Wire/pin repair, net flags, boundary port promotion
    repair_stats, repaired_seg_unions = _apply_wire_repair(
        trace_segs,
        comp_elements,
        gray=gray,
        solid_bin=solid_bin,
        dotted_mask=dotted_mask,
        comp_body_mask=comp_body_mask,
        el_masks=el_masks,
        ocr_tokens=ocr_tokens,
        external_ports=external_ports,
        stroke_w=stroke_w,
        state=state,
    )
    flags_list = net_flags or []
    flag_to_root = _attach_net_flags(flags_list, trace_segs, state)
    comp_roots = _component_net_roots(comp_elements, state)
    promoted_boundary_flags = (
        _promote_boundary_edge_ports(
            trace_segs, state.raw_touches, flags_list, valid_gnds, comp_roots, uf, flag_to_root, w, h,
            seam_margins_px=seam_margins_px,
        )
        if (promote_boundary_ports and comp_elements and trace_segs and comp_roots)
        else []
    )
    if promote_boundary_ports and comp_elements:
        _promote_border_exiting_leads(
            comp_elements, trace_segs, flags_list, promoted_boundary_flags, valid_gnds, flag_to_root,
            solid_bin, comp_body_mask, el_masks, dotted_mask, stroke_w, state,
            seam_margins_px=seam_margins_px,
        )
    all_flags_list = list(flags_list) + promoted_boundary_flags

    # 6. Net naming, pruning and result assembly
    root_to_name = _assign_net_names(all_flags_list, flag_to_root, trace_segs, state)
    for s in trace_segs:
        s.net_name = root_to_name[uf.find(s.id)]

    if prune_unanchored_segments and comp_elements and trace_segs:
        trace_segs, surviving_px_nets = _prune_unanchored_pixel_segments(
            trace_segs, state.raw_touches, flag_to_root, valid_gnds, repaired_seg_unions, comp_roots,
            root_to_name, stroke_w, seam_margins_px=seam_margins_px, img_wh=(w, h),
        )
    else:
        surviving_px_nets = set(root_to_name.values())

    traced_junctions, traced_crossings = _annotate_junctions_and_crossings(
        raw_junctions, raw_crossings, root_to_name, surviving_px_nets, uf
    )
    comp_touches, net_to_comp_indices, element_pin_nets = _collect_pin_touches(
        comp_elements, root_to_name, state
    )
    flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(sid)] for nf_idx, sid in flag_to_root.items()
    }

    return GraphTraceResult(
        element_pin_nets=element_pin_nets,
        comp_touches=comp_touches,
        traced_segments=trace_segs,
        traced_junctions=traced_junctions,
        traced_crossings=traced_crossings,
        valid_gnd_elements=valid_gnds,
        comp_elements=comp_elements,
        flag_to_net=flag_to_net,
        crossing_zones=crossing_zones,
        net_to_comp_indices=dict(net_to_comp_indices),
        two_pin_is_horiz=m.two_pin_is_horiz,
        repair_stats=repair_stats,
        dotted_counts=m.dotted_counts,
        promoted_boundary_flags=promoted_boundary_flags,
    )



def project_trace_to_schematic_grid(
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    router_version: Optional[str] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """
    Unified spatially-indexed O(N) projection of a traced (or stitched multi-tile)
    `GraphTraceResult` onto the LTspice 16-unit schematic grid with strict zero-false-short,
    zero-2pin-crossover, chirality-matched transistor placement, and zero-grid-split guarantees.

    Dispatches to Stage 2 Corridor-Guided Orthogonal A* Router (`project_trace_to_schematic_grid_v2`)
    when `router_version="v2"` or `RETROSCHEM_GRID_ROUTER=v2`; defaults to `"v1"`.
    """
    rver = (
        router_version.strip().lower()
        if router_version is not None
        else os.environ.get("RETROSCHEM_GRID_ROUTER", "v1").strip().lower()
    )
    if rver == "v2":
        return project_trace_to_schematic_grid_v2(
            trace=trace,
            comp_elements=comp_elements,
            components=components,
            net_flags=net_flags,
            ocr_tokens=ocr_tokens,
            px_to_sch=px_to_sch,
            seam_sch_bounds=seam_sch_bounds,
        )
    # 0. Grid-aligned IC geometry, 5+ pin coil spine tap fallback, 2-pin axes & transistor chirality
    for el, comp in zip(comp_elements, components):
        if not comp.custom_pins:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch)
    _attach_extra_ind_spine_taps(trace, comp_elements, components)
    tr_pins = _align_component_orientations_to_trace(
        trace, comp_elements, components, bind_transistor_fn=_bind_transistor_pins
    )

    # 1. Traced nets per pin, wire-track-first placement, pin collision resolution
    comp_pin_tnet = _assign_component_pin_nets(trace, comp_elements, components, tr_pins)
    seg_grid_map = _build_snapped_wire_tracks(trace.traced_segments, px_to_sch)
    _align_components_to_wire_tracks(trace, comp_elements, components, comp_pin_tnet, seg_grid_map, px_to_sch)
    _resolve_grid_pin_collisions(components, comp_pin_tnet)
    pins = _index_projected_pins(components, comp_pin_tnet)
    valid_proj_nets: Set[str] = set(pins.tnet_to_pin_coords.keys())
    if seam_sch_bounds is not None:
        sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
        net_sides: Dict[str, Set[str]] = defaultdict(set)
        for s in trace.traced_segments:
            if s.net_name in valid_proj_nets:
                continue
            gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
            for px, py in ((gx1, gy1), (gx2, gy2)):
                if sx_lo is not None and px <= sx_lo:
                    net_sides[s.net_name].add("L")
                if sx_hi is not None and px >= sx_hi:
                    net_sides[s.net_name].add("R")
                if sy_lo is not None and py <= sy_lo:
                    net_sides[s.net_name].add("T")
                if sy_hi is not None and py >= sy_hi:
                    net_sides[s.net_name].add("B")
        for net_nm, sides in net_sides.items():
            if len(sides) >= 2:
                valid_proj_nets.add(net_nm)

    # 2. Project wires, then connect pins and heal grid-quantization splits
    ic_world_boxes = _get_ic_world_boxes(components)
    wire_idx = _project_segments_onto_grid(
        trace, components, seg_grid_map, px_to_sch, pins, ic_world_boxes, valid_proj_nets
    )
    _reconnect_projected_net_wires(
        wires_by_net=wire_idx.wires_by_net,
        tnet_to_pin_coords=pins.tnet_to_pin_coords,
        pin_coord_to_side=pins.pin_coord_to_side,
        custom_connected_pin_coords=pins.custom_connected_pin_coords,
        conflicts_fn=wire_idx.conflicts,
        try_add_fn=wire_idx.try_add,
        outward_pin_coords=pins.outward_pin_coords,
    )

    # 3. Ground / net-flag / external-port labels (before pruning)
    all_net_flags = list(net_flags) + list(getattr(trace, "promoted_boundary_flags", ()) or ())
    emitter = _LabelEmitter()
    if (not components) or ("0" in valid_proj_nets):
        _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace, components, all_net_flags, comp_pin_tnet, ocr_tokens, px_to_sch,
        valid_proj_nets, wire_idx, pins, emitter,
    )

    # 4. Trim / enforce connectivity, straighten micro-elbows, then trim / enforce again
    accepted_wires, labels = _trim_and_enforce_connected(
        wire_idx.accepted_wires, emitter.labels, components, pins, seam_sch_bounds=seam_sch_bounds
    )
    accepted_wires = _straighten_pin_micro_elbows(
        accepted_wires,
        components=components,
        comp_pin_tnet=comp_pin_tnet,
        labels=labels,
        ic_world_boxes=ic_world_boxes,
        two_pin_bodies=pins.two_pin_bodies,
        pin_coord_to_tnet=pins.pin_coord_to_tnet,
        tnet_to_pin_coords=pins.tnet_to_pin_coords,
    )
    accepted_wires, labels = _trim_and_enforce_connected(
        accepted_wires, labels, components, pins, seam_sch_bounds=seam_sch_bounds
    )
    emitter.reset(labels)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pins.pin_coord_to_tnet)

    # 5. Topology verification: drop shorting labels, rejoin split nets, label floating custom pins
    point_to_net = _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)
    tnet_to_emit_name, safe_idx = _choose_emit_net_names(pins.tnet_to_pin_coords, emitter.labels, point_to_net)
    _label_split_net_clusters(tnet_to_emit_name, pins.tnet_to_pin_coords, point_to_net, emitter)
    if pins.custom_connected_pin_coords:
        _label_floating_custom_pins(accepted_wires, tnet_to_emit_name, safe_idx, pins, emitter)

    return sch_wires, sch_junctions, emitter.labels


def trace_and_project_schematic_topology(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    gnd_elements: List[DetectedElement],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    dotted_counts: Optional[Dict[str, int]] = None,
    tracer_version: Optional[str] = None,
    router_version: Optional[str] = None,
    cost_field: Optional[WireCostField] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel], GraphTraceResult]:
    """
    Run deterministic crossing-aware wire graph tracing and project onto the
    LTspice 16-unit schematic grid with a strict topology-preservation guarantee:
      1. Aligns component orientations (2-pin physical axes & 8-way transistor chirality).
      2. Never crosses 2-pin opposite-side pins, foreign pins, crossing wires, or IC interiors.
      3. Resolves accidental cross-net pin collisions on the 16-unit grid.
      4. Projects multi-pin ICs & hybrid op-amps onto grid-aligned `custom_bbox`/`custom_pins`.
      5. Enforces strict zero-dangling / component-anchored wires and verifies final topology.
    """
    all_elements = list(comp_elements) + list(gnd_elements)
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg,
        elements=all_elements,
        yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        gray=gray,
        bgr=bgr,
        external_ports=external_ports,
        seam_margins_px=seam_margins_px,
        core_bar_mask=core_bar_mask,
        dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks,
        dotted_counts=dotted_counts,
        tracer_version=tracer_version,
        cost_field=cost_field,
    )
    sch_wires, sch_junctions, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
        router_version=router_version,
    )
    return sch_wires, sch_junctions, labels, trace


__all__ = [
    "GraphTraceResult",
    "IcObstacle",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "UnionFind",
    "WireCostField",
    "attach_extra_ind_spine_taps",
    "build_analytical_wire_cost_field",
    "build_grid_aligned_ic_geometry",
    "detect_dotted_dashed_outlines",
    "enforce_strictly_connected_wires",
    "project_trace_to_schematic_grid",
    "project_trace_to_schematic_grid_v2",
    "trace_and_project_schematic_topology",
    "trace_pin_connectivity",
    "trace_pin_connectivity_v2",
]
