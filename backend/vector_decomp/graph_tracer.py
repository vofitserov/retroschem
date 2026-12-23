"""
Crossing-Aware Soft-Cost Wire Graph Tracer & Corridor-Guided CAD Router Facade.

Public facade over the V2 wire-tracing & schematic-routing modules:
  - `wire_schema.py`: canonical dataclasses (`TraceSegment`, `TracedJunction`,
    `TracedCrossing`, `PinTouch`, `GraphTraceResult`), component body masks,
    `WireCostField`, and analytical soft-cost field builder.
  - `wire_tracer_v2.py`: soft-cost 2-layer (H/V + Diag) pin-seeded graph tracer
    with automatic Stage 3 neural `wire_field.onnx` cost-field fusion.
  - `grid_placement.py`: component orientation & pin-to-touch binding, wire-track
    alignment, pin-collision resolution, `_GridWireIndex`, `_ElbowStraightener`,
    clean junction emission, and net labeling.
  - `grid_router_v2.py`: corridor-guided 2-layer orthogonal Steiner A* CAD router
    with bounded PathFinder rip-up-and-reroute and zero-short verification.
  - `ic_geometry.py`: grid-aligned multi-pin IC/op-amp synthesis & obstacle clipping.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.geometry import UnionFind
from ..models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from .grid_placement import (
    _ElbowStraightener,
    _GridWireIndex,
    _align_component_orientations_to_trace,
    _assign_2pin_along_world_axis,
    _assign_3pin_crystal_pins,
    _assign_touches_to_world_pins,
    _bind_transistor_pins,
    _build_snapped_wire_tracks,
    _emit_clean_same_net_junctions,
    _fast_indexed_point_to_net,
    enforce_strictly_connected_wires,
)
from .grid_router_v2 import project_trace_to_schematic_grid_v2
from .ic_geometry import (
    IcObstacle,
    _clip_seg_outside_2pin_bodies,
    _clip_seg_outside_ic_boxes,
    _get_ic_world_boxes,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
    build_grid_aligned_ic_geometry,
)
from .magnetic_grouping import (
    _attach_extra_ind_spine_taps,
    attach_extra_ind_spine_taps,
)
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import detect_dotted_dashed_outlines
from .wire_schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    _CroppedMask,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _build_component_body_masks,
    _extract_runs_from_axis_mask,
    build_analytical_wire_cost_field,
)
from .wire_tracer_v2 import (
    _build_comp_owner_image,
    trace_pin_connectivity_v2,
)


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
    Crossing-aware planar wire connectivity tracer operating directly in working
    image coordinates via Wire Tracer V2 (`trace_pin_connectivity_v2`) + Stage 3
    `wire_field.onnx` hybrid cost field.
    """
    _ = tracer_version  # V2 is the sole tracer; arg retained for signature compatibility.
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
    Project a traced `GraphTraceResult` onto the LTspice 16-unit schematic grid
    via the Stage 2 Corridor-Guided Orthogonal Steiner A* Router
    (`project_trace_to_schematic_grid_v2`).
    """
    _ = router_version  # V2 is the sole router; arg retained for signature compatibility.
    return project_trace_to_schematic_grid_v2(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
        bind_transistor_fn=_bind_transistor_pins,
    )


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
    Run V2 crossing-aware wire graph tracing and project onto the LTspice 16-unit
    schematic grid with strict topology-preservation and zero-short guarantees.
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
