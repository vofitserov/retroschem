"""
Crossing-Aware Soft-Cost Wire Graph Tracer & Corridor-Guided CAD Router Facade.

Public backward-compatible facade over the wire-tracing & schematic-routing modules:
  - ``backend/recognition/wires/``: canonical wire schema dataclasses
    (``TraceSegment``, ``TracedJunction``, ``TracedCrossing``, ``PinTouch``,
    ``GraphTraceResult``, ``WireCostField``), component body masks, H/V crossing
    priors, Stage-1 analytical soft-cost field builder, and soft-cost 2-layer
    pin-seeded graph tracer (``trace_pin_connectivity``).
  - ``grid_placement.py``: component orientation & pin-to-touch binding, wire-track
    alignment, pin-collision resolution, ``_GridWireIndex``, ``_ElbowStraightener``,
    clean junction emission, and net labeling.
  - ``grid_router.py``: corridor-guided 2-layer orthogonal Steiner A* CAD router
    with bounded PathFinder rip-up-and-reroute and zero-short verification.
  - ``ic_geometry.py``: grid-aligned multi-pin IC/op-amp synthesis & obstacle clipping.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.geometry import UnionFind
from ..models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from ..recognition.wires.analytical_cost import build_analytical_wire_cost_field
from ..recognition.wires.body_masks import (
    _CroppedMask,
    _build_comp_owner_image,
    _build_component_body_masks,
)
from ..recognition.wires.hv_graph import _extract_runs_from_axis_mask
from ..recognition.wires.schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
)
from ..recognition.wires.tracer import trace_pin_connectivity as _trace_pin_connectivity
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
from .grid_router import project_trace_to_schematic_grid as _project_trace_to_schematic_grid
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
    cost_field: Optional[WireCostField] = None,
    detect_dotted_fn: Optional[Callable[..., Any]] = None,
) -> GraphTraceResult:
    """Crossing-aware planar wire connectivity tracer operating in working image coordinates
    via ``backend.recognition.wires.tracer.trace_pin_connectivity``.
    """
    return _trace_pin_connectivity(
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
        detect_dotted_fn=detect_dotted_fn,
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
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Project a traced ``GraphTraceResult`` onto the LTspice 16-unit schematic grid
    via the Corridor-Guided Orthogonal Steiner A* Router (``grid_router``).
    """
    return _project_trace_to_schematic_grid(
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
    cost_field: Optional[WireCostField] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel], GraphTraceResult]:
    """Run crossing-aware wire graph tracing and project onto the LTspice 16-unit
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
    "enforce_strictly_connected_wires",
    "project_trace_to_schematic_grid",
    "trace_and_project_schematic_topology",
    "trace_pin_connectivity",
]
