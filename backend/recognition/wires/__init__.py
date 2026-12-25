"""Modular crossing-aware wire recognition package (Stage 4 & Stage 5).

Covers Stage 4 (Neural Non-Wire Outlines) and Stage 5 (Wire Tracing) across the
``work_px`` pixel frame and downsampled ``wire_lattice`` grid.

Acyclic intra-package DAG:
  - ``schema``: wire data structures, constants, and lattice coordinate helpers
  - ``profiles``: declarative per-component-family ``ComponentWireProfile`` registry
  - ``repair``: non-wire outline result container, stroke-width estimation, 2D stipple detection
  - ``body_masks``: component body masks, pin exclusion, GND validation, blocking masks
  - ``hv_graph``: H/V axis stroke runs and 4-way crossing vs. junction classification
  - ``analytical_cost``: isolated Stage 5 analytical ``WireCostField`` builder
  - ``neural_outlines``: Stage 4 6-channel neural outline track & mask extraction (ONNX boundary)
  - ``neural_cost``: Stage 5 hybrid neural + analytical ``WireCostField`` fusion (ONNX boundary)
  - ``terminal_seeding``: pin, rim, ext_port, ground, net-flag, and border seeding
  - ``path_verifier``: 4-invariant candidate wire-path verifier
  - ``voronoi_kruskal``: 2-layer CSR graph, Voronoi Dijkstra, Kruskal MST, rescue passes
  - ``net_naming``: polyline coalescing, rail/ground net naming, port promotion, touches
  - ``tracer``: top-level ``trace_pin_connectivity`` orchestrator
"""

from __future__ import annotations

from . import repair
from .analytical_cost import build_analytical_wire_cost_field
from .profiles import (
    COMPONENT_WIRE_PROFILES,
    ComponentWireProfile,
    get_component_wire_profile,
    get_element_wire_profile,
)
from .repair import (
    DottedDashedResult,
    empty_dotted_dashed_result,
    estimate_wire_stroke_width,
    find_2d_stipple_dot_ids,
)
from .schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    compute_lattice_stride,
    lat_to_px,
    px_to_lat,
)
from .tracer import trace_pin_connectivity

__all__ = [
    "COMPONENT_WIRE_PROFILES",
    "ComponentWireProfile",
    "DottedDashedResult",
    "GraphTraceResult",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "WireCostField",
    "build_analytical_wire_cost_field",
    "compute_lattice_stride",
    "empty_dotted_dashed_result",
    "estimate_wire_stroke_width",
    "find_2d_stipple_dot_ids",
    "get_component_wire_profile",
    "get_element_wire_profile",
    "lat_to_px",
    "px_to_lat",
    "repair",
    "trace_pin_connectivity",
]
