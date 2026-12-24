"""Modular crossing-aware wire recognition package.

Acyclic intra-package DAG:
  - ``schema``: wire data structures, constants, and lattice coordinate helpers
  - ``body_masks``: component body masks, pin exclusion, GND validation, blocking masks
  - ``hv_graph``: H/V axis stroke runs and 4-way crossing vs. junction classification
  - ``analytical_cost``: isolated Stage-1 analytical ``WireCostField`` builder
  - ``terminal_seeding``: pin, rim, ext_port, ground, net-flag, and border seeding
  - ``path_verifier``: 4-invariant candidate wire-path verifier
  - ``voronoi_kruskal``: 2-layer CSR graph, Voronoi Dijkstra, Kruskal MST, rescue passes
  - ``net_naming``: polyline coalescing, rail/ground net naming, port promotion, touches
  - ``tracer``: top-level ``trace_pin_connectivity`` orchestrator
"""

from __future__ import annotations

from .analytical_cost import build_analytical_wire_cost_field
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
    "GraphTraceResult",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "WireCostField",
    "build_analytical_wire_cost_field",
    "compute_lattice_stride",
    "lat_to_px",
    "px_to_lat",
    "trace_pin_connectivity",
]
