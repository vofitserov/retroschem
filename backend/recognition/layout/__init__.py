"""CAD Schematic Grid Placement and Corridor-Guided Orthogonal Steiner A* Routing.

Strictly layered acyclic DAG inside ``backend/recognition/layout/``:
  - ``pin_binding`` (Layer 0): 2-pin axis/polarity alignment, 8-way transistor
    chirality + inline-pin binding, IC/crystal/axial+side/Hungarian pin assignment,
    and border-clipped partial component reconciliation.
  - ``planar`` (Layer 0): planar wire coalescing, ``_GridWireIndex``,
    ``enforce_strictly_connected_wires``, ``_emit_clean_same_net_junctions``,
    and ``_ElbowStraightener``.
  - ``placement`` (Layer 1 -> ``pin_binding``): wire-track clustering & alignment,
    collision/overlap separation, ``GridPlacementResult``, ``place_components_on_grid``,
    ``SchPt``.
  - ``astar`` (Layer 1 -> ``planar``): ``CorridorDistanceField``, 2-layer H/V
    occupancy grid, obstacle index, ``NetRouteSpec``, ``AStarRouteResult``,
    ``GridPt``, ``route_schematic_nets_astar``.
  - ``labels`` (Layer 2 -> ``planar``, ``placement``): ground, net-flag,
    split-cluster, and floating-custom-pin label emission + short filtering.
  - ``router`` (Layer 3 -> ``placement``, ``astar``, ``planar``, ``labels``):
    ``route_placed_components``, ``project_trace_to_schematic_grid``, and full
    backward-compatible re-exports.
"""

from __future__ import annotations

from .placement import (
    GridPlacementResult,
    SchPt,
    place_components_on_grid,
)
from .router import (
    AStarRouteResult,
    CorridorDistanceField,
    GridPt,
    NetRouteSpec,
    enforce_strictly_connected_wires,
    project_trace_to_schematic_grid,
    route_placed_components,
    route_schematic_nets_astar,
)

__all__ = [
    "AStarRouteResult",
    "CorridorDistanceField",
    "GridPlacementResult",
    "GridPt",
    "NetRouteSpec",
    "SchPt",
    "enforce_strictly_connected_wires",
    "place_components_on_grid",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_nets_astar",
]
