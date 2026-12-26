"""CAD schematic grid placement and corridor-guided orthogonal Steiner A* routing package.

Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Package Exports).
Re-exports the public placement and routing API from the strictly layered acyclic
DAG inside ``backend/recognition/layout/``:
  - ``pin_binding`` (Layer 0): 2-pin axis/polarity alignment, 8-way transistor
    chirality + inline-pin binding, IC/crystal/axial+side/Hungarian pin assignment,
    and border-clipped partial component reconciliation.
  - ``planar`` (Layer 0): planar wire coalescing, axis-unified ``_GridWireIndex``,
    ``enforce_strictly_connected_wires``, and ``_emit_clean_same_net_junctions``.
  - ``diode_bridge`` (Layer 0): full-wave diode bridge detection, snubber cap
    pairing, and canonical planar 2x2 LTspice-native placement.
  - ``placement`` (Layer 1 -> ``pin_binding``, ``diode_bridge``): wire-track
    clustering & alignment, collision/overlap separation, pin outward-side/axis
    indexing, ``GridPlacementResult``, ``place_components_on_grid``, ``SchPt``.
  - ``grid_index`` (Layer 1 -> ``planar``): ``CorridorDistanceField``,
    ``_ObstacleMap``, and axis-unified 2-layer (H/V) ``_RouterOccupancy``.
  - ``astar`` (Layer 2 -> ``planar``, ``grid_index``): ``NetRouteSpec``,
    ``AStarRouteResult``, ``_AStarConfig``, ``_HistoryPenalties``,
    ``route_schematic_nets_astar``.
  - ``cleanup`` (Layer 2 -> ``planar``, ``placement``): conflict-free post-routing
    micro-elbow & Z-dogleg ``_ElbowStraightener``.
  - ``labels`` (Layer 2 -> ``planar``, ``placement``): ground, net-flag,
    split-cluster, and floating-custom-pin label emission + short filtering.
  - ``router`` (Layer 3 -> ``placement``, ``planar``, ``grid_index``, ``astar``,
    ``cleanup``, ``labels``): global-rail clustering, ``route_placed_components``,
    ``project_trace_to_schematic_grid``, and full backward-compatible re-exports.
"""

from __future__ import annotations

from .diode_bridge import (
    DiodeBridgeGroup,
    find_diode_bridges,
    layout_diode_bridges,
)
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
    "DiodeBridgeGroup",
    "GridPlacementResult",
    "GridPt",
    "NetRouteSpec",
    "SchPt",
    "enforce_strictly_connected_wires",
    "find_diode_bridges",
    "layout_diode_bridges",
    "place_components_on_grid",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_nets_astar",
]
