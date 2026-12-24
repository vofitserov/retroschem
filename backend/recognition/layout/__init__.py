"""CAD Schematic Grid Placement and Corridor-Guided Orthogonal Steiner A* Routing.

Strictly separates pre-routing component placement (`placement.py`) from pure
obstacle-aware A* net routing, wire cleanup, junction dot emission, and net
labeling (`router.py`):
  - `placement`: `GridPlacementResult`, `place_components_on_grid`, `SchPt`
  - `router`: `NetRouteSpec`, `AStarRouteResult`, `GridPt`,
    `route_schematic_nets_astar`, `route_placed_components`,
    `project_trace_to_schematic_grid`, `enforce_strictly_connected_wires`
"""

from __future__ import annotations

from .placement import (
    GridPlacementResult,
    SchPt,
    place_components_on_grid,
)
from .router import (
    AStarRouteResult,
    GridPt,
    NetRouteSpec,
    enforce_strictly_connected_wires,
    project_trace_to_schematic_grid,
    route_placed_components,
    route_schematic_nets_astar,
)

__all__ = [
    "AStarRouteResult",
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
