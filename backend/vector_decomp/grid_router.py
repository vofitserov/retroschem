"""Backward-compatible re-export facade for the Corridor-Guided Orthogonal Steiner A* Router.

Canonical implementations now live under `backend.recognition.layout`:
  - Pure Steiner A* routing, wire cleanup, junction & label emission:
    `backend.recognition.layout.router`
  - Pre-routing component placement mutations (`_reconcile_partial_border_components`,
    `_separate_overlapping_2pin_bodies`):
    `backend.recognition.layout.placement`
"""

from __future__ import annotations

from backend.recognition.layout.placement import (
    _reconcile_partial_border_components,
    _separate_overlapping_2pin_bodies,
)
from backend.recognition.layout.router import (
    AStarRouteResult,
    GridPt,
    NetRouteSpec,
    SchPt,
    _AXIS_H,
    _AXIS_V,
    _CorridorField,
    _DIR_TO_VEC,
    _OPPOSITE_DIR,
    _ObstacleMap,
    _RouterOccupancy,
    _astar_connect_to_terminal,
    _build_net_route_specs,
    _collect_pin_outward_sides_and_soft_interiors,
    _compute_net_bbox_g,
    _nudge_anchor_off_obstacles,
    _pin_exit_penalty,
    _project_wire_only_fallback,
    _pt_to_orth_seg_dist,
    _route_single_net_steiner,
    _split_global_rail_into_spatial_clusters,
    _step_dir_label,
    _to_grid,
    _to_sch,
    _verify_zero_cross_net_shorts,
    project_trace_to_schematic_grid,
    route_placed_components,
    route_schematic_nets_astar,
)

__all__ = [
    "AStarRouteResult",
    "GridPt",
    "NetRouteSpec",
    "SchPt",
    "_AXIS_H",
    "_AXIS_V",
    "_CorridorField",
    "_DIR_TO_VEC",
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_astar_connect_to_terminal",
    "_build_net_route_specs",
    "_collect_pin_outward_sides_and_soft_interiors",
    "_compute_net_bbox_g",
    "_nudge_anchor_off_obstacles",
    "_pin_exit_penalty",
    "_project_wire_only_fallback",
    "_pt_to_orth_seg_dist",
    "_reconcile_partial_border_components",
    "_route_single_net_steiner",
    "_separate_overlapping_2pin_bodies",
    "_split_global_rail_into_spatial_clusters",
    "_step_dir_label",
    "_to_grid",
    "_to_sch",
    "_verify_zero_cross_net_shorts",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_nets_astar",
]
