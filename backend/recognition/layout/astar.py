"""Corridor-guided 2-layer (H/V) orthogonal Steiner A* router & PathFinder rip-up.

Layer 1 of ``backend.recognition.layout`` (depends ONLY on ``planar``):
  - Public routing specs & results (``NetRouteSpec``, ``AStarRouteResult``, ``GridPt``)
  - Exact Manhattan corridor distance field (``CorridorDistanceField`` / ``_CorridorField``)
  - Static grid obstacle map (``_ObstacleMap``) and 2-layer (H/V) unit-edge occupancy
    grid with O(|route|) rip-up & restore (``_RouterOccupancy``)
  - Multi-source single-target orthogonal A* (``_astar_connect_to_terminal``),
    per-net Steiner tree routing (``_route_single_net_steiner``), bounded PathFinder
    rip-up-and-reroute orchestrator (``route_schematic_nets_astar``), and spatial
    global-rail clustering helpers (``_nudge_anchor_off_obstacles``,
    ``_pt_to_orth_seg_dist``, ``_split_global_rail_into_spatial_clusters``)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_cdt

from backend.common.geometry import UnionFind
from backend.vector_decomp.ic_geometry import (
    IcObstacle,
    _ic_obstacle_horiz_span,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
)
from backend.vintage_library import GRID_SIZE

from .planar import SchPt, _merge_1d_intervals


GridPt = Tuple[int, int]  # Integer grid indices (gx, gy) where sch_x = gx * step

_AXIS_H = 0
_AXIS_V = 1
_DIR_TO_VEC: Dict[str, Tuple[int, int]] = {
    "L": (-1, 0),
    "R": (1, 0),
    "T": (0, -1),
    "B": (0, 1),
}
_OPPOSITE_DIR: Dict[str, str] = {"L": "R", "R": "L", "T": "B", "B": "T"}


# ---------------------------------------------------------------------------
# Public Dataclasses for Direct Router Unit Testing & Full-Sheet Reuse
# ---------------------------------------------------------------------------

@dataclass
class NetRouteSpec:
    """Routing specification for one electrical net (or one spatial cluster of a global rail)."""

    net_name: str
    terminals: List[SchPt]
    corridor_segs: List[Tuple[int, int, int, int]] = field(default_factory=list)
    pin_sides: Dict[SchPt, str] = field(default_factory=dict)
    ic_pin_pts: Set[SchPt] = field(default_factory=set)
    is_global_rail: bool = False


@dataclass
class AStarRouteResult:
    """Output of `route_schematic_nets_astar(...)`."""

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = field(default_factory=dict)
    accepted_wires: List[Tuple[int, int, int, int, str]] = field(default_factory=list)
    unrouted_nets: Set[str] = field(default_factory=set)
    unrouted_terminals: Dict[str, List[SchPt]] = field(default_factory=dict)
    ripped_up_count: int = 0
    reroute_passes: int = 0
    per_net_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Corridor Distance Field Helper (Exact Grid-Space Manhattan Distance)
# ---------------------------------------------------------------------------

class CorridorDistanceField:
    """
    Fast O(1) Manhattan distance lookup `dist(gx, gy)` to a net's projected corridor guide
    segments within a bounded grid box, backed by C-compiled `distance_transform_cdt`
    (with automatic segment-distance fallback for giant sparse bounding boxes).
    """

    _MAX_DENSE_CELLS = 160_000

    def __init__(
        self,
        corridor_segs_g: Sequence[Tuple[int, int, int, int]],
        min_gx: int,
        min_gy: int,
        max_gx: int,
        max_gy: int,
        *,
        clamp: int = 6,
        weight: float = 1.6,
        off_corridor_base: float = 5.0,
    ) -> None:
        self.min_gx = min_gx
        self.min_gy = min_gy
        self.max_gx = max_gx
        self.max_gy = max_gy
        self.w = max_gx - min_gx + 1
        self.h = max_gy - min_gy + 1
        self.clamp = clamp
        self.weight = weight
        self.off_corridor_base = off_corridor_base
        self.has_guide = bool(corridor_segs_g) and (weight > 0.0 or off_corridor_base > 0.0)
        self._table: Optional[List[float]] = None
        self._segs_g: List[Tuple[int, int, int, int]] = []
        self.h_edges: Set[GridPt] = set()
        self.v_edges: Set[GridPt] = set()

        if not self.has_guide:
            return

        clipped = self._clip_corridor_segments(corridor_segs_g, min_gx, min_gy, max_gx, max_gy, clamp + 2)
        if not clipped:
            self.has_guide = False
            return

        self._segs_g = clipped
        if self.w * self.h <= self._MAX_DENSE_CELLS:
            if not self._build_dense_distance_table(clipped):
                self.has_guide = False

    def _clip_corridor_segments(
        self,
        corridor_segs_g: Sequence[Tuple[int, int, int, int]],
        min_gx: int,
        min_gy: int,
        max_gx: int,
        max_gy: int,
        pad: int,
    ) -> List[Tuple[int, int, int, int]]:
        """Filter segments intersecting/near the search box and index exact H/V corridor edges."""
        clipped: List[Tuple[int, int, int, int]] = []
        h_edges = self.h_edges
        v_edges = self.v_edges
        for x1, y1, x2, y2 in corridor_segs_g:
            lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
            lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
            if hi_x < min_gx - pad or lo_x > max_gx + pad or hi_y < min_gy - pad or lo_y > max_gy + pad:
                continue
            clipped.append((lo_x, lo_y, hi_x, hi_y))
            if lo_y == hi_y and min_gy <= lo_y <= max_gy:
                for gx in range(max(min_gx, lo_x), min(max_gx, hi_x)):
                    h_edges.add((gx, lo_y))
            elif lo_x == hi_x and min_gx <= lo_x <= max_gx:
                for gy in range(max(min_gy, lo_y), min(max_gy, hi_y)):
                    v_edges.add((lo_x, gy))
        return clipped

    def _build_dense_distance_table(self, clipped: Sequence[Tuple[int, int, int, int]]) -> bool:
        """Rasterize clipped corridor segments and compute O(1) clamped Manhattan cost table."""
        min_gx, min_gy, max_gx, max_gy = self.min_gx, self.min_gy, self.max_gx, self.max_gy
        mask = np.ones((self.h, self.w), dtype=np.uint8)
        any_on = False
        for lo_x, lo_y, hi_x, hi_y in clipped:
            if lo_y == hi_y:
                if min_gy <= lo_y <= max_gy:
                    c0 = max(min_gx, lo_x) - min_gx
                    c1 = min(max_gx, hi_x) - min_gx
                    if c1 >= c0:
                        mask[lo_y - min_gy, c0 : c1 + 1] = 0
                        any_on = True
            elif lo_x == hi_x:
                if min_gx <= lo_x <= max_gx:
                    r0 = max(min_gy, lo_y) - min_gy
                    r1 = min(max_gy, hi_y) - min_gy
                    if r1 >= r0:
                        mask[r0 : r1 + 1, lo_x - min_gx] = 0
                        any_on = True
            else:
                steps = max(abs(hi_x - lo_x), abs(hi_y - lo_y), 1)
                for k in range(steps + 1):
                    gx = int(round(lo_x + (hi_x - lo_x) * (k / steps)))
                    gy = int(round(lo_y + (hi_y - lo_y) * (k / steps)))
                    if min_gx <= gx <= max_gx and min_gy <= gy <= max_gy:
                        mask[gy - min_gy, gx - min_gx] = 0
                        any_on = True
        if not any_on:
            return False
        dt = distance_transform_cdt(mask, metric="taxicab")
        np.minimum(dt, self.clamp, out=dt)
        cost_arr = dt.astype(np.float64) * self.weight
        if self.off_corridor_base > 0.0:
            cost_arr[dt > 0] += self.off_corridor_base
        self._table = cost_arr.ravel().tolist()
        return True

    def cost_at_idx(self, cell_idx: int, gx: int, gy: int) -> float:
        """Corridor deviation penalty at grid point `(gx, gy)` (O(1) when dense table is active)."""
        if not self.has_guide:
            return 0.0
        tbl = self._table
        if tbl is not None:
            return tbl[cell_idx]
        best = self.clamp
        for lo_x, lo_y, hi_x, hi_y in self._segs_g:
            dx = (lo_x - gx) if gx < lo_x else ((gx - hi_x) if gx > hi_x else 0)
            dy = (lo_y - gy) if gy < lo_y else ((gy - hi_y) if gy > hi_y else 0)
            d = dx + dy
            if d < best:
                best = d
                if best == 0:
                    return 0.0
        return (self.off_corridor_base + best * self.weight) if best > 0 else 0.0


_CorridorField = CorridorDistanceField


# ---------------------------------------------------------------------------
# 2-Layer (H/V) Occupancy Grid + Obstacle Index + Steiner A*
# ---------------------------------------------------------------------------

def _to_grid(pt: SchPt, step: int) -> GridPt:
    return (int(round(pt[0] / float(step))), int(round(pt[1] / float(step))))


def _to_sch(pt: GridPt, step: int) -> SchPt:
    return (pt[0] * step, pt[1] * step)


class _ObstacleMap:
    """Precomputed static grid obstacles (IC boxes, magnetic cores, 2-pin bodies, soft interiors)."""

    def __init__(
        self,
        ic_world_boxes: Sequence[IcObstacle],
        h_bodies_by_y: Dict[int, List[Tuple[int, int]]],
        v_bodies_by_x: Dict[int, List[Tuple[int, int]]],
        *,
        step: int = GRID_SIZE,
        comp_soft_interior_pts: Optional[Set[GridPt]] = None,
        pin_coord_to_tnet: Optional[Dict[SchPt, str]] = None,
        pin_sides: Optional[Dict[SchPt, str]] = None,
    ) -> None:
        self.step = step
        self.hard_pts: Set[GridPt] = set()
        self.hard_h: Set[GridPt] = set()  # Unit H-edge (gx, gy) -- (gx+1, gy)
        self.hard_v: Set[GridPt] = set()  # Unit V-edge (gx, gy) -- (gx, gy+1)
        self.ic_wall_h: Set[GridPt] = set()
        self.ic_wall_v: Set[GridPt] = set()
        self.body_interior_pts: Set[GridPt] = set()
        self.soft_interior_pts: Set[GridPt] = set(comp_soft_interior_pts) if comp_soft_interior_pts else set()
        # Per-net escape exceptions when a component's own sloped-wall pin (e.g. triangular op-amp)
        # snaps 1..8u inside the continuous polygon boundary due to 16u grid quantization.
        self.pin_escape_pts: Dict[str, Set[GridPt]] = defaultdict(set)
        self.pin_escape_h: Dict[str, Set[GridPt]] = defaultdict(set)
        self.pin_escape_v: Dict[str, Set[GridPt]] = defaultdict(set)

        self._populate_ic_obstacles(ic_world_boxes, step)
        self._populate_body_obstacles(h_bodies_by_y, v_bodies_by_x, step)
        if pin_coord_to_tnet:
            self._populate_pin_escapes(pin_coord_to_tnet, pin_sides or {}, step)

    def _populate_ic_obstacles(self, ic_world_boxes: Sequence[IcObstacle], step: int) -> None:
        """Precompute exact blocked points & unit edges for IC / op-amp / magnetic-core obstacles."""
        for box in ic_world_boxes:
            ix0, iy0, ix1, iy1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            gx0 = int(math.floor(ix0 / float(step)))
            gx1 = int(math.ceil(ix1 / float(step)))
            gy0 = int(math.floor(iy0 / float(step)))
            gy1 = int(math.ceil(iy1 / float(step)))
            single_box = (box,)
            for gy in range(gy0, gy1 + 1):
                sy = gy * step
                sp_h = _ic_obstacle_horiz_span(box, sy)
                if sp_h is not None:
                    for gx in range(gx0, gx1 + 1):
                        if sp_h[0] < gx * step < sp_h[1]:
                            self.hard_pts.add((gx, gy))
                for gx in range(gx0, gx1):
                    sx = gx * step
                    if _seg_hits_ic_interior(sx, sy, sx + step, sy, single_box):
                        self.hard_h.add((gx, gy))
                    elif (sy == iy0 or sy == iy1) and ix0 <= sx and (sx + step) <= ix1:
                        self.ic_wall_h.add((gx, gy))
            for gx in range(gx0, gx1 + 1):
                sx = gx * step
                for gy in range(gy0, gy1):
                    sy = gy * step
                    if _seg_hits_ic_interior(sx, sy, sx, sy + step, single_box):
                        self.hard_v.add((gx, gy))
                    elif (sx == ix0 or sx == ix1) and iy0 <= sy and (sy + step) <= iy1:
                        self.ic_wall_v.add((gx, gy))

    def _populate_body_obstacles(
        self,
        h_bodies_by_y: Dict[int, List[Tuple[int, int]]],
        v_bodies_by_x: Dict[int, List[Tuple[int, int]]],
        step: int,
    ) -> None:
        """Precompute collinear-blocked edges AND interior spine points for 2-pin component bodies."""
        for y, spans in h_bodies_by_y.items():
            gy = int(round(y / float(step)))
            for blo, bhi in spans:
                g_lo = int(round(blo / float(step)))
                g_hi = int(round(bhi / float(step)))
                if g_hi <= g_lo:
                    continue
                for gx in range(g_lo, g_hi):
                    self.hard_h.add((gx, gy))
                for gx in range(g_lo + 1, g_hi):
                    self.body_interior_pts.add((gx, gy))

        for x, spans in v_bodies_by_x.items():
            gx = int(round(x / float(step)))
            for blo, bhi in spans:
                g_lo = int(round(blo / float(step)))
                g_hi = int(round(bhi / float(step)))
                if g_hi <= g_lo:
                    continue
                for gy in range(g_lo, g_hi):
                    self.hard_v.add((gx, gy))
                for gy in range(g_lo + 1, g_hi):
                    self.body_interior_pts.add((gx, gy))

    def _populate_pin_escapes(
        self,
        pin_coord_to_tnet: Dict[SchPt, str],
        sides_map: Dict[SchPt, str],
        step: int,
    ) -> None:
        """Allow real component pins quantized near sloped walls to escape strictly on their own net."""
        for pt, net_nm in pin_coord_to_tnet.items():
            if not net_nm or net_nm.startswith("__NC_"):
                continue
            gpt = _to_grid(pt, step)
            sd = sides_map.get(pt)
            dirs_to_try: List[Tuple[int, int]] = [_DIR_TO_VEC[sd]] if sd in _DIR_TO_VEC else []
            if gpt in self.hard_pts:
                self.pin_escape_pts[net_nm].add(gpt)
                if not dirs_to_try:
                    dirs_to_try = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                for dx, dy in dirs_to_try:
                    cx, cy = gpt
                    for _step_i in range(2):
                        nx, ny = cx + dx, cy + dy
                        if dy == 0:
                            self.pin_escape_h[net_nm].add((min(cx, nx), cy))
                        else:
                            self.pin_escape_v[net_nm].add((cx, min(cy, ny)))
                        if (nx, ny) not in self.hard_pts:
                            break
                        self.pin_escape_pts[net_nm].add((nx, ny))
                        cx, cy = nx, ny
            elif dirs_to_try:
                dx, dy = dirs_to_try[0]
                nx, ny = gpt[0] + dx, gpt[1] + dy
                if (nx, ny) not in self.hard_pts:
                    if dy == 0 and (min(gpt[0], nx), gpt[1]) in self.hard_h:
                        self.pin_escape_h[net_nm].add((min(gpt[0], nx), gpt[1]))
                    elif dx == 0 and (gpt[0], min(gpt[1], ny)) in self.hard_v:
                        self.pin_escape_v[net_nm].add((gpt[0], min(gpt[1], ny)))


class _RouterOccupancy:
    """
    Exact 2-layer (H/V) unit-edge occupancy index guaranteeing zero cross-net shorts.

    Tracks unit H/V edges per `route_id` (and electrical `net_name`) plus per-vertex H/V
    incident edge counts per net, enabling O(1) checks for:
      - Collinear foreign overlap
      - Pure perpendicular crossing (foreign net has degree 2 on the perpendicular axis,
        degree 0 on the parallel axis, and no terminal/pin at the vertex)
      - Incremental `commit_route` and `rip_up_route` for PathFinder rip-up-and-reroute.
    """

    def __init__(self, terminal_owner: Dict[GridPt, str]) -> None:
        self.terminal_owner: Dict[GridPt, str] = dict(terminal_owner)
        # Edge -> electrical net_name and set of route_ids using this unit edge
        self.h_edge_owner: Dict[GridPt, str] = {}
        self.v_edge_owner: Dict[GridPt, str] = {}
        self.h_edge_routes: Dict[GridPt, Set[int]] = defaultdict(set)
        self.v_edge_routes: Dict[GridPt, Set[int]] = defaultdict(set)
        # Per-vertex incident edge counts per electrical net: pt -> {net_name: 1|2}
        self.h_node_deg: Dict[GridPt, Dict[str, int]] = defaultdict(dict)
        self.v_node_deg: Dict[GridPt, Dict[str, int]] = defaultdict(dict)
        # Per-route stored unit edges for O(|route|) rip-up and snapshot/restore
        self.route_h_edges: Dict[int, Set[GridPt]] = defaultdict(set)
        self.route_v_edges: Dict[int, Set[GridPt]] = defaultdict(set)
        self.route_net: Dict[int, str] = {}

    def _inc_node_deg(self, deg_map: Dict[GridPt, Dict[str, int]], pt: GridPt, net_name: str) -> None:
        d = deg_map[pt]
        d[net_name] = d.get(net_name, 0) + 1

    def _dec_node_deg(self, deg_map: Dict[GridPt, Dict[str, int]], pt: GridPt, net_name: str) -> None:
        d = deg_map.get(pt)
        if not d:
            return
        nv = d.get(net_name, 0) - 1
        if nv <= 0:
            d.pop(net_name, None)
            if not d:
                deg_map.pop(pt, None)
        else:
            d[net_name] = nv

    def add_unit_edge(self, route_id: int, net_name: str, axis: int, edge: GridPt) -> None:
        self.route_net[route_id] = net_name
        if axis == _AXIS_H:
            if edge in self.route_h_edges[route_id]:
                return
            self.route_h_edges[route_id].add(edge)
            routes = self.h_edge_routes[edge]
            was_empty = not routes
            routes.add(route_id)
            if was_empty:
                self.h_edge_owner[edge] = net_name
                gx, gy = edge
                self._inc_node_deg(self.h_node_deg, (gx, gy), net_name)
                self._inc_node_deg(self.h_node_deg, (gx + 1, gy), net_name)
        else:
            if edge in self.route_v_edges[route_id]:
                return
            self.route_v_edges[route_id].add(edge)
            routes = self.v_edge_routes[edge]
            was_empty = not routes
            routes.add(route_id)
            if was_empty:
                self.v_edge_owner[edge] = net_name
                gx, gy = edge
                self._inc_node_deg(self.v_node_deg, (gx, gy), net_name)
                self._inc_node_deg(self.v_node_deg, (gx, gy + 1), net_name)

    def commit_path(self, route_id: int, net_name: str, pts: Sequence[GridPt]) -> None:
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if y1 == y2 and abs(x2 - x1) == 1:
                self.add_unit_edge(route_id, net_name, _AXIS_H, (min(x1, x2), y1))
            elif x1 == x2 and abs(y2 - y1) == 1:
                self.add_unit_edge(route_id, net_name, _AXIS_V, (x1, min(y1, y2)))

    def rip_up_route(self, route_id: int) -> Tuple[Set[GridPt], Set[GridPt]]:
        """Remove all unit edges owned by `route_id`; returns `(old_h, old_v)` for rollback."""
        net_name = self.route_net.get(route_id, "")
        old_h = set(self.route_h_edges.pop(route_id, ()))
        old_v = set(self.route_v_edges.pop(route_id, ()))
        for edge in old_h:
            routes = self.h_edge_routes.get(edge)
            if routes is not None:
                routes.discard(route_id)
                if not routes:
                    self.h_edge_routes.pop(edge, None)
                    owner = self.h_edge_owner.pop(edge, net_name)
                    gx, gy = edge
                    self._dec_node_deg(self.h_node_deg, (gx, gy), owner)
                    self._dec_node_deg(self.h_node_deg, (gx + 1, gy), owner)
        for edge in old_v:
            routes = self.v_edge_routes.get(edge)
            if routes is not None:
                routes.discard(route_id)
                if not routes:
                    self.v_edge_routes.pop(edge, None)
                    owner = self.v_edge_owner.pop(edge, net_name)
                    gx, gy = edge
                    self._dec_node_deg(self.v_node_deg, (gx, gy), owner)
                    self._dec_node_deg(self.v_node_deg, (gx, gy + 1), owner)
        return old_h, old_v

    def restore_route(self, route_id: int, net_name: str, h_edges: Iterable[GridPt], v_edges: Iterable[GridPt]) -> None:
        for e in h_edges:
            self.add_unit_edge(route_id, net_name, _AXIS_H, e)
        for e in v_edges:
            self.add_unit_edge(route_id, net_name, _AXIS_V, e)

    def has_foreign_wire(self, pt: GridPt, net_name: str) -> bool:
        hd = self.h_node_deg.get(pt)
        if hd:
            for m in hd:
                if m != net_name:
                    return True
        vd = self.v_node_deg.get(pt)
        if vd:
            for m in vd:
                if m != net_name:
                    return True
        return False

    def is_pure_foreign_crossing(self, pt: GridPt, net_name: str, move_axis: int) -> bool:
        """
        True iff `pt` carries ONLY a straight perpendicular pass-through wire of a foreign
        net (degree 2 on `1 - move_axis`, degree 0 on `move_axis`, no same-net wire on
        `1 - move_axis`, and no terminal/pin at `pt`).
        """
        if pt in self.terminal_owner:
            return False
        hd = self.h_node_deg.get(pt)
        vd = self.v_node_deg.get(pt)
        if move_axis == _AXIS_H:
            # Crossing a foreign V wire horizontally: must have NO foreign H wire and ONLY deg-2 foreign V wire
            if hd:
                for m in hd:
                    if m != net_name:
                        return False
            if not vd:
                return False
            has_foreign_v = False
            for m, deg in vd.items():
                if m == net_name:
                    return False
                if deg != 2:
                    return False
                has_foreign_v = True
            return has_foreign_v
        else:
            # Crossing a foreign H wire vertically: must have NO foreign V wire and ONLY deg-2 foreign H wire
            if vd:
                for m in vd:
                    if m != net_name:
                        return False
            if not hd:
                return False
            has_foreign_h = False
            for m, deg in hd.items():
                if m == net_name:
                    return False
                if deg != 2:
                    return False
                has_foreign_h = True
            return has_foreign_h

    def blocking_routes_along_path(self, pts: Sequence[GridPt], net_name: str) -> Tuple[Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
        """
        Inspect a congestion-mode path `pts` and return:
          - `blocking_route_ids`: foreign route_ids whose wires were illegally overlapped/cornered
          - `contested_edges`: `[(axis, edge), ...]`
          - `contested_pts`: `[pt, ...]`
        """
        blockers: Set[int] = set()
        contested_edges: List[Tuple[int, GridPt]] = []
        contested_pts: List[GridPt] = []

        for idx, ((x1, y1), (x2, y2)) in enumerate(zip(pts, pts[1:])):
            axis = _AXIS_H if y1 == y2 else _AXIS_V
            edge = (min(x1, x2), y1) if axis == _AXIS_H else (x1, min(y1, y2))
            if axis == _AXIS_H:
                owner = self.h_edge_owner.get(edge)
                if owner is not None and owner != net_name:
                    blockers.update(self.h_edge_routes.get(edge, ()))
                    contested_edges.append((_AXIS_H, edge))
            else:
                owner = self.v_edge_owner.get(edge)
                if owner is not None and owner != net_name:
                    blockers.update(self.v_edge_routes.get(edge, ()))
                    contested_edges.append((_AXIS_V, edge))

            # Check interior bend or endpoint conflict on `(x2, y2)`
            v = (x2, y2)
            is_end = idx == len(pts) - 2
            turns_here = False
            if not is_end:
                nx, ny = pts[idx + 2]
                nxt_axis = _AXIS_H if ny == y2 else _AXIS_V
                turns_here = nxt_axis != axis
            if self.has_foreign_wire(v, net_name):
                if is_end or turns_here or not self.is_pure_foreign_crossing(v, net_name, axis):
                    contested_pts.append(v)
                    for e_h in ((v[0] - 1, v[1]), (v[0], v[1])):
                        if self.h_edge_owner.get(e_h) not in (None, net_name):
                            blockers.update(self.h_edge_routes.get(e_h, ()))
                    for e_v in ((v[0], v[1] - 1), (v[0], v[1])):
                        if self.v_edge_owner.get(e_v) not in (None, net_name):
                            blockers.update(self.v_edge_routes.get(e_v, ()))
        return blockers, contested_edges, contested_pts

    def valid_tree_nodes(self, route_id: int, net_name: str, connected_terminals: Iterable[GridPt]) -> Set[GridPt]:
        """All grid vertices currently on `route_id`'s Steiner tree where a new branch may safely attach."""
        pts: Set[GridPt] = set()
        for t in connected_terminals:
            if not self.has_foreign_wire(t, net_name):
                pts.add(t)
        for gx, gy in self.route_h_edges.get(route_id, ()):
            for p in ((gx, gy), (gx + 1, gy)):
                if not self.has_foreign_wire(p, net_name):
                    pts.add(p)
        for gx, gy in self.route_v_edges.get(route_id, ()):
            for p in ((gx, gy), (gx, gy + 1)):
                if not self.has_foreign_wire(p, net_name):
                    pts.add(p)
        return pts

    def export_coalesced_wires(self, step: int) -> Tuple[Dict[str, List[Tuple[int, int, int, int]]], List[Tuple[int, int, int, int, str]]]:
        """Merge collinear unit edges per electrical net into maximal clean schematic segments."""
        h_by_net_y: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
        v_by_net_x: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
        for (gx, gy), net_name in self.h_edge_owner.items():
            h_by_net_y[net_name][gy * step].append((gx * step, (gx + 1) * step))
        for (gx, gy), net_name in self.v_edge_owner.items():
            v_by_net_x[net_name][gx * step].append((gy * step, (gy + 1) * step))

        wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        accepted_wires: List[Tuple[int, int, int, int, str]] = []
        for net_name in sorted(set(h_by_net_y.keys()) | set(v_by_net_x.keys())):
            for y, ivals in sorted(h_by_net_y.get(net_name, {}).items()):
                for c0, c1 in _merge_1d_intervals(ivals):
                    wires_by_net[net_name].append((c0, y, c1, y))
                    accepted_wires.append((c0, y, c1, y, net_name))
            for x, ivals in sorted(v_by_net_x.get(net_name, {}).items()):
                for c0, c1 in _merge_1d_intervals(ivals):
                    wires_by_net[net_name].append((x, c0, x, c1))
                    accepted_wires.append((x, c0, x, c1, net_name))
        return dict(wires_by_net), accepted_wires


def _step_dir_label(ux: int, uy: int, vx: int, vy: int) -> str:
    if vx > ux:
        return "R"
    if vx < ux:
        return "L"
    if vy > uy:
        return "B"
    return "T"


def _pin_exit_penalty(
    pin_pt: GridPt,
    neighbor_pt: GridPt,
    pin_sides_g: Dict[GridPt, str],
    ic_pins_g: Set[GridPt],
    same_net_pins_g: Set[GridPt],
    *,
    inward_pen: float = 6.5,
    ic_off_axis_pen: float = 6.0,
    passive_off_axis_pen: float = 6.0,
) -> float:
    """Penalty for departing/entering a pin off its natural outward side (`L/R/T/B`)."""
    side = pin_sides_g.get(pin_pt)
    if not side:
        return 0.0
    if neighbor_pt in same_net_pins_g:
        # Direct pin-to-pin jumper (e.g. tied IC pins 2-3) is never penalized
        return 0.0
    d = _step_dir_label(pin_pt[0], pin_pt[1], neighbor_pt[0], neighbor_pt[1])
    if d == side:
        return 0.0
    if d == _OPPOSITE_DIR[side]:
        return inward_pen
    return ic_off_axis_pen if (pin_pt in ic_pins_g) else passive_off_axis_pen


_SPARSE_OFF = 100_000
_SPARSE_STRIDE = 200_000
_ASTAR_INF = 1e18
_CARDINAL_MOVES: Tuple[Tuple[int, int, int], ...] = (
    (1, 0, _AXIS_H),
    (-1, 0, _AXIS_H),
    (0, 1, _AXIS_V),
    (0, -1, _AXIS_V),
)


class _AStarStepContext:
    """Prebound read-only tables and penalty weights for one A* terminal search."""

    __slots__ = (
        "tx",
        "ty",
        "min_gx",
        "min_gy",
        "w",
        "net_name",
        "same_net_pins_g",
        "pin_sides_g",
        "ic_pins_g",
        "hard_pts",
        "hard_h",
        "hard_v",
        "esc_pts",
        "esc_h",
        "esc_v",
        "ic_wall_h",
        "ic_wall_v",
        "body_int",
        "soft_int",
        "term_owner",
        "h_edge_owner",
        "v_edge_owner",
        "has_foreign_wire",
        "is_pure_cross",
        "corr_cost",
        "corr_has_guide",
        "corr_off_base",
        "corr_h_edges",
        "corr_v_edges",
        "bend_penalty",
        "crossing_penalty",
        "congestion_base_penalty",
        "history_h",
        "history_v",
        "history_pt",
        "allow_foreign",
        "use_history",
    )

    def __init__(
        self,
        *,
        tx: int,
        ty: int,
        min_gx: int,
        min_gy: int,
        w: int,
        net_name: str,
        same_net_pins_g: Set[GridPt],
        pin_sides_g: Dict[GridPt, str],
        ic_pins_g: Set[GridPt],
        obs: _ObstacleMap,
        occ: _RouterOccupancy,
        corridor: CorridorDistanceField,
        bend_penalty: float,
        crossing_penalty: float,
        congestion_base_penalty: float,
        history_h: Dict[GridPt, float],
        history_v: Dict[GridPt, float],
        history_pt: Dict[GridPt, float],
        allow_foreign: bool,
        use_history: bool,
    ) -> None:
        self.tx = tx
        self.ty = ty
        self.min_gx = min_gx
        self.min_gy = min_gy
        self.w = w
        self.net_name = net_name
        self.same_net_pins_g = same_net_pins_g
        self.pin_sides_g = pin_sides_g
        self.ic_pins_g = ic_pins_g
        self.hard_pts = obs.hard_pts
        self.hard_h = obs.hard_h
        self.hard_v = obs.hard_v
        self.esc_pts = obs.pin_escape_pts.get(net_name, ())
        self.esc_h = obs.pin_escape_h.get(net_name, ())
        self.esc_v = obs.pin_escape_v.get(net_name, ())
        self.ic_wall_h = obs.ic_wall_h
        self.ic_wall_v = obs.ic_wall_v
        self.body_int = obs.body_interior_pts
        self.soft_int = obs.soft_interior_pts
        self.term_owner = occ.terminal_owner
        self.h_edge_owner = occ.h_edge_owner
        self.v_edge_owner = occ.v_edge_owner
        self.has_foreign_wire = occ.has_foreign_wire
        self.is_pure_cross = occ.is_pure_foreign_crossing
        self.corr_cost = corridor.cost_at_idx
        self.corr_has_guide = corridor.has_guide
        self.corr_off_base = corridor.off_corridor_base
        self.corr_h_edges = corridor.h_edges
        self.corr_v_edges = corridor.v_edges
        self.bend_penalty = bend_penalty
        self.crossing_penalty = crossing_penalty
        self.congestion_base_penalty = congestion_base_penalty
        self.history_h = history_h
        self.history_v = history_v
        self.history_pt = history_pt
        self.allow_foreign = allow_foreign
        self.use_history = use_history


def _pack_astar_state(gx: int, gy: int, axis: int, min_gx: int, min_gy: int, w: int, use_dense: bool) -> int:
    if use_dense:
        return ((gy - min_gy) * w + (gx - min_gx)) * 2 + axis
    return ((gy + _SPARSE_OFF) * _SPARSE_STRIDE + (gx + _SPARSE_OFF)) * 2 + axis


def _unpack_astar_state(key: int, min_gx: int, min_gy: int, w: int, use_dense: bool) -> Tuple[int, int, int]:
    axis = key & 1
    cell = key >> 1
    if use_dense:
        return (cell % w) + min_gx, (cell // w) + min_gy, axis
    return (cell % _SPARSE_STRIDE) - _SPARSE_OFF, (cell // _SPARSE_STRIDE) - _SPARSE_OFF, axis


def _seed_astar_sources(
    sources: Set[GridPt],
    tx: int,
    ty: int,
    net_name: str,
    same_net_pins_g: Set[GridPt],
    occ: _RouterOccupancy,
    min_gx: int,
    min_gy: int,
    max_gx: int,
    max_gy: int,
    w: int,
    use_dense: bool,
    g_cost: Any,
    heap: List[Tuple[float, int, int]],
) -> Set[GridPt]:
    """Seed valid Steiner tree nodes into the A* open set with exact departure-axis costs."""
    h_node_deg = occ.h_node_deg
    v_node_deg = occ.v_node_deg
    seed_pts: Set[GridPt] = set()
    for sx, sy in sources:
        if sx < min_gx or sx > max_gx or sy < min_gy or sy > max_gy:
            continue
        pt = (sx, sy)
        seed_pts.add(pt)
        is_term = pt in same_net_pins_g
        has_own_h = net_name in h_node_deg.get(pt, ())
        has_own_v = net_name in v_node_deg.get(pt, ())
        mh = abs(sx - tx) + abs(sy - ty)
        for ax in (_AXIS_H, _AXIS_V):
            # Prefer departing directly from a terminal (0.0) or along an existing tree wire axis (0.0);
            # a small T-branch cost (0.35) avoids redundant parallel branches while keeping T-junctions cheap.
            if is_term or (ax == _AXIS_H and has_own_h) or (ax == _AXIS_V and has_own_v) or (not has_own_h and not has_own_v):
                init_g = 0.0
            else:
                init_g = 0.35
            st = _pack_astar_state(sx, sy, ax, min_gx, min_gy, w, use_dense)
            old_g = g_cost[st] if use_dense else g_cost.get(st, _ASTAR_INF)
            if init_g < old_g:
                g_cost[st] = init_g
                heapq.heappush(heap, (init_g + mh * 1.0001, mh, st))
    return seed_pts


def _eval_astar_neighbor_cost(
    ctx: _AStarStepContext,
    ux: int,
    uy: int,
    cur_ax: int,
    u_is_seed: bool,
    vx: int,
    vy: int,
    move_ax: int,
) -> Optional[float]:
    """Return total step cost for `(ux, uy) -> (vx, vy)` along `move_ax`, or None if blocked."""
    u_pt = (ux, uy)
    v_pt = (vx, vy)
    # 1. Static hard obstacles (IC interiors, magnetic cores, collinear 2-pin bodies, foreign pins/terminals)
    if v_pt in ctx.hard_pts and v_pt not in ctx.esc_pts:
        return None
    t_own = ctx.term_owner.get(v_pt)
    if t_own is not None and t_own != ctx.net_name:
        return None

    if move_ax == _AXIS_H:
        edge = (ux if ux < vx else vx, uy)
        if edge in ctx.hard_h and edge not in ctx.esc_h:
            return None
        e_owner = ctx.h_edge_owner.get(edge)
        wall_pen = 1.2 if (edge in ctx.ic_wall_h and not (u_pt in ctx.same_net_pins_g and v_pt in ctx.same_net_pins_g)) else 0.0
        hist_e = ctx.history_h.get(edge, 0.0) if ctx.use_history else 0.0
    else:
        edge = (ux, uy if uy < vy else vy)
        if edge in ctx.hard_v and edge not in ctx.esc_v:
            return None
        e_owner = ctx.v_edge_owner.get(edge)
        wall_pen = 1.2 if (edge in ctx.ic_wall_v and not (u_pt in ctx.same_net_pins_g and v_pt in ctx.same_net_pins_g)) else 0.0
        hist_e = ctx.history_v.get(edge, 0.0) if ctx.use_history else 0.0

    # 2. Dynamic wire conflicts & legal bare perpendicular crossings
    extra = wall_pen + hist_e
    if e_owner is not None and e_owner != ctx.net_name:
        if not ctx.allow_foreign:
            return None
        extra += ctx.congestion_base_penalty

    v_is_goal = (vx == ctx.tx and vy == ctx.ty)
    if ctx.has_foreign_wire(v_pt, ctx.net_name):
        if v_is_goal:
            if not ctx.allow_foreign:
                return None
            extra += ctx.congestion_base_penalty + (ctx.history_pt.get(v_pt, 0.0) if ctx.use_history else 0.0)
        elif ctx.is_pure_cross(v_pt, ctx.net_name, move_ax):
            if e_owner != ctx.net_name:
                extra += ctx.crossing_penalty
        else:
            if not ctx.allow_foreign:
                return None
            extra += ctx.congestion_base_penalty + (ctx.history_pt.get(v_pt, 0.0) if ctx.use_history else 0.0)

    if ctx.use_history and v_pt in ctx.history_pt:
        extra += ctx.history_pt[v_pt]

    # 3. Step + bend + edge-exact corridor + pin-exit + soft component-body avoidance costs
    step_c = 1.0 + extra
    on_corr_edge = (
        (edge in ctx.corr_h_edges) if move_ax == _AXIS_H else (edge in ctx.corr_v_edges)
    ) if ctx.corr_has_guide else False

    if move_ax != cur_ax and not u_is_seed:
        step_c += 0.45 if on_corr_edge else ctx.bend_penalty

    if not on_corr_edge:
        if u_pt in ctx.pin_sides_g:
            step_c += _pin_exit_penalty(u_pt, v_pt, ctx.pin_sides_g, ctx.ic_pins_g, ctx.same_net_pins_g)
        if v_is_goal and v_pt in ctx.pin_sides_g:
            step_c += _pin_exit_penalty(v_pt, u_pt, ctx.pin_sides_g, ctx.ic_pins_g, ctx.same_net_pins_g)

    if v_pt in ctx.body_int:
        step_c += 14.0
    elif v_pt in ctx.soft_int:
        step_c += 6.0

    if ctx.corr_has_guide and not on_corr_edge:
        cell_v = (vy - ctx.min_gy) * ctx.w + (vx - ctx.min_gx)
        c_dev = ctx.corr_cost(cell_v, vx, vy)
        step_c += c_dev if c_dev >= ctx.corr_off_base else ctx.corr_off_base

    return step_c


def _reconstruct_astar_path(
    best_goal_state: int,
    parent: Any,
    min_gx: int,
    min_gy: int,
    w: int,
    use_dense: bool,
) -> List[GridPt]:
    """Reconstruct grid polyline from seed -> goal from packed parent pointers."""
    rev_pts: List[GridPt] = []
    cur = best_goal_state
    while cur >= 0:
        px, py, _ = _unpack_astar_state(cur, min_gx, min_gy, w, use_dense)
        rev_pts.append((px, py))
        cur = parent[cur] if use_dense else parent.get(cur, -1)
    rev_pts.reverse()
    return rev_pts


def _run_astar_loop(
    ctx: _AStarStepContext,
    g_cost: Any,
    parent: Any,
    heap: List[Tuple[float, int, int]],
    seed_pts: Set[GridPt],
    max_gx: int,
    max_gy: int,
    use_dense: bool,
    max_expansions: int,
) -> int:
    """Run main A* open-set expansion loop; returns packed goal state or -1."""
    tx, ty, min_gx, min_gy, w = ctx.tx, ctx.ty, ctx.min_gx, ctx.min_gy, ctx.w
    allow_foreign = ctx.allow_foreign
    net_name = ctx.net_name
    has_foreign_wire = ctx.has_foreign_wire
    expansions = 0

    while heap:
        f_cur, _mh_cur, cur_st = heapq.heappop(heap)
        cur_g = g_cost[cur_st] if use_dense else g_cost.get(cur_st, _ASTAR_INF)
        ux, uy, cur_ax = _unpack_astar_state(cur_st, min_gx, min_gy, w, use_dense)
        if f_cur > cur_g + (abs(ux - tx) + abs(uy - ty)) * 1.0001 + 1e-6:
            continue
        if ux == tx and uy == ty:
            return cur_st
        expansions += 1
        if expansions > max_expansions:
            break

        u_pt = (ux, uy)
        u_is_seed = u_pt in seed_pts
        u_locked_straight = (not allow_foreign) and (not u_is_seed) and has_foreign_wire(u_pt, net_name)

        for dx, dy, move_ax in _CARDINAL_MOVES:
            if u_locked_straight and move_ax != cur_ax:
                continue
            vx, vy = ux + dx, uy + dy
            if vx < min_gx or vx > max_gx or vy < min_gy or vy > max_gy:
                continue
            step_c = _eval_astar_neighbor_cost(ctx, ux, uy, cur_ax, u_is_seed, vx, vy, move_ax)
            if step_c is None:
                continue
            nxt_g = cur_g + step_c
            nxt_st = _pack_astar_state(vx, vy, move_ax, min_gx, min_gy, w, use_dense)
            old_g = g_cost[nxt_st] if use_dense else g_cost.get(nxt_st, _ASTAR_INF)
            if nxt_g < old_g:
                g_cost[nxt_st] = nxt_g
                parent[nxt_st] = cur_st
                mh_v = abs(vx - tx) + abs(vy - ty)
                heapq.heappush(heap, (nxt_g + mh_v * 1.0001, mh_v, nxt_st))

    return -1


def _astar_connect_to_terminal(
    *,
    sources: Set[GridPt],
    goal: GridPt,
    net_name: str,
    same_net_pins_g: Set[GridPt],
    pin_sides_g: Dict[GridPt, str],
    ic_pins_g: Set[GridPt],
    obs: _ObstacleMap,
    occ: _RouterOccupancy,
    corridor: CorridorDistanceField,
    min_gx: int,
    min_gy: int,
    max_gx: int,
    max_gy: int,
    bend_penalty: float,
    crossing_penalty: float,
    congestion_base_penalty: float,
    history_h: Dict[GridPt, float],
    history_v: Dict[GridPt, float],
    history_pt: Dict[GridPt, float],
    allow_foreign: bool = False,
    use_history: bool = True,
    max_expansions: int = 35_000,
) -> Optional[List[GridPt]]:
    """
    Multi-source single-target 2-layer (H/V) orthogonal A* from any node in `sources`
    (already on net `net_name`'s Steiner tree) to `goal`.

    Using multi-source `sources -> goal` gives an exact O(1) admissible Manhattan heuristic
    `abs(gx - tx) + abs(gy - ty)` regardless of how large the existing Steiner tree is!
    """
    if goal in sources:
        return [goal]

    tx, ty = goal
    w = max_gx - min_gx + 1
    h = max_gy - min_gy + 1
    use_dense = (w * h) <= 160_000
    g_cost: Any = [_ASTAR_INF] * (w * h * 2) if use_dense else {}
    parent: Any = [-1] * (w * h * 2) if use_dense else {}
    heap: List[Tuple[float, int, int]] = []

    seed_pts = _seed_astar_sources(
        sources, tx, ty, net_name, same_net_pins_g, occ,
        min_gx, min_gy, max_gx, max_gy, w, use_dense, g_cost, heap,
    )
    ctx = _AStarStepContext(
        tx=tx, ty=ty, min_gx=min_gx, min_gy=min_gy, w=w, net_name=net_name,
        same_net_pins_g=same_net_pins_g, pin_sides_g=pin_sides_g, ic_pins_g=ic_pins_g,
        obs=obs, occ=occ, corridor=corridor, bend_penalty=bend_penalty,
        crossing_penalty=crossing_penalty, congestion_base_penalty=congestion_base_penalty,
        history_h=history_h, history_v=history_v, history_pt=history_pt,
        allow_foreign=allow_foreign, use_history=use_history,
    )
    best_goal_state = _run_astar_loop(
        ctx, g_cost, parent, heap, seed_pts, max_gx, max_gy, use_dense, max_expansions
    )
    if best_goal_state < 0:
        return None
    return _reconstruct_astar_path(best_goal_state, parent, min_gx, min_gy, w, use_dense)


def _compute_net_bbox_g(
    terms_g: Sequence[GridPt],
    corridor_g: Sequence[Tuple[int, int, int, int]],
    ic_world_boxes: Sequence[IcObstacle],
    step: int,
    margin: int,
) -> Tuple[int, int, int, int]:
    """Compute bounded grid search box covering terminals, corridor guides, and intersecting ICs + margin."""
    xs = [p[0] for p in terms_g]
    ys = [p[1] for p in terms_g]
    for x1, y1, x2, y2 in corridor_g:
        xs.extend((x1, x2))
        ys.extend((y1, y2))
    min_gx, max_gx = min(xs) - margin, max(xs) + margin
    min_gy, max_gy = min(ys) - margin, max(ys) + margin

    # Expand cleanly around any IC box that overlaps the search box so detours never clip an IC wall
    for box in ic_world_boxes:
        bx0 = int(math.floor(int(box[0]) / float(step)))
        by0 = int(math.floor(int(box[1]) / float(step)))
        bx1 = int(math.ceil(int(box[2]) / float(step)))
        by1 = int(math.ceil(int(box[3]) / float(step)))
        if bx1 >= min_gx and bx0 <= max_gx and by1 >= min_gy and by0 <= max_gy:
            min_gx = min(min_gx, bx0 - 4)
            max_gx = max(max_gx, bx1 + 4)
            min_gy = min(min_gy, by0 - 4)
            max_gy = max(max_gy, by1 + 4)
    return min_gx, min_gy, max_gx, max_gy


def _initial_steiner_pair_order(terms_g: Sequence[GridPt]) -> Tuple[List[GridPt], List[GridPt]]:
    """Seed Steiner tree ordering from the closest Manhattan terminal pair."""
    best_i, best_j = 0, 1
    best_d = abs(terms_g[0][0] - terms_g[1][0]) + abs(terms_g[0][1] - terms_g[1][1])
    if len(terms_g) > 2:
        for i in range(len(terms_g)):
            ax, ay = terms_g[i]
            for j in range(i + 1, len(terms_g)):
                d = abs(ax - terms_g[j][0]) + abs(ay - terms_g[j][1])
                if d < best_d:
                    best_d = d
                    best_i, best_j = i, j
    connected = [terms_g[best_i]]
    remaining = [terms_g[best_j]] + [p for idx, p in enumerate(terms_g) if idx not in (best_i, best_j)]
    return connected, remaining


class _SteinerPairRouter:
    """Runs A* on a tight corridor box with lazy wider-margin + gentle-corridor fallback."""

    def __init__(
        self,
        *,
        net_name: str,
        terms_g: Sequence[GridPt],
        corridor_g: Sequence[Tuple[int, int, int, int]],
        pin_sides_g: Dict[GridPt, str],
        ic_pins_g: Set[GridPt],
        obs: _ObstacleMap,
        occ: _RouterOccupancy,
        ic_world_boxes: Sequence[IcObstacle],
        step: int,
        bend_penalty: float,
        crossing_penalty: float,
        corridor_weight: float,
        corridor_clamp: int,
        congestion_base_penalty: float,
        history_h: Dict[GridPt, float],
        history_v: Dict[GridPt, float],
        history_pt: Dict[GridPt, float],
        use_history: bool,
        max_expansions: int,
    ) -> None:
        self.net_name = net_name
        self.terms_g = terms_g
        self.corridor_g = corridor_g
        self.same_net_pins_g = set(terms_g)
        self.pin_sides_g = pin_sides_g
        self.ic_pins_g = ic_pins_g
        self.obs = obs
        self.occ = occ
        self.ic_world_boxes = ic_world_boxes
        self.step = step
        self.bend_penalty = bend_penalty
        self.crossing_penalty = crossing_penalty
        self.congestion_base_penalty = congestion_base_penalty
        self.history_h = history_h
        self.history_v = history_v
        self.history_pt = history_pt
        self.use_history = use_history
        self.max_expansions = max_expansions
        self.bbox_small = _compute_net_bbox_g(terms_g, corridor_g, ic_world_boxes, step, margin=12)
        self.corr_small = CorridorDistanceField(
            corridor_g, *self.bbox_small, clamp=corridor_clamp, weight=corridor_weight
        )
        self.bbox_wide: Optional[Tuple[int, int, int, int]] = None
        self.corr_wide: Optional[CorridorDistanceField] = None

    def _run_in_box(
        self,
        sources: Set[GridPt],
        target: GridPt,
        bbox: Tuple[int, int, int, int],
        corridor: CorridorDistanceField,
        *,
        allow_foreign: bool,
        max_expansions: int,
    ) -> Optional[List[GridPt]]:
        return _astar_connect_to_terminal(
            sources=sources,
            goal=target,
            net_name=self.net_name,
            same_net_pins_g=self.same_net_pins_g,
            pin_sides_g=self.pin_sides_g,
            ic_pins_g=self.ic_pins_g,
            obs=self.obs,
            occ=self.occ,
            corridor=corridor,
            min_gx=bbox[0],
            min_gy=bbox[1],
            max_gx=bbox[2],
            max_gy=bbox[3],
            bend_penalty=self.bend_penalty,
            crossing_penalty=self.crossing_penalty,
            congestion_base_penalty=self.congestion_base_penalty,
            history_h=self.history_h,
            history_v=self.history_v,
            history_pt=self.history_pt,
            allow_foreign=allow_foreign,
            use_history=self.use_history,
            max_expansions=max_expansions,
        )

    def run(self, sources: Set[GridPt], target: GridPt, *, allow_foreign: bool) -> Optional[List[GridPt]]:
        path = self._run_in_box(
            sources, target, self.bbox_small, self.corr_small,
            allow_foreign=allow_foreign, max_expansions=self.max_expansions,
        )
        if path is not None:
            return path
        if self.bbox_wide is None:
            self.bbox_wide = _compute_net_bbox_g(self.terms_g, self.corridor_g, self.ic_world_boxes, self.step, margin=28)
            self.corr_wide = CorridorDistanceField(
                self.corridor_g, *self.bbox_wide, clamp=12, weight=0.45, off_corridor_base=0.85
            )
        assert self.corr_wide is not None
        return self._run_in_box(
            sources, target, self.bbox_wide, self.corr_wide,
            allow_foreign=allow_foreign, max_expansions=self.max_expansions * 2,
        )


def _route_single_net_steiner(
    route_id: int,
    spec: NetRouteSpec,
    terms_g: List[GridPt],
    corridor_g: List[Tuple[int, int, int, int]],
    pin_sides_g: Dict[GridPt, str],
    ic_pins_g: Set[GridPt],
    obs: _ObstacleMap,
    occ: _RouterOccupancy,
    ic_world_boxes: Sequence[IcObstacle],
    *,
    step: int,
    bend_penalty: float,
    crossing_penalty: float,
    corridor_weight: float,
    corridor_clamp: int,
    congestion_base_penalty: float,
    history_h: Dict[GridPt, float],
    history_v: Dict[GridPt, float],
    history_pt: Dict[GridPt, float],
    use_history: bool,
    max_expansions: int,
) -> Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
    """
    Route all terminals of `spec` into a single orthogonal Steiner tree on `occ`.

    Returns:
      - `failed_terms`: terminals that could not be connected in strict zero-conflict mode
      - `diag_blockers`: foreign `route_id`s identified by congestion-mode diagnostic A*
      - `diag_edges`: contested `(axis, edge)` cells along congestion-mode paths
      - `diag_pts`: contested vertices along congestion-mode paths
    """
    net_name = spec.net_name
    if len(terms_g) < 2:
        return [], set(), [], []

    pair_router = _SteinerPairRouter(
        net_name=net_name, terms_g=terms_g, corridor_g=corridor_g, pin_sides_g=pin_sides_g,
        ic_pins_g=ic_pins_g, obs=obs, occ=occ, ic_world_boxes=ic_world_boxes, step=step,
        bend_penalty=bend_penalty, crossing_penalty=crossing_penalty,
        corridor_weight=corridor_weight, corridor_clamp=corridor_clamp,
        congestion_base_penalty=congestion_base_penalty,
        history_h=history_h, history_v=history_v, history_pt=history_pt,
        use_history=use_history, max_expansions=max_expansions,
    )
    connected, remaining = _initial_steiner_pair_order(terms_g)

    failed_terms: List[GridPt] = []
    diag_blockers: Set[int] = set()
    diag_edges: List[Tuple[int, GridPt]] = []
    diag_pts: List[GridPt] = []

    while remaining:
        if len(remaining) > 1 and len(connected) > 1:
            best_rem_idx = min(
                range(len(remaining)),
                key=lambda k: min(
                    abs(remaining[k][0] - cx) + abs(remaining[k][1] - cy) for cx, cy in connected
                ),
            )
            nxt = remaining.pop(best_rem_idx)
        else:
            nxt = remaining.pop(0)

        tree_sources = occ.valid_tree_nodes(route_id, net_name, connected)
        if not tree_sources:
            failed_terms.append(nxt)
            continue

        path = pair_router.run(tree_sources, nxt, allow_foreign=False)
        if path is not None:
            occ.commit_path(route_id, net_name, path)
            connected.append(nxt)
        else:
            failed_terms.append(nxt)
            cong_path = pair_router.run(tree_sources, nxt, allow_foreign=True)
            if cong_path is not None:
                b_ids, c_edges, c_pts = occ.blocking_routes_along_path(cong_path, net_name)
                b_ids.discard(route_id)
                diag_blockers.update(b_ids)
                diag_edges.extend(c_edges)
                diag_pts.extend(c_pts)

    return failed_terms, diag_blockers, diag_edges, diag_pts


_PreparedRoute = Tuple[NetRouteSpec, List[GridPt], List[Tuple[int, int, int, int]], Dict[GridPt, str], Set[GridPt]]


def _route_sort_key(
    item: Tuple[int, NetRouteSpec, List[GridPt], List[Tuple[int, int, int, int]], Dict[GridPt, str], Set[GridPt]]
) -> Tuple[int, int, int, int, str, int]:
    """Deterministic net ordering: short local 2-pin & tight IC-fanout nets first, long rails/GND last."""
    raw_idx, spec, terms_g, _corr_g, _sides_g, ic_g = item
    xs = [p[0] for p in terms_g]
    ys = [p[1] for p in terms_g]
    hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
    has_ic = 0 if (ic_g and len(terms_g) <= 3 and hpwl <= 24) else 1
    bucket = 0 if len(terms_g) == 2 else (1 if len(terms_g) <= 4 else 2)
    return (1 if spec.is_global_rail else 0, has_ic, bucket, hpwl, spec.net_name, raw_idx)


def _prepare_routable_nets(
    net_specs: Sequence[NetRouteSpec],
    pin_coord_to_tnet: Dict[SchPt, str],
    obs: _ObstacleMap,
    step: int,
) -> Tuple[Dict[GridPt, str], Dict[int, _PreparedRoute], List[int]]:
    """Reserve terminals, filter/convert net geometries to grid coords, and sort deterministically."""
    terminal_owner: Dict[GridPt, str] = {_to_grid(pt, step): tn for pt, tn in pin_coord_to_tnet.items()}
    for spec in net_specs:
        for pt in spec.terminals:
            terminal_owner.setdefault(_to_grid(pt, step), spec.net_name)

    prepared: List[Tuple[int, NetRouteSpec, List[GridPt], List[Tuple[int, int, int, int]], Dict[GridPt, str], Set[GridPt]]] = []
    for raw_idx, spec in enumerate(net_specs):
        esc_pts_n = obs.pin_escape_pts.get(spec.net_name, ())
        uniq_terms_g: List[GridPt] = []
        seen_t: Set[GridPt] = set()
        for pt in spec.terminals:
            gpt = _to_grid(pt, step)
            if gpt in seen_t or (gpt in obs.hard_pts and gpt not in esc_pts_n):
                continue
            t_own = terminal_owner.get(gpt)
            if t_own is not None and t_own != spec.net_name:
                continue
            seen_t.add(gpt)
            uniq_terms_g.append(gpt)
        if len(uniq_terms_g) < 2:
            continue
        corr_g: List[Tuple[int, int, int, int]] = []
        for x1, y1, x2, y2 in spec.corridor_segs:
            gx1, gy1 = _to_grid((x1, y1), step)
            gx2, gy2 = _to_grid((x2, y2), step)
            if (gx1, gy1) != (gx2, gy2):
                corr_g.append((gx1, gy1, gx2, gy2))
        sides_g = {_to_grid(pt, step): sd for pt, sd in spec.pin_sides.items() if sd in _DIR_TO_VEC}
        ic_g = {_to_grid(pt, step) for pt in spec.ic_pin_pts}
        prepared.append((raw_idx, spec, uniq_terms_g, corr_g, sides_g, ic_g))

    prepared.sort(key=_route_sort_key)
    by_id: Dict[int, _PreparedRoute] = {}
    route_order: List[int] = []
    for rid, (_raw, spec, terms_g, corr_g, sides_g, ic_g) in enumerate(prepared):
        by_id[rid] = (spec, terms_g, corr_g, sides_g, ic_g)
        route_order.append(rid)
    return terminal_owner, by_id, route_order


def _bump_conflict_history(
    history_h: Dict[GridPt, float],
    history_v: Dict[GridPt, float],
    history_pt: Dict[GridPt, float],
    c_edges: Iterable[Tuple[int, GridPt]],
    c_pts: Iterable[GridPt],
    delta: float,
) -> None:
    """Increment PathFinder historical congestion penalties on contested edges and vertices."""
    for ax, edge in c_edges:
        if ax == _AXIS_H:
            history_h[edge] += delta
        else:
            history_v[edge] += delta
    for pt in c_pts:
        history_pt[pt] += delta


def _attempt_ripup_group(
    rid: int,
    b_ids: List[int],
    by_id: Dict[int, _PreparedRoute],
    occ: _RouterOccupancy,
    failed_by_route: Dict[int, List[GridPt]],
    blockers_by_route: Dict[int, Set[int]],
    route_one: Callable[[int, bool], Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]],
    history_h: Dict[GridPt, float],
    history_v: Dict[GridPt, float],
    history_pt: Dict[GridPt, float],
    history_increment: float,
) -> Tuple[bool, int]:
    """Snapshot, rip up, and reroute a blocked net with its blockers; rollback if unimproved."""
    group = [rid] + b_ids
    before_fail_total = sum(len(failed_by_route.get(g_id, ())) for g_id in group)
    snapshots: Dict[int, Tuple[Set[GridPt], Set[GridPt], List[GridPt], Set[int]]] = {}
    for g_id in group:
        old_h, old_v = occ.rip_up_route(g_id)
        snapshots[g_id] = (
            old_h,
            old_v,
            list(failed_by_route.get(g_id, ())),
            set(blockers_by_route.get(g_id, ())),
        )

    new_fails: Dict[int, List[GridPt]] = {}
    new_blockers: Dict[int, Set[int]] = {}
    new_c_edges: List[Tuple[int, GridPt]] = []
    new_c_pts: List[GridPt] = []
    for idx_g, g_id in enumerate(group):
        f_t, b_g, ce_g, cp_g = route_one(g_id, idx_g > 0)
        new_fails[g_id] = f_t
        new_blockers[g_id] = b_g
        new_c_edges.extend(ce_g)
        new_c_pts.extend(cp_g)

    after_fail_total = sum(len(new_fails[g_id]) for g_id in group)
    if after_fail_total < before_fail_total:
        for g_id in group:
            if new_fails[g_id]:
                failed_by_route[g_id] = new_fails[g_id]
                blockers_by_route[g_id] = new_blockers[g_id]
            else:
                failed_by_route.pop(g_id, None)
                blockers_by_route.pop(g_id, None)
        _bump_conflict_history(history_h, history_v, history_pt, new_c_edges, new_c_pts, history_increment)
        return True, len(b_ids)

    # Roll back cleanly to prior strictly valid state, still bumping history for next pass
    for g_id in group:
        occ.rip_up_route(g_id)
    for g_id in group:
        old_h, old_v, old_f, old_b = snapshots[g_id]
        occ.restore_route(g_id, by_id[g_id][0].net_name, old_h, old_v)
        if old_f:
            failed_by_route[g_id] = old_f
            blockers_by_route[g_id] = old_b
        else:
            failed_by_route.pop(g_id, None)
            blockers_by_route.pop(g_id, None)
    _bump_conflict_history(history_h, history_v, history_pt, new_c_edges, new_c_pts, history_increment * 0.75)
    return False, len(b_ids)


def _run_pathfinder_ripup_passes(
    route_order: List[int],
    by_id: Dict[int, _PreparedRoute],
    occ: _RouterOccupancy,
    failed_by_route: Dict[int, List[GridPt]],
    blockers_by_route: Dict[int, Set[int]],
    route_one: Callable[[int, bool], Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]],
    history_h: Dict[GridPt, float],
    history_v: Dict[GridPt, float],
    history_pt: Dict[GridPt, float],
    *,
    max_ripup_passes: int,
    history_increment: float,
) -> Tuple[int, int]:
    """Run bounded PathFinder rip-up-and-reroute passes over blocked nets."""
    ripped_up_count = 0
    reroute_passes = 0
    for pass_i in range(max_ripup_passes):
        pending_rids = [rid for rid in route_order if failed_by_route.get(rid) and blockers_by_route.get(rid)]
        if not pending_rids:
            break
        reroute_passes += 1
        any_improved = False
        for rid in pending_rids:
            if not failed_by_route.get(rid):
                continue
            b_ids = sorted(b for b in blockers_by_route.get(rid, ()) if b != rid and b in by_id)
            if not b_ids:
                continue
            improved, ripped = _attempt_ripup_group(
                rid, b_ids, by_id, occ, failed_by_route, blockers_by_route,
                route_one, history_h, history_v, history_pt, history_increment,
            )
            ripped_up_count += ripped
            if improved:
                any_improved = True
        if not any_improved and pass_i >= 1:
            break
    return ripped_up_count, reroute_passes


def _build_astar_route_result(
    route_order: List[int],
    by_id: Dict[int, _PreparedRoute],
    failed_by_route: Dict[int, List[GridPt]],
    occ: _RouterOccupancy,
    step: int,
    ripped_up_count: int,
    reroute_passes: int,
) -> AStarRouteResult:
    """Export coalesced schematic wires and summarize per-net routing statistics."""
    wires_by_net, accepted_wires = occ.export_coalesced_wires(step)
    unrouted_nets: Set[str] = set()
    unrouted_terminals: Dict[str, List[SchPt]] = defaultdict(list)
    per_net_stats: Dict[str, Dict[str, Any]] = {}

    for rid in route_order:
        spec, terms_g, _cg, _sg, _icg = by_id[rid]
        f_terms = failed_by_route.get(rid, [])
        if f_terms:
            unrouted_nets.add(spec.net_name)
            unrouted_terminals[spec.net_name].extend(_to_sch(p, step) for p in f_terms)
        st = per_net_stats.setdefault(spec.net_name, {"terminals": 0, "failed": 0, "clusters": 0})
        st["terminals"] += len(terms_g)
        st["failed"] += len(f_terms)
        st["clusters"] += 1

    return AStarRouteResult(
        wires_by_net=wires_by_net,
        accepted_wires=accepted_wires,
        unrouted_nets=unrouted_nets,
        unrouted_terminals=dict(unrouted_terminals),
        ripped_up_count=ripped_up_count,
        reroute_passes=reroute_passes,
        per_net_stats=per_net_stats,
    )


def route_schematic_nets_astar(
    net_specs: Sequence[NetRouteSpec],
    *,
    pin_coord_to_tnet: Dict[SchPt, str],
    ic_world_boxes: Sequence[IcObstacle] = (),
    h_bodies_by_y: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    v_bodies_by_x: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    comp_soft_interior_pts: Optional[Set[SchPt]] = None,
    step: int = GRID_SIZE,
    max_ripup_passes: int = 3,
    bend_penalty: float = 2.5,
    crossing_penalty: float = 4.5,
    corridor_weight: float = 1.6,
    corridor_clamp: int = 6,
    congestion_base_penalty: float = 80.0,
    history_increment: float = 12.0,
    max_expansions_per_pair: int = 35_000,
) -> AStarRouteResult:
    """
    Route all schematic nets on the 16-unit CAD grid using a 2-layer (H/V) obstacle-aware
    corridor-guided Steiner A* router with bounded PathFinder rip-up-and-reroute (up to 3 passes).

    Guarantees:
      - Zero IC/op-amp/magnetic-core interior crossings.
      - Zero collinear 2-pin component body crossings.
      - Zero foreign-pin touches and zero cross-net shorts (bare perpendicular wire crossings
        pass strictly in wire interiors with no bend, endpoint, or junction dot).
      - Strictly acyclic Steiner trees whose leaves are real net terminals (zero dangling stubs).
    """
    soft_pts_g: Set[GridPt] = (
        {_to_grid(pt, step) for pt in comp_soft_interior_pts} if comp_soft_interior_pts else set()
    )
    all_pin_sides: Dict[SchPt, str] = {}
    for spec in net_specs:
        for pt, sd in spec.pin_sides.items():
            all_pin_sides.setdefault(pt, sd)
    obs = _ObstacleMap(
        ic_world_boxes, h_bodies_by_y or {}, v_bodies_by_x or {},
        step=step, comp_soft_interior_pts=soft_pts_g,
        pin_coord_to_tnet=pin_coord_to_tnet, pin_sides=all_pin_sides,
    )

    terminal_owner, by_id, route_order = _prepare_routable_nets(net_specs, pin_coord_to_tnet, obs, step)
    occ = _RouterOccupancy(terminal_owner)
    history_h: Dict[GridPt, float] = defaultdict(float)
    history_v: Dict[GridPt, float] = defaultdict(float)
    history_pt: Dict[GridPt, float] = defaultdict(float)
    failed_by_route: Dict[int, List[GridPt]] = {}
    blockers_by_route: Dict[int, Set[int]] = {}

    def _route_one(rid: int, use_history: bool) -> Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
        spec, terms_g, corr_g, sides_g, ic_g = by_id[rid]
        return _route_single_net_steiner(
            rid, spec, terms_g, corr_g, sides_g, ic_g, obs, occ, ic_world_boxes,
            step=step, bend_penalty=bend_penalty, crossing_penalty=crossing_penalty,
            corridor_weight=corridor_weight, corridor_clamp=corridor_clamp,
            congestion_base_penalty=congestion_base_penalty,
            history_h=history_h, history_v=history_v, history_pt=history_pt,
            use_history=use_history, max_expansions=max_expansions_per_pair,
        )

    # Pass 0: Initial strict routing pass across all nets
    for rid in route_order:
        f_terms, b_ids, c_edges, c_pts = _route_one(rid, False)
        if f_terms:
            failed_by_route[rid] = f_terms
            blockers_by_route[rid] = b_ids
            _bump_conflict_history(history_h, history_v, history_pt, c_edges, c_pts, history_increment)

    ripped_up_count, reroute_passes = _run_pathfinder_ripup_passes(
        route_order, by_id, occ, failed_by_route, blockers_by_route, _route_one,
        history_h, history_v, history_pt,
        max_ripup_passes=max_ripup_passes, history_increment=history_increment,
    )
    return _build_astar_route_result(route_order, by_id, failed_by_route, occ, step, ripped_up_count, reroute_passes)


# ---------------------------------------------------------------------------
# Spec-Preparation Helpers (Obstacle-Free Anchor Nudging & Global Rail Clustering)
# ---------------------------------------------------------------------------

def _nudge_anchor_off_obstacles(
    pt: SchPt,
    net_name: str,
    pin_coord_to_tnet: Dict[SchPt, str],
    ic_world_boxes: Sequence[IcObstacle],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
    *,
    step: int = GRID_SIZE,
) -> Optional[SchPt]:
    """Ensure a non-pin anchor (GND / flag / seam) is not inside an IC box or on a foreign pin."""
    def _is_clear(cand: SchPt) -> bool:
        if _pt_in_ic_interior(cand[0], cand[1], ic_world_boxes):
            return False
        own = pin_coord_to_tnet.get(cand)
        return own is None or own == net_name

    if _is_clear(pt):
        return pt

    # Prefer snapping to a nearby clear endpoint on the net's own corridor first
    best_ep: Optional[SchPt] = None
    best_d = 64.0
    for x1, y1, x2, y2 in corridor_segs:
        for ep in ((x1, y1), (x2, y2)):
            if _is_clear(ep):
                d = math.hypot(ep[0] - pt[0], ep[1] - pt[1])
                if d < best_d:
                    best_d = d
                    best_ep = ep
    if best_ep is not None:
        return best_ep

    for rad in (step, 2 * step):
        for dx, dy in ((rad, 0), (-rad, 0), (0, rad), (0, -rad), (rad, rad), (-rad, rad), (rad, -rad), (-rad, -rad)):
            cand = (pt[0] + dx, pt[1] + dy)
            if _is_clear(cand):
                return cand
    return None


def _pt_to_orth_seg_dist(px: int, py: int, seg: Tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = seg
    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
    dx = (lo_x - px) if px < lo_x else ((px - hi_x) if px > hi_x else 0)
    dy = (lo_y - py) if py < lo_y else ((py - hi_y) if py > hi_y else 0)
    return math.hypot(dx, dy)


def _build_global_rail_clusters_uf(
    all_pts: Sequence[SchPt],
    anchor_set: Set[SchPt],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
) -> UnionFind[int]:
    """Union-Find grouping touching corridor segments and nearby pins/anchors of a global rail."""
    n_s, n_p = len(corridor_segs), len(all_pts)
    uf: UnionFind[int] = UnionFind(prefer_min=True)
    for k in range(n_s + n_p):
        uf.add(k)

    # 1. Connect corridor segments whose bounding boxes touch or lie within <= 32u
    for i in range(n_s):
        ax0, ay0, ax1, ay1 = corridor_segs[i]
        alo_x, ahi_x = (ax0, ax1) if ax0 <= ax1 else (ax1, ax0)
        alo_y, ahi_y = (ay0, ay1) if ay0 <= ay1 else (ay1, ay0)
        for j in range(i + 1, n_s):
            bx0, by0, bx1, by1 = corridor_segs[j]
            blo_x, bhi_x = (bx0, bx1) if bx0 <= bx1 else (bx1, bx0)
            blo_y, bhi_y = (by0, by1) if by0 <= by1 else (by1, by0)
            if ahi_x + 32 >= blo_x and bhi_x + 32 >= alo_x and ahi_y + 32 >= blo_y and bhi_y + 32 >= alo_y:
                uf.union(i, j)

    # 2. Attach each pin / anchor to all nearby corridor segments (<= 64u)
    for p_i, (px, py) in enumerate(all_pts):
        p_node = n_s + p_i
        best_s, best_d = -1, 96.0
        for s_i, seg in enumerate(corridor_segs):
            d = _pt_to_orth_seg_dist(px, py, seg)
            if d <= 48.0:
                uf.union(p_node, s_i)
            if d < best_d:
                best_d, best_s = d, s_i
        if best_s >= 0 and best_d <= 80.0:
            uf.union(p_node, best_s)

    # 3. Also connect pins/anchors directly within <= 80u of an anchor (or <= 64u pin-to-pin)
    for i in range(n_p):
        px1, py1 = all_pts[i]
        for j in range(i + 1, n_p):
            px2, py2 = all_pts[j]
            thr = 96 if (all_pts[i] in anchor_set or all_pts[j] in anchor_set) else 64
            if abs(px1 - px2) + abs(py1 - py2) <= thr:
                uf.union(n_s + i, n_s + j)
    return uf


def _merge_lone_comp_pin_clusters(
    cl_pts: Dict[int, List[SchPt]],
    cl_segs: Dict[int, List[Tuple[int, int, int, int]]],
    comp_pin_set: Set[SchPt],
    anchor_set: Set[SchPt],
) -> None:
    """Merge lone anchorless 1-pin clusters within <= 160u of another cluster for a physical wire."""
    roots = [r for r in cl_pts if cl_pts[r]]
    if len(roots) < 2:
        return
    for r in list(roots):
        pts_r = cl_pts.get(r, [])
        if len(pts_r) == 1 and pts_r[0] in comp_pin_set and pts_r[0] not in anchor_set:
            px, py = pts_r[0]
            best_other = None
            best_md = 160
            for o in roots:
                if o == r or not cl_pts.get(o):
                    continue
                md = min(abs(px - qx) + abs(py - qy) for qx, qy in cl_pts[o])
                if md <= best_md:
                    best_md, best_other = md, o
            if best_other is not None:
                cl_pts[best_other].extend(pts_r)
                cl_segs[best_other].extend(cl_segs.get(r, []))
                cl_pts[r] = []


def _split_global_rail_into_spatial_clusters(
    net_name: str,
    comp_pins: Sequence[SchPt],
    anchors: Sequence[SchPt],
    corridor_segs: Sequence[Tuple[int, int, int, int]],
    pin_sides: Dict[SchPt, str],
    ic_pin_pts: Set[SchPt],
) -> List[NetRouteSpec]:
    """
    Partition a global rail (`"0"` / GND or multi-flag power rail) into natural local
    wire-connected clusters so separate local GND symbols never spawn spider-web cross-sheet
    wires, while every physically connected GND bus or nearby grounded pin routes cleanly.
    """
    all_pts = list(dict.fromkeys(list(comp_pins) + list(anchors)))
    if not all_pts:
        return []
    anchor_set = set(anchors)
    comp_pin_set = set(comp_pins)
    n_s = len(corridor_segs)
    uf = _build_global_rail_clusters_uf(all_pts, anchor_set, corridor_segs)

    cl_pts: Dict[int, List[SchPt]] = defaultdict(list)
    cl_segs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for s_i, seg in enumerate(corridor_segs):
        cl_segs[uf.find(s_i)].append(seg)
    for p_i, pt in enumerate(all_pts):
        cl_pts[uf.find(n_s + p_i)].append(pt)

    _merge_lone_comp_pin_clusters(cl_pts, cl_segs, comp_pin_set, anchor_set)

    specs: List[NetRouteSpec] = []
    for r in sorted(cl_pts.keys()):
        pts_r = list(dict.fromkeys(cl_pts[r]))
        if len(pts_r) < 2:
            continue
        if comp_pin_set and not any(p in comp_pin_set for p in pts_r):
            continue
        specs.append(
            NetRouteSpec(
                net_name=net_name,
                terminals=pts_r,
                corridor_segs=cl_segs.get(r, []),
                pin_sides={p: pin_sides[p] for p in pts_r if p in pin_sides},
                ic_pin_pts={p for p in pts_r if p in ic_pin_pts},
                is_global_rail=True,
            )
        )
    return specs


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
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_astar_connect_to_terminal",
    "_compute_net_bbox_g",
    "_nudge_anchor_off_obstacles",
    "_pin_exit_penalty",
    "_pt_to_orth_seg_dist",
    "_route_single_net_steiner",
    "_split_global_rail_into_spatial_clusters",
    "_step_dir_label",
    "_to_grid",
    "_to_sch",
    "route_schematic_nets_astar",
]
