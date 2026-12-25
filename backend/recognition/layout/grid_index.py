"""Grid spatial data structures for corridor-guided 2-layer (H/V) Steiner A* routing.

Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
Layer 1 of ``backend.recognition.layout`` (depends ONLY on ``planar``):
  - Grid coordinate helpers & direction constants (``GridPt``, ``_AXIS_H``, ``_AXIS_V``,
    ``_DIR_TO_VEC``, ``_OPPOSITE_DIR``, ``_to_grid``, ``_to_sch``)
  - Exact Manhattan corridor distance field (``CorridorDistanceField`` / ``_CorridorField``)
  - Static grid obstacle map (``_ObstacleMap``)
  - Axis-unified 2-layer (H/V) unit-edge occupancy grid with O(|route|) rip-up & restore
    (``_RouterOccupancy``)
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_cdt

from backend.recognition.ic.geometry import (
    IcObstacle,
    _ic_obstacle_horiz_span,
    _seg_hits_ic_interior,
)
from backend.vintage_library import GRID_SIZE

from .planar import SchPt, _merge_1d_intervals


GridPt = Tuple[int, int]  # Integer grid indices (gx, gy) where sch_x = gx * step

_AXIS_H = 0
_AXIS_V = 1
_EDGE_STEP: Tuple[Tuple[int, int], Tuple[int, int]] = ((1, 0), (0, 1))
_DIR_TO_VEC: Dict[str, Tuple[int, int]] = {
    "L": (-1, 0),
    "R": (1, 0),
    "T": (0, -1),
    "B": (0, 1),
}
_OPPOSITE_DIR: Dict[str, str] = {"L": "R", "R": "L", "T": "B", "B": "T"}


def _to_grid(pt: SchPt, step: int) -> GridPt:
    """Convert a `schematic_grid` coordinate `(x, y)` into rounded `unit_grid` indices.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
    Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `step` (`int` schematic units per cell).
    Outputs: `GridPt` `(gx, gy)` integer indices in `unit_grid`.
    """
    return (int(round(pt[0] / float(step))), int(round(pt[1] / float(step))))


def _to_sch(pt: GridPt, step: int) -> SchPt:
    """Convert a `unit_grid` index `(gx, gy)` back to a `schematic_grid` coordinate.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
    Inputs: `pt` (`GridPt` in `unit_grid`); `step` (`int` schematic units per cell).
    Outputs: `SchPt` `(gx * step, gy * step)` in `schematic_grid` (16u).
    """
    return (pt[0] * step, pt[1] * step)


# ---------------------------------------------------------------------------
# Corridor Distance Field Helper (Exact Grid-Space Manhattan Distance)
# ---------------------------------------------------------------------------


class CorridorDistanceField:
    """Manhattan corridor-deviation penalty field within a bounded `unit_grid` search box.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
    Uses a dense C-compiled taxicab distance transform (`<= 160_000` cells) for O(1)
    lookups and falls back automatically to direct segment distance on giant sparse boxes.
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
        """Build corridor edge sets and an optional dense Manhattan cost table.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `corridor_segs_g` (`Sequence[Tuple[int, int, int, int]]` in `unit_grid`);
            `min_gx`, `min_gy`, `max_gx`, `max_gy` (`int` inclusive `unit_grid` bounds);
            `clamp` (`int` max Manhattan distance); `weight`, `off_corridor_base` (`float`).
        Outputs: `None`; initializes `h_edges`, `v_edges`, `_segs_g`, `_table`, and `has_guide`.
        """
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
        self.edges: Tuple[Set[GridPt], Set[GridPt]] = (self.h_edges, self.v_edges)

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
        """Filter `unit_grid` corridor segments near the search box and index exact H/V edges.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `corridor_segs_g` (`Sequence[Tuple[int, int, int, int]]` in `unit_grid`);
            `min_gx`, `min_gy`, `max_gx`, `max_gy`, `pad` (`int` in `unit_grid`).
        Outputs: `List[Tuple[int, int, int, int]]` normalized clipped segments; mutates
            `self.h_edges` and `self.v_edges` in place.
        """
        clipped: List[Tuple[int, int, int, int]] = []
        h_edges, v_edges = self.h_edges, self.v_edges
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
        """Rasterize clipped corridor segments and compute the flat O(1) Manhattan cost table.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `clipped` (`Sequence[Tuple[int, int, int, int]]` segments in `unit_grid`).
        Outputs: `bool` (`True` if any cell landed inside the box and `self._table` was built,
            `False` otherwise).
        """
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
        """Return the corridor deviation penalty at `unit_grid` cell `(gx, gy)`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `cell_idx` (`int` row-major flat index `(gy - min_gy) * w + (gx - min_gx)`);
            `gx`, `gy` (`int` coordinates in `unit_grid`).
        Outputs: `float` penalty (`0.0` when on-corridor or unguided, else clamped taxicab cost).
        """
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
# Static Grid Obstacle Map
# ---------------------------------------------------------------------------


class _ObstacleMap:
    """Precomputed static `unit_grid` obstacle sets for A* routing.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
    Stores blocked interior points/edges for IC, op-amp, and magnetic-core boxes, IC wall
    edges, collinear 2-pin component body spans/spines, soft interiors, and per-net pin escapes.
    """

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
        """Rasterize static schematic obstacles and pin escapes onto `unit_grid`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `ic_world_boxes` (`Sequence[IcObstacle]` in `schematic_grid` 16u);
            `h_bodies_by_y`, `v_bodies_by_x` (2-pin body spans in `schematic_grid` 16u);
            `step` (`int`, default `GRID_SIZE = 16`); `comp_soft_interior_pts`
            (`Optional[Set[GridPt]]` in `unit_grid`); `pin_coord_to_tnet`, `pin_sides`
            (optional pin maps in `schematic_grid` 16u).
        Outputs: `None`; populates `hard_*`, `ic_wall_*`, `body_interior_pts`,
            `soft_interior_pts`, and `pin_escape_*` sets in `unit_grid`.
        """
        self.step = step
        self.hard_pts: Set[GridPt] = set()
        self.hard_h: Set[GridPt] = set()  # Unit H-edge (gx, gy) -- (gx+1, gy)
        self.hard_v: Set[GridPt] = set()  # Unit V-edge (gx, gy) -- (gx, gy+1)
        self.hard_edges: Tuple[Set[GridPt], Set[GridPt]] = (self.hard_h, self.hard_v)
        self.ic_wall_h: Set[GridPt] = set()
        self.ic_wall_v: Set[GridPt] = set()
        self.ic_wall_edges: Tuple[Set[GridPt], Set[GridPt]] = (self.ic_wall_h, self.ic_wall_v)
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
        """Populate `unit_grid` blocked points, interior edges, and boundary walls for IC boxes.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `ic_world_boxes` (`Sequence[IcObstacle]` in `schematic_grid` 16u);
            `step` (`int` schematic units per grid cell).
        Outputs: `None`; populates `hard_pts`, `hard_h`, `hard_v`, `ic_wall_h`, and `ic_wall_v`.
        """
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
        """Populate collinear blocked `unit_grid` edges and spine vertices for 2-pin bodies.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `h_bodies_by_y`, `v_bodies_by_x` (`Dict[int, List[Tuple[int, int]]]` spans in
            `schematic_grid` 16u); `step` (`int` schematic units per grid cell).
        Outputs: `None`; updates `hard_h`, `hard_v`, and `body_interior_pts` in `unit_grid`.
        """
        for axis, bodies_map in ((_AXIS_H, h_bodies_by_y), (_AXIS_V, v_bodies_by_x)):
            hard_set = self.hard_edges[axis]
            for coord, spans in bodies_map.items():
                gc = int(round(coord / float(step)))
                for blo, bhi in spans:
                    g_lo = int(round(blo / float(step)))
                    g_hi = int(round(bhi / float(step)))
                    if g_hi <= g_lo:
                        continue
                    for pos in range(g_lo, g_hi):
                        pt = (pos, gc) if axis == _AXIS_H else (gc, pos)
                        hard_set.add(pt)
                        if pos > g_lo:
                            self.body_interior_pts.add(pt)

    def _populate_pin_escapes(
        self,
        pin_coord_to_tnet: Dict[SchPt, str],
        sides_map: Dict[SchPt, str],
        step: int,
    ) -> None:
        """Register per-net `unit_grid` escape points and edges for pins near sloped walls.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `pin_coord_to_tnet` (`Dict[SchPt, str]` in `schematic_grid` 16u);
            `sides_map` (`Dict[SchPt, str]` outward side `"L"/"R"/"T"/"B"` in `schematic_grid`
            16u); `step` (`int` schematic units per grid cell).
        Outputs: `None`; populates `pin_escape_pts`, `pin_escape_h`, and `pin_escape_v`.
        """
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


# ---------------------------------------------------------------------------
# Axis-Unified 2-Layer (H/V) Occupancy Grid
# ---------------------------------------------------------------------------


class _RouterOccupancy:
    """Axis-unified 2-layer (H/V) `unit_grid` edge occupancy index for Steiner A* routing.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
    Tracks edge net ownership, active route IDs, and per-vertex per-net degrees to enforce
    zero cross-net shorts and enable O(|route|) PathFinder rip-up and rollback.
    """

    def __init__(self, terminal_owner: Dict[GridPt, str]) -> None:
        """Initialize terminal ownership and empty H/V edge and vertex occupancy tables.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `terminal_owner` (`Dict[GridPt, str]` mapping `unit_grid` pin terminals to nets).
        Outputs: `None`; allocates `(H, V)` owner/route/degree/edge maps and legacy aliases.
        """
        self.terminal_owner: Dict[GridPt, str] = dict(terminal_owner)
        self.edge_owner: Tuple[Dict[GridPt, str], Dict[GridPt, str]] = ({}, {})
        self.edge_routes: Tuple[Dict[GridPt, Set[int]], Dict[GridPt, Set[int]]] = (
            defaultdict(set),
            defaultdict(set),
        )
        self.node_deg: Tuple[Dict[GridPt, Dict[str, int]], Dict[GridPt, Dict[str, int]]] = (
            defaultdict(dict),
            defaultdict(dict),
        )
        self.route_edges: Tuple[Dict[int, Set[GridPt]], Dict[int, Set[GridPt]]] = (
            defaultdict(set),
            defaultdict(set),
        )
        # Direct aliases preserving legacy H/V attribute names at zero cost
        self.h_edge_owner, self.v_edge_owner = self.edge_owner
        self.h_edge_routes, self.v_edge_routes = self.edge_routes
        self.h_node_deg, self.v_node_deg = self.node_deg
        self.route_h_edges, self.route_v_edges = self.route_edges
        self.route_net: Dict[int, str] = {}

    @staticmethod
    def _adjust_node_deg(deg_map: Dict[GridPt, Dict[str, int]], pt: GridPt, net_name: str, delta: int) -> None:
        """Increment or decrement a net's incident wire degree at `unit_grid` vertex `pt`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `deg_map` (`Dict[GridPt, Dict[str, int]]`); `pt` (`GridPt` in `unit_grid`);
            `net_name` (`str`); `delta` (`int` signed degree change).
        Outputs: `None`; mutates `deg_map` in place and prunes zero-degree entries.
        """
        if delta > 0:
            d = deg_map[pt]
            d[net_name] = d.get(net_name, 0) + delta
            return
        d = deg_map.get(pt)
        if not d:
            return
        nv = d.get(net_name, 0) + delta
        if nv <= 0:
            d.pop(net_name, None)
            if not d:
                deg_map.pop(pt, None)
        else:
            d[net_name] = nv

    def add_unit_edge(self, route_id: int, net_name: str, axis: int, edge: GridPt) -> None:
        """Record one occupied `unit_grid` H or V edge for `(route_id, net_name)`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `route_id` (`int`); `net_name` (`str`); `axis` (`int`, `_AXIS_H` or `_AXIS_V`);
            `edge` (`GridPt` lower-left origin in `unit_grid`).
        Outputs: `None`; updates `route_net`, `route_edges`, `edge_routes`, and (on first
            occupant) `edge_owner` and endpoint `node_deg`.
        """
        self.route_net[route_id] = net_name
        r_edges = self.route_edges[axis][route_id]
        if edge in r_edges:
            return
        r_edges.add(edge)
        routes = self.edge_routes[axis][edge]
        was_empty = not routes
        routes.add(route_id)
        if was_empty:
            self.edge_owner[axis][edge] = net_name
            gx, gy = edge
            dx, dy = _EDGE_STEP[axis]
            deg_map = self.node_deg[axis]
            self._adjust_node_deg(deg_map, (gx, gy), net_name, 1)
            self._adjust_node_deg(deg_map, (gx + dx, gy + dy), net_name, 1)

    def commit_path(self, route_id: int, net_name: str, pts: Sequence[GridPt]) -> None:
        """Commit every consecutive unit step of an orthogonal `unit_grid` path into occupancy.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `route_id` (`int`); `net_name` (`str`); `pts` (`Sequence[GridPt]` orthogonal
            unit-step vertices in `unit_grid`).
        Outputs: `None`; registers each H/V unit edge via `add_unit_edge`.
        """
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if y1 == y2 and abs(x2 - x1) == 1:
                self.add_unit_edge(route_id, net_name, _AXIS_H, (min(x1, x2), y1))
            elif x1 == x2 and abs(y2 - y1) == 1:
                self.add_unit_edge(route_id, net_name, _AXIS_V, (x1, min(y1, y2)))

    def rip_up_route(self, route_id: int) -> Tuple[Set[GridPt], Set[GridPt]]:
        """Remove all H and V `unit_grid` edges belonging to `route_id` for rip-up/reroute.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `route_id` (`int` route identifier).
        Outputs: `Tuple[Set[GridPt], Set[GridPt]]` `(old_h_edges, old_v_edges)` in `unit_grid`
            for rollback; clears edge owners and endpoint degrees for vacated edges.
        """
        net_name = self.route_net.get(route_id, "")
        removed: List[Set[GridPt]] = []
        for axis in (_AXIS_H, _AXIS_V):
            old_edges = set(self.route_edges[axis].pop(route_id, ()))
            removed.append(old_edges)
            dx, dy = _EDGE_STEP[axis]
            e_routes = self.edge_routes[axis]
            e_owner = self.edge_owner[axis]
            deg_map = self.node_deg[axis]
            for edge in old_edges:
                routes = e_routes.get(edge)
                if routes is not None:
                    routes.discard(route_id)
                    if not routes:
                        e_routes.pop(edge, None)
                        owner = e_owner.pop(edge, net_name)
                        gx, gy = edge
                        self._adjust_node_deg(deg_map, (gx, gy), owner, -1)
                        self._adjust_node_deg(deg_map, (gx + dx, gy + dy), owner, -1)
        return removed[0], removed[1]

    def restore_route(
        self, route_id: int, net_name: str, h_edges: Iterable[GridPt], v_edges: Iterable[GridPt]
    ) -> None:
        """Restore previously ripped-up H and V `unit_grid` edge sets for `(route_id, net_name)`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `route_id` (`int`); `net_name` (`str`); `h_edges`, `v_edges` (`Iterable[GridPt]`
            in `unit_grid`).
        Outputs: `None`; re-inserts all edges via `add_unit_edge`.
        """
        for axis, edges in ((_AXIS_H, h_edges), (_AXIS_V, v_edges)):
            for e in edges:
                self.add_unit_edge(route_id, net_name, axis, e)

    def has_foreign_wire(self, pt: GridPt, net_name: str) -> bool:
        """Return True if any net other than `net_name` has wire degree at `unit_grid` `pt`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `pt` (`GridPt` in `unit_grid`); `net_name` (`str`).
        Outputs: `bool` indicating whether a foreign net occupies vertex `pt`.
        """
        return any(m != net_name for deg_map in self.node_deg for m in deg_map.get(pt, ()))

    def is_pure_foreign_crossing(self, pt: GridPt, net_name: str, move_axis: int) -> bool:
        """Check whether `pt` holds only a straight perpendicular foreign pass-through wire.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `pt` (`GridPt` in `unit_grid`); `net_name` (`str`); `move_axis` (`int`,
            `_AXIS_H` or `_AXIS_V` of the crossing wire).
        Outputs: `bool` (`True` iff `pt` is not a terminal, has zero foreign degree on
            `move_axis`, and has only degree-2 foreign wire(s) on `1 - move_axis`).
        """
        if pt in self.terminal_owner:
            return False
        same_d = self.node_deg[move_axis].get(pt)
        if same_d and any(m != net_name for m in same_d):
            return False
        perp_d = self.node_deg[1 - move_axis].get(pt)
        if not perp_d:
            return False
        return all(m != net_name and deg == 2 for m, deg in perp_d.items())

    def blocking_routes_along_path(
        self, pts: Sequence[GridPt], net_name: str
    ) -> Tuple[Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
        """Identify foreign blocking routes, contested edges, and contested vertices along `pts`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `pts` (`Sequence[GridPt]` congestion-mode orthogonal path in `unit_grid`);
            `net_name` (`str`).
        Outputs: `Tuple[Set[int], List[Tuple[int, GridPt]], List[GridPt]]`
            `(blockers, contested_edges, contested_pts)` in `unit_grid`.
        """
        blockers: Set[int] = set()
        contested_edges: List[Tuple[int, GridPt]] = []
        contested_pts: List[GridPt] = []

        for idx, ((x1, y1), (x2, y2)) in enumerate(zip(pts, pts[1:])):
            axis = _AXIS_H if y1 == y2 else _AXIS_V
            edge = (min(x1, x2), y1) if axis == _AXIS_H else (x1, min(y1, y2))
            owner = self.edge_owner[axis].get(edge)
            if owner is not None and owner != net_name:
                blockers.update(self.edge_routes[axis].get(edge, ()))
                contested_edges.append((axis, edge))

            v = (x2, y2)
            is_end = idx == len(pts) - 2
            turns_here = (not is_end) and ((_AXIS_H if pts[idx + 2][1] == y2 else _AXIS_V) != axis)
            if self.has_foreign_wire(v, net_name):
                if is_end or turns_here or not self.is_pure_foreign_crossing(v, net_name, axis):
                    contested_pts.append(v)
                    for ax, (dx, dy) in enumerate(_EDGE_STEP):
                        for e in ((v[0] - dx, v[1] - dy), v):
                            if self.edge_owner[ax].get(e) not in (None, net_name):
                                blockers.update(self.edge_routes[ax].get(e, ()))
        return blockers, contested_edges, contested_pts

    def valid_tree_nodes(
        self, route_id: int, net_name: str, connected_terminals: Iterable[GridPt]
    ) -> Set[GridPt]:
        """Collect all foreign-wire-free Steiner tree vertices where `route_id` may attach.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `route_id` (`int`); `net_name` (`str`); `connected_terminals`
            (`Iterable[GridPt]` already-connected pins in `unit_grid`).
        Outputs: `Set[GridPt]` of safe attachment vertices in `unit_grid`.
        """
        pts: Set[GridPt] = {t for t in connected_terminals if not self.has_foreign_wire(t, net_name)}
        for axis, (dx, dy) in enumerate(_EDGE_STEP):
            for gx, gy in self.route_edges[axis].get(route_id, ()):
                for p in ((gx, gy), (gx + dx, gy + dy)):
                    if not self.has_foreign_wire(p, net_name):
                        pts.add(p)
        return pts

    def export_coalesced_wires(
        self, step: int
    ) -> Tuple[Dict[str, List[Tuple[int, int, int, int]]], List[Tuple[int, int, int, int, str]]]:
        """Scale occupied `unit_grid` edges by `step` and merge collinear segments per net.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Grid Index).
        Inputs: `step` (`int` schematic units per grid cell, typically `GRID_SIZE = 16`).
        Outputs: `Tuple[Dict[str, List[Tuple[int, int, int, int]]], List[Tuple[int, int, int, int, str]]]`
            `(wires_by_net, accepted_wires)` in `schematic_grid` (16u).
        """
        by_axis: Tuple[Dict[str, Dict[int, List[Tuple[int, int]]]], Dict[str, Dict[int, List[Tuple[int, int]]]]] = (
            defaultdict(lambda: defaultdict(list)),
            defaultdict(lambda: defaultdict(list)),
        )
        for (gx, gy), net_name in self.edge_owner[_AXIS_H].items():
            by_axis[_AXIS_H][net_name][gy * step].append((gx * step, (gx + 1) * step))
        for (gx, gy), net_name in self.edge_owner[_AXIS_V].items():
            by_axis[_AXIS_V][net_name][gx * step].append((gy * step, (gy + 1) * step))

        wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        accepted_wires: List[Tuple[int, int, int, int, str]] = []
        for net_name in sorted(set(by_axis[0].keys()) | set(by_axis[1].keys())):
            for y, ivals in sorted(by_axis[0].get(net_name, {}).items()):
                for c0, c1 in _merge_1d_intervals(ivals):
                    wires_by_net[net_name].append((c0, y, c1, y))
                    accepted_wires.append((c0, y, c1, y, net_name))
            for x, ivals in sorted(by_axis[1].get(net_name, {}).items()):
                for c0, c1 in _merge_1d_intervals(ivals):
                    wires_by_net[net_name].append((x, c0, x, c1))
                    accepted_wires.append((x, c0, x, c1, net_name))
        return dict(wires_by_net), accepted_wires


__all__ = [
    "CorridorDistanceField",
    "GridPt",
    "SchPt",
    "_AXIS_H",
    "_AXIS_V",
    "_CorridorField",
    "_DIR_TO_VEC",
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_to_grid",
    "_to_sch",
]
