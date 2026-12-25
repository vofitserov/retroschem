"""Corridor-guided 2-layer (H/V) orthogonal Steiner A* router & PathFinder rip-up.

Layer 2 of ``backend.recognition.layout`` (depends ONLY on ``planar`` and ``grid_index``):
  - Public routing specs & results (``NetRouteSpec``, ``AStarRouteResult``)
  - Immutable search config & PathFinder history containers (``_AStarConfig``, ``_HistoryPenalties``)
  - Multi-source single-target orthogonal A* (``_astar_connect_to_terminal``),
    per-net Steiner tree routing (``_route_single_net_steiner``), and bounded PathFinder
    rip-up-and-reroute orchestrator (``route_schematic_nets_astar``)
  - Re-exports grid spatial primitives from ``grid_index`` for backward compatibility.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from backend.recognition.ic.geometry import IcObstacle
from backend.vintage_library import GRID_SIZE

from .grid_index import (
    CorridorDistanceField,
    GridPt,
    _AXIS_H,
    _AXIS_V,
    _CorridorField,
    _DIR_TO_VEC,
    _OPPOSITE_DIR,
    _ObstacleMap,
    _RouterOccupancy,
    _to_grid,
    _to_sch,
)
from .planar import SchPt


# ---------------------------------------------------------------------------
# Public Dataclasses & Internal Config / History Containers
# ---------------------------------------------------------------------------


@dataclass
class NetRouteSpec:
    """Routing specification for one electrical net or global-rail spatial cluster in `schematic_grid` (16u)."""

    net_name: str
    terminals: List[SchPt]
    corridor_segs: List[Tuple[int, int, int, int]] = field(default_factory=list)
    pin_sides: Dict[SchPt, str] = field(default_factory=dict)
    ic_pin_pts: Set[SchPt] = field(default_factory=set)
    is_global_rail: bool = False


@dataclass
class AStarRouteResult:
    """Aggregated routing outputs, unrouted diagnostics, and PathFinder stats from `route_schematic_nets_astar`."""

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = field(default_factory=dict)
    accepted_wires: List[Tuple[int, int, int, int, str]] = field(default_factory=list)
    unrouted_nets: Set[str] = field(default_factory=set)
    unrouted_terminals: Dict[str, List[SchPt]] = field(default_factory=dict)
    ripped_up_count: int = 0
    reroute_passes: int = 0
    per_net_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class _AStarConfig:
    """Immutable routing costs and search limits forwarded across Steiner A* passes."""

    step: int = GRID_SIZE
    max_ripup_passes: int = 3
    bend_penalty: float = 2.5
    crossing_penalty: float = 4.5
    corridor_weight: float = 1.6
    corridor_clamp: int = 6
    congestion_base_penalty: float = 80.0
    history_increment: float = 12.0
    max_expansions_per_pair: int = 35_000


@dataclass
class _HistoryPenalties:
    """PathFinder historical congestion penalties indexed by axis (`0=H`, `1=V`) and `unit_grid` vertex."""

    edges: Tuple[Dict[GridPt, float], Dict[GridPt, float]] = field(
        default_factory=lambda: (defaultdict(float), defaultdict(float))
    )
    pts: Dict[GridPt, float] = field(default_factory=lambda: defaultdict(float))

    def bump(self, c_edges: Iterable[Tuple[int, GridPt]], c_pts: Iterable[GridPt], delta: float) -> None:
        """Increment PathFinder historical congestion penalties on contested edges and vertices.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: `c_edges` (iterable of `(axis, GridPt)` in `unit_grid`), `c_pts` (iterable of `GridPt` in `unit_grid`), and `delta` (float penalty increment).
        Outputs: `None`; mutates `self.edges` and `self.pts` in place.
        """
        for ax, edge in c_edges:
            self.edges[ax][edge] += delta
        for pt in c_pts:
            self.pts[pt] += delta


# ---------------------------------------------------------------------------
# Pin Exit Direction & Single-Step Neighbor Evaluation
# ---------------------------------------------------------------------------


def _step_dir_label(ux: int, uy: int, vx: int, vy: int) -> str:
    """Return the cardinal direction label (`"R"`, `"L"`, `"B"`, or `"T"`) for a step from `(ux, uy)` to `(vx, vy)`.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `ux`, `uy`, `vx`, `vy` (int coordinates of adjacent points in `unit_grid` or `schematic_grid`).
    Outputs: Single-character cardinal direction string (`"R"`, `"L"`, `"B"`, or `"T"`).
    """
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
    """Compute the cost penalty for departing from or entering a pin off its natural outward side (`L/R/T/B`).

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `pin_pt`, `neighbor_pt` (`GridPt` in `unit_grid`), `pin_sides_g` (`Dict[GridPt, str]`), `ic_pins_g`, `same_net_pins_g` (`Set[GridPt]`), and optional float penalties (`inward_pen`, `ic_off_axis_pen`, `passive_off_axis_pen`).
    Outputs: Float penalty (`0.0` for outward exits, unannotated pins, or direct same-net pin-to-pin jumpers; otherwise inward or off-axis penalty).
    """
    side = pin_sides_g.get(pin_pt)
    if not side or neighbor_pt in same_net_pins_g:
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
    """Prebound axis-indexed read-only tables and penalty weights for one A* terminal search."""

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
        "hard_edges",
        "esc_pts",
        "esc_edges",
        "ic_wall_edges",
        "body_int",
        "soft_int",
        "term_owner",
        "edge_owner",
        "has_foreign_wire",
        "is_pure_cross",
        "corr_cost",
        "corr_has_guide",
        "corr_off_base",
        "corr_edges",
        "bend_penalty",
        "crossing_penalty",
        "congestion_base_penalty",
        "history_edges",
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
        cfg: _AStarConfig,
        history: _HistoryPenalties,
        allow_foreign: bool,
        use_history: bool,
    ) -> None:
        """Bind read-only obstacle, occupancy, corridor, penalty, and history lookups for one A* search.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: Goal `(tx, ty)` and bbox origin/width `(min_gx, min_gy, w)` in `unit_grid`, `net_name`, pin metadata (`same_net_pins_g`, `pin_sides_g`, `ic_pins_g`), `obs`, `occ`, `corridor`, `cfg`, `history`, and search flags (`allow_foreign`, `use_history`).
        Outputs: `None`; populates all slotted attributes on `self`.
        """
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
        self.hard_edges = obs.hard_edges
        self.esc_pts = obs.pin_escape_pts.get(net_name, ())
        self.esc_edges = (
            obs.pin_escape_h.get(net_name, ()),
            obs.pin_escape_v.get(net_name, ()),
        )
        self.ic_wall_edges = obs.ic_wall_edges
        self.body_int = obs.body_interior_pts
        self.soft_int = obs.soft_interior_pts
        self.term_owner = occ.terminal_owner
        self.edge_owner = occ.edge_owner
        self.has_foreign_wire = occ.has_foreign_wire
        self.is_pure_cross = occ.is_pure_foreign_crossing
        self.corr_cost = corridor.cost_at_idx
        self.corr_has_guide = corridor.has_guide
        self.corr_off_base = corridor.off_corridor_base
        self.corr_edges = corridor.edges
        self.bend_penalty = cfg.bend_penalty
        self.crossing_penalty = cfg.crossing_penalty
        self.congestion_base_penalty = cfg.congestion_base_penalty
        self.history_edges = history.edges
        self.history_pt = history.pts
        self.allow_foreign = allow_foreign
        self.use_history = use_history


def _pack_astar_state(gx: int, gy: int, axis: int, min_gx: int, min_gy: int, w: int, use_dense: bool) -> int:
    """Pack a `(gx, gy, axis)` A* search state into a single non-negative integer key.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `gx`, `gy` (`unit_grid` ints), `axis` (`0=H` or `1=V`), bbox origin/width `(min_gx, min_gy, w)` in `unit_grid`, and `use_dense` (bool selecting dense vs. sparse stride encoding).
    Outputs: Packed integer state key encoding `(gx, gy, axis)`.
    """
    if use_dense:
        return ((gy - min_gy) * w + (gx - min_gx)) * 2 + axis
    return ((gy + _SPARSE_OFF) * _SPARSE_STRIDE + (gx + _SPARSE_OFF)) * 2 + axis


def _unpack_astar_state(key: int, min_gx: int, min_gy: int, w: int, use_dense: bool) -> Tuple[int, int, int]:
    """Unpack a packed integer A* state key back into `(gx, gy, axis)`.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `key` (packed int state), bbox origin/width `(min_gx, min_gy, w)` in `unit_grid`, and `use_dense` (bool matching packing mode).
    Outputs: Tuple `(gx, gy, axis)` in `unit_grid` with `axis` in `{0, 1}`.
    """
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
    """Seed in-bounds Steiner tree nodes into the A* open heap with axis-aware departure costs.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `sources` (`Set[GridPt]`), goal `(tx, ty)`, bbox bounds `(min_gx, min_gy, max_gx, max_gy, w)` in `unit_grid`, `net_name`, `same_net_pins_g`, `occ` (`_RouterOccupancy`), `use_dense`, and mutable `g_cost` and `heap`.
    Outputs: `Set[GridPt]` of in-bounds seeded source nodes in `unit_grid`; mutates `g_cost` and `heap` in place.
    """
    h_node_deg, v_node_deg = occ.node_deg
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
    """Evaluate the single-step A* transition cost from `(ux, uy)` to `(vx, vy)` along `move_ax`, or reject blocked moves.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `ctx` (`_AStarStepContext`), source `(ux, uy)`, arrival axis `cur_ax`, `u_is_seed` (bool), neighbor `(vx, vy)` in `unit_grid`, and `move_ax` (`0=H`, `1=V`).
    Outputs: Total float step cost (step, bend, crossing, corridor, pin-exit, soft interior, IC wall, congestion, and history costs), or `None` if blocked.
    """
    u_pt = (ux, uy)
    v_pt = (vx, vy)
    # 1. Static hard obstacles (IC interiors, magnetic cores, collinear 2-pin bodies, foreign pins)
    if v_pt in ctx.hard_pts and v_pt not in ctx.esc_pts:
        return None
    t_own = ctx.term_owner.get(v_pt)
    if t_own is not None and t_own != ctx.net_name:
        return None

    edge = (ux if ux < vx else vx, uy) if move_ax == _AXIS_H else (ux, uy if uy < vy else vy)
    if edge in ctx.hard_edges[move_ax] and edge not in ctx.esc_edges[move_ax]:
        return None

    # 2. Dynamic wire conflicts, wall/history costs, and legal bare perpendicular crossings
    e_owner = ctx.edge_owner[move_ax].get(edge)
    extra = (
        1.2
        if (edge in ctx.ic_wall_edges[move_ax] and not (u_pt in ctx.same_net_pins_g and v_pt in ctx.same_net_pins_g))
        else 0.0
    )
    if ctx.use_history:
        extra += ctx.history_edges[move_ax].get(edge, 0.0)

    if e_owner is not None and e_owner != ctx.net_name:
        if not ctx.allow_foreign:
            return None
        extra += ctx.congestion_base_penalty

    v_is_goal = vx == ctx.tx and vy == ctx.ty
    if ctx.has_foreign_wire(v_pt, ctx.net_name):
        if (not v_is_goal) and ctx.is_pure_cross(v_pt, ctx.net_name, move_ax):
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
    on_corr_edge = ctx.corr_has_guide and (edge in ctx.corr_edges[move_ax])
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
    """Reconstruct an ordered unit-grid polyline from a seeded source to the goal using packed parent pointers.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `best_goal_state` (packed int goal key), `parent` (dense list or sparse dict of parent keys), bbox origin/width `(min_gx, min_gy, w)` in `unit_grid`, and `use_dense` (bool).
    Outputs: Ordered `List[GridPt]` from source to goal in `unit_grid`.
    """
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
    """Execute the 2-layer (H/V) orthogonal A* expansion loop until reaching the goal or hitting the expansion limit.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `ctx` (`_AStarStepContext`), mutable `g_cost`, `parent`, and min-`heap`, `seed_pts` (`Set[GridPt]`), bbox maxima `(max_gx, max_gy)` in `unit_grid`, `use_dense` (bool), and `max_expansions` (int).
    Outputs: Packed goal state integer if reached, else `-1`; mutates `g_cost`, `parent`, and `heap` in place.
    """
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
    bbox: Tuple[int, int, int, int],
    cfg: _AStarConfig,
    history: _HistoryPenalties,
    allow_foreign: bool = False,
    use_history: bool = True,
    max_expansions: Optional[int] = None,
) -> Optional[List[GridPt]]:
    """Run multi-source single-target 2-layer (H/V) orthogonal A* from an existing Steiner tree to `goal`.

    Using multi-source `sources -> goal` preserves an O(1) admissible Manhattan heuristic
    regardless of how large the existing Steiner tree is.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `sources` (`Set[GridPt]`), `goal` (`GridPt`), `bbox` (`(min_gx, min_gy, max_gx, max_gy)`) in `unit_grid`, `net_name`, pin metadata (`same_net_pins_g`, `pin_sides_g`, `ic_pins_g`), `obs`, `occ`, `corridor`, `cfg`, `history`, and flags (`allow_foreign`, `use_history`, `max_expansions`).
    Outputs: Ordered `List[GridPt]` path in `unit_grid` from a source node to `goal`, or `None` if unreachable.
    """
    if goal in sources:
        return [goal]

    min_gx, min_gy, max_gx, max_gy = bbox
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
        obs=obs, occ=occ, corridor=corridor, cfg=cfg, history=history,
        allow_foreign=allow_foreign, use_history=use_history,
    )
    limit = cfg.max_expansions_per_pair if max_expansions is None else max_expansions
    best_goal_state = _run_astar_loop(
        ctx, g_cost, parent, heap, seed_pts, max_gx, max_gy, use_dense, limit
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
    """Compute a bounded unit-grid search box spanning a net's terminals, corridor guides, and intersecting ICs.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `terms_g` (`Sequence[GridPt]`) and `corridor_g` (`Sequence[Tuple[int, int, int, int]]`) in `unit_grid`, `ic_world_boxes` (`Sequence[IcObstacle]` in `schematic_grid`), `step` (int grid step), and `margin` (int `unit_grid` padding).
    Outputs: Bounding box tuple `(min_gx, min_gy, max_gx, max_gy)` in `unit_grid`.
    """
    xs = [p[0] for p in terms_g]
    ys = [p[1] for p in terms_g]
    for x1, y1, x2, y2 in corridor_g:
        xs.extend((x1, x2))
        ys.extend((y1, y2))
    min_gx, max_gx = min(xs) - margin, max(xs) + margin
    min_gy, max_gy = min(ys) - margin, max(ys) + margin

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
    """Initialize incremental Steiner routing by picking the closest Manhattan terminal pair first.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `terms_g` (`Sequence[GridPt]` with length >= 2 in `unit_grid`).
    Outputs: Tuple `(connected, remaining)` of `List[GridPt]` with the closest pair split across `connected[0]` and `remaining[0]`.
    """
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
        cfg: _AStarConfig,
        history: _HistoryPenalties,
        use_history: bool,
    ) -> None:
        """Initialize the tight search box and corridor distance field for one net's Steiner pair routing.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: `net_name`, `terms_g`, `corridor_g`, `pin_sides_g`, `ic_pins_g` in `unit_grid`, `obs`, `occ`, `ic_world_boxes` (`schematic_grid`), `cfg`, `history`, and `use_history` (bool).
        Outputs: `None`; populates tight `bbox_small`/`corr_small` and defers wide fallback fields on `self`.
        """
        self.net_name = net_name
        self.terms_g = terms_g
        self.corridor_g = corridor_g
        self.same_net_pins_g = set(terms_g)
        self.pin_sides_g = pin_sides_g
        self.ic_pins_g = ic_pins_g
        self.obs = obs
        self.occ = occ
        self.ic_world_boxes = ic_world_boxes
        self.cfg = cfg
        self.history = history
        self.use_history = use_history
        self.bbox_small = _compute_net_bbox_g(terms_g, corridor_g, ic_world_boxes, cfg.step, margin=12)
        self.corr_small = CorridorDistanceField(
            corridor_g, *self.bbox_small, clamp=cfg.corridor_clamp, weight=cfg.corridor_weight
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
        """Run `_astar_connect_to_terminal` for one `(sources, target)` query inside a given box and corridor field.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: `sources` (`Set[GridPt]`), `target` (`GridPt`), `bbox` (`unit_grid`), `corridor` (`CorridorDistanceField`), `allow_foreign` (bool), and `max_expansions` (int).
        Outputs: Ordered `List[GridPt]` path in `unit_grid`, or `None` if no route is found.
        """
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
            bbox=bbox,
            cfg=self.cfg,
            history=self.history,
            allow_foreign=allow_foreign,
            use_history=self.use_history,
            max_expansions=max_expansions,
        )

    def run(self, sources: Set[GridPt], target: GridPt, *, allow_foreign: bool) -> Optional[List[GridPt]]:
        """Route from `sources` to `target` in the tight corridor box, lazily falling back to a wider gentler box.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: `sources` (`Set[GridPt]`), `target` (`GridPt`) in `unit_grid`, and `allow_foreign` (bool).
        Outputs: Ordered `List[GridPt]` path in `unit_grid`, or `None`; lazily caches `self.bbox_wide` and `self.corr_wide`.
        """
        path = self._run_in_box(
            sources, target, self.bbox_small, self.corr_small,
            allow_foreign=allow_foreign, max_expansions=self.cfg.max_expansions_per_pair,
        )
        if path is not None:
            return path
        if self.bbox_wide is None:
            self.bbox_wide = _compute_net_bbox_g(
                self.terms_g, self.corridor_g, self.ic_world_boxes, self.cfg.step, margin=28
            )
            self.corr_wide = CorridorDistanceField(
                self.corridor_g, *self.bbox_wide, clamp=12, weight=0.45, off_corridor_base=0.85
            )
        assert self.corr_wide is not None
        return self._run_in_box(
            sources, target, self.bbox_wide, self.corr_wide,
            allow_foreign=allow_foreign, max_expansions=self.cfg.max_expansions_per_pair * 2,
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
    cfg: _AStarConfig,
    history: _HistoryPenalties,
    use_history: bool,
) -> Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
    """Route all terminals of one net into an orthogonal Steiner tree on `occ`, diagnosing blockers on failure.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `route_id` (int), `spec` (`NetRouteSpec`), `terms_g`, `corridor_g`, `pin_sides_g`, `ic_pins_g` in `unit_grid`, `obs`, `occ`, `ic_world_boxes` (`schematic_grid`), `cfg`, `history`, and `use_history` (bool).
    Outputs: Tuple `(failed_terms, diag_blockers, diag_edges, diag_pts)` in `unit_grid`; commits routed paths to `occ` in place.
    """
    net_name = spec.net_name
    if len(terms_g) < 2:
        return [], set(), [], []

    pair_router = _SteinerPairRouter(
        net_name=net_name, terms_g=terms_g, corridor_g=corridor_g, pin_sides_g=pin_sides_g,
        ic_pins_g=ic_pins_g, obs=obs, occ=occ, ic_world_boxes=ic_world_boxes,
        cfg=cfg, history=history, use_history=use_history,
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
    """Compute the deterministic routing priority key placing short local and tight IC-fanout nets before global rails.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `item` tuple `(raw_idx, spec, terms_g, corr_g, sides_g, ic_g)` with coordinates in `unit_grid`.
    Outputs: Sort-key tuple `(is_global_rail, has_tight_ic, fanout_bucket, hpwl, net_name, raw_idx)`.
    """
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
    """Reserve terminal ownership, convert and filter net geometries to `unit_grid`, and sort routes deterministically.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `net_specs` (`Sequence[NetRouteSpec]` in `schematic_grid`), `pin_coord_to_tnet` (`Dict[SchPt, str]`), `obs` (`_ObstacleMap`), and `step` (int grid step).
    Outputs: Tuple `(terminal_owner, by_id, route_order)` mapping unit-grid terminals to nets, route IDs to prepared specs, and deterministic routing order.
    """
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


def _attempt_ripup_group(
    rid: int,
    b_ids: List[int],
    by_id: Dict[int, _PreparedRoute],
    occ: _RouterOccupancy,
    failed_by_route: Dict[int, List[GridPt]],
    blockers_by_route: Dict[int, Set[int]],
    route_one: Callable[[int, bool], Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]],
    history: _HistoryPenalties,
    history_increment: float,
) -> Tuple[bool, int]:
    """Snapshot, rip up, and reroute a blocked net with its blockers, rolling back if total failures do not drop.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `rid` (failed route ID), `b_ids` (blocker route IDs), `by_id`, `occ`, `failed_by_route`, `blockers_by_route`, `route_one` callback, `history`, and `history_increment` (float).
    Outputs: Tuple `(improved, ripped_blocker_count)`; mutates `occ`, `failed_by_route`, `blockers_by_route`, and `history` in place.
    """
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
        history.bump(new_c_edges, new_c_pts, history_increment)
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
    history.bump(new_c_edges, new_c_pts, history_increment * 0.75)
    return False, len(b_ids)


def _run_pathfinder_ripup_passes(
    route_order: List[int],
    by_id: Dict[int, _PreparedRoute],
    occ: _RouterOccupancy,
    failed_by_route: Dict[int, List[GridPt]],
    blockers_by_route: Dict[int, Set[int]],
    route_one: Callable[[int, bool], Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]],
    history: _HistoryPenalties,
    cfg: _AStarConfig,
) -> Tuple[int, int]:
    """Run bounded PathFinder rip-up-and-reroute passes over routes with failed terminals and known blockers.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `route_order`, `by_id`, `occ`, `failed_by_route`, `blockers_by_route`, `route_one` callback, `history`, and `cfg` (`_AStarConfig`).
    Outputs: Tuple `(ripped_up_count, reroute_passes)`; mutates `occ`, failure/blocker dicts, and `history` in place.
    """
    ripped_up_count = 0
    reroute_passes = 0
    for pass_i in range(cfg.max_ripup_passes):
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
                route_one, history, cfg.history_increment,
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
    """Export coalesced schematic-grid wires from occupancy state and summarize per-net routing statistics.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `route_order`, `by_id`, `failed_by_route` (`unit_grid`), `occ` (`_RouterOccupancy`), `step` (int grid step), `ripped_up_count`, and `reroute_passes`.
    Outputs: `AStarRouteResult` with coalesced wires and unrouted terminal coordinates in `schematic_grid` (16u).
    """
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
    """Route all schematic nets on the CAD grid using 2-layer (H/V) obstacle-aware corridor-guided Steiner A* with PathFinder rip-up.

    Enforces zero IC/core interior crossings, zero collinear 2-pin body crossings, zero cross-net
    shorts (permitting bare perpendicular wire-interior crossings), and acyclic terminal-anchored trees.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
    Inputs: `net_specs` (`Sequence[NetRouteSpec]`), `pin_coord_to_tnet`, `ic_world_boxes`, `h_bodies_by_y`, `v_bodies_by_x`, `comp_soft_interior_pts` in `schematic_grid` (16u), plus grid `step`, rip-up count, and cost/expansion limits.
    Outputs: `AStarRouteResult` with coalesced wires, unrouted diagnostics, and PathFinder statistics in `schematic_grid` (16u).
    """
    cfg = _AStarConfig(
        step=step,
        max_ripup_passes=max_ripup_passes,
        bend_penalty=bend_penalty,
        crossing_penalty=crossing_penalty,
        corridor_weight=corridor_weight,
        corridor_clamp=corridor_clamp,
        congestion_base_penalty=congestion_base_penalty,
        history_increment=history_increment,
        max_expansions_per_pair=max_expansions_per_pair,
    )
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
    history = _HistoryPenalties()
    failed_by_route: Dict[int, List[GridPt]] = {}
    blockers_by_route: Dict[int, Set[int]] = {}

    def _route_one(rid: int, use_history: bool) -> Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
        """Route one prepared net ID on the shared occupancy grid with optional PathFinder history penalties.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — A*)
        Inputs: `rid` (int prepared route ID) and `use_history` (bool enabling historical congestion penalties).
        Outputs: Tuple `(failed_terms, diag_blockers, diag_edges, diag_pts)` in `unit_grid`; commits paths to `occ` in place.
        """
        spec, terms_g, corr_g, sides_g, ic_g = by_id[rid]
        return _route_single_net_steiner(
            rid, spec, terms_g, corr_g, sides_g, ic_g, obs, occ, ic_world_boxes,
            cfg=cfg, history=history, use_history=use_history,
        )

    # Pass 0: Initial strict routing pass across all nets
    for rid in route_order:
        f_terms, b_ids, c_edges, c_pts = _route_one(rid, False)
        if f_terms:
            failed_by_route[rid] = f_terms
            blockers_by_route[rid] = b_ids
            history.bump(c_edges, c_pts, cfg.history_increment)

    ripped_up_count, reroute_passes = _run_pathfinder_ripup_passes(
        route_order, by_id, occ, failed_by_route, blockers_by_route, _route_one, history, cfg
    )
    return _build_astar_route_result(route_order, by_id, failed_by_route, occ, step, ripped_up_count, reroute_passes)


__all__ = [
    "AStarRouteResult",
    "CorridorDistanceField",
    "GridPt",
    "NetRouteSpec",
    "SchPt",
    "_AXIS_H",
    "_AXIS_V",
    "_AStarConfig",
    "_CorridorField",
    "_DIR_TO_VEC",
    "_HistoryPenalties",
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_astar_connect_to_terminal",
    "_compute_net_bbox_g",
    "_pin_exit_penalty",
    "_route_single_net_steiner",
    "_step_dir_label",
    "_to_grid",
    "_to_sch",
    "route_schematic_nets_astar",
]
