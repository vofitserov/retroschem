"""Planar wire coalescing, spatial wire indexing, connectivity enforcement, and junctions.

Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
Layer 0 (leaf) of ``backend.recognition.layout``:
  - 1D interval merging and O(W log W) per-net planarization / maximal segment
    reconstruction (``_merge_1d_intervals``, ``_planarize_net_segments``,
    ``_reconstruct_maximal_wires``)
  - O(1) axis-unified incremental orthogonal wire spatial index (``_GridWireIndex``)
  - Strict zero-dangling component-anchored connectivity enforcement
    (``_peel_unanchored_tips``, ``_filter_anchored_components``,
    ``_prune_orphan_labels``, ``enforce_strictly_connected_wires``)
  - Clean same-net degree >= 3 junction dot emission (``_emit_clean_same_net_junctions``)
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import JunctionModel, NetLabelModel
from backend.recognition.ic.geometry import _seg_hits_ic_interior
from backend.vintage_library import snap_to_grid


SchPt = Tuple[int, int]  # Schematic grid coordinates (x, y) in multiples of GRID_SIZE (16)


def _merge_1d_intervals(ivals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or touching closed 1D integer intervals `[a, b]`.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `ivals` (`List[Tuple[int, int]]` closed intervals in `schematic_grid` 16u).
    Outputs: `List[Tuple[int, int]]` of sorted disjoint merged intervals; sorts `ivals` in place.
    """
    if not ivals:
        return []
    ivals.sort()
    out: List[Tuple[int, int]] = []
    c0, c1 = ivals[0]
    for n0, n1 in ivals[1:]:
        if n0 <= c1:
            if n1 > c1:
                c1 = n1
        else:
            out.append((c0, c1))
            c0, c1 = n0, n1
    out.append((c0, c1))
    return out


def _planarize_net_segments(
    segs: Sequence[Tuple[int, int, int, int]],
    anchor_by_y: Dict[int, List[int]],
    anchor_by_x: Dict[int, List[int]],
    *,
    anchor_tol: int = 0,
) -> Tuple[Dict[SchPt, Set[SchPt]], Set[SchPt]]:
    """Planarize one net's orthogonal segments by splitting at HxV crossings and anchors.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `segs` (`Sequence[Tuple[int, int, int, int]]` orthogonal segments in
        `schematic_grid` 16u); `anchor_by_y`, `anchor_by_x` (`Dict[int, List[int]]` anchor
        coordinates indexed by row/col); `anchor_tol` (`int` snap tolerance in `schematic_grid`).
    Outputs: `Tuple[Dict[SchPt, Set[SchPt]], Set[SchPt]]` `(adj, net_anchors)` in
        `schematic_grid` (16u), computed in O(W log W).
    """
    h_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2 in segs:
        if y1 == y2:
            h_raw[y1].append((x1, x2) if x1 <= x2 else (x2, x1))
        elif x1 == x2:
            v_raw[x1].append((y1, y2) if y1 <= y2 else (y2, y1))

    merged_h: List[Tuple[int, int, int]] = [
        (c0, c1, y)
        for y, ivals in sorted(h_raw.items())
        for c0, c1 in _merge_1d_intervals(ivals)
    ]

    merged_v: List[Tuple[int, int, int]] = []
    v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for x, ivals in sorted(v_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            vi = len(merged_v)
            merged_v.append((x, c0, c1))
            v_by_x[x].append((c0, c1, vi))

    h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in merged_h]
    v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in merged_v]
    net_anchors: Set[SchPt] = set()
    sorted_vx = sorted(v_by_x.keys())
    tol_offsets = range(-anchor_tol, anchor_tol + 1)

    for hi, (x0, x1, y) in enumerate(merged_h):
        for vx in sorted_vx[bisect_left(sorted_vx, x0) : bisect_right(sorted_vx, x1)]:
            for vy0, vy1, vi in v_by_x[vx]:
                if vy0 <= y <= vy1:
                    h_splits[hi].add(vx)
                    v_splits[vi].add(y)
        for dy in tol_offsets:
            for px in anchor_by_y.get(y + dy, ()):
                if x0 - anchor_tol <= px <= x1 + anchor_tol:
                    cx = min(max(px, x0), x1)
                    h_splits[hi].add(cx)
                    net_anchors.add((cx, y))

    for vi, (x, y0, y1) in enumerate(merged_v):
        for dx in tol_offsets:
            for py in anchor_by_x.get(x + dx, ()):
                if y0 - anchor_tol <= py <= y1 + anchor_tol:
                    cy = min(max(py, y0), y1)
                    v_splits[vi].add(cy)
                    net_anchors.add((x, cy))

    adj: Dict[SchPt, Set[SchPt]] = defaultdict(set)
    for hi, (_, _, y) in enumerate(merged_h):
        xs = sorted(h_splits[hi])
        for xa, xb in zip(xs, xs[1:]):
            if xa != xb:
                a, b = (xa, y), (xb, y)
                adj[a].add(b)
                adj[b].add(a)
    for vi, (x, _, _) in enumerate(merged_v):
        ys = sorted(v_splits[vi])
        for ya, yb in zip(ys, ys[1:]):
            if ya != yb:
                a, b = (x, ya), (x, yb)
                adj[a].add(b)
                adj[b].add(a)

    return adj, net_anchors


def _reconstruct_maximal_wires(
    adj: Dict[SchPt, Set[SchPt]],
    net_name: str,
    surviving_nodes: Optional[Set[SchPt]] = None,
) -> List[Tuple[int, int, int, int, str]]:
    """Collapse planar orthogonal adjacency edges back into maximal collinear wire segments.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `adj` (`Dict[SchPt, Set[SchPt]]` planar graph in `schematic_grid` 16u);
        `net_name` (`str`); `surviving_nodes` (`Optional[Set[SchPt]]` vertex filter).
    Outputs: `List[Tuple[int, int, int, int, str]]` maximal `(x1, y1, x2, y2, net_name)`
        segments in `schematic_grid` (16u).
    """
    h_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    nodes = surviving_nodes if surviving_nodes is not None else adj.keys()
    for u in nodes:
        for v in adj.get(u, ()):
            if (surviving_nodes is None or v in surviving_nodes) and u < v:
                if u[1] == v[1]:
                    h_edges[u[1]].append((u[0], v[0]))
                elif u[0] == v[0]:
                    v_edges[u[0]].append((u[1], v[1]))

    out: List[Tuple[int, int, int, int, str]] = []
    for y, ivals in sorted(h_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((c0, y, c1, y, net_name))
    for x, ivals in sorted(v_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((x, c0, x, c1, net_name))
    return out


class _GridWireIndex:
    """Axis-unified O(1) spatial index for grid-aligned orthogonal schematic wires.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Enforces zero cross-net shorts, IC-interior avoidance, and collinear 2-pin body
    clearance on `schematic_grid` (16u) with incremental edge and pin updates.
    """

    def __init__(
        self,
        *,
        pins_by_y: Optional[Dict[int, List[Tuple[int, str]]]] = None,
        pins_by_x: Optional[Dict[int, List[Tuple[int, str]]]] = None,
        ic_world_boxes: Sequence[Tuple[Any, ...]] = (),
        h_bodies_by_y: Optional[Dict[int, List[Tuple[int, int]]]] = None,
        v_bodies_by_x: Optional[Dict[int, List[Tuple[int, int]]]] = None,
        track_accepted: bool = True,
    ) -> None:
        """Initialize pin, IC obstacle, 2-pin body, and H/V wire bucket tables.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pins_by_y`, `pins_by_x` (optional `schematic_grid` 16u pin buckets);
            `ic_world_boxes` (`Sequence` of IC obstacles in `schematic_grid` 16u);
            `h_bodies_by_y`, `v_bodies_by_x` (optional 2-pin body span buckets);
            `track_accepted` (`bool` recording accepted wire lists).
        Outputs: `None`; initializes empty H/V wire, endpoint, and acceptance structures.
        """
        self.pins_by_y: Dict[int, List[Tuple[int, str]]] = (
            pins_by_y if pins_by_y is not None else defaultdict(list)
        )
        self.pins_by_x: Dict[int, List[Tuple[int, str]]] = (
            pins_by_x if pins_by_x is not None else defaultdict(list)
        )
        self.ic_world_boxes = ic_world_boxes
        self.h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = (
            h_bodies_by_y if h_bodies_by_y is not None else defaultdict(list)
        )
        self.v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = (
            v_bodies_by_x if v_bodies_by_x is not None else defaultdict(list)
        )
        self._track_accepted = track_accepted

        self.h_wires_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.v_wires_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.h_endpoints_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.v_endpoints_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        # Axis-indexed 2-tuples (0 = H along constant y, 1 = V along constant x)
        self._pins = (self.pins_by_y, self.pins_by_x)
        self._bodies = (self.h_bodies_by_y, self.v_bodies_by_x)
        self._wires = (self.h_wires_by_y, self.v_wires_by_x)
        self._perp_ends = (self.v_endpoints_by_y, self.h_endpoints_by_x)
        self._own_ends = (self.h_endpoints_by_x, self.v_endpoints_by_y)

        self.accepted_wires: List[Tuple[int, int, int, int, str]] = []
        self.wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        self.seen_wire_keys: Set[Tuple[SchPt, SchPt]] = set()

    @classmethod
    def from_wires(
        cls,
        wires: Sequence[Tuple[int, int, int, int, str]],
        *,
        track_accepted: bool = False,
    ) -> "_GridWireIndex":
        """Build a populated `_GridWireIndex` directly from wire segment tuples.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `wires` (`Sequence[Tuple[int, int, int, int, str]]` in `schematic_grid` 16u);
            `track_accepted` (`bool`, default `False`).
        Outputs: `_GridWireIndex` with all orthogonal segments indexed unconditionally.
        """
        idx = cls(track_accepted=track_accepted)
        for x1, y1, x2, y2, net_name in wires:
            idx.index_existing(x1, y1, x2, y2, net_name)
        return idx

    @staticmethod
    def _remove_one(bucket: List[Any], item: Any) -> None:
        """Remove at most one matching occurrence of `item` from `bucket`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `bucket` (`List[Any]` spatial hash bucket); `item` (`Any` entry to remove).
        Outputs: `None`; mutates `bucket` in place, ignoring absent items.
        """
        try:
            bucket.remove(item)
        except ValueError:
            pass

    @staticmethod
    def _orth_span(x1: int, y1: int, x2: int, y2: int) -> Optional[Tuple[int, int, int, int]]:
        """Decompose a non-zero orthogonal segment into `(axis, coord, lo, hi)`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `x1`, `y1`, `x2`, `y2` (`int` endpoints in `schematic_grid` 16u).
        Outputs: `Tuple[int, int, int, int]` `(axis, coord, lo, hi)` (`0=H`, `1=V`),
            or `None` if zero-length or diagonal.
        """
        if x1 == x2 and y1 == y2:
            return None
        if y1 == y2:
            return (0, y1, x1, x2) if x1 <= x2 else (0, y1, x2, x1)
        if x1 == x2:
            return (1, x1, y1, y2) if y1 <= y2 else (1, x1, y2, y1)
        return None

    def add_pin(self, pt: SchPt, net_name: str) -> None:
        """Register one pin or net-label coordinate incrementally in the spatial index.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `None`; appends `(x, net_name)` and `(y, net_name)` to `pins_by_y`/`pins_by_x`.
        """
        px, py = int(pt[0]), int(pt[1])
        self.pins_by_y[py].append((px, net_name))
        self.pins_by_x[px].append((py, net_name))

    def remove_pin(self, pt: SchPt, net_name: str) -> None:
        """Remove one pin or net-label coordinate incrementally from the spatial index.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `None`; removes one matching entry from `pins_by_y` and `pins_by_x`.
        """
        px, py = int(pt[0]), int(pt[1])
        for bucket, item in ((self.pins_by_y.get(py), (px, net_name)), (self.pins_by_x.get(px), (py, net_name))):
            if bucket is not None:
                self._remove_one(bucket, item)

    def conflicts(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        net_name: str,
        *,
        allow_end: Optional[SchPt] = None,
    ) -> bool:
        """Check whether an orthogonal segment violates IC, body, or foreign-net separation.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `x1`, `y1`, `x2`, `y2` (`int` in `schematic_grid` 16u); `net_name` (`str`);
            `allow_end` (`Optional[SchPt]` endpoint exempted from foreign contact checks).
        Outputs: `bool` (`True` if invalid, hits an IC interior/2-pin body, or shorts a
            foreign pin/wire within `+-2u`).
        """
        span = self._orth_span(x1, y1, x2, y2)
        if span is None or _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return True
        axis, coord, lo, hi = span
        ae = (allow_end[axis], allow_end[1 - axis]) if allow_end is not None else None  # (ae_along, ae_const)
        pins_map, wires_map, perp_ends = self._pins[axis], self._wires[axis], self._perp_ends[axis]

        # 1. Foreign pins, collinear wires, and perpendicular wire endpoints within +-2 along `coord`
        for c in range(coord - 2, coord + 3):
            for bucket in (pins_map.get(c, ()), perp_ends.get(c, ())):
                for pos, fnet in bucket:
                    if fnet != net_name and lo - 2 <= pos <= hi + 2 and ae != (pos, c):
                        return True
            for f_lo, f_hi, fnet in wires_map.get(c, ()):
                if fnet != net_name and min(hi, f_hi) + 2 >= max(lo, f_lo):
                    if ae is not None and c == ae[1] and (f_hi == lo == ae[0] or f_lo == hi == ae[0]):
                        continue
                    return True

        # 2. Collinear 2-pin component body intrusion
        if any(lo < bhi and hi > blo for blo, bhi in self._bodies[axis].get(coord, ())):
            return True

        # 3. Endpoints landing on a foreign perpendicular wire
        perp_wires = self._wires[1 - axis]
        for end_pos in (lo, hi):
            if ae == (end_pos, coord):
                continue
            for p in range(end_pos - 2, end_pos + 3):
                if any(fnet != net_name and f_lo - 2 <= coord <= f_hi + 2 for f_lo, f_hi, fnet in perp_wires.get(p, ())):
                    return True
        return False

    def index_existing(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Insert a valid orthogonal wire segment unconditionally into the spatial index.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `x1`, `y1`, `x2`, `y2` (`int` in `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `None`; updates `seen_wire_keys`, wire/endpoint buckets, and (when enabled)
            `accepted_wires` and `wires_by_net`.
        """
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        span = self._orth_span(a[0], a[1], b[0], b[1])
        if span is None:
            return
        axis, coord, lo, hi = span
        self.seen_wire_keys.add((a, b) if a <= b else (b, a))
        if self._track_accepted:
            self.accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
            self.wires_by_net[net_name].append((a[0], a[1], b[0], b[1]))
        self._wires[axis][coord].append((lo, hi, net_name))
        ends = self._own_ends[axis]
        ends[lo].append((coord, net_name))
        ends[hi].append((coord, net_name))

    def unindex(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Remove one orthogonal wire segment from spatial wire and endpoint buckets in O(1).

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `x1`, `y1`, `x2`, `y2` (`int` in `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `None`; discards the key from `seen_wire_keys` and removes the bucket entries.
        """
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        span = self._orth_span(a[0], a[1], b[0], b[1])
        if span is None:
            return
        axis, coord, lo, hi = span
        self.seen_wire_keys.discard((a, b) if a <= b else (b, a))
        w_bucket = self._wires[axis].get(coord)
        if w_bucket is not None:
            self._remove_one(w_bucket, (lo, hi, net_name))
        ends = self._own_ends[axis]
        for end_pos in (lo, hi):
            ep_bucket = ends.get(end_pos)
            if ep_bucket is not None:
                self._remove_one(ep_bucket, (coord, net_name))

    def try_add(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        """Grid-snap and insert an orthogonal wire segment if unseen and conflict-free.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `x1`, `y1`, `x2`, `y2` (`int` snapped to `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `bool` (`True` if added via `index_existing`, `False` if rejected).
        """
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if self._orth_span(a[0], a[1], b[0], b[1]) is None:
            return False
        key = (a, b) if a <= b else (b, a)
        if key in self.seen_wire_keys or self.conflicts(a[0], a[1], b[0], b[1], net_name):
            return False
        self.index_existing(a[0], a[1], b[0], b[1], net_name)
        return True

    def _matches_wire_at(self, pt: SchPt, pred: Callable[[str], bool]) -> bool:
        """Test whether any indexed H or V wire within `+-2u` of `pt` satisfies `pred`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `pred` (`Callable[[str], bool]`
            net-name filter predicate).
        Outputs: `bool` (`True` on the first matching wire within `+-2u`).
        """
        px, py = pt
        for axis, coord, pos in ((0, py, px), (1, px, py)):
            wires_map = self._wires[axis]
            for c in range(coord - 2, coord + 3):
                for lo, hi, wnet in wires_map.get(c, ()):
                    if pred(wnet) and lo - 2 <= pos <= hi + 2:
                        return True
        return False

    def point_has_foreign(self, pt: SchPt, net_name: str) -> bool:
        """Return True if any wire of a net other than `net_name` passes within `+-2u` of `pt`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `net_name` (`str`).
        Outputs: `bool` indicating foreign-wire presence at `pt`.
        """
        return self._matches_wire_at(pt, lambda wnet: wnet != net_name)

    def point_on_wire(self, pt: SchPt, net_name: Optional[str] = None) -> bool:
        """Return True if an indexed wire (optionally matching `net_name`) lies within `+-2u` of `pt`.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
        Inputs: `pt` (`SchPt` in `schematic_grid` 16u); `net_name` (`Optional[str]`).
        Outputs: `bool` indicating whether `pt` touches a matching wire.
        """
        if net_name is None:
            return self._matches_wire_at(pt, lambda _wnet: True)
        return self._matches_wire_at(pt, lambda wnet: wnet == net_name)


# ---------------------------------------------------------------------------
# Strict Zero-Dangling / Component-Anchored Connectivity Enforcement
# ---------------------------------------------------------------------------


def _peel_unanchored_tips(adj: Dict[SchPt, Set[SchPt]], all_anchors: Set[SchPt]) -> None:
    """Iteratively prune all degree-1 wire vertices not sitting on a valid anchor.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `adj` (`Dict[SchPt, Set[SchPt]]` planar graph in `schematic_grid` 16u);
        `all_anchors` (`Set[SchPt]` pins, labels, and extra anchor points).
    Outputs: `None`; mutates `adj` in place by removing unanchored dead-end chains.
    """
    peel_q: deque[SchPt] = deque(
        pt for pt, nbrs in adj.items() if len(nbrs) == 1 and pt not in all_anchors
    )
    while peel_q:
        u = peel_q.popleft()
        nbrs = adj.get(u)
        if not nbrs or len(nbrs) != 1 or u in all_anchors:
            continue
        v = next(iter(nbrs))
        adj[v].discard(u)
        del adj[u]
        if not adj[v]:
            del adj[v]
        elif len(adj[v]) == 1 and v not in all_anchors:
            peel_q.append(v)


def _filter_anchored_components(
    adj: Dict[SchPt, Set[SchPt]],
    comp_pin_points: Set[SchPt],
    all_anchors: Set[SchPt],
    extra_set: Set[SchPt],
    require_component_anchor: bool,
) -> Set[SchPt]:
    """Select planar graph vertices belonging to validly anchored connected components.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `adj` (`Dict[SchPt, Set[SchPt]]` in `schematic_grid` 16u); `comp_pin_points`
        (`Set[SchPt]`); `all_anchors` (`Set[SchPt]`); `extra_set` (`Set[SchPt]` extra
        rail/seam anchors); `require_component_anchor` (`bool`).
    Outputs: `Set[SchPt]` of surviving vertices from components with `>= 2` anchors
        (and a component pin or `>= 64u`-spanning extra-anchor span when required).
    """
    visited: Set[SchPt] = set()
    surviving_nodes: Set[SchPt] = set()
    for start in list(adj.keys()):
        if start in visited or not adj.get(start):
            continue
        cc: List[SchPt] = []
        bfs_q: deque[SchPt] = deque([start])
        visited.add(start)
        while bfs_q:
            cur = bfs_q.popleft()
            cc.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    bfs_q.append(nb)

        cc_anchors = sum(1 for p in cc if p in all_anchors)
        if require_component_anchor:
            ok_cc = cc_anchors >= 2 and any(p in comp_pin_points for p in cc)
            if not ok_cc and extra_set:
                cc_extra = [p for p in cc if p in extra_set]
                if len(cc_extra) >= 2:
                    xs_cc = [p[0] for p in cc_extra]
                    ys_cc = [p[1] for p in cc_extra]
                    ok_cc = (max(xs_cc) - min(xs_cc) >= 64) or (max(ys_cc) - min(ys_cc) >= 64)
            if not ok_cc:
                continue
        elif cc_anchors < 2:
            continue
        surviving_nodes.update(cc)
    return surviving_nodes


def _prune_orphan_labels(
    clean_output: Sequence[Tuple[int, int, int, int, str]],
    labels: Sequence[NetLabelModel],
    comp_pin_points: Set[SchPt],
    require_component_anchor: bool,
) -> List[NetLabelModel]:
    """Drop floating net labels sitting on neither a component pin nor a surviving wire.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `clean_output` (`Sequence[Tuple[int, int, int, int, str]]` in `schematic_grid`
        16u); `labels` (`Sequence[NetLabelModel]` in `schematic_grid` 16u);
        `comp_pin_points` (`Set[SchPt]`); `require_component_anchor` (`bool`).
    Outputs: `List[NetLabelModel]` of retained anchored labels (all labels if check disabled).
    """
    if not require_component_anchor:
        return list(labels)
    wire_idx = _GridWireIndex.from_wires(clean_output, track_accepted=False)
    return [
        lbl
        for lbl in labels
        if (int(lbl.x), int(lbl.y)) in comp_pin_points or wire_idx.point_on_wire((int(lbl.x), int(lbl.y)))
    ]


def enforce_strictly_connected_wires(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    *,
    comp_pin_points: Set[SchPt],
    labels: Sequence[NetLabelModel],
    require_component_anchor: bool = True,
    extra_anchors: Optional[Set[SchPt]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """Enforce zero-dangling, component-anchored wire connectivity via O(W log W) planarization.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `accepted_wires` (`Sequence[Tuple[int, int, int, int, str]]` in `schematic_grid`
        16u); `comp_pin_points` (`Set[SchPt]` component pin coordinates); `labels`
        (`Sequence[NetLabelModel]`); `require_component_anchor` (`bool`); `extra_anchors`
        (`Optional[Set[SchPt]]` additional valid wire endpoints).
    Outputs: `Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]` of
        maximal collinear cleaned wires and non-orphan labels in `schematic_grid` (16u).
    """
    if not accepted_wires:
        if require_component_anchor and comp_pin_points:
            return [], [l for l in labels if (int(l.x), int(l.y)) in comp_pin_points]
        return [], list(labels)

    extra_set: Set[SchPt] = set(extra_anchors) if extra_anchors else set()
    all_anchors: Set[SchPt] = set(comp_pin_points) | {(int(l.x), int(l.y)) for l in labels} | extra_set

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, net_name in accepted_wires:
        if y1 == y2 and x1 != x2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            wires_by_net[net_name].append((lo, y1, hi, y1))
        elif x1 == x2 and y1 != y2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            wires_by_net[net_name].append((x1, lo, x1, hi))

    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in all_anchors:
        anc_by_y[py].append(px)
        anc_by_x[px].append(py)

    clean_output: List[Tuple[int, int, int, int, str]] = []
    for net_name, segs in sorted(wires_by_net.items()):
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)
        _peel_unanchored_tips(adj, all_anchors)
        if not adj:
            continue
        surviving_nodes = _filter_anchored_components(
            adj, comp_pin_points, all_anchors, extra_set, require_component_anchor
        )
        if surviving_nodes:
            clean_output.extend(_reconstruct_maximal_wires(adj, net_name, surviving_nodes))

    kept_labels = _prune_orphan_labels(clean_output, labels, comp_pin_points, require_component_anchor)
    return clean_output, kept_labels


def _emit_clean_same_net_junctions(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    pin_coord_to_tnet: Dict[SchPt, str],
) -> List[JunctionModel]:
    """Emit `JunctionModel` dots at true same-net degree >= 3 HxV wire intersections.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Planar).
    Inputs: `accepted_wires` (`Sequence[Tuple[int, int, int, int, str]]` in `schematic_grid`
        16u); `pin_coord_to_tnet` (`Dict[SchPt, str]` pin-net map in `schematic_grid` 16u).
    Outputs: `List[JunctionModel]` deduplicated T-junction and 4-way cross dots in
        `schematic_grid` (16u), excluding L-corners and foreign pin/wire contacts.
    """
    wire_idx = _GridWireIndex.from_wires(accepted_wires, track_accepted=False)
    h_by_net: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    v_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))

    for x1, y1, x2, y2, net_name in accepted_wires:
        if y1 == y2 and x1 != x2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            h_by_net[net_name].append((lo, hi, y1))
        elif x1 == x2 and y1 != y2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            v_by_net[net_name][x1].append((lo, hi))

    sch_junctions: List[JunctionModel] = []
    seen_junc_pts: Set[SchPt] = set()
    for net_name, net_h in h_by_net.items():
        net_v_map = v_by_net.get(net_name)
        if not net_v_map:
            continue
        sorted_vx = sorted(net_v_map.keys())
        for hx0, hx1, hy in net_h:
            for vx in sorted_vx[bisect_left(sorted_vx, hx0) : bisect_right(sorted_vx, hx1)]:
                for vy0, vy1 in net_v_map[vx]:
                    if vy0 <= hy <= vy1 and (hx0 < vx < hx1 or vy0 < hy < vy1):
                        pt = (vx, hy)
                        if (
                            pt not in seen_junc_pts
                            and pin_coord_to_tnet.get(pt, net_name) == net_name
                            and not wire_idx.point_has_foreign(pt, net_name)
                        ):
                            seen_junc_pts.add(pt)
                            sch_junctions.append(JunctionModel(x=vx, y=hy))
    return sch_junctions


__all__ = [
    "SchPt",
    "_GridWireIndex",
    "_emit_clean_same_net_junctions",
    "_filter_anchored_components",
    "_merge_1d_intervals",
    "_peel_unanchored_tips",
    "_planarize_net_segments",
    "_prune_orphan_labels",
    "_reconstruct_maximal_wires",
    "enforce_strictly_connected_wires",
]
