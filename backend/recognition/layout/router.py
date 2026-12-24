"""
Pure Corridor-Guided Orthogonal Steiner A* CAD Router, Wire Cleanup, Junction & Label Emission.

Operates on already-placed schematic components (`GridPlacementResult` produced by
`backend.recognition.layout.placement.place_components_on_grid`):
  1. **Corridor Distance Field per Net**: rasterizes each net's pixel-traced `TraceSegment`s onto
     the 16-unit grid and computes an exact C-level Manhattan distance transform `D_N(gx, gy)`
     (`scipy.ndimage.distance_transform_cdt`) so routed wires preserve the schematic's original
     visual layout without ever suffering from grid-quantization splits.
  2. **2-Layer (H/V) Obstacle-Aware Orthogonal Steiner A* Router**: routes each net strictly on
     the 16-unit grid (`(gx, gy, axis in {H, V})`), obeying hard obstacles (IC/op-amp interiors,
     magnetic core bars, 2-pin component bodies, foreign pins, foreign collinear/corner wires)
     while permitting legal bare perpendicular crossings with a soft crossing penalty, preferring
     outward pin exits, minimizing bends, and merging onto existing same-net Steiner trees.
  3. **Bounded PathFinder Rip-Up-and-Reroute (up to 3 passes)**: when congestion blocks a pin,
     runs congestion-aware A* to identify the blocking foreign net(s), increments history
     congestion costs on contested cells, and rips up & reroutes cleanly with guaranteed
     zero-short rollback safety.
  4. **Wire Cleanup, Coalescing, Clean Junctions, Labels & Zero-Short Verification**: enforces
     strict zero-dangling component-anchored connectivity, collapses micro-elbows, coalesces unit
     steps into maximal collinear `WireModel` segments, emits `JunctionModel` dots strictly at
     true same-net degree >= 3 intersections, emits GND/flag/fallback labels, and verifies zero
     cross-net shorts via `extract_point_to_net`.

`project_trace_to_schematic_grid(...)` orchestrates `place_components_on_grid(...)` followed
strictly by `route_placed_components(...)` with identical `(wires, junctions, labels)` contract.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
import heapq
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.ndimage import distance_transform_cdt

from backend.common.geometry import UnionFind
from backend.models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from backend.netlist import extract_point_to_net
from backend.recognition.layout.placement import (
    GridPlacementResult,
    SchPt,
    _ProjectedPinIndex,
    place_components_on_grid,
)
from backend.vector_decomp.ic_geometry import (
    IcObstacle,
    _ic_obstacle_horiz_span,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
)
from backend.recognition.core.types import Element
from backend.vector_decomp.schema import AnnotatedTextToken
from backend.recognition.wires.net_naming import _is_global_rail_flag_name
from backend.recognition.wires.schema import GraphTraceResult, _TRANSISTOR_TYPES
from backend.vintage_library import GRID_SIZE, get_world_pins, snap_to_grid


# ---------------------------------------------------------------------------
# Planar Wire Coalescing, Spatial Wire Index, Connectivity Enforcement,
# Junction Dot Emission, Micro-Elbow Straightening & Net Labeling
# ---------------------------------------------------------------------------

def _merge_1d_intervals(ivals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge sorted/unsorted overlapping or touching closed 1D intervals `[a, b]`."""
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
) -> Tuple[Dict[Tuple[int, int], Set[Tuple[int, int]]], Set[Tuple[int, int]]]:
    """
    Merge collinear orthogonal segments of one net, split at every same-net HxV
    intersection and every anchor point (within `anchor_tol`), and return
    `(adjacency_graph, snapped_anchors_on_net)`. Runs in O(W log W).
    """
    h_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2 in segs:
        if y1 == y2:
            h_raw[y1].append((x1, x2) if x1 <= x2 else (x2, x1))
        elif x1 == x2:
            v_raw[x1].append((y1, y2) if y1 <= y2 else (y2, y1))

    merged_h: List[Tuple[int, int, int]] = []
    for y, ivals in sorted(h_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            merged_h.append((c0, c1, y))

    merged_v: List[Tuple[int, int, int]] = []
    v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for x, ivals in sorted(v_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            vi = len(merged_v)
            merged_v.append((x, c0, c1))
            v_by_x[x].append((c0, c1, vi))

    h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in merged_h]
    v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in merged_v]
    net_anchors: Set[Tuple[int, int]] = set()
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

    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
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
    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
    net_name: str,
    surviving_nodes: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int, int, int, str]]:
    """Collapse planar orthogonal adjacency edges back into maximal collinear wire segments."""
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
    """
    O(1) spatial index for grid-aligned orthogonal wires, enforcing zero cross-net
    shorts, zero IC-interior crossings, and zero 2-pin component body crossings.
    Supports incremental edge addition/removal (`index_existing`, `unindex`) and
    pin movement (`add_pin`, `remove_pin`) so post-projection straighteners and
    seam-jog smoothers share one unified index with zero O(W) full rebuilds.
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

        self.accepted_wires: List[Tuple[int, int, int, int, str]] = []
        self.wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        self.seen_wire_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    @staticmethod
    def _remove_one(bucket: List[Any], item: Any) -> None:
        try:
            bucket.remove(item)
        except ValueError:
            pass

    def add_pin(self, pt: Tuple[int, int], net_name: str) -> None:
        """Register one pin/label point incrementally."""
        px, py = int(pt[0]), int(pt[1])
        self.pins_by_y[py].append((px, net_name))
        self.pins_by_x[px].append((py, net_name))

    def remove_pin(self, pt: Tuple[int, int], net_name: str) -> None:
        """Remove one pin/label point incrementally."""
        px, py = int(pt[0]), int(pt[1])
        by_y = self.pins_by_y.get(py)
        if by_y is not None:
            self._remove_one(by_y, (px, net_name))
        by_x = self.pins_by_x.get(px)
        if by_x is not None:
            self._remove_one(by_x, (py, net_name))

    def conflicts(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        net_name: str,
        *,
        allowed_nets: Optional[Set[str]] = None,
        allow_end: Optional[Tuple[int, int]] = None,
    ) -> bool:
        if x1 == x2 and y1 == y2:
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return True
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            for yy in (y1 - 2, y1 - 1, y1, y1 + 1, y1 + 2):
                for px, pnet in self.pins_by_y.get(yy, ()):
                    if (pnet != net_name if allowed_nets is None else pnet not in allowed_nets) and lo - 2 <= px <= hi + 2:
                        if allow_end is not None and (px, yy) == allow_end:
                            continue
                        return True
                for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and min(hi, fx_hi) + 2 >= max(lo, fx_lo):
                        if (
                            allow_end is not None
                            and yy == allow_end[1]
                            and ((fx_hi == lo == allow_end[0]) or (fx_lo == hi == allow_end[0]))
                        ):
                            continue
                        return True
                for fx, fnet in self.v_endpoints_by_y.get(yy, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and lo - 2 <= fx <= hi + 2:
                        if allow_end is not None and (fx, yy) == allow_end:
                            continue
                        return True
            # Strictly forbid collinear intrusion across any 2-pin component body span (blo, bhi)
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_x in (lo, hi):
                if allow_end is not None and (end_x, y1) == allow_end:
                    continue
                for xx in (end_x - 2, end_x - 1, end_x, end_x + 1, end_x + 2):
                    for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                        if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and fy_lo - 2 <= y1 <= fy_hi + 2:
                            return True
            return False
        if x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            for xx in (x1 - 2, x1 - 1, x1, x1 + 1, x1 + 2):
                for py, pnet in self.pins_by_x.get(xx, ()):
                    if (pnet != net_name if allowed_nets is None else pnet not in allowed_nets) and lo - 2 <= py <= hi + 2:
                        if allow_end is not None and (xx, py) == allow_end:
                            continue
                        return True
                for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and min(hi, fy_hi) + 2 >= max(lo, fy_lo):
                        if (
                            allow_end is not None
                            and xx == allow_end[0]
                            and ((fy_hi == lo == allow_end[1]) or (fy_lo == hi == allow_end[1]))
                        ):
                            continue
                        return True
                for fy, fnet in self.h_endpoints_by_x.get(xx, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and lo - 2 <= fy <= hi + 2:
                        if allow_end is not None and (xx, fy) == allow_end:
                            continue
                        return True
            for blo, bhi in self.v_bodies_by_x.get(x1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_y in (lo, hi):
                if allow_end is not None and (x1, end_y) == allow_end:
                    continue
                for yy in (end_y - 2, end_y - 1, end_y, end_y + 1, end_y + 2):
                    for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                        if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and fx_lo - 2 <= x1 <= fx_hi + 2:
                            return True
            return False
        return True

    def index_existing(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Register an existing orthogonal wire segment unconditionally into the spatial index."""
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return
        key = (a, b) if a <= b else (b, a)
        self.seen_wire_keys.add(key)
        if self._track_accepted:
            self.accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
            self.wires_by_net[net_name].append((a[0], a[1], b[0], b[1]))
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            self.h_wires_by_y[a[1]].append((lo, hi, net_name))
            self.h_endpoints_by_x[lo].append((a[1], net_name))
            self.h_endpoints_by_x[hi].append((a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            self.v_wires_by_x[a[0]].append((lo, hi, net_name))
            self.v_endpoints_by_y[lo].append((a[0], net_name))
            self.v_endpoints_by_y[hi].append((a[0], net_name))

    def unindex(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Remove one orthogonal wire segment from the spatial index in O(1) bucket time."""
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return
        key = (a, b) if a <= b else (b, a)
        self.seen_wire_keys.discard(key)
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            by_y = self.h_wires_by_y.get(a[1])
            if by_y is not None:
                self._remove_one(by_y, (lo, hi, net_name))
            ep_lo = self.h_endpoints_by_x.get(lo)
            if ep_lo is not None:
                self._remove_one(ep_lo, (a[1], net_name))
            ep_hi = self.h_endpoints_by_x.get(hi)
            if ep_hi is not None:
                self._remove_one(ep_hi, (a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            by_x = self.v_wires_by_x.get(a[0])
            if by_x is not None:
                self._remove_one(by_x, (lo, hi, net_name))
            ep_lo = self.v_endpoints_by_y.get(lo)
            if ep_lo is not None:
                self._remove_one(ep_lo, (a[0], net_name))
            ep_hi = self.v_endpoints_by_y.get(hi)
            if ep_hi is not None:
                self._remove_one(ep_hi, (a[0], net_name))

    def try_add(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return False
        key = (a, b) if a <= b else (b, a)
        if key in self.seen_wire_keys:
            return False
        if self.conflicts(a[0], a[1], b[0], b[1], net_name):
            return False
        self.index_existing(a[0], a[1], b[0], b[1], net_name)
        return True

    def point_has_foreign(self, pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in self.h_wires_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in self.v_wires_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    def point_on_wire(self, pt: Tuple[int, int], net_name: Optional[str] = None) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, wnet in self.h_wires_by_y.get(yy, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, wnet in self.v_wires_by_x.get(xx, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= py <= hi + 2:
                    return True
        return False


def enforce_strictly_connected_wires(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    *,
    comp_pin_points: Set[Tuple[int, int]],
    labels: Sequence[NetLabelModel],
    require_component_anchor: bool = True,
    extra_anchors: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """
    Enforce the strict zero-dangling / component-anchored schematic wire invariant in
    O(W log W) time via exact per-net planarization:

      1. Iterative unbounded degree-1 dead-end peeling: removes EVERY wire tip of planar
         degree 1 that is NOT anchored on a component pin or external/rail/ground label.
         (No dangling lines or dead branches of ANY length can survive.)
      2. Component-anchored connected-component survival: every surviving wire tree MUST
         contain at least 1 component pin (`require_component_anchor=True`) AND connect at
         least 2 distinct anchor points (e.g. >=2 component pins, or >=1 component pin and
         >=1 external edge connection / GND / power rail flag). Eliminates 100% of 0-pin
         floating wire fragments, stray boxes/rectangles, and 1-pin dead self-loops!
      3. Maximal collinear interval re-merging for crisp schematic wire segments.
      4. Orphan label cleanup: drops any floating NetLabelModel that lies on neither a
         component pin nor any surviving connected wire.
    """
    if not accepted_wires:
        if require_component_anchor and comp_pin_points:
            kept_lbls = [l for l in labels if (int(l.x), int(l.y)) in comp_pin_points]
            return [], kept_lbls
        return [], list(labels)

    label_points: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    extra_set: Set[Tuple[int, int]] = set(extra_anchors) if extra_anchors else set()
    all_anchors: Set[Tuple[int, int]] = set(comp_pin_points) | label_points | extra_set

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for x1, y1, x2, y2, net_name in accepted_wires:
        if x1 == x2 and y1 == y2:
            continue
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            wires_by_net.setdefault(net_name, []).append((lo, y1, hi, y1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            wires_by_net.setdefault(net_name, []).append((x1, lo, x1, hi))

    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in all_anchors:
        anc_by_y[py].append(px)
        anc_by_x[px].append(py)

    clean_output: List[Tuple[int, int, int, int, str]] = []

    for net_name, segs in wires_by_net.items():
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)

        # 3. Phase 1: Unbounded iterative degree-1 dead-end peeling of ALL unanchored tips
        peel_q: deque[Tuple[int, int]] = deque(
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

        if not adj:
            continue

        # 4. Phase 2: Component-anchored connected-component survival filter
        visited: Set[Tuple[int, int]] = set()
        surviving_nodes: Set[Tuple[int, int]] = set()
        for start in list(adj.keys()):
            if start in visited or not adj.get(start):
                continue
            cc: List[Tuple[int, int]] = []
            bfs_q: deque[Tuple[int, int]] = deque([start])
            visited.add(start)
            while bfs_q:
                cur = bfs_q.popleft()
                cc.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        bfs_q.append(nb)

            cc_comp_pins = [p for p in cc if p in comp_pin_points]
            cc_anchors = [p for p in cc if p in all_anchors]
            if require_component_anchor:
                ok_cc = len(cc_comp_pins) >= 1 and len(cc_anchors) >= 2
                if not ok_cc and extra_set:
                    cc_extra = [p for p in cc if p in extra_set]
                    if len(cc_extra) >= 2:
                        xs_cc = [p[0] for p in cc_extra]
                        ys_cc = [p[1] for p in cc_extra]
                        if (max(xs_cc) - min(xs_cc) >= 64) or (max(ys_cc) - min(ys_cc) >= 64):
                            ok_cc = True
                if not ok_cc:
                    continue
            else:
                if len(cc_anchors) < 2:
                    continue
            surviving_nodes.update(cc)

        if not surviving_nodes:
            continue

        # 5. Phase 3: Reconstruct maximal clean orthogonal wires from surviving nodes
        clean_output.extend(_reconstruct_maximal_wires(adj, net_name, surviving_nodes))

    # 6. Phase 4: Prune orphan NetLabelModels sitting on neither any component pin nor any surviving wire
    out_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    out_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, _ in clean_output:
        if y1 == y2:
            out_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            out_v_by_x[x1].append((min(y1, y2), max(y1, y2)))

    def _on_surviving_wire(pt: Tuple[int, int]) -> bool:
        px, py = pt
        for lo, hi in out_h_by_y.get(py, ()):
            if lo - 2 <= px <= hi + 2:
                return True
        for lo, hi in out_v_by_x.get(px, ()):
            if lo - 2 <= py <= hi + 2:
                return True
        return False

    kept_labels: List[NetLabelModel] = []
    for lbl in labels:
        lpt = (int(lbl.x), int(lbl.y))
        if lpt in comp_pin_points or _on_surviving_wire(lpt):
            kept_labels.append(lbl)
        elif not require_component_anchor:
            kept_labels.append(lbl)

    return clean_output, kept_labels


def _emit_clean_same_net_junctions(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    pin_coord_to_tnet: Dict[Tuple[int, int], str],
) -> List[JunctionModel]:
    """
    Emit `JunctionModel` dots ONLY at true same-net degree >= 3 intersections
    (3-wire T-junctions and 4-wire connected crosses), NEVER at smooth 2-wire
    L-corners and NEVER touching foreign wires or pins. Runs in O(W log W).
    """
    all_h_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    all_v_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    h_by_net: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    v_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))

    for x1, y1, x2, y2, net_name in accepted_wires:
        if y1 == y2 and x1 != x2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            all_h_by_y[y1].append((lo, hi, net_name))
            h_by_net[net_name].append((lo, hi, y1))
        elif x1 == x2 and y1 != y2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            all_v_by_x[x1].append((lo, hi, net_name))
            v_by_net[net_name][x1].append((lo, hi))

    def _point_has_foreign_wire(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in all_h_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in all_v_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    sch_junctions: List[JunctionModel] = []
    seen_junc_pts: Set[Tuple[int, int]] = set()
    for net_name, net_h in h_by_net.items():
        net_v_map = v_by_net.get(net_name)
        if not net_v_map:
            continue
        sorted_vx = sorted(net_v_map.keys())
        for hx0, hx1, hy in net_h:
            lo_idx = bisect_left(sorted_vx, hx0)
            hi_idx = bisect_right(sorted_vx, hx1)
            for vx in sorted_vx[lo_idx:hi_idx]:
                for vy0, vy1 in net_v_map[vx]:
                    if vy0 <= hy <= vy1:
                        h_int = hx0 < vx < hx1
                        v_int = vy0 < hy < vy1
                        if not (h_int or v_int):
                            continue
                        pt = (vx, hy)
                        if pt in seen_junc_pts:
                            continue
                        if pin_coord_to_tnet.get(pt, net_name) != net_name:
                            continue
                        if not _point_has_foreign_wire(pt, net_name):
                            seen_junc_pts.add(pt)
                            sch_junctions.append(JunctionModel(x=vx, y=hy))
    return sch_junctions


def _fast_indexed_point_to_net(
    components: List[ComponentModel],
    wires: List[WireModel],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel],
) -> Dict[Tuple[int, int], str]:
    """Spatially-indexed O(W + P) point-to-net map delegating cleanly to `backend.netlist.extract_point_to_net`."""
    return extract_point_to_net(components, wires, junctions, labels, include_nc_pins=False)


def _index_pin_outward_axes(
    components: Sequence[ComponentModel],
) -> Tuple[
    Dict[Tuple[int, int], List[ComponentModel]],
    Dict[Tuple[int, int], str],
    Set[Tuple[int, int]],
    List[ComponentModel],
]:
    """Return (components by pin point, expected outward pin axis, all pin points, ext_port comps)."""
    comp_by_pin: Dict[Tuple[int, int], List[ComponentModel]] = defaultdict(list)
    pin_out_axis: Dict[Tuple[int, int], str] = {}
    all_pin_pts: Set[Tuple[int, int]] = set()
    ext_port_comps: List[ComponentModel] = []
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if comp.type == "ext_port":
            ext_port_comps.append(comp)
        if len(wpins) == 2:
            ax2 = "H" if int(wpins[0]["y"]) == int(wpins[1]["y"]) else "V"
            for wp in wpins:
                pin_out_axis[(int(wp["x"]), int(wp["y"]))] = ax2
        elif comp.custom_pins:
            for wp in wpins:
                sd = str(wp.get("side") or "").upper()
                if sd in ("T", "B"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "V"
                elif sd in ("L", "R"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "H"
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
            pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
            if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
                pa_pt, pb_pt, pc_pt = wmap[pair_nms[0]], wmap[pair_nms[1]], wmap[ctrl_nm]
                if pa_pt[0] == pb_pt[0]:
                    pin_out_axis[pa_pt] = "V"
                    pin_out_axis[pb_pt] = "V"
                    pin_out_axis[pc_pt] = "H"
                elif pa_pt[1] == pb_pt[1]:
                    pin_out_axis[pa_pt] = "H"
                    pin_out_axis[pb_pt] = "H"
                    pin_out_axis[pc_pt] = "V"
        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            all_pin_pts.add(pt)
            comp_by_pin[pt].append(comp)
    return comp_by_pin, pin_out_axis, all_pin_pts, ext_port_comps


def _pt_on_same_net_adj(pt: Tuple[int, int], adj: Dict[Tuple[int, int], Set[Tuple[int, int]]]) -> bool:
    """True if `pt` is a node of, or lies on an edge of, the planar net graph `adj`."""
    if pt in adj:
        return True
    px, py = pt
    for u, nbrs in adj.items():
        for v in nbrs:
            if u < v:
                if u[1] == v[1] == py and min(u[0], v[0]) <= px <= max(u[0], v[0]):
                    return True
                if u[0] == v[0] == px and min(u[1], v[1]) <= py <= max(u[1], v[1]):
                    return True
    return False


def _axis_of(a: Tuple[int, int], b: Tuple[int, int]) -> str:
    return "H" if a[1] == b[1] else "V"


class _ElbowStraightener:
    """Per-net planar wire graphs plus a foreign-wire/pin index for conflict-free edits."""

    def __init__(
        self,
        accepted_wires: List[Tuple[int, int, int, int, str]],
        components: Sequence[ComponentModel],
        labels: List[NetLabelModel],
        ic_world_boxes: Sequence[Tuple[int, int, int, int]],
        two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
        pin_coord_to_tnet: Dict[Tuple[int, int], str],
    ) -> None:
        self.ic_world_boxes = ic_world_boxes
        self.pin_coord_to_tnet = pin_coord_to_tnet
        self.components = components
        self.labels = labels
        self.two_pin_bodies = two_pin_bodies
        (
            self.comp_by_pin,
            self.pin_out_axis,
            self.all_pin_pts,
            self.ext_port_comps,
        ) = _index_pin_outward_axes(components)

        self.h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (x1, y1), (x2, y2) in two_pin_bodies:
            if y1 == y2:
                self.h_bodies_by_y[y1].append((min(x1, x2), max(x1, x2)))
            elif x1 == x2:
                self.v_bodies_by_x[x1].append((min(y1, y2), max(y1, y2)))

        segs_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for x1, y1, x2, y2, wn in accepted_wires:
            if (x1, y1) != (x2, y2):
                segs_by_net[wn].append((x1, y1, x2, y2))

        self.label_pts: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
        self.special_by_y: Dict[int, List[int]] = defaultdict(list)
        self.special_by_x: Dict[int, List[int]] = defaultdict(list)
        for pt in (self.all_pin_pts | self.label_pts):
            self.special_by_y[pt[1]].append(pt[0])
            self.special_by_x[pt[0]].append(pt[1])

        self.net_adjs: Dict[str, Dict[Tuple[int, int], Set[Tuple[int, int]]]] = {}
        for net_nm, nsegs in segs_by_net.items():
            adj, _ = _planarize_net_segments(nsegs, self.special_by_y, self.special_by_x, anchor_tol=0)
            self.net_adjs[net_nm] = adj

        pins_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        pins_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for pt, tn in self.pin_coord_to_tnet.items():
            pins_by_y[pt[1]].append((pt[0], tn))
            pins_by_x[pt[0]].append((pt[1], tn))
        self.wire_idx = _GridWireIndex(
            pins_by_y=pins_by_y,
            pins_by_x=pins_by_x,
            ic_world_boxes=self.ic_world_boxes,
            h_bodies_by_y=self.h_bodies_by_y,
            v_bodies_by_x=self.v_bodies_by_x,
            track_accepted=False,
        )
        for nm, adj in self.net_adjs.items():
            for u, nbrs in adj.items():
                for v in nbrs:
                    if u < v:
                        self.wire_idx.index_existing(u[0], u[1], v[0], v[1], nm)

    def seg_conflicts_strict(self, a: Tuple[int, int], b: Tuple[int, int], net_nm: str) -> bool:
        """True if a new wire a->b would touch a foreign pin/wire/endpoint, an IC interior, or a 2-pin body."""
        return self.wire_idx.conflicts(a[0], a[1], b[0], b[1], net_nm)

    def point_has_foreign_wire(self, pt: Tuple[int, int], net_nm: str) -> bool:
        return self.wire_idx.point_has_foreign(pt, net_nm)

    def add_edge(
        self, adj: Dict[Tuple[int, int], Set[Tuple[int, int]]], u: Tuple[int, int], v: Tuple[int, int], net_nm: str
    ) -> None:
        if u == v:
            return
        adj[u].add(v)
        adj[v].add(u)
        self.wire_idx.index_existing(u[0], u[1], v[0], v[1], net_nm)

    def remove_edge(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        u: Tuple[int, int],
        v: Tuple[int, int],
        net_nm: Optional[str] = None,
    ) -> None:
        if u in adj:
            adj[u].discard(v)
            if not adj[u]:
                del adj[u]
        if v in adj:
            adj[v].discard(u)
            if not adj[v]:
                del adj[v]
        if net_nm is not None:
            self.wire_idx.unindex(u[0], u[1], v[0], v[1], net_nm)

    def snap_ext_ports_to_corners(
        self,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
        labels: List[NetLabelModel],
    ) -> bool:
        """Pass 1: move an ext_port sitting on a <=32u stub onto the stub's wire corner K."""
        changed = False
        comp_by_pin = self.comp_by_pin
        pin_coord_to_tnet = self.pin_coord_to_tnet
        for ep in self.ext_port_comps:
            old_pt = (int(ep.x), int(ep.y))
            if len(comp_by_pin.get(old_pt, ())) > 1:
                continue
            tnet = comp_pin_tnet.get(ep.id, {}).get("1")
            if not tnet or tnet not in self.net_adjs:
                continue
            adj = self.net_adjs[tnet]
            nbrs = adj.get(old_pt)
            if not nbrs or len(nbrs) != 1:
                continue
            k_pt = next(iter(nbrs))
            stub_len = abs(k_pt[0] - old_pt[0]) + abs(k_pt[1] - old_pt[1])
            if stub_len > 32:
                continue
            if (
                k_pt in self.all_pin_pts
                or _pt_in_ic_interior(k_pt[0], k_pt[1], self.ic_world_boxes)
                or self.point_has_foreign_wire(k_pt, tnet)
            ):
                continue
            k_nbrs = adj.get(k_pt, set())
            if len(k_nbrs) < 2:
                continue
            # Only snap if K actually turns perpendicular (a real stub elbow)
            stub_ax = _axis_of(k_pt, old_pt)
            has_perp = any(_axis_of(nb, k_pt) != stub_ax for nb in k_nbrs if nb != old_pt)
            if not has_perp:
                continue

            ep.x, ep.y = int(k_pt[0]), int(k_pt[1])
            self.remove_edge(adj, old_pt, k_pt, tnet)
            self.all_pin_pts.discard(old_pt)
            self.all_pin_pts.add(k_pt)
            comp_by_pin[old_pt] = [c for c in comp_by_pin[old_pt] if c is not ep]
            comp_by_pin[k_pt].append(ep)
            if pin_coord_to_tnet.get(old_pt) == tnet and not comp_by_pin[old_pt]:
                del pin_coord_to_tnet[old_pt]
                self.wire_idx.remove_pin(old_pt, tnet)
            prev_k = pin_coord_to_tnet.get(k_pt)
            if prev_k != tnet:
                if prev_k is not None:
                    self.wire_idx.remove_pin(k_pt, prev_k)
                self.wire_idx.add_pin(k_pt, tnet)
            pin_coord_to_tnet[k_pt] = tnet
            if tnet in tnet_to_pin_coords:
                tnet_to_pin_coords[tnet] = [k_pt if p == old_pt else p for p in tnet_to_pin_coords[tnet]]
            for lbl in labels:
                if (int(lbl.x), int(lbl.y)) == old_pt:
                    lbl.x, lbl.y = int(k_pt[0]), int(k_pt[1])
                    self.label_pts.discard(old_pt)
                    self.label_pts.add(k_pt)
            changed = True
        return changed

    def _try_collapse_l_elbow(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """
        Pattern A: short off-axis L-elbow P -> K (<=32u) -> Q, where P->K leaves P
        perpendicular to its natural outward axis and Q meets a perpendicular wire.
        Rewires as P -> Q' (+ Q -> Q'). Valid on-axis leads are never collapsed.
        """
        out_ax = self.pin_out_axis.get(p_pt)
        is_ext_pin = any(c.type == "ext_port" for c in self.comp_by_pin.get(p_pt, ()))
        is_off_axis = is_ext_pin or ((out_ax is not None) and (ax_pk != out_ax))
        if not (is_off_axis and len_pk <= 32 and len_kq >= 16):
            return False
        q_nbrs = adj.get(q_pt, set())
        q_has_perp = any(_axis_of(nb, q_pt) == ax_pk for nb in q_nbrs if nb != k_pt)
        if not q_has_perp:
            # Pattern A2: Q is a pure degree-1 NetLabelModel (e.g. GND '0' or 'EXT_*') with
            # no component pin — slide Q onto P's natural outward axis (e.g. R103 -> GND!)
            if (
                len(q_nbrs) == 1
                and q_pt in self.label_pts
                and q_pt not in self.all_pin_pts
            ):
                q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
                if (
                    q_prime != p_pt
                    and q_prime != q_pt
                    and q_prime not in self.all_pin_pts
                    and q_prime not in self.label_pts
                    and not _pt_in_ic_interior(q_prime[0], q_prime[1], self.ic_world_boxes)
                    and not _pt_on_same_net_adj(q_prime, adj)
                    and not self.seg_conflicts_strict(p_pt, q_prime, net_nm)
                ):
                    self.remove_edge(adj, p_pt, k_pt, net_nm)
                    self.remove_edge(adj, k_pt, q_pt, net_nm)
                    self.add_edge(adj, p_pt, q_prime, net_nm)
                    for lbl in self.labels:
                        if (int(lbl.x), int(lbl.y)) == q_pt:
                            lbl.x, lbl.y = int(q_prime[0]), int(q_prime[1])
                    self.label_pts.discard(q_pt)
                    self.label_pts.add(q_prime)
                    self.special_by_y[q_prime[1]].append(q_prime[0])
                    self.special_by_x[q_prime[0]].append(q_prime[1])
                    return True
            return False
        q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
        if q_prime == p_pt or q_prime == q_pt or self.seg_conflicts_strict(p_pt, q_prime, net_nm):
            return False
        q_to_qp_on_net = _pt_on_same_net_adj(q_prime, adj)
        q_to_qp_ok = q_to_qp_on_net or (not self.seg_conflicts_strict(q_pt, q_prime, net_nm))
        if not q_to_qp_ok:
            return False
        self.remove_edge(adj, p_pt, k_pt, net_nm)
        self.remove_edge(adj, k_pt, q_pt, net_nm)
        self.add_edge(adj, p_pt, q_prime, net_nm)
        if not q_to_qp_on_net:
            self.add_edge(adj, q_pt, q_prime, net_nm)
        return True

    def _try_collapse_z_dogleg(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """Pattern B: Z-dogleg P -> K1 (<=48u) -> K2 (<=32u sideways) -> F (parallel to P->K1)."""
        if not (len_pk <= 48 and len_kq <= 32 and q_pt not in self.all_pin_pts and q_pt not in self.label_pts):
            return False
        q_nbrs = adj.get(q_pt, set())
        if len(q_nbrs) != 2:
            return False
        far_pt = next(o for o in q_nbrs if o != k_pt)
        if _axis_of(far_pt, q_pt) != ax_pk:
            return False
        far_nbrs = adj.get(far_pt, set())
        far_has_perp = any(_axis_of(nb, far_pt) == ax_kq for nb in far_nbrs if nb != q_pt)
        if not far_has_perp:
            return False
        f_prime = (far_pt[0], p_pt[1]) if ax_pk == "H" else (p_pt[0], far_pt[1])
        if f_prime == p_pt or f_prime == far_pt or self.seg_conflicts_strict(p_pt, f_prime, net_nm):
            return False
        f_on_net = _pt_on_same_net_adj(f_prime, adj)
        if not (f_on_net or not self.seg_conflicts_strict(far_pt, f_prime, net_nm)):
            return False
        self.remove_edge(adj, p_pt, k_pt, net_nm)
        self.remove_edge(adj, k_pt, q_pt, net_nm)
        self.remove_edge(adj, q_pt, far_pt, net_nm)
        self.add_edge(adj, p_pt, f_prime, net_nm)
        if not f_on_net:
            self.add_edge(adj, far_pt, f_prime, net_nm)
        return True

    def collapse_pin_elbows(self) -> bool:
        """Pass 2: collapse pin-attached micro L-elbows & Z-doglegs (up to 2 sweeps per net)."""
        changed = False
        for net_nm, adj in self.net_adjs.items():
            for _iter in range(2):
                iter_changed = False
                net_pins = [p for p in self.all_pin_pts if p in adj and self.pin_coord_to_tnet.get(p) == net_nm]
                for p_pt in net_pins:
                    if p_pt not in adj:
                        continue
                    for k_pt in list(adj.get(p_pt, ())):
                        if k_pt not in adj or k_pt in self.all_pin_pts or k_pt in self.label_pts:
                            continue
                        k_nbrs = adj.get(k_pt, set())
                        if len(k_nbrs) != 2:
                            continue
                        len_pk = abs(k_pt[0] - p_pt[0]) + abs(k_pt[1] - p_pt[1])
                        ax_pk = _axis_of(k_pt, p_pt)
                        q_pt = next(o for o in k_nbrs if o != p_pt)
                        ax_kq = _axis_of(q_pt, k_pt)
                        if ax_kq == ax_pk:
                            continue
                        len_kq = abs(q_pt[0] - k_pt[0]) + abs(q_pt[1] - k_pt[1])
                        args = (adj, net_nm, p_pt, k_pt, q_pt, ax_pk, ax_kq, len_pk, len_kq)
                        if self._try_collapse_l_elbow(*args) or self._try_collapse_z_dogleg(*args):
                            iter_changed = True
                            changed = True
                            break
                if not iter_changed:
                    break
        return changed


    def rebuild_wires(self) -> List[Tuple[int, int, int, int, str]]:
        """Maximal collinear wires per net, re-planarized at any newly created T-intersections."""
        rebuilt: List[Tuple[int, int, int, int, str]] = []
        for net_nm, adj in self.net_adjs.items():
            raw_segs = _reconstruct_maximal_wires(adj, net_nm)
            clean_adj, _ = _planarize_net_segments(
                [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in raw_segs],
                self.special_by_y,
                self.special_by_x,
                anchor_tol=0,
            )
            rebuilt.extend(_reconstruct_maximal_wires(clean_adj, net_nm))
        return rebuilt


class _LabelEmitter:
    """Deduplicating NetLabelModel factory (one label per (name, grid point))."""

    def __init__(self) -> None:
        self.labels: List[NetLabelModel] = []
        self.placed_keys: Set[Tuple[str, int, int]] = set()
        self.next_id = 1

    def add(self, name: str, x: int, y: int) -> Optional[str]:
        gx, gy = snap_to_grid(x), snap_to_grid(y)
        key = (name, gx, gy)
        if key in self.placed_keys:
            return None
        lid = f"lbl{self.next_id}"
        self.next_id += 1
        self.labels.append(NetLabelModel(id=lid, name=name, x=gx, y=gy))
        self.placed_keys.add(key)
        return lid

    def reset(self, labels: List[NetLabelModel]) -> None:
        """Adopt a new label list (ids keep counting up)."""
        self.labels = labels
        self.placed_keys = {(l.name, int(l.x), int(l.y)) for l in labels}


def _emit_ground_labels(
    trace: GraphTraceResult,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """GND "0" label per valid ground symbol, snapped onto a nearby ground wire end or pin."""
    gnd_wires = wire_idx.wires_by_net.get("0", [])
    for g in trace.valid_gnd_elements:
        port = next((p for p in g.pins if p.name == "gnd" or p.side == "T"), None)
        if port is None and g.pins:
            port = g.pins[0]
        gx, gy = (
            px_to_sch(float(port.x), float(port.y))
            if port is not None and port.x is not None and port.y is not None
            else px_to_sch(g.cx, float(g.bbox[1]))
        )
        best_pt = (gx, gy)
        if not wire_idx.point_on_wire(best_pt, "0"):
            best_d = 64.0
            for x1, y1, x2, y2 in gnd_wires:
                for pt in ((x1, y1), (x2, y2)):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
            if not wire_idx.point_on_wire(best_pt, "0"):
                for pt in pins.tnet_to_pin_coords.get("0", []):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
        if pins.pin_coord_to_tnet.get(best_pt, "0") == "0" and not wire_idx.point_has_foreign(best_pt, "0"):
            emitter.add("0", best_pt[0], best_pt[1])
        elif wire_idx.point_on_wire((gx, gy + 16), "0"):
            emitter.add("0", gx, gy + 16)


def _snap_flag_label_point(
    lx: int,
    ly: int,
    target_tnet: Optional[str],
    is_ext: bool,
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
) -> Tuple[int, int]:
    """Snap a flag label onto its net's nearest wire end (dangling ends preferred for ext ports) or pin."""
    cand_wires = wire_idx.wires_by_net.get(target_tnet, []) if target_tnet is not None else []
    best_pt = (lx, ly)
    if wire_idx.point_on_wire(best_pt, target_tnet):
        return best_pt
    ep_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for x1, y1, x2, y2 in cand_wires:
        ep_counts[(x1, y1)] += 1
        ep_counts[(x2, y2)] += 1
    max_snap = 96.0 if (is_ext or target_tnet in valid_proj_nets) else 64.0
    best_score = max_snap
    for x1, y1, x2, y2 in cand_wires:
        for pt in ((x1, y1), (x2, y2)):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d >= max_snap:
                continue
            sc = d - (14.0 if (is_ext and ep_counts[pt] == 1) else 0.0)
            if sc < best_score:
                best_score = sc
                best_pt = pt
    if best_pt == (lx, ly) and target_tnet is not None:
        pin_best = 1e9 if target_tnet in valid_proj_nets else best_score
        for pt in pins.tnet_to_pin_coords.get(target_tnet, ()):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d < pin_best:
                pin_best = d
                best_pt = pt
    # External ports: extend the wire straight out to the flag position when possible
    if is_ext and best_pt != (lx, ly) and target_tnet is not None and not wire_idx.point_on_wire((lx, ly), target_tnet):
        if (lx == best_pt[0] or ly == best_pt[1]) and abs(lx - best_pt[0]) + abs(ly - best_pt[1]) <= 48:
            if wire_idx.try_add(best_pt[0], best_pt[1], lx, ly, target_tnet):
                best_pt = (lx, ly)
    return best_pt


def _emit_net_flag_labels(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """
    Labels for OCR net flags and external edge ports on component-anchored nets.
    External-port labels anchor onto matching wired `ext_port` pins.
    """
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    ext_port_pin_locs: List[Tuple[int, int, str]] = [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(all_net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if is_ext and ext_port_pin_locs:
            near_eps = [
                (math.hypot(ex - lx, ey - ly), ex, ey, enet)
                for ex, ey, enet in ext_port_pin_locs
                if (target_tnet is None or not enet or enet == target_tnet)
                and math.hypot(ex - lx, ey - ly) <= 64.0
            ]
            if near_eps:
                near_eps.sort(key=lambda it: it[0])
                lx, ly = near_eps[0][1], near_eps[0][2]
                if target_tnet is None and near_eps[0][3]:
                    target_tnet = near_eps[0][3]

        if components and (target_tnet is None or target_tnet not in valid_proj_nets):
            if (lx, ly) not in pin_coord_to_tnet or pin_coord_to_tnet[(lx, ly)].startswith("__NC_"):
                continue

        if not is_glob:
            if lname.upper() in used_non_global_flag_names:
                continue
            used_non_global_flag_names.add(lname.upper())

        best_pt = _snap_flag_label_point(lx, ly, target_tnet, is_ext, valid_proj_nets, wire_idx, pins)

        collides_foreign = (
            target_tnet is not None
            and (
                (best_pt in pin_coord_to_tnet and pin_coord_to_tnet[best_pt] != target_tnet)
                or wire_idx.point_has_foreign(best_pt, target_tnet)
            )
        )
        if collides_foreign:
            best_pt = (lx, ly)
            if wire_idx.point_on_wire(best_pt, None) or best_pt in pin_coord_to_tnet:
                continue

        lid = emitter.add(lname, best_pt[0], best_pt[1])
        if lid is not None:
            for tok in ocr_tokens:
                if (
                    tok.role == "net"
                    and tok.assigned_element_id is None
                    and abs(tok.cx - float(nf["cx"])) <= 1.5
                    and abs(tok.cy - float(nf["cy"])) <= 1.5
                ):
                    tok.assigned_element_id = lid
                    break


def _drop_net_merging_labels(
    components: Sequence[ComponentModel],
    sch_wires: List[WireModel],
    sch_junctions: List[JunctionModel],
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> Dict[Tuple[int, int], str]:
    """
    Remove labels that short distinct traced nets together in the schematic topology.
    Returns the (possibly recomputed) point -> topology net map.
    """
    labels = emitter.labels
    point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, labels)
    topo_net_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pins.pin_coord_to_tnet.items():
        if not tn.startswith("__NC_"):
            t_net = point_to_net.get(pt)
            if t_net is not None:
                topo_net_to_tnets[t_net].add(tn)

    merged_topo_nets = {k for k, v in topo_net_to_tnets.items() if len(v) > 1}
    if merged_topo_nets:
        bad_lbl_ids = {
            l.id
            for l in labels
            if point_to_net.get((int(l.x), int(l.y))) in merged_topo_nets
            and pins.pin_coord_to_tnet.get((int(l.x), int(l.y))) not in (None, l.name)
        }
        if bad_lbl_ids:
            emitter.reset([l for l in labels if l.id not in bad_lbl_ids])
            point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, emitter.labels)
    return point_to_net


def _choose_emit_net_names(
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    labels: Sequence[NetLabelModel],
    point_to_net: Dict[Tuple[int, int], str],
) -> Tuple[Dict[str, str], int]:
    """
    Label name per traced net that needs one; auto/conflicting names become NETnnn.
    Returns (traced net -> emitted name, next NETnnn index).
    """
    existing_label_names = {l.name for l in labels}
    tnet_to_emit_name: Dict[str, str] = {}
    safe_idx = 1
    for tnet, pcoords in sorted(tnet_to_pin_coords.items()):
        if tnet == "0":
            tnet_to_emit_name[tnet] = "0"
            continue
        if len(set(pcoords)) < 2 and tnet not in existing_label_names:
            continue
        cand_name = tnet
        conflict_lbl = bool(re.fullmatch(r"N\d{3,}", cand_name))
        if not conflict_lbl:
            my_topo_nets = {point_to_net.get(pt) for pt in pcoords}
            for l in labels:
                if l.name == cand_name and point_to_net.get((int(l.x), int(l.y))) not in my_topo_nets:
                    conflict_lbl = True
                    break
        if conflict_lbl:
            while (
                f"NET{safe_idx:03d}" in existing_label_names
                or f"NET{safe_idx:03d}" in tnet_to_emit_name.values()
            ):
                safe_idx += 1
            cand_name = f"NET{safe_idx:03d}"
        tnet_to_emit_name[tnet] = cand_name
    return tnet_to_emit_name, safe_idx


def _label_split_net_clusters(
    tnet_to_emit_name: Dict[str, str],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    point_to_net: Dict[Tuple[int, int], str],
    emitter: _LabelEmitter,
) -> None:
    """Rejoin traced nets split across several topology clusters (and ground) with labels."""
    for tnet, emit_name in tnet_to_emit_name.items():
        pcoords = sorted(set(tnet_to_pin_coords[tnet]))
        if not pcoords:
            continue
        by_topo_cluster: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for pt in pcoords:
            by_topo_cluster[point_to_net.get(pt, f"__solo_{pt}")].append(pt)
        if emit_name == "0" or len(by_topo_cluster) > 1:
            for cluster_net, pts_in_c in by_topo_cluster.items():
                if emit_name == "0" and cluster_net == "0":
                    continue
                if cluster_net == emit_name and len(by_topo_cluster) == 1:
                    continue
                emitter.add(emit_name, pts_in_c[0][0], pts_in_c[0][1])


def _label_floating_custom_pins(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    tnet_to_emit_name: Dict[str, str],
    safe_idx: int,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Guarantee no connected custom IC / tapped-coil pin is left floating (labels pin + nearest wire end)."""
    final_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    final_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    final_wires_by_net: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, wn in accepted_wires:
        if y1 == y2:
            final_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            final_v_by_x[x1].append((min(y1, y2), max(y1, y2)))
        final_wires_by_net[wn].append((x1, y1))
        final_wires_by_net[wn].append((x2, y2))

    def _pt_on_final_wire(pt_c: Tuple[int, int]) -> bool:
        px_c, py_c = pt_c
        return any(lo - 2 <= px_c <= hi + 2 for lo, hi in final_h_by_y.get(py_c, ())) or any(
            lo - 2 <= py_c <= hi + 2 for lo, hi in final_v_by_x.get(px_c, ())
        )

    labels = emitter.labels
    lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
    for pt, tnet in sorted(pins.custom_connected_pin_coords.items()):
        if _pt_on_final_wire(pt) or (pt in lbl_pts_now) or (pins.pin_coord_counts.get(pt, 0) > 1):
            continue
        emit_name = tnet_to_emit_name.get(tnet)
        if not emit_name:
            if tnet == "0":
                emit_name = "0"
            elif (not re.fullmatch(r"N\d{3,}", tnet)) and (tnet not in used_lbl_names_now):
                emit_name = tnet
            else:
                while f"NET{safe_idx:03d}" in used_lbl_names_now:
                    safe_idx += 1
                emit_name = f"NET{safe_idx:03d}"
            tnet_to_emit_name[tnet] = emit_name
            used_lbl_names_now.add(emit_name)
        if emitter.add(emit_name, pt[0], pt[1]) is not None:
            lbl_pts_now.add(pt)
        net_wire_pts = final_wires_by_net.get(tnet)
        if net_wire_pts:
            near_wpt = min(net_wire_pts, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
            if pins.pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                if emitter.add(emit_name, near_wpt[0], near_wpt[1]) is not None:
                    lbl_pts_now.add(near_wpt)


# ---------------------------------------------------------------------------
# Corridor-Guided 2-Layer (H/V) Orthogonal Steiner A* Router
# ---------------------------------------------------------------------------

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
# Step 2: Corridor Distance Field Helper (Exact Grid-Space Manhattan Distance)
# ---------------------------------------------------------------------------

class _CorridorField:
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

        # Keep only segments that intersect or lie near our search box, and index exact grid edges
        pad = clamp + 2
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
                ex0 = max(min_gx, lo_x)
                ex1 = min(max_gx, hi_x)
                for gx in range(ex0, ex1):
                    h_edges.add((gx, lo_y))
            elif lo_x == hi_x and min_gx <= lo_x <= max_gx:
                ey0 = max(min_gy, lo_y)
                ey1 = min(max_gy, hi_y)
                for gy in range(ey0, ey1):
                    v_edges.add((lo_x, gy))

        if not clipped:
            self.has_guide = False
            return

        self._segs_g = clipped
        if self.w * self.h <= self._MAX_DENSE_CELLS:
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
                    # Rasterize diagonal guide via integer steps
                    steps = max(abs(hi_x - lo_x), abs(hi_y - lo_y), 1)
                    for k in range(steps + 1):
                        gx = int(round(lo_x + (hi_x - lo_x) * (k / steps)))
                        gy = int(round(lo_y + (hi_y - lo_y) * (k / steps)))
                        if min_gx <= gx <= max_gx and min_gy <= gy <= max_gy:
                            mask[gy - min_gy, gx - min_gx] = 0
                            any_on = True
            if any_on:
                dt = distance_transform_cdt(mask, metric="taxicab")
                np.minimum(dt, clamp, out=dt)
                cost_arr = dt.astype(np.float64) * weight
                if off_corridor_base > 0.0:
                    cost_arr[dt > 0] += off_corridor_base
                self._table = cost_arr.ravel().tolist()
            else:
                self.has_guide = False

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


# ---------------------------------------------------------------------------
# Step 3 & 4: 2-Layer (H/V) Occupancy Grid + Obstacle Index + Steiner A*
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

        # 1. Precompute exact blocked points & unit edges for all IC / triangle op-amp / magnetic-core obstacles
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

        # 2. Precompute collinear-blocked edges AND interior spine points for 2-pin component bodies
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

        # 3. Guarantee every real component pin can escape outward even if a sloped triangle wall
        #    quantized slightly outside the snapped 16u pin coordinate (strictly scoped to the pin's own net!)
        if pin_coord_to_tnet:
            sides_map = pin_sides or {}
            for pt, net_nm in pin_coord_to_tnet.items():
                if not net_nm or net_nm.startswith("__NC_"):
                    continue
                gpt = _to_grid(pt, step)
                sd = sides_map.get(pt)
                dirs_to_try: List[Tuple[int, int]] = []
                if sd in _DIR_TO_VEC:
                    dirs_to_try.append(_DIR_TO_VEC[sd])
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
                    # Pin sits on the boundary, check if its immediate outward step clips a sloped edge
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
    corridor: _CorridorField,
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
    n_states = w * h * 2

    INF = 1e18
    if use_dense:
        g_cost: Any = [INF] * n_states
        parent: Any = [-1] * n_states
    else:
        g_cost = {}
        parent = {}

    # Priority queue entries: (f, h_tie, state_key)
    heap: List[Tuple[float, int, int]] = []
    # For sparse mode we pack (gx, gy, axis) as ((gy + 100000) * 200000 + (gx + 100000)) * 2 + axis
    _SPARSE_OFF = 100_000
    _SPARSE_STRIDE = 200_000

    def _pack(gx: int, gy: int, axis: int) -> int:
        if use_dense:
            return ((gy - min_gy) * w + (gx - min_gx)) * 2 + axis
        return ((gy + _SPARSE_OFF) * _SPARSE_STRIDE + (gx + _SPARSE_OFF)) * 2 + axis

    def _unpack(key: int) -> Tuple[int, int, int]:
        axis = key & 1
        cell = key >> 1
        if use_dense:
            return (cell % w) + min_gx, (cell // w) + min_gy, axis
        return (cell % _SPARSE_STRIDE) - _SPARSE_OFF, (cell // _SPARSE_STRIDE) - _SPARSE_OFF, axis

    # Seed all valid tree nodes with exact departure axis costs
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
            st = _pack(sx, sy, ax)
            if use_dense:
                if init_g < g_cost[st]:
                    g_cost[st] = init_g
                    heapq.heappush(heap, (init_g + mh * 1.0001, mh, st))
            else:
                if init_g < g_cost.get(st, INF):
                    g_cost[st] = init_g
                    heapq.heappush(heap, (init_g + mh * 1.0001, mh, st))

    hard_pts = obs.hard_pts
    hard_h = obs.hard_h
    hard_v = obs.hard_v
    esc_pts = obs.pin_escape_pts.get(net_name, ())
    esc_h = obs.pin_escape_h.get(net_name, ())
    esc_v = obs.pin_escape_v.get(net_name, ())
    ic_wall_h = obs.ic_wall_h
    ic_wall_v = obs.ic_wall_v
    body_int = obs.body_interior_pts
    soft_int = obs.soft_interior_pts
    term_owner = occ.terminal_owner
    h_edge_owner = occ.h_edge_owner
    v_edge_owner = occ.v_edge_owner
    has_foreign_wire = occ.has_foreign_wire
    is_pure_cross = occ.is_pure_foreign_crossing
    corr_cost = corridor.cost_at_idx
    corr_has_guide = corridor.has_guide
    corr_off_base = corridor.off_corridor_base
    corr_h_edges = corridor.h_edges
    corr_v_edges = corridor.v_edges

    expansions = 0
    best_goal_state = -1

    while heap:
        f_cur, _mh_cur, cur_st = heapq.heappop(heap)
        cur_g = g_cost[cur_st] if use_dense else g_cost.get(cur_st, INF)
        ux, uy, cur_ax = _unpack(cur_st)
        mh_u = abs(ux - tx) + abs(uy - ty)
        if f_cur > cur_g + mh_u * 1.0001 + 1e-6:
            continue

        if ux == tx and uy == ty:
            best_goal_state = cur_st
            break

        expansions += 1
        if expansions > max_expansions:
            break

        u_pt = (ux, uy)
        u_is_seed = u_pt in seed_pts
        # If `u_pt` carries a foreign crossing wire, bending at `u_pt` is strictly forbidden in normal mode!
        u_locked_straight = (not allow_foreign) and (not u_is_seed) and has_foreign_wire(u_pt, net_name)

        # Explore 4 orthogonal neighbors
        for dx, dy, move_ax in ((1, 0, _AXIS_H), (-1, 0, _AXIS_H), (0, 1, _AXIS_V), (0, -1, _AXIS_V)):
            if u_locked_straight and move_ax != cur_ax:
                continue
            vx, vy = ux + dx, uy + dy
            if vx < min_gx or vx > max_gx or vy < min_gy or vy > max_gy:
                continue

            v_pt = (vx, vy)
            # 1. Static hard obstacles (IC interiors, magnetic cores, collinear 2-pin bodies, foreign pins/terminals)
            if v_pt in hard_pts and v_pt not in esc_pts:
                continue
            t_own = term_owner.get(v_pt)
            if t_own is not None and t_own != net_name:
                continue

            if move_ax == _AXIS_H:
                edge = (ux if ux < vx else vx, uy)
                if edge in hard_h and edge not in esc_h:
                    continue
                e_owner = h_edge_owner.get(edge)
                wall_pen = 1.2 if (edge in ic_wall_h and not (u_pt in same_net_pins_g and v_pt in same_net_pins_g)) else 0.0
                hist_e = history_h.get(edge, 0.0) if use_history else 0.0
            else:
                edge = (ux, uy if uy < vy else vy)
                if edge in hard_v and edge not in esc_v:
                    continue
                e_owner = v_edge_owner.get(edge)
                wall_pen = 1.2 if (edge in ic_wall_v and not (u_pt in same_net_pins_g and v_pt in same_net_pins_g)) else 0.0
                hist_e = history_v.get(edge, 0.0) if use_history else 0.0

            # 2. Dynamic wire conflicts & legal bare perpendicular crossings
            extra = wall_pen + hist_e
            if e_owner is not None and e_owner != net_name:
                if not allow_foreign:
                    continue
                extra += congestion_base_penalty

            v_is_goal = (vx == tx and vy == ty)
            if has_foreign_wire(v_pt, net_name):
                if v_is_goal:
                    if not allow_foreign:
                        continue
                    extra += congestion_base_penalty + (history_pt.get(v_pt, 0.0) if use_history else 0.0)
                elif is_pure_cross(v_pt, net_name, move_ax):
                    if e_owner != net_name:
                        extra += crossing_penalty
                else:
                    if not allow_foreign:
                        continue
                    extra += congestion_base_penalty + (history_pt.get(v_pt, 0.0) if use_history else 0.0)

            if use_history and v_pt in history_pt:
                extra += history_pt[v_pt]

            # 3. Step + bend + edge-exact corridor + pin-exit + soft component-body avoidance costs
            step_c = 1.0 + extra
            on_corr_edge = (
                (edge in corr_h_edges) if move_ax == _AXIS_H else (edge in corr_v_edges)
            ) if corr_has_guide else False

            if move_ax != cur_ax and not u_is_seed:
                # Following a real traced schematic corner onto a corridor edge is cheap;
                # bending off-corridor in open white space pays the full bend penalty.
                step_c += 0.45 if on_corr_edge else bend_penalty

            if not on_corr_edge:
                if u_pt in pin_sides_g:
                    step_c += _pin_exit_penalty(u_pt, v_pt, pin_sides_g, ic_pins_g, same_net_pins_g)
                if v_is_goal and v_pt in pin_sides_g:
                    step_c += _pin_exit_penalty(v_pt, u_pt, pin_sides_g, ic_pins_g, same_net_pins_g)

            if v_pt in body_int:
                step_c += 14.0
            elif v_pt in soft_int:
                step_c += 6.0

            cell_v = (vy - min_gy) * w + (vx - min_gx)
            if corr_has_guide and not on_corr_edge:
                c_dev = corr_cost(cell_v, vx, vy)
                step_c += c_dev if c_dev >= corr_off_base else corr_off_base

            nxt_g = cur_g + step_c
            nxt_st = (cell_v * 2 + move_ax) if use_dense else _pack(vx, vy, move_ax)
            old_g = g_cost[nxt_st] if use_dense else g_cost.get(nxt_st, INF)
            if nxt_g < old_g:
                if use_dense:
                    g_cost[nxt_st] = nxt_g
                    parent[nxt_st] = cur_st
                else:
                    g_cost[nxt_st] = nxt_g
                    parent[nxt_st] = cur_st
                mh_v = abs(vx - tx) + abs(vy - ty)
                heapq.heappush(heap, (nxt_g + mh_v * 1.0001, mh_v, nxt_st))

    if best_goal_state < 0:
        return None

    # Reconstruct grid path from seed -> goal
    rev_pts: List[GridPt] = []
    cur = best_goal_state
    while cur >= 0:
        px, py, _ = _unpack(cur)
        rev_pts.append((px, py))
        if use_dense:
            cur = parent[cur]
        else:
            cur = parent.get(cur, -1)
    rev_pts.reverse()
    return rev_pts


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
    same_net_pins_g = set(terms_g)
    if len(terms_g) < 2:
        return [], set(), [], []

    # Precompute initial corridor field (margin=12) and build wider box lazily only if a pair fails
    bbox_small = _compute_net_bbox_g(terms_g, corridor_g, ic_world_boxes, step, margin=12)
    corr_small = _CorridorField(
        corridor_g, *bbox_small, clamp=corridor_clamp, weight=corridor_weight
    )
    bbox_wide: Optional[Tuple[int, int, int, int]] = None
    corr_wide: Optional[_CorridorField] = None

    def _run_pair(sources: Set[GridPt], target: GridPt, *, allow_foreign: bool) -> Optional[List[GridPt]]:
        nonlocal bbox_wide, corr_wide
        path = _astar_connect_to_terminal(
            sources=sources,
            goal=target,
            net_name=net_name,
            same_net_pins_g=same_net_pins_g,
            pin_sides_g=pin_sides_g,
            ic_pins_g=ic_pins_g,
            obs=obs,
            occ=occ,
            corridor=corr_small,
            min_gx=bbox_small[0],
            min_gy=bbox_small[1],
            max_gx=bbox_small[2],
            max_gy=bbox_small[3],
            bend_penalty=bend_penalty,
            crossing_penalty=crossing_penalty,
            congestion_base_penalty=congestion_base_penalty,
            history_h=history_h,
            history_v=history_v,
            history_pt=history_pt,
            allow_foreign=allow_foreign,
            use_history=use_history,
            max_expansions=max_expansions,
        )
        if path is not None:
            return path
        # Automatic margin + gentle-corridor fallback (handles wide detours or sparse global rails)
        if bbox_wide is None:
            bbox_wide = _compute_net_bbox_g(terms_g, corridor_g, ic_world_boxes, step, margin=28)
            corr_wide = _CorridorField(
                corridor_g,
                *bbox_wide,
                clamp=12,
                weight=0.45,
                off_corridor_base=0.85,
            )
        assert corr_wide is not None
        return _astar_connect_to_terminal(
            sources=sources,
            goal=target,
            net_name=net_name,
            same_net_pins_g=same_net_pins_g,
            pin_sides_g=pin_sides_g,
            ic_pins_g=ic_pins_g,
            obs=obs,
            occ=occ,
            corridor=corr_wide,
            min_gx=bbox_wide[0],
            min_gy=bbox_wide[1],
            max_gx=bbox_wide[2],
            max_gy=bbox_wide[3],
            bend_penalty=bend_penalty,
            crossing_penalty=crossing_penalty,
            congestion_base_penalty=congestion_base_penalty,
            history_h=history_h,
            history_v=history_v,
            history_pt=history_pt,
            allow_foreign=allow_foreign,
            use_history=use_history,
            max_expansions=max_expansions * 2,
        )

    # Order multi-pin Steiner tree: start from the closest terminal pair (Manhattan)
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

    connected: List[GridPt] = [terms_g[best_i]]
    remaining: List[GridPt] = [terms_g[best_j]] + [
        p for idx, p in enumerate(terms_g) if idx not in (best_i, best_j)
    ]

    failed_terms: List[GridPt] = []
    diag_blockers: Set[int] = set()
    diag_edges: List[Tuple[int, GridPt]] = []
    diag_pts: List[GridPt] = []

    while remaining:
        # Pick the remaining terminal closest to the already-connected terminal set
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

        path = _run_pair(tree_sources, nxt, allow_foreign=False)
        if path is not None:
            occ.commit_path(route_id, net_name, path)
            connected.append(nxt)
        else:
            failed_terms.append(nxt)
            # Run diagnostic congestion-allowed A* to identify blocking foreign net(s)
            cong_path = _run_pair(tree_sources, nxt, allow_foreign=True)
            if cong_path is not None:
                b_ids, c_edges, c_pts = occ.blocking_routes_along_path(cong_path, net_name)
                b_ids.discard(route_id)
                diag_blockers.update(b_ids)
                diag_edges.extend(c_edges)
                diag_pts.extend(c_pts)

    return failed_terms, diag_blockers, diag_edges, diag_pts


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
    h_bodies = h_bodies_by_y or {}
    v_bodies = v_bodies_by_x or {}
    soft_pts_g: Set[GridPt] = (
        {_to_grid(pt, step) for pt in comp_soft_interior_pts} if comp_soft_interior_pts else set()
    )
    all_pin_sides: Dict[SchPt, str] = {}
    for spec in net_specs:
        for pt, sd in spec.pin_sides.items():
            all_pin_sides.setdefault(pt, sd)
    obs = _ObstacleMap(
        ic_world_boxes,
        h_bodies,
        v_bodies,
        step=step,
        comp_soft_interior_pts=soft_pts_g,
        pin_coord_to_tnet=pin_coord_to_tnet,
        pin_sides=all_pin_sides,
    )

    # Reserve all fixed component pins + all net terminals so no early net runs over a later net's terminal
    terminal_owner: Dict[GridPt, str] = {}
    for pt, tn in pin_coord_to_tnet.items():
        terminal_owner[_to_grid(pt, step)] = tn
    for spec in net_specs:
        for pt in spec.terminals:
            gpt = _to_grid(pt, step)
            terminal_owner.setdefault(gpt, spec.net_name)

    # Pre-convert per-spec geometry to grid coordinates and filter out invalid (<2 unique terminals)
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

    # Deterministic net ordering: short local 2-pin & tight IC-fanout nets first, long rails/GND last
    def _route_sort_key(
        item: Tuple[int, NetRouteSpec, List[GridPt], List[Tuple[int, int, int, int]], Dict[GridPt, str], Set[GridPt]]
    ) -> Tuple[int, int, int, int, str, int]:
        raw_idx, spec, terms_g, _corr_g, _sides_g, ic_g = item
        xs = [p[0] for p in terms_g]
        ys = [p[1] for p in terms_g]
        hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
        has_ic = 0 if (ic_g and len(terms_g) <= 3 and hpwl <= 24) else 1
        bucket = 0 if len(terms_g) == 2 else (1 if len(terms_g) <= 4 else 2)
        return (1 if spec.is_global_rail else 0, has_ic, bucket, hpwl, spec.net_name, raw_idx)

    prepared.sort(key=_route_sort_key)

    by_id: Dict[int, Tuple[NetRouteSpec, List[GridPt], List[Tuple[int, int, int, int]], Dict[GridPt, str], Set[GridPt]]] = {}
    route_order: List[int] = []
    for rid, (_raw, spec, terms_g, corr_g, sides_g, ic_g) in enumerate(prepared):
        by_id[rid] = (spec, terms_g, corr_g, sides_g, ic_g)
        route_order.append(rid)

    occ = _RouterOccupancy(terminal_owner)
    history_h: Dict[GridPt, float] = defaultdict(float)
    history_v: Dict[GridPt, float] = defaultdict(float)
    history_pt: Dict[GridPt, float] = defaultdict(float)

    failed_by_route: Dict[int, List[GridPt]] = {}
    blockers_by_route: Dict[int, Set[int]] = {}

    def _route_one(rid: int, *, use_history: bool) -> Tuple[List[GridPt], Set[int], List[Tuple[int, GridPt]], List[GridPt]]:
        spec, terms_g, corr_g, sides_g, ic_g = by_id[rid]
        return _route_single_net_steiner(
            rid,
            spec,
            terms_g,
            corr_g,
            sides_g,
            ic_g,
            obs,
            occ,
            ic_world_boxes,
            step=step,
            bend_penalty=bend_penalty,
            crossing_penalty=crossing_penalty,
            corridor_weight=corridor_weight,
            corridor_clamp=corridor_clamp,
            congestion_base_penalty=congestion_base_penalty,
            history_h=history_h,
            history_v=history_v,
            history_pt=history_pt,
            use_history=use_history,
            max_expansions=max_expansions_per_pair,
        )

    # Pass 0: Initial strict routing pass across all nets
    for rid in route_order:
        f_terms, b_ids, c_edges, c_pts = _route_one(rid, use_history=False)
        if f_terms:
            failed_by_route[rid] = f_terms
            blockers_by_route[rid] = b_ids
            for ax, edge in c_edges:
                if ax == _AXIS_H:
                    history_h[edge] += history_increment
                else:
                    history_v[edge] += history_increment
            for pt in c_pts:
                history_pt[pt] += history_increment

    # Step 4: Bounded PathFinder Rip-Up-and-Reroute (up to `max_ripup_passes`)
    ripped_up_count = 0
    reroute_passes = 0

    for _pass_i in range(max_ripup_passes):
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

            group = [rid] + b_ids
            before_fail_total = sum(len(failed_by_route.get(g_id, ())) for g_id in group)

            # Snapshot group edges so we can cleanly roll back if rerouting doesn't improve
            snapshots: Dict[int, Tuple[Set[GridPt], Set[GridPt], List[GridPt], Set[int]]] = {}
            for g_id in group:
                old_h, old_v = occ.rip_up_route(g_id)
                snapshots[g_id] = (
                    old_h,
                    old_v,
                    list(failed_by_route.get(g_id, ())),
                    set(blockers_by_route.get(g_id, ())),
                )
            ripped_up_count += len(b_ids)

            # Reroute the previously-blocked net FIRST (priority), then each blocker with history active
            new_fails: Dict[int, List[GridPt]] = {}
            new_blockers: Dict[int, Set[int]] = {}
            new_c_edges: List[Tuple[int, GridPt]] = []
            new_c_pts: List[GridPt] = []

            for idx_g, g_id in enumerate(group):
                f_t, b_g, ce_g, cp_g = _route_one(g_id, use_history=(idx_g > 0))
                new_fails[g_id] = f_t
                new_blockers[g_id] = b_g
                new_c_edges.extend(ce_g)
                new_c_pts.extend(cp_g)

            after_fail_total = sum(len(new_fails[g_id]) for g_id in group)
            if after_fail_total < before_fail_total:
                any_improved = True
                for g_id in group:
                    if new_fails[g_id]:
                        failed_by_route[g_id] = new_fails[g_id]
                        blockers_by_route[g_id] = new_blockers[g_id]
                    else:
                        failed_by_route.pop(g_id, None)
                        blockers_by_route.pop(g_id, None)
                for ax, edge in new_c_edges:
                    if ax == _AXIS_H:
                        history_h[edge] += history_increment
                    else:
                        history_v[edge] += history_increment
                for pt in new_c_pts:
                    history_pt[pt] += history_increment
            else:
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
                for ax, edge in new_c_edges:
                    if ax == _AXIS_H:
                        history_h[edge] += history_increment * 0.75
                    else:
                        history_v[edge] += history_increment * 0.75
                for pt in new_c_pts:
                    history_pt[pt] += history_increment * 0.75

        if not any_improved and _pass_i >= 1:
            break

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


# ---------------------------------------------------------------------------
# Step 1, 2 & 5 Helpers for `project_trace_to_schematic_grid`
# ---------------------------------------------------------------------------

def _collect_pin_outward_sides_and_soft_interiors(
    components: Sequence[ComponentModel],
    pins: _ProjectedPinIndex,
    *,
    step: int = GRID_SIZE,
) -> Tuple[Dict[SchPt, str], Set[SchPt], Set[SchPt]]:
    """
    Build exact natural outward exit directions (`L/R/T/B`) for every component pin (ICs,
    op-amps, 2-pin passives, varres, transistors) plus soft interior points inside transistor
    bodies so routed wires avoid slashing through transistor circles.
    """
    pin_sides: Dict[SchPt, str] = dict(pins.pin_coord_to_side)
    ic_pin_pts: Set[SchPt] = set(pins.custom_connected_pin_coords.keys())
    soft_interiors: Set[SchPt] = set()
    all_pin_pts: Set[SchPt] = set(pins.pin_coord_to_tnet.keys())

    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if not wpins:
            continue
        if len(wpins) == 2:
            p0 = (int(wpins[0]["x"]), int(wpins[0]["y"]))
            p1 = (int(wpins[1]["x"]), int(wpins[1]["y"]))
            if p0[1] == p1[1] and p0[0] != p1[0]:
                lo, hi = (p0, p1) if p0[0] < p1[0] else (p1, p0)
                pin_sides.setdefault(lo, "L")
                pin_sides.setdefault(hi, "R")
            elif p0[0] == p1[0] and p0[1] != p1[1]:
                lo, hi = (p0, p1) if p0[1] < p1[1] else (p1, p0)
                pin_sides.setdefault(lo, "T")
                pin_sides.setdefault(hi, "B")
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3 and not comp.custom_pins:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
            pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
            if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
                pa, pb, pc = wmap[pair_nms[0]], wmap[pair_nms[1]], wmap[ctrl_nm]
                if pa[0] == pb[0] and pa[1] != pb[1]:
                    top_p, bot_p = (pa, pb) if pa[1] < pb[1] else (pb, pa)
                    pin_sides[top_p] = "T"
                    pin_sides[bot_p] = "B"
                    pin_sides[pc] = "L" if pc[0] < pa[0] else "R"
                elif pa[1] == pb[1] and pa[0] != pb[0]:
                    lft_p, rgt_p = (pa, pb) if pa[0] < pb[0] else (pb, pa)
                    pin_sides[lft_p] = "L"
                    pin_sides[rgt_p] = "R"
                    pin_sides[pc] = "T" if pc[1] < pa[1] else "B"
                # Add strict interior points of the transistor pin bounding box as soft avoidance cells
                xs = [pa[0], pb[0], pc[0]]
                ys = [pa[1], pb[1], pc[1]]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                for sx in range(x0 + step, x1, step):
                    for sy in range(y0 + step, y1, step):
                        if (sx, sy) not in all_pin_pts:
                            soft_interiors.add((sx, sy))
        elif comp.type == "varres" and len(wpins) >= 3:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            if "1" in wmap and "2" in wmap:
                p1, p2 = wmap["1"], wmap["2"]
                if p1[1] == p2[1] and p1[0] != p2[0]:
                    lo, hi = (p1, p2) if p1[0] < p2[0] else (p2, p1)
                    pin_sides.setdefault(lo, "L")
                    pin_sides.setdefault(hi, "R")
                elif p1[0] == p2[0] and p1[1] != p2[1]:
                    lo, hi = (p1, p2) if p1[1] < p2[1] else (p2, p1)
                    pin_sides.setdefault(lo, "T")
                    pin_sides.setdefault(hi, "B")
                if "W" in wmap:
                    pw = wmap["W"]
                    mx = 0.5 * (p1[0] + p2[0])
                    my = 0.5 * (p1[1] + p2[1])
                    if abs(pw[0] - mx) >= abs(pw[1] - my):
                        pin_sides.setdefault(pw, "R" if pw[0] >= mx else "L")
                    else:
                        pin_sides.setdefault(pw, "B" if pw[1] >= my else "T")
        elif comp.custom_pins:
            for wp in wpins:
                pt = (int(wp["x"]), int(wp["y"]))
                if wp.get("connected", True) is not False:
                    ic_pin_pts.add(pt)

    return pin_sides, ic_pin_pts, soft_interiors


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
    n_p = len(all_pts)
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
        best_s = -1
        best_d = 96.0
        for s_i, seg in enumerate(corridor_segs):
            d = _pt_to_orth_seg_dist(px, py, seg)
            if d <= 48.0:
                uf.union(p_node, s_i)
            if d < best_d:
                best_d = d
                best_s = s_i
        if best_s >= 0 and best_d <= 80.0:
            uf.union(p_node, best_s)

    # 3. Also connect pins/anchors directly within <= 80u of an anchor (or <= 64u pin-to-pin)
    for i in range(n_p):
        px1, py1 = all_pts[i]
        for j in range(i + 1, n_p):
            px2, py2 = all_pts[j]
            md = abs(px1 - px2) + abs(py1 - py2)
            thr = 96 if (all_pts[i] in anchor_set or all_pts[j] in anchor_set) else 64
            if md <= thr:
                uf.union(n_s + i, n_s + j)

    # Group points and segments per cluster
    cl_pts: Dict[int, List[SchPt]] = defaultdict(list)
    cl_segs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for s_i, seg in enumerate(corridor_segs):
        cl_segs[uf.find(s_i)].append(seg)
    for p_i, pt in enumerate(all_pts):
        cl_pts[uf.find(n_s + p_i)].append(pt)

    # 4. If a lone comp-pin cluster (no anchor, 1 pin) sits within <= 160u of another cluster,
    #    merge it into the nearest cluster so it gets a clean physical ground wire!
    roots = [r for r in cl_pts if cl_pts[r]]
    if len(roots) >= 2:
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
                        best_md = md
                        best_other = o
                if best_other is not None:
                    cl_pts[best_other].extend(pts_r)
                    cl_segs[best_other].extend(cl_segs.get(r, []))
                    cl_pts[r] = []

    specs: List[NetRouteSpec] = []
    for r in sorted(cl_pts.keys()):
        pts_r = list(dict.fromkeys(cl_pts[r]))
        if len(pts_r) < 2:
            continue
        # Ensure cluster has at least one component pin (unless global seam bridge)
        if comp_pin_set and not any(p in comp_pin_set for p in pts_r):
            continue
        segs_r = cl_segs.get(r, [])
        p_sides = {p: pin_sides[p] for p in pts_r if p in pin_sides}
        ic_pts = {p for p in pts_r if p in ic_pin_pts}
        specs.append(
            NetRouteSpec(
                net_name=net_name,
                terminals=pts_r,
                corridor_segs=segs_r,
                pin_sides=p_sides,
                ic_pin_pts=ic_pts,
                is_global_rail=True,
            )
        )
    return specs


def _build_net_route_specs(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: Sequence[IcObstacle],
    valid_proj_nets: Set[str],
    pin_sides: Dict[SchPt, str],
    ic_pin_pts: Set[SchPt],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[NetRouteSpec], Set[SchPt]]:
    """
    Assemble `NetRouteSpec`s for all routable nets from component pins, GND symbols,
    external-port / flag anchors, and tile-seam boundary anchors.
    Returns `(specs, seam_anchor_pts)`.
    """
    # 1. Group projected corridor segments by net
    corridor_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    seam_anchors_by_net: Dict[str, Set[SchPt]] = defaultdict(set)
    all_seam_anchors: Set[SchPt] = set()

    for s in trace.traced_segments:
        net_nm = s.net_name
        if not net_nm or (components and net_nm not in valid_proj_nets):
            continue
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if (gx1, gy1) == (gx2, gy2):
            continue
        corridor_by_net[net_nm].append((gx1, gy1, gx2, gy2))
        if seam_sch_bounds is not None:
            sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
            for pt in ((gx1, gy1), (gx2, gy2)):
                if (
                    (sx_lo is not None and pt[0] <= sx_lo)
                    or (sx_hi is not None and pt[0] >= sx_hi)
                    or (sy_lo is not None and pt[1] <= sy_lo)
                    or (sy_hi is not None and pt[1] >= sy_hi)
                ):
                    clr = _nudge_anchor_off_obstacles(
                        pt, net_nm, pins.pin_coord_to_tnet, ic_world_boxes, corridor_by_net[net_nm]
                    )
                    if clr is not None:
                        seam_anchors_by_net[net_nm].add(clr)
                        all_seam_anchors.add(clr)

    # 2. Collect GND ("0") symbol anchors
    gnd_anchors: List[SchPt] = []
    if (not components) or ("0" in valid_proj_nets):
        gnd_corr = corridor_by_net.get("0", [])
        for g in trace.valid_gnd_elements:
            port = next((p for p in g.pins if p.name == "gnd" or p.side == "T"), None)
            if port is None and g.pins:
                port = g.pins[0]
            raw_pt = (
                px_to_sch(float(port.x), float(port.y))
                if port is not None and port.x is not None and port.y is not None
                else px_to_sch(g.cx, float(g.bbox[1]))
            )
            clr = _nudge_anchor_off_obstacles(
                raw_pt, "0", pins.pin_coord_to_tnet, ic_world_boxes, gnd_corr
            )
            if clr is not None:
                gnd_anchors.append(clr)

    # 3. Collect external-port & flag anchors (avoiding spurious spurs to floating OCR text centroids)
    ext_port_pin_locs: List[Tuple[int, int, str]] = [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]
    flag_anchors_by_net: Dict[str, List[SchPt]] = defaultdict(list)
    global_flag_nets: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_net_flags):
        target_tnet = trace.flag_to_net.get(nf_idx)
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))

        # Snap external-port flags to matching `ext_port` component pin (avoids 16u duplicate stub)
        snapped_to_ext_comp = False
        if is_ext and ext_port_pin_locs:
            near_eps = [
                (math.hypot(ex - lx, ey - ly), ex, ey, enet)
                for ex, ey, enet in ext_port_pin_locs
                if (target_tnet is None or not enet or enet == target_tnet)
                and math.hypot(ex - lx, ey - ly) <= 64.0
            ]
            if near_eps:
                near_eps.sort(key=lambda it: it[0])
                lx, ly = near_eps[0][1], near_eps[0][2]
                if target_tnet is None and near_eps[0][3]:
                    target_tnet = near_eps[0][3]
                snapped_to_ext_comp = True

        if target_tnet is None or (components and target_tnet not in valid_proj_nets):
            continue
        if is_glob:
            global_flag_nets.add(target_tnet)
        if snapped_to_ext_comp:
            # Already represented by the ext_port component's pin
            continue

        net_pins = list(dict.fromkeys(pins.tnet_to_pin_coords.get(target_tnet, ())))
        net_corr = corridor_by_net.get(target_tnet, [])
        if is_ext:
            # External edge port: route right out to the border coordinate (or nearest corridor tip <= 48u)
            cand_pt = (lx, ly)
            if net_corr:
                # If raw flag lies slightly off the corridor endpoint, keep (lx, ly) if clear & collinear
                best_ep = min(
                    (ep for x1, y1, x2, y2 in net_corr for ep in ((x1, y1), (x2, y2))),
                    key=lambda p: math.hypot(p[0] - lx, p[1] - ly),
                )
                if math.hypot(best_ep[0] - lx, best_ep[1] - ly) <= 32.0 and not any(
                    _pt_to_orth_seg_dist(lx, ly, seg) == 0.0 for seg in net_corr
                ):
                    cand_pt = best_ep
            clr = _nudge_anchor_off_obstacles(
                cand_pt, target_tnet, pins.pin_coord_to_tnet, ic_world_boxes, net_corr
            )
            if clr is not None:
                flag_anchors_by_net[target_tnet].append(clr)
        elif is_glob or len(net_pins) == 1:
            # Global rail anchor OR 1-pin named signal net: snap onto the nearest corridor endpoint
            # (within <= 96u) so OCR text offset above a wire never creates an ugly stub!
            cand_pt: Optional[SchPt] = None
            if net_corr:
                best_ep = min(
                    (ep for x1, y1, x2, y2 in net_corr for ep in ((x1, y1), (x2, y2))),
                    key=lambda p: math.hypot(p[0] - lx, p[1] - ly),
                )
                if math.hypot(best_ep[0] - lx, best_ep[1] - ly) <= 96.0:
                    cand_pt = best_ep
            if cand_pt is None and len(net_pins) == 1:
                px0, py0 = net_pins[0]
                if math.hypot(lx - px0, ly - py0) <= 96.0:
                    cand_pt = (lx, ly)
            if cand_pt is not None:
                clr = _nudge_anchor_off_obstacles(
                    cand_pt, target_tnet, pins.pin_coord_to_tnet, ic_world_boxes, net_corr
                )
                if clr is not None:
                    flag_anchors_by_net[target_tnet].append(clr)

    # 4. Assemble final NetRouteSpecs
    specs: List[NetRouteSpec] = []
    all_net_names = sorted(
        valid_proj_nets
        | set(pins.tnet_to_pin_coords.keys())
        | set(seam_anchors_by_net.keys())
    )
    for net_nm in all_net_names:
        if not net_nm or net_nm.startswith("__NC_"):
            continue
        comp_pins_n = list(dict.fromkeys(pins.tnet_to_pin_coords.get(net_nm, ())))
        extra_anchors: List[SchPt] = list(seam_anchors_by_net.get(net_nm, ()))
        if net_nm == "0":
            extra_anchors.extend(gnd_anchors)
        extra_anchors.extend(flag_anchors_by_net.get(net_nm, ()))
        corr_segs = corridor_by_net.get(net_nm, [])

        is_global = (net_nm == "0") or (
            net_nm in global_flag_nets and len(set(extra_anchors)) >= 2
        )
        if is_global:
            specs.extend(
                _split_global_rail_into_spatial_clusters(
                    net_nm, comp_pins_n, extra_anchors, corr_segs, pin_sides, ic_pin_pts
                )
            )
            continue

        terms = list(dict.fromkeys(comp_pins_n + extra_anchors))
        if len(terms) < 2:
            continue
        p_sides = {p: pin_sides[p] for p in terms if p in pin_sides}
        ic_pts = {p for p in terms if p in ic_pin_pts}
        specs.append(
            NetRouteSpec(
                net_name=net_nm,
                terminals=terms,
                corridor_segs=corr_segs,
                pin_sides=p_sides,
                ic_pin_pts=ic_pts,
                is_global_rail=False,
            )
        )
    return specs, all_seam_anchors


def _verify_zero_cross_net_shorts(
    components: Sequence[ComponentModel],
    sch_wires: Sequence[WireModel],
    sch_junctions: Sequence[JunctionModel],
    labels: Sequence[NetLabelModel],
    pins: _ProjectedPinIndex,
) -> Dict[str, Set[str]]:
    """
    Verify the zero-cross-net-short invariant via `extract_point_to_net`.
    Returns `{topo_net: {tnet_1, tnet_2, ...}}` for any topology net merging >1 distinct
    traced nets (empty dict when zero shorts exist!).
    """
    p2n = extract_point_to_net(components, sch_wires, sch_junctions, labels, include_nc_pins=False)
    topo_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pins.pin_coord_to_tnet.items():
        if not tn.startswith("__NC_"):
            t_net = p2n.get(pt)
            if t_net is not None:
                topo_to_tnets[t_net].add(tn)
    return {k: v for k, v in topo_to_tnets.items() if len(v) > 1}


def _project_wire_only_fallback(
    trace: GraphTraceResult,
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    all_net_flags: Sequence[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Clean fallback when `components` is empty (wire-only trace projection)."""
    pins = _ProjectedPinIndex()
    wire_idx = _GridWireIndex()
    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if (gx1, gy1) != (gx2, gy2):
            wire_idx.try_add(gx1, gy1, gx2, gy2, s.net_name or "N001")
    emitter = _LabelEmitter()
    _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace, [], all_net_flags, {}, ocr_tokens, px_to_sch, set(), wire_idx, pins, emitter
    )
    accepted_wires = list(wire_idx.accepted_wires)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, {})
    return sch_wires, sch_junctions, emitter.labels



# ---------------------------------------------------------------------------
# Public Entrypoints: Pure Routing (`route_placed_components`) and Full
# Placement -> Routing Orchestrator (`project_trace_to_schematic_grid`)
# ---------------------------------------------------------------------------

def route_placed_components(
    *,
    trace: GraphTraceResult,
    components: List[ComponentModel],
    placement: GridPlacementResult,
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """
    Pure CAD routing, wire cleanup, junction dot emission, and net label emission operating on
    already-placed components (`placement = place_components_on_grid(...)`).
    """
    comp_pin_tnet = placement.comp_pin_tnet
    seg_grid_map = placement.seg_grid_map
    pins = placement.pins
    ic_world_boxes = placement.ic_world_boxes
    valid_proj_nets = placement.valid_proj_nets

    all_net_flags = list(net_flags) + list(getattr(trace, "promoted_boundary_flags", ()) or ())
    if not components:
        return _project_wire_only_fallback(trace, seg_grid_map, px_to_sch, all_net_flags, ocr_tokens)

    # Step 2 & 3 & 4: Build net specs, run corridor-guided Steiner A* + PathFinder rip-up-and-reroute
    pin_sides, ic_pin_pts, soft_interiors = _collect_pin_outward_sides_and_soft_interiors(components, pins)
    net_specs, seam_anchors = _build_net_route_specs(
        trace,
        components,
        all_net_flags,
        comp_pin_tnet,
        seg_grid_map,
        px_to_sch,
        pins,
        ic_world_boxes,
        valid_proj_nets,
        pin_sides,
        ic_pin_pts,
        seam_sch_bounds=seam_sch_bounds,
    )

    route_res = route_schematic_nets_astar(
        net_specs,
        pin_coord_to_tnet=pins.pin_coord_to_tnet,
        ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y,
        v_bodies_by_x=pins.v_bodies_by_x,
        comp_soft_interior_pts=soft_interiors,
        step=GRID_SIZE,
    )

    # Step 5: Populate spatial index for GND / net-flag labels, coalesce & straighten micro-elbows
    wire_idx = _GridWireIndex(
        pins_by_y=pins.pins_by_y,
        pins_by_x=pins.pins_by_x,
        ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y,
        v_bodies_by_x=pins.v_bodies_by_x,
        track_accepted=True,
    )
    for x1, y1, x2, y2, net_nm in route_res.accepted_wires:
        wire_idx.index_existing(x1, y1, x2, y2, net_nm)

    emitter = _LabelEmitter()
    if "0" in valid_proj_nets:
        _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace,
        components,
        all_net_flags,
        comp_pin_tnet,
        ocr_tokens,
        px_to_sch,
        valid_proj_nets,
        wire_idx,
        pins,
        emitter,
    )

    # Clean post-route micro-elbow cleanup (ext_port corner snaps + <=32u pin L/Z-elbow collapse,
    # keeping placed 2-pin component coordinates locked to their true image-space positions!)
    accepted_wires = list(wire_idx.accepted_wires)
    labels = list(emitter.labels)
    real_comp_pins: Set[SchPt] = {
        pt for pt, tn in pins.pin_coord_to_tnet.items() if not tn.startswith("__NC_")
    }
    accepted_wires, labels = enforce_strictly_connected_wires(
        accepted_wires,
        comp_pin_points=real_comp_pins,
        labels=labels,
        require_component_anchor=True,
        extra_anchors=seam_anchors or None,
    )
    if accepted_wires and components:
        st = _ElbowStraightener(
            accepted_wires, components, labels, ic_world_boxes, pins.two_pin_bodies, pins.pin_coord_to_tnet
        )
        changed = st.snap_ext_ports_to_corners(comp_pin_tnet, pins.tnet_to_pin_coords, labels)
        changed = st.collapse_pin_elbows() or changed
        if changed:
            accepted_wires = st.rebuild_wires()
            real_comp_pins = {
                pt for pt, tn in pins.pin_coord_to_tnet.items() if not tn.startswith("__NC_")
            }
            accepted_wires, labels = enforce_strictly_connected_wires(
                accepted_wires,
                comp_pin_points=real_comp_pins,
                labels=labels,
                require_component_anchor=True,
                extra_anchors=seam_anchors or None,
            )

    # Final planar coalescing pass per net to guarantee maximal clean segments
    coalesced: List[Tuple[int, int, int, int, str]] = []
    by_net_final: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, wn in accepted_wires:
        if (x1, y1) != (x2, y2):
            by_net_final[wn].append((x1, y1, x2, y2))
    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for pt in set(pins.pin_coord_to_tnet.keys()) | {(int(l.x), int(l.y)) for l in labels} | seam_anchors:
        anc_by_y[pt[1]].append(pt[0])
        anc_by_x[pt[0]].append(pt[1])
    for net_nm, segs in sorted(by_net_final.items()):
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)
        coalesced.extend(_reconstruct_maximal_wires(adj, net_nm))
    accepted_wires = coalesced

    emitter.reset(labels)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pins.pin_coord_to_tnet)

    # Topology verification: drop any shorting label, rejoin only truly unroutable split nets,
    # and label truly isolated custom IC pins
    point_to_net = _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)
    tnet_to_emit_name, safe_idx = _choose_emit_net_names(
        pins.tnet_to_pin_coords, emitter.labels, point_to_net
    )
    _label_split_net_clusters(tnet_to_emit_name, pins.tnet_to_pin_coords, point_to_net, emitter)
    if pins.custom_connected_pin_coords:
        _label_floating_custom_pins(accepted_wires, tnet_to_emit_name, safe_idx, pins, emitter)

    # Final zero-short invariant check via `extract_point_to_net`: if any newly emitted fallback
    # label accidentally merged two distinct traced nets, strip only that offending label cleanly.
    if _verify_zero_cross_net_shorts(components, sch_wires, sch_junctions, emitter.labels, pins):
        _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)

    return sch_wires, sch_junctions, emitter.labels


def project_trace_to_schematic_grid(
    trace: GraphTraceResult,
    comp_elements: List[Element],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    bind_transistor_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """
    Topology-Preserving Corridor-Guided Orthogonal A* CAD Layout & Router.

    Orchestrates the strictly separated two-phase layout pipeline:
      1. Placement phase (`place_components_on_grid`): grid-aligned IC/op-amp geometry,
         rare 5+ pin coil spine taps, 2-pin axis + 8-way transistor chirality, wire-track
         snapping preserving magnetic-group alignment, border-component reconciliation,
         pin collision resolution, and overlapping 2-pin body separation.
      2. Pure routing phase (`route_placed_components`): corridor distance field + 2-layer
         (H/V) obstacle-aware orthogonal Steiner A* routing with bounded PathFinder
         rip-up-and-reroute, micro-elbow cleanup, maximal collinear wire coalescing, clean
         same-net degree >= 3 junction dots, GND / external-port / flag label emission, and
         zero-short topology verification.
    """
    placement = place_components_on_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
        bind_transistor_fn=bind_transistor_fn,
    )
    return route_placed_components(
        trace=trace,
        components=components,
        placement=placement,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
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
    "_ElbowStraightener",
    "_GridWireIndex",
    "_LabelEmitter",
    "_OPPOSITE_DIR",
    "_ObstacleMap",
    "_RouterOccupancy",
    "_astar_connect_to_terminal",
    "_axis_of",
    "_build_net_route_specs",
    "_choose_emit_net_names",
    "_collect_pin_outward_sides_and_soft_interiors",
    "_compute_net_bbox_g",
    "_drop_net_merging_labels",
    "_emit_clean_same_net_junctions",
    "_emit_ground_labels",
    "_emit_net_flag_labels",
    "_fast_indexed_point_to_net",
    "_index_pin_outward_axes",
    "_label_floating_custom_pins",
    "_label_split_net_clusters",
    "_merge_1d_intervals",
    "_nudge_anchor_off_obstacles",
    "_pin_exit_penalty",
    "_planarize_net_segments",
    "_project_wire_only_fallback",
    "_pt_on_same_net_adj",
    "_pt_to_orth_seg_dist",
    "_reconstruct_maximal_wires",
    "_route_single_net_steiner",
    "_snap_flag_label_point",
    "_split_global_rail_into_spatial_clusters",
    "_step_dir_label",
    "_to_grid",
    "_to_sch",
    "_verify_zero_cross_net_shorts",
    "enforce_strictly_connected_wires",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_nets_astar",
]
