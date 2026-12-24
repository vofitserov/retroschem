"""Planar wire coalescing, spatial wire indexing, connectivity enforcement & elbow cleanup.

Layer 0 (leaf) of ``backend.recognition.layout``:
  - 1D interval merging and O(W log W) per-net planarization / maximal segment
    reconstruction (``_merge_1d_intervals``, ``_planarize_net_segments``,
    ``_reconstruct_maximal_wires``)
  - O(1) incremental orthogonal wire spatial index (``_GridWireIndex``)
  - Strict zero-dangling component-anchored connectivity enforcement
    (``enforce_strictly_connected_wires``)
  - Clean same-net degree >= 3 junction dot emission (``_emit_clean_same_net_junctions``)
  - Pin outward-axis & planar adjacency helpers plus conflict-free micro-elbow
    straightening (``_index_pin_outward_axes``, ``_pt_on_same_net_adj``,
    ``_axis_of``, ``_ElbowStraightener``)
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel, JunctionModel, NetLabelModel
from backend.recognition.wires.schema import _TRANSISTOR_TYPES
from backend.vector_decomp.ic_geometry import (
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
)
from backend.vintage_library import get_world_pins, snap_to_grid


SchPt = Tuple[int, int]  # Schematic grid coordinates (x, y) in multiples of GRID_SIZE (16)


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


__all__ = [
    "SchPt",
    "_ElbowStraightener",
    "_GridWireIndex",
    "_axis_of",
    "_emit_clean_same_net_junctions",
    "_index_pin_outward_axes",
    "_merge_1d_intervals",
    "_planarize_net_segments",
    "_pt_on_same_net_adj",
    "_reconstruct_maximal_wires",
    "enforce_strictly_connected_wires",
]
