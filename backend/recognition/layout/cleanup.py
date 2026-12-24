"""Post-routing wire micro-elbow straightening and ext_port corner snapping.

Layer 2 of ``backend.recognition.layout`` (depends ONLY on ``planar`` and ``placement``):
  - Planar adjacency helpers (``_pt_on_same_net_adj``, ``_axis_of``)
  - Thin outward-axis index adapter (``_index_pin_outward_axes``) delegating to
    ``placement._index_projected_pins``
  - Conflict-free micro-elbow & Z-dogleg straightener (``_ElbowStraightener``)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel, NetLabelModel
from backend.recognition.ic.geometry import IcObstacle, _pt_in_ic_interior

from .placement import _ProjectedPinIndex, _index_projected_pins
from .planar import (
    SchPt,
    _GridWireIndex,
    _planarize_net_segments,
    _reconstruct_maximal_wires,
)


def _index_pin_outward_axes(
    components: Sequence[ComponentModel],
) -> Tuple[
    Dict[SchPt, List[ComponentModel]],
    Dict[SchPt, str],
    Set[SchPt],
    List[ComponentModel],
]:
    """Return `(comp_by_pin, pin_out_axis, all_pin_pts, ext_port_comps)` via `_index_projected_pins`."""
    ix = _index_projected_pins(components, {})
    return ix.comp_by_pin, ix.pin_out_axis, set(ix.comp_by_pin.keys()), ix.ext_port_comps


def _pt_on_same_net_adj(pt: SchPt, adj: Dict[SchPt, Set[SchPt]]) -> bool:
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


def _axis_of(a: SchPt, b: SchPt) -> str:
    return "H" if a[1] == b[1] else "V"


class _ElbowStraightener:
    """Per-net planar wire graphs plus a foreign-wire/pin index for conflict-free edits."""

    def __init__(
        self,
        accepted_wires: List[Tuple[int, int, int, int, str]],
        components: Sequence[ComponentModel],
        labels: List[NetLabelModel],
        ic_world_boxes: Sequence[IcObstacle],
        two_pin_bodies: Sequence[Tuple[SchPt, SchPt]],
        pin_coord_to_tnet: Dict[SchPt, str],
        *,
        pins: Optional[_ProjectedPinIndex] = None,
    ) -> None:
        self.ic_world_boxes = ic_world_boxes
        self.pin_coord_to_tnet = pin_coord_to_tnet
        self.components = components
        self.labels = labels
        self.two_pin_bodies = two_pin_bodies

        if pins is not None:
            self.comp_by_pin: Dict[SchPt, List[ComponentModel]] = defaultdict(
                list, {pt: list(cs) for pt, cs in pins.comp_by_pin.items()}
            )
            self.pin_out_axis = pins.pin_out_axis
            self.all_pin_pts = set(pins.comp_by_pin.keys())
            self.ext_port_comps = pins.ext_port_comps
            self.h_bodies_by_y = pins.h_bodies_by_y
            self.v_bodies_by_x = pins.v_bodies_by_x
        else:
            (
                self.comp_by_pin,
                self.pin_out_axis,
                self.all_pin_pts,
                self.ext_port_comps,
            ) = _index_pin_outward_axes(components)
            self.h_bodies_by_y = defaultdict(list)
            self.v_bodies_by_x = defaultdict(list)
            for (x1, y1), (x2, y2) in two_pin_bodies:
                if y1 == y2:
                    self.h_bodies_by_y[y1].append((min(x1, x2), max(x1, x2)))
                elif x1 == x2:
                    self.v_bodies_by_x[x1].append((min(y1, y2), max(y1, y2)))

        segs_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for x1, y1, x2, y2, wn in accepted_wires:
            if (x1, y1) != (x2, y2):
                segs_by_net[wn].append((x1, y1, x2, y2))

        self.label_pts: Set[SchPt] = {(int(l.x), int(l.y)) for l in labels}
        self.special_by_y: Dict[int, List[int]] = defaultdict(list)
        self.special_by_x: Dict[int, List[int]] = defaultdict(list)
        for pt in (self.all_pin_pts | self.label_pts):
            self.special_by_y[pt[1]].append(pt[0])
            self.special_by_x[pt[0]].append(pt[1])

        self.net_adjs: Dict[str, Dict[SchPt, Set[SchPt]]] = {}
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

    def seg_conflicts_strict(self, a: SchPt, b: SchPt, net_nm: str) -> bool:
        """True if a new wire a->b would touch a foreign pin/wire/endpoint, an IC interior, or a 2-pin body."""
        return self.wire_idx.conflicts(a[0], a[1], b[0], b[1], net_nm)

    def point_has_foreign_wire(self, pt: SchPt, net_nm: str) -> bool:
        return self.wire_idx.point_has_foreign(pt, net_nm)

    def add_edge(self, adj: Dict[SchPt, Set[SchPt]], u: SchPt, v: SchPt, net_nm: str) -> None:
        if u == v:
            return
        adj[u].add(v)
        adj[v].add(u)
        self.wire_idx.index_existing(u[0], u[1], v[0], v[1], net_nm)

    def remove_edge(
        self,
        adj: Dict[SchPt, Set[SchPt]],
        u: SchPt,
        v: SchPt,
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
        tnet_to_pin_coords: Dict[str, List[SchPt]],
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
            if abs(k_pt[0] - old_pt[0]) + abs(k_pt[1] - old_pt[1]) > 32:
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
            if not any(_axis_of(nb, k_pt) != stub_ax for nb in k_nbrs if nb != old_pt):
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
        adj: Dict[SchPt, Set[SchPt]],
        net_nm: str,
        p_pt: SchPt,
        k_pt: SchPt,
        q_pt: SchPt,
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
        q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
        if not q_has_perp:
            # Pattern A2: Q is a pure degree-1 NetLabelModel (e.g. GND '0' or 'EXT_*') with
            # no component pin — slide Q onto P's natural outward axis (e.g. R103 -> GND!)
            if (
                len(q_nbrs) == 1
                and q_pt in self.label_pts
                and q_pt not in self.all_pin_pts
                and q_prime != p_pt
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
        if q_prime == p_pt or q_prime == q_pt or self.seg_conflicts_strict(p_pt, q_prime, net_nm):
            return False
        q_to_qp_on_net = _pt_on_same_net_adj(q_prime, adj)
        if not (q_to_qp_on_net or not self.seg_conflicts_strict(q_pt, q_prime, net_nm)):
            return False
        self.remove_edge(adj, p_pt, k_pt, net_nm)
        self.remove_edge(adj, k_pt, q_pt, net_nm)
        self.add_edge(adj, p_pt, q_prime, net_nm)
        if not q_to_qp_on_net:
            self.add_edge(adj, q_pt, q_prime, net_nm)
        return True

    def _try_collapse_z_dogleg(
        self,
        adj: Dict[SchPt, Set[SchPt]],
        net_nm: str,
        p_pt: SchPt,
        k_pt: SchPt,
        q_pt: SchPt,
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
        if not any(_axis_of(nb, far_pt) == ax_kq for nb in far_nbrs if nb != q_pt):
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
    "_ElbowStraightener",
    "_axis_of",
    "_index_pin_outward_axes",
    "_pt_on_same_net_adj",
]
