"""Ground, net-flag, split-cluster, and floating-custom-pin label emission & cleanup.

Layer 2 of ``backend.recognition.layout`` (depends on ``planar`` and ``placement``):
  - Deduplicating ``NetLabelModel`` factory (``_LabelEmitter``)
  - Ground ``"0"`` and OCR net-flag / external-port label emission
    (``_emit_ground_labels``, ``_snap_flag_label_point``, ``_emit_net_flag_labels``)
  - Topology-aware label short filtering and fallback net naming
    (``_fast_indexed_point_to_net``, ``_drop_net_merging_labels``,
    ``_choose_emit_net_names``, ``_label_split_net_clusters``,
    ``_label_floating_custom_pins``)
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from backend.netlist import extract_point_to_net
from backend.recognition.wires.net_naming import _is_global_rail_flag_name
from backend.recognition.wires.schema import GraphTraceResult
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.vintage_library import snap_to_grid

from .placement import _ProjectedPinIndex
from .planar import _GridWireIndex


def _fast_indexed_point_to_net(
    components: List[ComponentModel],
    wires: List[WireModel],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel],
) -> Dict[Tuple[int, int], str]:
    """Compute the spatially indexed schematic point-to-topology-net map excluding NC pins.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `components`, `wires`, `junctions`, and `labels` in `schematic_grid` (16u).
    Outputs: `Dict[Tuple[int, int], str]` mapping `schematic_grid` (16u) points to topology net names.
    """
    return extract_point_to_net(components, wires, junctions, labels, include_nc_pins=False)


class _LabelEmitter:
    """Deduplicating `NetLabelModel` factory allowing at most one label per `(name, grid_point)`."""

    def __init__(self) -> None:
        """Initialize an empty deduplicated label list and monotonic ID counter.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
        Inputs: `None`.
        Outputs: `None`; initializes `self.labels`, `self.placed_keys`, and `self.next_id`.
        """
        self.labels: List[NetLabelModel] = []
        self.placed_keys: Set[Tuple[str, int, int]] = set()
        self.next_id = 1

    def add(self, name: str, x: int, y: int) -> Optional[str]:
        """Snap `(x, y)` onto the schematic grid and emit a `NetLabelModel` if `(name, gx, gy)` is new.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
        Inputs: `name` (str label name) and `x`, `y` (int coordinates in `schematic_grid` 16u).
        Outputs: Assigned label ID (`"lblN"`), or `None` if deduplicated; appends to `self.labels` in place.
        """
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
        """Adopt a replacement label list and rebuild the deduplication set while keeping `next_id` monotonic.

        Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
        Inputs: `labels` (`List[NetLabelModel]` in `schematic_grid` 16u).
        Outputs: `None`; replaces `self.labels` and `self.placed_keys` in place.
        """
        self.labels = labels
        self.placed_keys = {(l.name, int(l.x), int(l.y)) for l in labels}


def _emit_ground_labels(
    trace: GraphTraceResult,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Emit a `"0"` ground label per valid ground symbol, snapped onto a nearby ground wire end or pin.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `trace` (`GraphTraceResult` with `valid_gnd_elements` in `work_px`), `px_to_sch` (`work_px -> schematic_grid` 16u), `wire_idx` (`_GridWireIndex`), `pins` (`_ProjectedPinIndex`), and `emitter` (`_LabelEmitter`).
    Outputs: `None`; appends collision-free `"0"` labels to `emitter` in place.
    """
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
    """Snap a flag label onto its net's nearest wire endpoint or pin, extending short external-port stubs if clear.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `lx`, `ly` (`schematic_grid` 16u ints), `target_tnet` (optional str traced net), `is_ext` (bool), `valid_proj_nets` (`Set[str]`), `wire_idx` (`_GridWireIndex`), and `pins` (`_ProjectedPinIndex`).
    Outputs: Snapped `(x, y)` coordinate in `schematic_grid` (16u); may add a `<= 48u` external-port wire extension to `wire_idx` in place.
    """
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


def _collect_ext_port_pin_locs(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> List[Tuple[int, int, str]]:
    """Collect schematic coordinates and traced net names for all placed `ext_port` components.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `components` (`Sequence[ComponentModel]` in `schematic_grid` 16u) and `comp_pin_tnet` (`Dict[str, Dict[str, str]]`).
    Outputs: `List[Tuple[int, int, str]]` of `(x, y, traced_net)` tuples in `schematic_grid` (16u).
    """
    return [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]


def _match_flag_to_ext_port(
    lx: int,
    ly: int,
    target_tnet: Optional[str],
    ext_port_pin_locs: Sequence[Tuple[int, int, str]],
    *,
    max_dist: float = 64.0,
) -> Tuple[int, int, Optional[str], bool]:
    """Snap an external-port flag onto the nearest net-compatible `ext_port` pin within `max_dist`.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `lx`, `ly` (`schematic_grid` 16u ints), `target_tnet` (optional str traced net), `ext_port_pin_locs` (`Sequence[Tuple[int, int, str]]`), and `max_dist` (float distance cap in `schematic_grid` units).
    Outputs: Tuple `(x, y, resolved_tnet, matched)` with coordinates in `schematic_grid` (16u).
    """
    if not ext_port_pin_locs:
        return lx, ly, target_tnet, False
    near_eps = [
        (math.hypot(ex - lx, ey - ly), ex, ey, enet)
        for ex, ey, enet in ext_port_pin_locs
        if (target_tnet is None or not enet or enet == target_tnet)
        and math.hypot(ex - lx, ey - ly) <= max_dist
    ]
    if not near_eps:
        return lx, ly, target_tnet, False
    near_eps.sort(key=lambda it: it[0])
    _, ex, ey, enet = near_eps[0]
    if target_tnet is None and enet:
        target_tnet = enet
    return ex, ey, target_tnet, True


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
    """Emit net labels for OCR net flags and external ports on anchored nets, avoiding foreign-net collisions.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `trace`, `components`, `all_net_flags` (`work_px` centroids), `comp_pin_tnet`, `ocr_tokens`, `px_to_sch` (`work_px -> schematic_grid` 16u), `valid_proj_nets`, `wire_idx`, `pins`, and `emitter`.
    Outputs: `None`; appends labels to `emitter`, may extend external-port wires in `wire_idx`, and assigns `assigned_element_id` on matching `ocr_tokens` in place.
    """
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    ext_port_pin_locs = _collect_ext_port_pin_locs(components, comp_pin_tnet)
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(all_net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if is_ext:
            lx, ly, target_tnet, _ = _match_flag_to_ext_port(lx, ly, target_tnet, ext_port_pin_locs)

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
    """Remove emitted labels that merge distinct traced nets in the extracted schematic topology.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `components`, `sch_wires`, `sch_junctions`, `pins` (`_ProjectedPinIndex`), and `emitter` (`_LabelEmitter`) in `schematic_grid` (16u).
    Outputs: Recomputed `Dict[Tuple[int, int], str]` point-to-topology-net map; updates `emitter.labels` in place if shorting labels are dropped.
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
    """Assign conflict-free label names for multi-pin and labeled traced nets, rewriting auto/colliding names to `NETnnn`.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `tnet_to_pin_coords` (`Dict[str, List[Tuple[int, int]]]` in `schematic_grid` 16u), `labels` (`Sequence[NetLabelModel]`), and `point_to_net` (`Dict[Tuple[int, int], str]`).
    Outputs: Tuple `(tnet_to_emit_name, next_safe_idx)` mapping traced nets to safe emitted label names plus next `NETnnn` index.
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
    """Rejoin traced nets split across multiple topology clusters (and ungrounded `"0"` clusters) using matching net labels.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `tnet_to_emit_name`, `tnet_to_pin_coords` (`schematic_grid` 16u), `point_to_net`, and `emitter` (`_LabelEmitter`).
    Outputs: `None`; appends cluster-bridging labels to `emitter` in place.
    """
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
    """Ensure no connected custom IC or tapped-coil pin remains floating by labeling the pin and its net's nearest wire end.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Labels)
    Inputs: `accepted_wires` (`(x1, y1, x2, y2, net)` in `schematic_grid` 16u), `tnet_to_emit_name`, `safe_idx` (int `NETnnn` counter), `pins` (`_ProjectedPinIndex`), and `emitter` (`_LabelEmitter`).
    Outputs: `None`; updates `tnet_to_emit_name` and appends pin/wire-endpoint labels to `emitter` in place.
    """
    wire_idx = _GridWireIndex.from_wires(accepted_wires, track_accepted=True)
    labels = emitter.labels
    lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
    for pt, tnet in sorted(pins.custom_connected_pin_coords.items()):
        if wire_idx.point_on_wire(pt) or (pt in lbl_pts_now) or (pins.pin_coord_counts.get(pt, 0) > 1):
            continue
        # Never emit a synthetic orphan NET### badge on an unanchored single-pin dead-end stub.
        if (
            re.fullmatch(r"N\d{3,}", tnet)
            and len(set(pins.tnet_to_pin_coords.get(tnet, ()))) < 2
            and not wire_idx.wires_by_net.get(tnet)
        ):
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
        net_segs = wire_idx.wires_by_net.get(tnet)
        if net_segs:
            near_wpt = min(
                (ep for x1, y1, x2, y2 in net_segs for ep in ((x1, y1), (x2, y2))),
                key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]),
            )
            if pins.pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                if emitter.add(emit_name, near_wpt[0], near_wpt[1]) is not None:
                    lbl_pts_now.add(near_wpt)


__all__ = [
    "_LabelEmitter",
    "_choose_emit_net_names",
    "_collect_ext_port_pin_locs",
    "_drop_net_merging_labels",
    "_emit_ground_labels",
    "_emit_net_flag_labels",
    "_fast_indexed_point_to_net",
    "_label_floating_custom_pins",
    "_label_split_net_clusters",
    "_match_flag_to_ext_port",
    "_snap_flag_label_point",
]
