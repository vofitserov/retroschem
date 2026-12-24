"""
Schematic connectivity extraction (Union-Find net builder respecting LTspice
wire-crossing vs junction rules) and standard SPICE (.cir) netlist generation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .common.geometry import UnionFind
from .common.part_registry import lookup_part_spice_model
from .models import ComponentModel, JunctionModel, NetInfo, NetLabelModel, SchematicModel, WireModel
from .vintage_library import (
    SYMBOL_LIBRARY,
    SymbolDef,
    format_si_value,
    get_component_world_pins,
    get_magnetic_group_core_type,
    get_magnetic_group_coupling_k,
    get_magnetic_group_id,
    get_tapped_ind_ordered_tap_pins,
    get_tapped_ind_tap_fraction,
    get_tapped_ind_tap_fractions,
    get_world_pins,
    is_3pin_crystal,
    is_tapped_inductor,
    parse_spice_value,
    parse_transformer_value,
    split_multi_tapped_inductance,
    split_tapped_inductance,
)


Point = Tuple[int, int]
_UnionFind = UnionFind


def point_on_segment_coords(
    px: int, py: int, x1: int, y1: int, x2: int, y2: int, tol: int = 2
) -> bool:
    """Return True if point (px, py) lies on segment (x1, y1)-(x2, y2) within tol."""
    if px < (x1 if x1 < x2 else x2) - tol or px > (x2 if x2 > x1 else x1) + tol:
        return False
    if py < (y1 if y1 < y2 else y2) - tol or py > (y2 if y2 > y1 else y1) + tol:
        return False
    # Cross product distance check for arbitrary/orthogonal segments
    dx = x2 - x1
    dy = y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return (px - x1) * (px - x1) + (py - y1) * (py - y1) <= tol * tol
    cross = abs((px - x1) * dy - (py - y1) * dx)
    return cross * cross <= (tol * tol) * seg_len_sq


def point_on_segment(p: Point, w: WireModel, tol: int = 2) -> bool:
    """Return True if point p lies on wire segment w (including endpoints)."""
    return point_on_segment_coords(p[0], p[1], w.x1, w.y1, w.x2, w.y2, tol=tol)


def is_ground_label(name: str) -> bool:
    return name.strip().upper() in {"0", "GND", "AGND", "DGND", "EARTH", "COM"}


@dataclass
class ExtractedTopology:
    point_to_net: Dict[Point, str]
    component_pin_nets: Dict[str, Dict[str, str]]  # comp.id -> {pin_name: net_name}
    net_to_pins: Dict[str, List[str]]              # net_name -> ["R1.1", "Q1.B", ...]
    net_to_points: Dict[str, List[Point]]
    unconnected_pins: List[Tuple[ComponentModel, str, Point]]
    nets: List[NetInfo] = field(default_factory=list)


def _build_point_net_index(
    components: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    junctions: Sequence[JunctionModel],
    labels: Sequence[NetLabelModel],
    *,
    include_nc_pins: bool = True,
) -> Tuple[
    Dict[Point, str],
    Dict[str, List[Point]],
    Dict[str, List[Dict]],
    Dict[Point, List[Tuple[ComponentModel, str]]],
    Dict[Point, List[str]],
    Set[Point],
]:
    """Core O(P + W) spatial Union-Find net builder shared by `extract_topology` and `extract_point_to_net`."""
    uf: UnionFind[Point] = UnionFind()

    # 1. Add all wire endpoints and connect endpoints of each wire
    wire_endpoints: Set[Point] = set()
    for w in wires:
        p1 = (int(w.x1), int(w.y1))
        p2 = (int(w.x2), int(w.y2))
        uf.union(p1, p2)
        wire_endpoints.add(p1)
        wire_endpoints.add(p2)

    # 2. Collect all component pins (honoring dynamic per-instance `custom_pins`)
    comp_pins_world: Dict[str, List[Dict]] = {}
    all_pin_points: Dict[Point, List[Tuple[ComponentModel, str]]] = defaultdict(list)
    nc_candidate_points: Set[Point] = set()
    for comp in components:
        wpins = get_component_world_pins(comp)
        comp_pins_world[comp.id] = wpins
        for p in wpins:
            pt = (int(p["x"]), int(p["y"]))
            if p.get("connected") is False:
                if include_nc_pins:
                    # Intentional NC pin: only enters connectivity graph if physically wired/labeled
                    nc_candidate_points.add(pt)
                continue
            uf.add(pt)
            all_pin_points[pt].append((comp, p["name"]))

    # 3. Collect all label / flag points
    label_points: Dict[Point, List[str]] = defaultdict(list)
    for lbl in labels:
        pt = (int(lbl.x), int(lbl.y))
        uf.add(pt)
        norm = "0" if is_ground_label(lbl.name) else lbl.name.strip()
        label_points[pt].append(norm)

    # 4. Collect all explicit junctions
    junction_points: Set[Point] = set()
    for j in junctions:
        pt = (int(j.x), int(j.y))
        uf.add(pt)
        junction_points.add(pt)

    # 5. Connect pins, wire endpoints, labels, and junctions to any wire they lie on
    # Spatial index by exact H/V coordinates makes this O(P + W) instead of O(P * W)
    # (~800x faster on 9,000-wire large schematics with bit-exact semantics!).
    tol = 2
    horiz_by_y: Dict[int, List[Tuple[int, int, Point]]] = defaultdict(list)
    vert_by_x: Dict[int, List[Tuple[int, int, Point]]] = defaultdict(list)
    diag_wires: List[Tuple[WireModel, Point]] = []
    for w in wires:
        x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
        p1 = (x1, y1)
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            horiz_by_y[y1].append((lo, hi, p1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            vert_by_x[x1].append((lo, hi, p1))
        else:
            diag_wires.append((w, p1))

    special_points: Set[Point] = (
        wire_endpoints
        | set(all_pin_points.keys())
        | set(label_points.keys())
        | junction_points
        | nc_candidate_points
    )
    points_touching_wire: Set[Point] = set()
    for pt in special_points:
        px, py = pt
        touched = False
        for yy in range(py - tol, py + tol + 1):
            segs = horiz_by_y.get(yy)
            if not segs:
                continue
            for lo, hi, wp1 in segs:
                if (lo - tol) <= px <= (hi + tol):
                    uf.union(pt, wp1)
                    touched = True
        for xx in range(px - tol, px + tol + 1):
            segs = vert_by_x.get(xx)
            if not segs:
                continue
            for lo, hi, wp1 in segs:
                if (lo - tol) <= py <= (hi + tol):
                    uf.union(pt, wp1)
                    touched = True
        for w, wp1 in diag_wires:
            if point_on_segment(pt, w, tol=tol):
                uf.union(pt, wp1)
                touched = True
        if touched:
            points_touching_wire.add(pt)

    # 6. Connect any identical-name global labels (including all ground "0" flags)
    label_name_to_pts: Dict[str, List[Point]] = defaultdict(list)
    for pt, names in label_points.items():
        for name in names:
            label_name_to_pts[name].append(pt)
    for pts in label_name_to_pts.values():
        for other in pts[1:]:
            uf.union(pts[0], other)

    # 7. Assign canonical net names to each connected component
    root_to_points: Dict[Point, List[Point]] = defaultdict(list)
    for pt in list(uf.parent.keys()):
        root_to_points[uf.find(pt)].append(pt)

    root_to_labels: Dict[Point, List[str]] = defaultdict(list)
    for pt, names in label_points.items():
        r = uf.find(pt)
        for n in names:
            if n not in root_to_labels[r]:
                root_to_labels[r].append(n)

    root_to_net: Dict[Point, str] = {}
    used_names: Set[str] = set()
    auto_idx = 1

    # Deterministic ordering of roots by (y, x)
    sorted_roots = sorted(root_to_points.keys(), key=lambda p: (p[1], p[0]))
    for r in sorted_roots:
        lbls = root_to_labels.get(r, [])
        if "0" in lbls:
            net_name = "0"
        elif lbls:
            net_name = lbls[0]
        else:
            while f"N{auto_idx:03d}" in used_names:
                auto_idx += 1
            net_name = f"N{auto_idx:03d}"
            auto_idx += 1
        root_to_net[r] = net_name
        used_names.add(net_name)

    point_to_net: Dict[Point, str] = {}
    net_to_points: Dict[str, List[Point]] = defaultdict(list)
    for r, pts in root_to_points.items():
        net_name = root_to_net[r]
        for pt in pts:
            point_to_net[pt] = net_name
        net_to_points[net_name].extend(pts)

    return point_to_net, net_to_points, comp_pins_world, all_pin_points, label_points, points_touching_wire


def extract_point_to_net(
    components: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    junctions: Sequence[JunctionModel],
    labels: Sequence[NetLabelModel],
    *,
    include_nc_pins: bool = False,
) -> Dict[Point, str]:
    """Lightweight O(P + W) point-to-net map matching `extract_topology(...).point_to_net`."""
    point_to_net, _, _, _, _, _ = _build_point_net_index(
        components, wires, junctions, labels, include_nc_pins=include_nc_pins
    )
    return point_to_net


def extract_topology(schematic: SchematicModel) -> ExtractedTopology:
    """
    Build electrical connectivity from wires, junctions, labels, and component pins.
    Respects LTspice rule: orthogonal crossing wires do NOT connect unless a
    junction, wire endpoint, pin, or net label exists at the intersection.
    """
    (
        point_to_net,
        net_to_points,
        comp_pins_world,
        all_pin_points,
        label_points,
        points_touching_wire,
    ) = _build_point_net_index(
        schematic.components,
        schematic.wires,
        schematic.junctions,
        schematic.labels,
        include_nc_pins=True,
    )

    # 8. Map every component pin to its net and identify unconnected pins
    component_pin_nets: Dict[str, Dict[str, str]] = {}
    net_to_pins: Dict[str, List[str]] = defaultdict(list)
    unconnected_pins: List[Tuple[ComponentModel, str, Point]] = []

    for comp in schematic.components:
        pin_map: Dict[str, str] = {}
        for p in comp_pins_world.get(comp.id, []):
            pt = (int(p["x"]), int(p["y"]))
            touches_wire = pt in points_touching_wire
            has_label = pt in label_points
            shared_pin = len(all_pin_points.get(pt, ())) > 1
            is_connected = touches_wire or has_label or shared_pin

            # Skip intentional NC pins (`connected=False` in `custom_pins`) unless the user
            # explicitly wired/labeled them on the schematic — prevents spurious ERC errors!
            if p.get("connected") is False and not is_connected:
                pin_map[p["name"]] = "NC"
                continue

            net_name = point_to_net[pt]
            pin_map[p["name"]] = net_name
            comp_tag = (comp.refdes or "").strip() or comp.id
            net_to_pins[net_name].append(f"{comp_tag}.{p['name']}")

            if not is_connected:
                unconnected_pins.append((comp, p["name"], pt))
        component_pin_nets[comp.id] = pin_map

    nets_list: List[NetInfo] = []
    for net_name in sorted(net_to_points.keys(), key=lambda n: (n != "0", n)):
        pts = sorted(set(net_to_points[net_name]))
        nets_list.append(
            NetInfo(
                name=net_name,
                pins=net_to_pins.get(net_name, []),
                points=[[p[0], p[1]] for p in pts],
            )
        )

    return ExtractedTopology(
        point_to_net=point_to_net,
        component_pin_nets=component_pin_nets,
        net_to_pins=dict(net_to_pins),
        net_to_points=dict(net_to_points),
        unconnected_pins=unconnected_pins,
        nets=nets_list,
    )


def _spice_inst_name(comp: ComponentModel, used_upper: Set[str], sym: SymbolDef) -> str:
    """
    Derive a valid, unique SPICE instance name without mutating `comp.refdes`.
    Uses `comp.refdes` verbatim when present and unique; uses `f"{sym.prefix}_{comp.id}"`
    when `comp.refdes` is empty `""`, and appends `_{k}` for multi-board duplicates.
    """
    raw = (comp.refdes or "").strip()
    if raw:
        base = re.sub(r"\s+", "_", raw)
    else:
        safe_id = re.sub(r"[^A-Za-z0-9_]+", "_", (comp.id or "1").strip()).strip("_") or "1"
        base = f"{sym.prefix}_{safe_id}"
    cand = base
    k = 2
    while cand.upper() in used_upper:
        cand = f"{base}_{k}"
        k += 1
    used_upper.add(cand.upper())
    return cand


@dataclass
class _NetlistEmitState:
    """Mutable accumulator shared across SPICE per-device-family emitters."""

    lines: List[str]
    used_models: Set[str] = field(default_factory=set)
    used_upper: Set[str] = field(default_factory=set)
    used_k_upper: Set[str] = field(default_factory=set)
    magnetic_groups: Dict[str, List[Tuple[ComponentModel, List[str]]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    unconnected_keys: Set[Tuple[str, str]] = field(default_factory=set)
    needs_opamp_sub: bool = False

    def unique_k_name(self, base_tag: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(base_tag).strip()).strip("_") or "MG"
        cand = f"K_{safe}"
        idx_k = 2
        while cand.upper() in self.used_k_upper:
            cand = f"K_{safe}_{idx_k}"
            idx_k += 1
        self.used_k_upper.add(cand.upper())
        return cand


_SpiceEmitter = Callable[
    [_NetlistEmitState, ComponentModel, SymbolDef, str, Dict[str, str], List[str], str, str],
    None,
]


def _emit_spice_two_pin_value(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit standard 2-pin value cards (`res`, `cap`, `polcap`, `voltage`, `current`)."""
    _ = (comp, sym, pin_map, model_name)
    state.lines.append(f"{inst} {nodes[0]} {nodes[1]} {val}")


def _emit_spice_varres(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a 2-terminal or wiper-split potentiometer (`varres`)."""
    _ = (sym, pin_map, model_name)
    try:
        wiper = float((comp.params or {}).get("wiper", 0.5))
    except (TypeError, ValueError):
        wiper = 0.5
    wiper = max(1e-3, min(1.0 - 1e-3, wiper))
    r_base = inst if inst.upper().startswith("R") else f"R_{inst}"
    nw = nodes[2] if len(nodes) >= 3 else "NC"
    w_connected = ((comp.id, "W") not in state.unconnected_keys) and (nw not in ("", "NC"))
    state.lines.append(f"* Variable Resistor {inst} ({val}, wiper={wiper:.2f})")
    if w_connected and nw not in (nodes[0], nodes[1]):
        r_total = parse_spice_value(val)
        r_total = max(1e-3, r_total if (r_total is not None and r_total > 0) else 10_000.0)
        r_a = format_si_value(max(1e-3, r_total * (1.0 - wiper)))
        r_b = format_si_value(max(1e-3, r_total * wiper))
        state.lines.append(f"{r_base}_A {nodes[0]} {nw} {r_a}")
        state.lines.append(f"{r_base}_B {nw} {nodes[1]} {r_b}")
    else:
        state.lines.append(f"{r_base} {nodes[0]} {nodes[1]} {val}")


def _emit_spice_varcap(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a variable / trimmer capacitor (`varcap`)."""
    _ = (comp, sym, pin_map, model_name)
    c_name = inst if inst.upper().startswith("C") else f"C_{inst}"
    state.lines.append(f"* Variable Capacitor {inst} ({val})")
    state.lines.append(f"{c_name} {nodes[0]} {nodes[1]} {val}")


def _emit_spice_tapped_inductor(
    state: _NetlistEmitState,
    comp: ComponentModel,
    inst: str,
    l_base: str,
    mag_gid: Optional[str],
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
) -> None:
    """Emit a single- or multi-tap coupled inductor chain (or plain inductor if taps unconnected)."""
    ordered_taps = get_tapped_ind_ordered_tap_pins(comp)
    raw_fracs = get_tapped_ind_tap_fractions(comp)
    n_ord = len(ordered_taps)
    if len(raw_fracs) >= n_ord and n_ord > 0:
        paired_fracs = list(raw_fracs[:n_ord])
    elif n_ord == 1:
        paired_fracs = [raw_fracs[0] if raw_fracs else get_tapped_ind_tap_fraction(comp)]
    else:
        paired_fracs = [
            max(0.1, min(0.9, float(i + 1) / float(n_ord + 1)))
            for i in range(n_ord)
        ]

    n_start, n_end = nodes[0], nodes[1]
    active_taps: List[Tuple[str, str, float]] = []
    prev_net = n_start
    for tp, tf in zip(ordered_taps, paired_fracs):
        tname = str(tp.get("name", "TAP"))
        if tname not in pin_map and tname == "TAP" and "CT" in pin_map:
            tname = "CT"
        ntap = pin_map.get(tname, "NC")
        tap_connected = (
            (comp.id, tname) not in state.unconnected_keys
            and ntap not in ("", "NC", n_start, n_end, prev_net)
        )
        if tap_connected:
            active_taps.append((tname, ntap, tf))
            prev_net = ntap

    if not active_taps:
        state.lines.append(f"{l_base} {nodes[0]} {nodes[1]} {val}")
        if mag_gid:
            state.magnetic_groups[mag_gid].append((comp, [l_base]))
        return

    l_tot = parse_spice_value(val)
    l_tot = max(1e-12, l_tot if (l_tot is not None and l_tot > 0) else 10e-3)
    k_self = 0.99
    raw_ck = (comp.annotations or {}).get("coupling_k")
    if raw_ck is not None:
        try:
            kv = float(raw_ck)
            if 0.0 < kv < 1.0:
                k_self = kv
        except (TypeError, ValueError):
            pass
    active_fracs = [f for _, _, f in active_taps]
    seg_ls, k_val = split_multi_tapped_inductance(l_tot, active_fracs, k=k_self)
    if len(seg_ls) != len(active_taps) + 1:
        even_fracs = [
            max(0.1, min(0.9, float(i + 1) / float(len(active_taps) + 1)))
            for i in range(len(active_taps))
        ]
        seg_ls, k_val = split_multi_tapped_inductance(l_tot, even_fracs, k=k_self)
        active_fracs = even_fracs

    if len(active_taps) == 1:
        state.lines.append(f"* Tapped Inductor {inst} ({val}, tap={active_fracs[0]:.2f})")
    else:
        taps_str = ",".join(f"{f:.2f}" for f in active_fracs)
        state.lines.append(f"* Tapped Inductor {inst} ({val}, taps=[{taps_str}])")

    chain = [n_start, *[nt for _, nt, _ in active_taps], n_end]
    seg_names: List[str] = []
    for seg_idx, seg_l in enumerate(seg_ls, start=1):
        sname = f"{l_base}_{seg_idx}"
        state.lines.append(f"{sname} {chain[seg_idx - 1]} {chain[seg_idx]} {format_si_value(seg_l)}")
        seg_names.append(sname)
    if mag_gid:
        state.magnetic_groups[mag_gid].append((comp, seg_names))
    else:
        k_name = state.unique_k_name(l_base)
        state.lines.append(f"{k_name} {' '.join(seg_names)} {k_val:.4g}")


def _emit_spice_inductor(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit plain or tapped inductors (`ind`, `ind_tapped`) and record magnetic groups."""
    _ = (sym, model_name)
    mag_gid = get_magnetic_group_id(comp)
    l_base = inst if inst.upper().startswith("L") else f"L_{inst}"
    if is_tapped_inductor(comp):
        _emit_spice_tapped_inductor(state, comp, inst, l_base, mag_gid, pin_map, nodes, val)
        return
    emitted_l = l_base if mag_gid else inst
    state.lines.append(f"{emitted_l} {nodes[0]} {nodes[1]} {val}")
    if mag_gid:
        state.magnetic_groups[mag_gid].append((comp, [emitted_l]))


def _emit_spice_transformer(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a 2-winding coupled transformer (`L_*_P`, `L_*_S`, and `K_*`)."""
    _ = (sym, pin_map, model_name)
    lp, ls, k = parse_transformer_value(val)
    lp_name = f"L_{inst}_P"
    ls_name = f"L_{inst}_S"
    wc = comp.annotations.get("winding_count") if comp.annotations else None
    ct_core = comp.annotations.get("core_type") if comp.annotations else None
    if wc or ct_core:
        desc_bits = []
        if wc:
            desc_bits.append(f"{wc}-winding")
        if ct_core:
            desc_bits.append(f"{ct_core}-core")
        state.lines.append(f"* Transformer {inst} ({', '.join(desc_bits)})")
    state.lines.append(f"{lp_name} {nodes[0]} {nodes[1]} {format_si_value(lp)}")
    state.lines.append(f"{ls_name} {nodes[2]} {nodes[3]} {format_si_value(ls)}")
    k_tx = state.unique_k_name(inst)
    state.lines.append(f"{k_tx} {lp_name} {ls_name} {k:.4g}")


def _emit_spice_crystal(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a 2-pin quartz crystal or 3-pin ceramic crystal filter."""
    _ = (sym, model_name)
    c_base = inst if inst.upper().startswith("C") else f"C_{inst}"
    if is_3pin_crystal(comp):
        n1 = pin_map.get("1", nodes[0] if len(nodes) > 0 else "NC")
        n2 = pin_map.get("2", nodes[1] if len(nodes) > 1 else "NC")
        ng = pin_map.get("GND", pin_map.get("3", "0"))
        state.lines.append(f"* 3-Pin Ceramic Crystal Filter {inst} ({val})")
        state.lines.append(f"{c_base}_1 {n1} {ng} 10p")
        state.lines.append(f"{c_base}_2 {n2} {ng} 10p")
        state.lines.append(f"{c_base}_C {n1} {n2} 2p")
    else:
        state.lines.append(f"* 2-Pin Quartz Crystal {inst} ({val})")
        state.lines.append(f"{c_base}_0 {nodes[0]} {nodes[1]} 5p")


def _emit_spice_antenna(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a 1-pin RF antenna source + matching impedance resistor to GND."""
    _ = (pin_map, model_name)
    ann_type = (comp.annotations or {}).get("antenna_type", "")
    z_ant = "300" if ("300" in val or ann_type == "dipole") else ("75" if "75" in val else "50")
    src_val = val if re.search(r"(?i)\b(sin|sine|pulse|ac)\b", val) else sym.default_value
    state.lines.append(f"* Antenna {inst} ({val}, Z={z_ant}ohm)")
    state.lines.append(f"V_{inst} N_{inst}_INT 0 {src_val}")
    state.lines.append(f"R_{inst} N_{inst}_INT {nodes[0]} {z_ant}")


def _emit_spice_ext_port(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit an informational comment for a passive external port."""
    _ = (sym, pin_map, val, model_name)
    port_lbl = (
        (comp.annotations or {}).get("port_label")
        or comp.refdes
        or comp.value
        or inst
    )
    state.lines.append(f"* External Port {port_lbl} ({inst}) -> net {nodes[0]}")


def _emit_spice_diode(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a diode or zener diode card and register its `.model`."""
    _ = (comp, sym, pin_map, val)
    state.lines.append(f"{inst} {nodes[0]} {nodes[1]} {model_name}")
    state.used_models.add(model_name)


def _emit_spice_transistor(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit BJT, JFET, or 4-terminal MOSFET card and register its `.model`."""
    _ = (sym, pin_map, val)
    if comp.type in ("nmos", "pmos"):
        state.lines.append(f"{inst} {nodes[0]} {nodes[1]} {nodes[2]} {nodes[2]} {model_name}")
    else:
        state.lines.append(f"{inst} {nodes[0]} {nodes[1]} {nodes[2]} {model_name}")
    state.used_models.add(model_name)


def _emit_spice_opamp(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a stock or multi-pin custom op-amp subcircuit call."""
    _ = (sym, val)
    ic_pins = (comp.annotations or {}).get("ic_pins") or []
    volt_by_pin = {
        str(p.get("pin", "")): p.get("voltage")
        for p in ic_pins
        if p.get("voltage")
    }
    if comp.custom_pins:
        ordered_cp = sorted(
            comp.custom_pins,
            key=lambda p: (int(p.get("order", 9999)), str(p.get("name", ""))),
        )
        live_nodes = [pin_map.get(str(p.get("name", "")), "NC") for p in ordered_cp]
        pin_summary = " ".join(
            f"pin{p.get('name')}={live_nodes[idx]}"
            + (f"({volt_by_pin[str(p.get('name'))]})" if str(p.get("name")) in volt_by_pin else "")
            for idx, p in enumerate(ordered_cp)
        )
        state.lines.append(f"* OpAmp IC {inst} {model_name} ({len(ordered_cp)} pins): {pin_summary}")
        state.lines.append(f"X{inst} {' '.join(live_nodes)} {model_name}")
        state.used_models.add(model_name)
        return

    if len(ic_pins) >= 4:
        pin_summary = " ".join(
            f"pin{p.get('pin')}={p.get('net', 'NC')}"
            + (f"({p['voltage']})" if p.get("voltage") else "")
            for p in ic_pins
        )
        state.lines.append(f"* OpAmp IC {inst} {model_name} ({len(ic_pins)} pins): {pin_summary}")
    state.lines.append(f"X{inst} {' '.join(nodes)} {model_name}")
    state.used_models.add(model_name)
    state.needs_opamp_sub = True


def _emit_spice_ic(
    state: _NetlistEmitState,
    comp: ComponentModel,
    sym: SymbolDef,
    inst: str,
    pin_map: Dict[str, str],
    nodes: List[str],
    val: str,
    model_name: str,
) -> None:
    """Emit a multi-pin IC subcircuit call with custom or annotated pin numbering."""
    _ = model_name
    ic_name = (comp.part_number or val or comp.model or sym.default_model or "IC").strip()
    ic_pins = (comp.annotations or {}).get("ic_pins") or []
    volt_by_pin = {
        str(p.get("pin", "")): p.get("voltage")
        for p in ic_pins
        if p.get("voltage")
    }
    if comp.custom_pins:
        ordered_cp = sorted(
            comp.custom_pins,
            key=lambda p: (int(p.get("order", 9999)), str(p.get("name", ""))),
        )
        live_nodes = [pin_map.get(str(p.get("name", "")), "NC") for p in ordered_cp]
        pin_summary = " ".join(
            f"pin{p.get('name')}={live_nodes[idx]}"
            + (f"({volt_by_pin[str(p.get('name'))]})" if str(p.get("name")) in volt_by_pin else "")
            for idx, p in enumerate(ordered_cp)
        )
        state.lines.append(f"* IC {inst} {ic_name} ({len(ordered_cp)} pins): {pin_summary}")
        state.lines.append(f"X{inst} {' '.join(live_nodes)} {ic_name}")
    elif ic_pins:
        pin_summary = " ".join(
            f"pin{p.get('pin')}={p.get('net', 'NC')}"
            + (f"({p['voltage']})" if p.get("voltage") else "")
            for p in ic_pins
        )
        state.lines.append(f"* IC {inst} {ic_name} ({len(ic_pins)} pins): {pin_summary}")
        traced_ic_nodes = [str(p.get("net") or "NC") for p in ic_pins]
        if any(n != "NC" for n in traced_ic_nodes):
            state.lines.append(f"X{inst} {' '.join(traced_ic_nodes)} {ic_name}")
        else:
            state.lines.append(f"X{inst} {' '.join(nodes)} {ic_name}")
    else:
        state.lines.append(f"X{inst} {' '.join(nodes)} {ic_name}")
    state.used_models.add(ic_name)


_SPICE_DEVICE_EMITTERS: Dict[str, _SpiceEmitter] = {
    "res": _emit_spice_two_pin_value,
    "varres": _emit_spice_varres,
    "cap": _emit_spice_two_pin_value,
    "polcap": _emit_spice_two_pin_value,
    "varcap": _emit_spice_varcap,
    "ind": _emit_spice_inductor,
    "ind_tapped": _emit_spice_inductor,
    "transformer": _emit_spice_transformer,
    "crystal": _emit_spice_crystal,
    "antenna": _emit_spice_antenna,
    "ext_port": _emit_spice_ext_port,
    "diode": _emit_spice_diode,
    "zener": _emit_spice_diode,
    "npn": _emit_spice_transistor,
    "pnp": _emit_spice_transistor,
    "njf": _emit_spice_transistor,
    "pjf": _emit_spice_transistor,
    "nmos": _emit_spice_transistor,
    "pmos": _emit_spice_transistor,
    "opamp": _emit_spice_opamp,
    "opamp2": _emit_spice_opamp,
    "ic": _emit_spice_ic,
    "voltage": _emit_spice_two_pin_value,
    "current": _emit_spice_two_pin_value,
}


def _emit_spice_magnetic_groups(state: _NetlistEmitState) -> None:
    """Emit unified SPICE mutual coupling directives across coupled magnetic groups."""
    for gid, entries in state.magnetic_groups.items():
        all_inductors = [lname for _, names in entries for lname in names]
        if len(all_inductors) < 2:
            continue
        grp_comps = [c for c, _ in entries]
        core_t = get_magnetic_group_core_type(grp_comps)
        k_grp = get_magnetic_group_coupling_k(grp_comps)
        k_name = state.unique_k_name(gid)
        state.lines.append(
            f"* Coupled Magnetic Group {gid} ({core_t}-core, {len(grp_comps)} windings, k={k_grp:.4g})"
        )
        state.lines.append(f"{k_name} {' '.join(all_inductors)} {k_grp:.4g}")


def _emit_spice_footer(
    state: _NetlistEmitState,
    schematic: SchematicModel,
    analysis_directives: Optional[List[str]],
) -> None:
    """Emit custom SPICE notes, `.model` cards, `.lib opamp.sub`, and analysis footer."""
    for note in schematic.notes:
        if note.is_spice and note.text.strip():
            state.lines.append(note.text.strip())

    model_cards: List[str] = []
    for m in sorted(state.used_models):
        card = lookup_part_spice_model(m, generic_fallback=True)
        if card:
            model_cards.append(card)

    if model_cards or state.needs_opamp_sub:
        state.lines.append("")
        state.lines.append("* Vintage Semiconductor & IC Models")
        state.lines.extend(model_cards)
        if state.needs_opamp_sub:
            state.lines.append(".lib opamp.sub")

    state.lines.append("")
    if analysis_directives:
        state.lines.extend(analysis_directives)
    else:
        state.lines.append(".op")
    state.lines.append(".backanno")
    state.lines.append(".end")


def generate_spice_netlist(
    schematic: SchematicModel,
    topology: Optional[ExtractedTopology] = None,
    analysis_directives: Optional[List[str]] = None,
) -> str:
    """Generate a clean, standard SPICE (.cir) netlist compatible with LTspice & ngspice."""
    topo = topology or extract_topology(schematic)
    state = _NetlistEmitState(
        lines=[
            f"* {schematic.title}",
            "* Generated by RetroSchem — Vintage Circuit GIF to LTspice Converter",
            "",
        ],
        unconnected_keys={(c.id, pname) for c, pname, _ in topo.unconnected_pins},
    )

    for comp in schematic.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            continue
        inst = _spice_inst_name(comp, state.used_upper, sym)
        pin_map = topo.component_pin_nets.get(comp.id, {})
        ordered_pins = sorted(sym.pins, key=lambda p: p.order)
        nodes = [pin_map.get(p.name, "NC") for p in ordered_pins]
        val = (comp.value or sym.default_value).strip()
        model_name = (comp.model or val or sym.default_model or "").strip()

        emitter = _SPICE_DEVICE_EMITTERS.get(comp.type)
        if emitter is not None:
            emitter(state, comp, sym, inst, pin_map, nodes, val, model_name)

    _emit_spice_magnetic_groups(state)
    _emit_spice_footer(state, schematic, analysis_directives)
    return "\n".join(state.lines) + "\n"
