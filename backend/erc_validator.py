"""
Electrical Rule Check (ERC) Validation Engine & Auto-Fixer for Vintage Analog Schematics.

Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).

Checks:
1. Missing ground reference node ('0' / GND)
2. Unconnected component pins (floating leads from broken GIF traces)
3. Single-pin dangling nets
4. Duplicate reference designators (e.g., two R1s)
5. Shorted 2-terminal components (both pins on identical net)
6. Voltage source loops / shorted voltage sources
7. Missing DC path to ground (capacitively isolated floating islands)
8. Unparseable or vintage European values (e.g. '4K7' -> auto-normalizable to '4.7k')
9. Semiconductor pin sanity (e.g., shorted transistor junctions, unknown model warning)
10. Post-DC checks (reverse-biased electrolytic capacitors, excessive resistor power dissipation)
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

from .models import (
    ComponentModel,
    ERCIssue,
    ERCReport,
    NetLabelModel,
    SchematicModel,
)
from .netlist import ExtractedTopology, extract_topology
from .vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    get_world_pins,
    normalize_vintage_value,
    parse_spice_value,
)


def _comp_display_name(comp: ComponentModel) -> str:
    """Return a human-readable identifier for a component in ERC messages.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel) whose refdes, type, and id are inspected.
    Outputs: Stripped refdes string when present, otherwise "<type> (<id>)".
    """
    ref = (comp.refdes or "").strip()
    return ref if ref else f"{comp.type} ({comp.id})"


class _ERCIssueCollector:
    """Sequential ERC issue collector assigning deterministic `erc_1..erc_N` IDs.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    """

    def __init__(self) -> None:
        """Initialize an empty ERC issue list and 1-based issue counter.

        Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
        Inputs: None.
        Outputs: Initializes `self.issues` and `self._counter` in place.
        """
        self.issues: List[ERCIssue] = []
        self._counter = 1

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        suggestion: str,
        x: Optional[int] = None,
        y: Optional[int] = None,
        component_id: Optional[str] = None,
        net_name: Optional[str] = None,
        auto_fixable: bool = False,
    ) -> None:
        """Create and append a numbered ERCIssue to the collector.

        Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
        Inputs: severity, code, message, suggestion, optional (x, y) coordinates, component_id, net_name, and auto_fixable flag.
        Outputs: Appends an ERCIssue with ID `erc_<N>` to `self.issues` and increments `self._counter`.
        """
        self.issues.append(
            ERCIssue(
                id=f"erc_{self._counter}",
                severity=severity,  # type: ignore[arg-type]
                code=code,
                message=message,
                suggestion=suggestion,
                x=x,
                y=y,
                component_id=component_id,
                net_name=net_name,
                auto_fixable=auto_fixable,
            )
        )
        self._counter += 1


def _check_empty_and_ground(
    schematic: SchematicModel,
    topo: ExtractedTopology,
    collector: _ERCIssueCollector,
) -> bool:
    """Check whether the schematic has components and a SPICE ground node ('0').

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), topo (ExtractedTopology), collector (_ERCIssueCollector).
    Outputs: True if net '0' exists in `topo.net_to_points`; appends EMPTY_SCHEMATIC or NO_GROUND errors to collector.
    """
    if not schematic.components:
        collector.add(
            "error",
            "EMPTY_SCHEMATIC",
            "Schematic contains no electronic components.",
            "Upload a vintage GIF circuit diagram or place components from the palette.",
        )

    has_ground = "0" in topo.net_to_points
    if schematic.components and not has_ground:
        collector.add(
            "error",
            "NO_GROUND",
            "No Ground (0 / GND) reference node found in the schematic.",
            "Place a GND flag on the reference rail (SPICE requires node 0).",
            auto_fixable=True,
        )
    return has_ground


def _check_refdes(
    schematic: SchematicModel,
    collector: _ERCIssueCollector,
) -> None:
    """Flag unlabeled components as info and case-insensitive duplicate RefDes as errors.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), collector (_ERCIssueCollector).
    Outputs: None; appends UNLABELED_REFDES and auto-fixable DUPLICATE_REFDES issues to collector.
    """
    refdes_map: Dict[str, List[ComponentModel]] = defaultdict(list)
    for comp in schematic.components:
        ref_clean = (comp.refdes or "").strip()
        if not ref_clean:
            collector.add(
                "info",
                "UNLABELED_REFDES",
                f"{_comp_display_name(comp)} has no printed reference designator on the diagram.",
                "Optional: assign a reference designator in the Inspector (SPICE export generates a unique internal ID automatically).",
                x=comp.x,
                y=comp.y,
                component_id=comp.id,
                auto_fixable=False,
            )
            continue
        refdes_map[ref_clean.upper()].append(comp)
    for comps in refdes_map.values():
        if len(comps) > 1:
            for dup in comps[1:]:
                collector.add(
                    "error",
                    "DUPLICATE_REFDES",
                    f"Duplicate reference designator '{dup.refdes}'.",
                    "Rename component to a unique designator (or click Auto-Fix).",
                    x=dup.x,
                    y=dup.y,
                    component_id=dup.id,
                    auto_fixable=True,
                )


def _check_unconnected_pins(
    topo: ExtractedTopology,
    unconnected_keys: Set[Tuple[str, str]],
    collector: _ERCIssueCollector,
) -> None:
    """Report floating component pins while softening 2-terminal varres wiper pins to info.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: topo (ExtractedTopology), unconnected_keys (set of (comp_id, pin_name) tuples), collector (_ERCIssueCollector).
    Outputs: None; appends UNCONNECTED_WIPER info or UNCONNECTED_PIN error issues to collector.
    """
    for comp, pin_name, pt in topo.unconnected_pins:
        if (
            comp.type == "varres"
            and pin_name == "W"
            and (comp.id, "1") not in unconnected_keys
            and (comp.id, "2") not in unconnected_keys
        ):
            collector.add(
                "info",
                "UNCONNECTED_WIPER",
                f"Wiper pin '{_comp_display_name(comp)}.W' is not connected (modeled as 2-terminal variable resistor).",
                "Connect pin W to use this variable resistor as a 3-terminal potentiometer.",
                x=pt[0],
                y=pt[1],
                component_id=comp.id,
            )
            continue
        collector.add(
            "error",
            "UNCONNECTED_PIN",
            f"Pin '{_comp_display_name(comp)}.{pin_name}' is not connected to any wire or net.",
            "Draw a wire to connect this pin, or align the component onto the wire endpoint.",
            x=pt[0],
            y=pt[1],
            component_id=comp.id,
        )


def _check_floating_nets(
    schematic: SchematicModel,
    topo: ExtractedTopology,
    collector: _ERCIssueCollector,
) -> None:
    """Warn on non-ground dangling nets attached to only one pin, excluding external ports.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), topo (ExtractedTopology), collector (_ERCIssueCollector).
    Outputs: None; appends FLOATING_NET warning issues to collector.
    """
    ext_port_ids = {c.id for c in schematic.components if c.type == "ext_port"}
    for net_name, pins in topo.net_to_pins.items():
        if len(pins) == 1 and net_name != "0":
            if any(
                topo.component_pin_nets.get(cid, {}).get("1") == net_name
                for cid in ext_port_ids
            ):
                continue
            pts = topo.net_to_points.get(net_name, [(0, 0)])
            collector.add(
                "warning",
                "FLOATING_NET",
                f"Net '{net_name}' connects to only one pin ({pins[0]}).",
                "Check if a wire from the scanned GIF was broken or an output load is missing.",
                x=pts[0][0],
                y=pts[0][1],
                net_name=net_name,
            )


def _resolve_component_pin_nets(
    comp: ComponentModel,
    sym: object,
    pmap: Dict[str, str],
) -> List[str]:
    """Return ordered connected pin net names for a component from custom or stock pin definitions.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel), sym (SymbolDef), pmap (mapping of pin name to net name).
    Outputs: List of net names in SPICE pin order (excluding empty/NC custom pins).
    """
    if comp.custom_pins:
        ordered_cp = sorted(
            comp.custom_pins,
            key=lambda p: (int(p.get("order", 9999)), str(p.get("name", ""))),
        )
        return [
            pmap.get(str(p.get("name", "")), "")
            for p in ordered_cp
            if pmap.get(str(p.get("name", "")), "") not in ("", "NC")
        ]
    return [pmap.get(p.name, "") for p in sorted(sym.pins, key=lambda p: p.order)]  # type: ignore[attr-defined]


def _check_passive_value(
    comp: ComponentModel,
    cname: str,
    collector: _ERCIssueCollector,
) -> None:
    """Validate passive component values for positive SPICE syntax and vintage notation.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel), cname (display name), collector (_ERCIssueCollector).
    Outputs: None; appends INVALID_VALUE error or auto-fixable VINTAGE_NOTATION info to collector.
    """
    if comp.type not in ("res", "varres", "cap", "polcap", "varcap", "ind"):
        return
    raw_val_s = (comp.value or "").strip()
    if not raw_val_s:
        return
    val_num = parse_spice_value(raw_val_s)
    if val_num is None or val_num <= 0:
        collector.add(
            "error",
            "INVALID_VALUE",
            f"{cname} has invalid or non-positive value '{comp.value}'.",
            "Set a valid SPICE value (e.g. 10k, 4.7k, 100n, 10u, 10m).",
            x=comp.x,
            y=comp.y,
            component_id=comp.id,
        )
        return
    norm = normalize_vintage_value(comp.value, comp.type)
    if norm != raw_val_s and any(
        ch in comp.value for ch in ("Ω", "ohm", "OHM", "Ohm", "K", "R")
    ):
        collector.add(
            "info",
            "VINTAGE_NOTATION",
            f"{cname} uses vintage notation '{comp.value}' (parsed as {norm}).",
            f"Can auto-normalize to LTspice standard '{norm}'.",
            x=comp.x,
            y=comp.y,
            component_id=comp.id,
            auto_fixable=True,
        )


def _check_shorted_component(
    comp: ComponentModel,
    cname: str,
    pin_nets: List[str],
    collector: _ERCIssueCollector,
) -> None:
    """Detect shorted 2-terminal components and variable resistors with shorted end terminals.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel), cname (display name), pin_nets (ordered pin net names), collector (_ERCIssueCollector).
    Outputs: None; appends SHORTED_COMPONENT error (for voltage sources) or warning to collector.
    """
    if len(pin_nets) == 2 and pin_nets[0] and pin_nets[0] == pin_nets[1]:
        sev = "error" if comp.type == "voltage" else "warning"
        collector.add(
            sev,
            "SHORTED_COMPONENT",
            f"{cname} has both pins shorted to the same net '{pin_nets[0]}'.",
            "Remove the shorting wire across this component.",
            x=comp.x,
            y=comp.y,
            component_id=comp.id,
            net_name=pin_nets[0],
        )
    elif comp.type == "varres" and len(pin_nets) >= 2 and pin_nets[0] and pin_nets[0] == pin_nets[1]:
        collector.add(
            "warning",
            "SHORTED_COMPONENT",
            f"{cname} has end terminals 1 and 2 shorted to the same net '{pin_nets[0]}'.",
            "Remove the shorting wire across this variable resistor.",
            x=comp.x,
            y=comp.y,
            component_id=comp.id,
            net_name=pin_nets[0],
        )


def _check_semiconductor_sanity(
    comp: ComponentModel,
    cname: str,
    pin_nets: List[str],
    collector: _ERCIssueCollector,
) -> None:
    """Check transistors for all-pins-shorted faults and semiconductors for unknown library models.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel), cname (display name), pin_nets (ordered pin net names), collector (_ERCIssueCollector).
    Outputs: None; appends SHORTED_TRANSISTOR error or UNKNOWN_MODEL warning issues to collector.
    """
    if comp.type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"):
        if len(set(pin_nets)) == 1:
            n_lbl = "four" if comp.type == "nmos_dg" else "three"
            collector.add(
                "error",
                "SHORTED_TRANSISTOR",
                f"All {n_lbl} terminals of {cname} are shorted to '{pin_nets[0]}'.",
                "Verify the transistor wiring against the original GIF diagram.",
                x=comp.x,
                y=comp.y,
                component_id=comp.id,
            )
        mname = (comp.model or comp.value or "").strip()
        if mname and mname not in VINTAGE_MODELS:
            collector.add(
                "warning",
                "UNKNOWN_MODEL",
                f"{cname} uses model '{mname}' which is not in the built-in vintage library.",
                "Select a close vintage substitute (e.g. 2N2222, 2N3904, 2N5457) for accurate simulation.",
                x=comp.x,
                y=comp.y,
                component_id=comp.id,
            )

    if comp.type in ("diode", "zener"):
        mname = (comp.model or comp.value or "").strip()
        if mname and mname not in VINTAGE_MODELS:
            collector.add(
                "warning",
                "UNKNOWN_MODEL",
                f"{cname} uses diode model '{mname}' not in the built-in library (will use generic silicon diode).",
                "Choose 1N4148, 1N4007, 1N34A, or 1N4733A.",
                x=comp.x,
                y=comp.y,
                component_id=comp.id,
            )


def _record_dc_conduction_edges(
    comp: ComponentModel,
    pmap: Dict[str, str],
    pin_nets: List[str],
    unconnected_keys: Set[Tuple[str, str]],
    dc_adj: Dict[str, Set[str]],
) -> None:
    """Add undirected DC-conducting net adjacency edges for a component into `dc_adj`.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: comp (ComponentModel), pmap (pin-to-net map), pin_nets (ordered nets), unconnected_keys (set), dc_adj (adjacency dict).
    Outputs: None; mutates `dc_adj` in place (skipping capacitors/crystals and separating transformer windings).
    """
    if comp.type in ("cap", "polcap", "varcap", "crystal"):
        return
    if comp.type == "varres":
        vr_nets = [pmap.get("1", ""), pmap.get("2", "")]
        if (comp.id, "W") not in unconnected_keys and pmap.get("W"):
            vr_nets.append(pmap["W"])
        valid_nets = [n for n in vr_nets if n and n != "NC"]
        for i in range(len(valid_nets)):
            for j in range(i + 1, len(valid_nets)):
                dc_adj[valid_nets[i]].add(valid_nets[j])
                dc_adj[valid_nets[j]].add(valid_nets[i])
    elif comp.type == "transformer" and len(pin_nets) == 4:
        dc_adj[pin_nets[0]].add(pin_nets[1])
        dc_adj[pin_nets[1]].add(pin_nets[0])
        dc_adj[pin_nets[2]].add(pin_nets[3])
        dc_adj[pin_nets[3]].add(pin_nets[2])
    elif comp.type in ("opamp", "opamp2"):
        if comp.custom_pins:
            for n in pin_nets:
                if n and n != "NC":
                    dc_adj[n].add("0")
                    dc_adj["0"].add(n)
        else:
            out_net = pmap.get("OUT")
            if out_net:
                dc_adj[out_net].add("0")
                dc_adj["0"].add(out_net)
            for p in ("IN+", "IN-"):
                n = pmap.get(p)
                if n:
                    dc_adj[n].add("0")
                    dc_adj["0"].add(n)
    elif comp.type in ("ic", "antenna", "ext_port"):
        for n in pin_nets:
            if n and n != "NC":
                dc_adj[n].add("0")
                dc_adj["0"].add(n)
    else:
        valid_nets = [n for n in pin_nets if n]
        for i in range(len(valid_nets)):
            for j in range(i + 1, len(valid_nets)):
                dc_adj[valid_nets[i]].add(valid_nets[j])
                dc_adj[valid_nets[j]].add(valid_nets[i])


def _check_components_and_build_graphs(
    schematic: SchematicModel,
    topo: ExtractedTopology,
    unconnected_keys: Set[Tuple[str, str]],
    collector: _ERCIssueCollector,
) -> Tuple[List[Tuple[ComponentModel, str, str]], Dict[str, Set[str]]]:
    """Run per-component ERC checks while assembling voltage-source and DC-conduction graphs.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), topo (ExtractedTopology), unconnected_keys (set), collector (_ERCIssueCollector).
    Outputs: Tuple of (voltage_edges list of (comp, n1, n2), dc_adj undirected net adjacency dict).
    """
    voltage_edges: List[Tuple[ComponentModel, str, str]] = []
    dc_adj: Dict[str, Set[str]] = defaultdict(set)

    for comp in schematic.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            continue
        pmap = topo.component_pin_nets.get(comp.id, {})
        pin_nets = _resolve_component_pin_nets(comp, sym, pmap)
        cname = _comp_display_name(comp)

        _check_passive_value(comp, cname, collector)
        _check_shorted_component(comp, cname, pin_nets, collector)
        if comp.type == "voltage" and len(pin_nets) == 2:
            voltage_edges.append((comp, pin_nets[0], pin_nets[1]))
        _check_semiconductor_sanity(comp, cname, pin_nets, collector)
        _record_dc_conduction_edges(comp, pmap, pin_nets, unconnected_keys, dc_adj)

    return voltage_edges, dc_adj


def _check_voltage_source_loops(
    voltage_edges: List[Tuple[ComponentModel, str, str]],
    collector: _ERCIssueCollector,
) -> None:
    """Detect cycles or parallel loops among ideal voltage sources via BFS.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: voltage_edges (list of (ComponentModel, net1, net2) tuples), collector (_ERCIssueCollector).
    Outputs: None; appends VOLTAGE_SOURCE_LOOP errors to collector when a cycle is found.
    """
    if len(voltage_edges) < 2:
        return
    v_adj: Dict[str, List[Tuple[str, ComponentModel]]] = defaultdict(list)
    for comp, n1, n2 in voltage_edges:
        if n1 != n2:
            v_adj[n1].append((n2, comp))
            v_adj[n2].append((n1, comp))
    visited_v: Set[str] = set()
    for start in list(v_adj.keys()):
        if start in visited_v:
            continue
        parent_map: Dict[str, Optional[str]] = {start: None}
        q = deque([start])
        visited_v.add(start)
        loop_found = False
        while q and not loop_found:
            u = q.popleft()
            for v, vcomp in v_adj[u]:
                if v not in visited_v:
                    visited_v.add(v)
                    parent_map[v] = u
                    q.append(v)
                elif parent_map.get(u) != v:
                    collector.add(
                        "error",
                        "VOLTAGE_SOURCE_LOOP",
                        f"Voltage source loop detected involving {_comp_display_name(vcomp)} between '{u}' and '{v}'.",
                        "Insert a small series resistance or remove the conflicting parallel voltage source.",
                        x=vcomp.x,
                        y=vcomp.y,
                        component_id=vcomp.id,
                    )
                    loop_found = True
                    break


def _check_dc_paths_to_ground(
    schematic: SchematicModel,
    topo: ExtractedTopology,
    has_ground: bool,
    dc_adj: Dict[str, Set[str]],
    collector: _ERCIssueCollector,
) -> None:
    """Detect multi-pin nets lacking a DC conduction path to ground ('0') via BFS.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), topo (ExtractedTopology), has_ground (bool), dc_adj (DC net graph), collector (_ERCIssueCollector).
    Outputs: None; appends NO_DC_PATH warnings for each unreachable multi-pin net.
    """
    if not (has_ground and schematic.components):
        return
    reachable_dc: Set[str] = {"0"}
    q = deque(["0"])
    while q:
        curr = q.popleft()
        for nxt in dc_adj.get(curr, ()):
            if nxt not in reachable_dc:
                reachable_dc.add(nxt)
                q.append(nxt)
    for net_name, pins in topo.net_to_pins.items():
        if net_name not in reachable_dc and len(pins) >= 2:
            pts = topo.net_to_points.get(net_name, [(0, 0)])
            collector.add(
                "warning",
                "NO_DC_PATH",
                f"Net '{net_name}' has no DC path to Ground (isolated by capacitors or transformer winding).",
                "Add a high-value bleed/bias resistor (e.g. 100k–1Meg) to GND; simulator will add Gmin leakage automatically.",
                x=pts[0][0],
                y=pts[0][1],
                net_name=net_name,
            )


def _check_low_cv_confidence(
    schematic: SchematicModel,
    collector: _ERCIssueCollector,
) -> None:
    """Emit informational review hints for components extracted with CV confidence below 0.72.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), collector (_ERCIssueCollector).
    Outputs: None; appends LOW_CV_CONFIDENCE info issues to collector.
    """
    for comp in schematic.components:
        if comp.confidence < 0.72:
            collector.add(
                "info",
                "LOW_CV_CONFIDENCE",
                f"{_comp_display_name(comp)} ({comp.type}) was extracted with {int(comp.confidence * 100)}% CV confidence.",
                "Toggle the Ghost GIF Underlay to verify its symbol type, orientation, and value.",
                x=comp.x,
                y=comp.y,
                component_id=comp.id,
            )


def _check_dc_operating_point(
    schematic: SchematicModel,
    topo: ExtractedTopology,
    unconnected_keys: Set[Tuple[str, str]],
    dc_voltages: Optional[Dict[str, float]],
    collector: _ERCIssueCollector,
) -> None:
    """Validate DC operating point for reverse-biased electrolytics and >0.25W resistor dissipation.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), topo (ExtractedTopology), unconnected_keys (set), dc_voltages (optional net-to-volts dict), collector (_ERCIssueCollector).
    Outputs: None; appends REVERSE_POLCAP and HIGH_RESISTOR_POWER warnings when limits are violated.
    """
    if not dc_voltages:
        return
    for comp in schematic.components:
        pmap = topo.component_pin_nets.get(comp.id, {})
        cname = _comp_display_name(comp)
        if comp.type == "polcap":
            vp = dc_voltages.get(pmap.get("+", "0"), 0.0)
            vn = dc_voltages.get(pmap.get("-", "0"), 0.0)
            if vp - vn < -0.5:
                collector.add(
                    "warning",
                    "REVERSE_POLCAP",
                    f"Electrolytic capacitor {cname} is reverse-biased by {vp - vn:.2f} V!",
                    "Rotate or flip this polarized capacitor by 180° to prevent damage in real hardware.",
                    x=comp.x,
                    y=comp.y,
                    component_id=comp.id,
                )
        elif comp.type in ("res", "varres"):
            rval = parse_spice_value(comp.value)
            if rval and rval > 0:
                v1 = dc_voltages.get(pmap.get("1", "0"), 0.0)
                v2 = dc_voltages.get(pmap.get("2", "0"), 0.0)
                if (
                    comp.type == "varres"
                    and (comp.id, "W") not in unconnected_keys
                    and pmap.get("W") not in (None, "", "NC", pmap.get("1"), pmap.get("2"))
                ):
                    try:
                        w_pos = max(1e-3, min(1.0 - 1e-3, float((comp.params or {}).get("wiper", 0.5))))
                    except (TypeError, ValueError):
                        w_pos = 0.5
                    vw = dc_voltages.get(pmap.get("W", "0"), 0.0)
                    pwr = ((v1 - vw) ** 2) / max(1e-3, rval * (1.0 - w_pos)) + ((vw - v2) ** 2) / max(1e-3, rval * w_pos)
                else:
                    pwr = (v1 - v2) ** 2 / rval
                if pwr > 0.25:
                    collector.add(
                        "warning",
                        "HIGH_RESISTOR_POWER",
                        f"Resistor {cname} dissipates {pwr:.2f} W in DC bias (exceeds vintage 1/4W carbon-comp rating).",
                        "Use a 1/2W or 1W wirewound/carbon resistor or verify bias resistor values.",
                        x=comp.x,
                        y=comp.y,
                        component_id=comp.id,
                    )


def run_erc(
    schematic: SchematicModel,
    topology: Optional[ExtractedTopology] = None,
    dc_voltages: Optional[Dict[str, float]] = None,
) -> ERCReport:
    """Run all Electrical Rule Checks on a schematic and return a structured ERC report.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel), optional precomputed topology (ExtractedTopology), optional dc_voltages (net-to-volts dict).
    Outputs: ERCReport summarizing validity (`error_count == 0`), severity counts, issues, nets, and component/node counts.
    """
    topo = topology or extract_topology(schematic)
    collector = _ERCIssueCollector()
    unconnected_keys: Set[Tuple[str, str]] = {(c.id, pn) for c, pn, _ in topo.unconnected_pins}

    has_ground = _check_empty_and_ground(schematic, topo, collector)
    _check_refdes(schematic, collector)
    _check_unconnected_pins(topo, unconnected_keys, collector)
    _check_floating_nets(schematic, topo, collector)
    voltage_edges, dc_adj = _check_components_and_build_graphs(
        schematic, topo, unconnected_keys, collector
    )
    _check_voltage_source_loops(voltage_edges, collector)
    _check_dc_paths_to_ground(schematic, topo, has_ground, dc_adj, collector)
    _check_low_cv_confidence(schematic, collector)
    _check_dc_operating_point(schematic, topo, unconnected_keys, dc_voltages, collector)

    issues = collector.issues
    err_cnt = sum(1 for i in issues if i.severity == "error")
    warn_cnt = sum(1 for i in issues if i.severity == "warning")
    info_cnt = sum(1 for i in issues if i.severity == "info")

    return ERCReport(
        valid=(err_cnt == 0),
        error_count=err_cnt,
        warning_count=warn_cnt,
        info_count=info_cnt,
        issues=issues,
        nets=topo.nets,
        node_count=len(topo.nets),
        component_count=len(schematic.components),
    )


def auto_fix_schematic(schematic: SchematicModel) -> Tuple[SchematicModel, List[str]]:
    """Apply safe deterministic repairs for duplicate RefDes, vintage passive notation, and missing GND.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Electrical Rule Check & Auto-Fix).
    Inputs: schematic (SchematicModel) to copy and repair without mutating the input instance.
    Outputs: Tuple of (fixed SchematicModel deep copy, list of human-readable change descriptions).
    """
    fixed = schematic.model_copy(deep=True)
    changes: List[str] = []

    # 1. Fix duplicate non-empty RefDes (never invent auto-numbers for unlabeled components!)
    seen_refs: Set[str] = set()
    prefix_counters: Dict[str, int] = defaultdict(int)
    for comp in fixed.components:
        sym = SYMBOL_LIBRARY.get(comp.type)
        prefix = sym.prefix if sym else "X"
        ref_up = (comp.refdes or "").strip().upper()
        if not ref_up:
            continue
        if ref_up in seen_refs:
            prefix_counters[prefix] += 1
            while f"{prefix}{prefix_counters[prefix]}".upper() in seen_refs:
                prefix_counters[prefix] += 1
            new_ref = f"{prefix}{prefix_counters[prefix]}"
            changes.append(f"Renamed duplicate '{comp.refdes}' -> '{new_ref}'")
            comp.refdes = new_ref
            seen_refs.add(new_ref.upper())
        else:
            seen_refs.add(ref_up)

    # 2. Normalize vintage European notation (4K7 -> 4.7k, 100uF -> 100u)
    for comp in fixed.components:
        if comp.type in ("res", "varres", "cap", "polcap", "varcap", "ind"):
            norm = normalize_vintage_value(comp.value, comp.type)
            if norm and norm != comp.value.strip():
                changes.append(f"Normalized {_comp_display_name(comp)} value '{comp.value}' -> '{norm}'")
                comp.value = norm

    # 3. Add ground flag on lowest-Y power return pin if missing GND
    topo = extract_topology(fixed)
    if fixed.components and "0" not in topo.net_to_points:
        # Prefer negative terminal of a voltage source, otherwise bottom-most component pin
        target_pt: Optional[Tuple[int, int]] = None
        for comp in fixed.components:
            if comp.type == "voltage":
                pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                neg = next((p for p in pins if p["name"] == "-"), None)
                if neg:
                    target_pt = (neg["x"], neg["y"])
                    break
        if target_pt is None:
            all_pts = []
            for comp in fixed.components:
                for p in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
                    if p.get("connected") is False:
                        continue
                    all_pts.append((p["x"], p["y"]))
            if all_pts:
                target_pt = max(all_pts, key=lambda p: p[1])
        if target_pt:
            fixed.labels.append(
                NetLabelModel(
                    id=f"lbl_gnd_{len(fixed.labels) + 1}",
                    name="0",
                    x=target_pt[0],
                    y=target_pt[1],
                )
            )
            changes.append(f"Added Ground (0) flag at ({target_pt[0]}, {target_pt[1]})")

    return fixed, changes
