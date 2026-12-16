"""
Unit and end-to-end integration tests for junction overshoot stub trimming and
smooth T-junction / L-corner / 4-way junction rendering across both small/medium
(`trace_and_project_schematic_topology`) and large-sheet (`project_trace_to_schematic_grid`)
projection paths.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

from backend.cv_pipeline import extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc, import_ltspice_asc
from backend.models import ComponentModel, JunctionModel, NetLabelModel, SchematicModel, WireModel
from backend.netlist import extract_topology
from backend.sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from backend.vector_decomp.graph_tracer import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    _emit_clean_same_net_junctions,
    _trim_junction_overshoot_stubs,
    project_trace_to_schematic_grid,
)
from backend.vector_decomp.schema import DetectedElement
from backend.vintage_library import get_world_pins, snap_to_grid

REAL_DIR = Path(__file__).resolve().parent.parent / "schematics"
CANVAS_JS = Path(__file__).resolve().parents[1] / "frontend" / "js" / "canvas.js"


def _analyze_wire_graph(sch: SchematicModel) -> Dict[str, object]:
    """
    Build the exact per-net planarized wire graph for `sch` and measure:
    - collinear_overshoots_64: dead-end leaf arms <= 64u continuing straight past a deg>=3 branch
    - any_junc_stubs_32: any dead-end leaf arm <= 32u sticking off a deg>=3 branch
    - any_junc_stubs_64: any dead-end leaf arm <= 64u sticking off a deg>=3 branch
    - dead_tips_32: any unanchored dead-end tip <= 32u anywhere in the schematic
    - bogus_l_corner_junctions: JunctionModels placed at vertices with planar degree <= 2
    """
    topo = extract_topology(sch)
    pins: Set[Tuple[int, int]] = set()
    body_intrusions_by_pin: Dict[Tuple[int, int], List[Tuple[str, int, int]]] = defaultdict(list)
    for comp in sch.components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        for wp in wpins:
            pins.add((int(wp["x"]), int(wp["y"])))
        if len(wpins) == 2:
            p1 = (int(wpins[0]["x"]), int(wpins[0]["y"]))
            p2 = (int(wpins[1]["x"]), int(wpins[1]["y"]))
            if p1[1] == p2[1] and p1[0] != p2[0]:
                lo, hi = min(p1[0], p2[0]), max(p1[0], p2[0])
                body_intrusions_by_pin[p1].append(("H", lo, hi))
                body_intrusions_by_pin[p2].append(("H", lo, hi))
            elif p1[0] == p2[0] and p1[1] != p2[1]:
                lo, hi = min(p1[1], p2[1]), max(p1[1], p2[1])
                body_intrusions_by_pin[p1].append(("V", lo, hi))
                body_intrusions_by_pin[p2].append(("V", lo, hi))
    labels: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in sch.labels}
    protected = pins | labels
    juncs: Set[Tuple[int, int]] = {(int(j.x), int(j.y)) for j in sch.junctions}

    by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for w in sch.wires:
        net = topo.point_to_net.get((int(w.x1), int(w.y1)), "__none__")
        by_net[net].append((int(w.x1), int(w.y1), int(w.x2), int(w.y2)))

    prot_by_y: Dict[int, List[int]] = defaultdict(list)
    prot_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in protected:
        prot_by_y[py].append(px)
        prot_by_x[px].append(py)

    collinear_overshoots_64: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    any_junc_stubs_32: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    any_junc_stubs_64: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    dead_hook_chains_64: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    body_intrusions: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    dead_tips_32: List[Tuple[Tuple[int, int], Tuple[int, int], int]] = []
    bogus_l_corner_junctions: List[Tuple[int, int]] = []

    for segs in by_net.values():
        h_segs = [(min(x1, x2), max(x1, x2), y1) for x1, y1, x2, y2 in segs if y1 == y2 and x1 != x2]
        v_segs = [(x1, min(y1, y2), max(y1, y2)) for x1, y1, x2, y2 in segs if x1 == x2 and y1 != y2]

        v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for vi, (vx, vy0, vy1) in enumerate(v_segs):
            v_by_x[vx].append((vy0, vy1, vi))
        sorted_vx = sorted(v_by_x.keys())

        h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in h_segs]
        v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in v_segs]

        for hi, (hx0, hx1, hy) in enumerate(h_segs):
            for vx in sorted_vx[bisect_left(sorted_vx, hx0) : bisect_right(sorted_vx, hx1)]:
                for vy0, vy1, vi in v_by_x[vx]:
                    if vy0 <= hy <= vy1:
                        h_splits[hi].add(vx)
                        v_splits[vi].add(hy)
            for px in prot_by_y.get(hy, ()):
                if hx0 <= px <= hx1:
                    h_splits[hi].add(px)
            for hj, (ox0, ox1, oy) in enumerate(h_segs):
                if hj != hi and oy == hy:
                    if hx0 <= ox0 <= hx1:
                        h_splits[hi].add(ox0)
                    if hx0 <= ox1 <= hx1:
                        h_splits[hi].add(ox1)

        for vi, (vx, vy0, vy1) in enumerate(v_segs):
            for py in prot_by_x.get(vx, ()):
                if vy0 <= py <= vy1:
                    v_splits[vi].add(py)
            for vj, (ox, oy0, oy1) in enumerate(v_segs):
                if vj != vi and ox == vx:
                    if vy0 <= oy0 <= vy1:
                        v_splits[vi].add(oy0)
                    if vy0 <= oy1 <= vy1:
                        v_splits[vi].add(oy1)

        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for hi, (_, _, hy) in enumerate(h_segs):
            xs = sorted(h_splits[hi])
            for a, b in zip(xs, xs[1:]):
                if a != b:
                    adj[(a, hy)].add((b, hy))
                    adj[(b, hy)].add((a, hy))
        for vi, (vx, _, _) in enumerate(v_segs):
            ys = sorted(v_splits[vi])
            for a, b in zip(ys, ys[1:]):
                if a != b:
                    adj[(vx, a)].add((vx, b))
                    adj[(vx, b)].add((vx, a))

        for pt, nbrs in adj.items():
            if len(nbrs) == 1 and pt not in protected:
                nbr = next(iter(nbrs))
                dist = abs(pt[0] - nbr[0]) + abs(pt[1] - nbr[1])
                if dist <= 32:
                    dead_tips_32.append((pt, nbr, dist))
                if len(adj[nbr]) >= 2:
                    for axis, lo, hi in body_intrusions_by_pin.get(nbr, ()):
                        if (axis == "H" and pt[1] == nbr[1] and lo < pt[0] < hi) or (
                            axis == "V" and pt[0] == nbr[0] and lo < pt[1] < hi
                        ):
                            body_intrusions.append((pt, nbr, dist))
                            break
                if len(adj[nbr]) >= 3:
                    dx, dy = pt[0] - nbr[0], pt[1] - nbr[1]
                    has_opposite = any(
                        (o[0] - nbr[0]) * dx + (o[1] - nbr[1]) * dy < 0
                        for o in adj[nbr]
                        if o != pt
                    )
                    if dist <= 32:
                        any_junc_stubs_32.append((pt, nbr, dist))
                    if dist <= 64:
                        any_junc_stubs_64.append((pt, nbr, dist))
                        if has_opposite:
                            collinear_overshoots_64.append((pt, nbr, dist))
                elif len(adj[nbr]) == 2 and nbr not in protected and dist < 64:
                    prev_p, cur_p, total_d = pt, nbr, dist
                    while cur_p not in protected and len(adj[cur_p]) == 2 and total_d <= 64:
                        na, nb = tuple(adj[cur_p])
                        nxt_p = nb if na == prev_p else na
                        total_d += abs(nxt_p[0] - cur_p[0]) + abs(nxt_p[1] - cur_p[1])
                        prev_p, cur_p = cur_p, nxt_p
                    if total_d <= 64 and len(adj[cur_p]) >= 3:
                        bdx, bdy = prev_p[0] - cur_p[0], prev_p[1] - cur_p[1]
                        if any((o[0] - cur_p[0]) * bdx + (o[1] - cur_p[1]) * bdy < 0 for o in adj[cur_p] if o != prev_p):
                            dead_hook_chains_64.append((pt, cur_p, total_d))

        for jpt in juncs:
            if jpt in adj and len(adj[jpt]) <= 2:
                bogus_l_corner_junctions.append(jpt)

    return {
        "collinear_overshoots_64": collinear_overshoots_64,
        "any_junc_stubs_32": any_junc_stubs_32,
        "any_junc_stubs_64": any_junc_stubs_64,
        "dead_hook_chains_64": dead_hook_chains_64,
        "body_intrusions": body_intrusions,
        "dead_tips_32": dead_tips_32,
        "bogus_l_corner_junctions": bogus_l_corner_junctions,
    }


def _to_schematic(
    wires: List[Tuple[int, int, int, int, str]],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel] | None = None,
) -> SchematicModel:
    return SchematicModel(
        wires=[WireModel(id=f"w{i}", x1=x1, y1=y1, x2=x2, y2=y2) for i, (x1, y1, x2, y2, _) in enumerate(wires, 1)],
        junctions=junctions,
        labels=labels or [],
    )


@pytest.mark.parametrize("overshoot", [16, 32, 48])
def test_3_wire_t_junction_overshoot_trimmed_smoothly(overshoot: int):
    """A vertical wire overshooting past a horizontal rail at a 3-wire T-junction trims cleanly to exact T."""
    raw_wires = [
        (0, 128, 256, 128, "0"),
        (128, 32, 128, 128 + overshoot, "0"),
    ]
    pins = {(0, 128), (256, 128), (128, 32)}
    pin_map = {pt: "0" for pt in pins}

    trimmed = _trim_junction_overshoot_stubs(raw_wires, pins, pin_points=pins)
    juncs = _emit_clean_same_net_junctions(trimmed, pin_map)

    assert sorted(trimmed) == [
        (0, 128, 256, 128, "0"),
        (128, 32, 128, 128, "0"),
    ]
    assert [(j.x, j.y) for j in juncs] == [(128, 128)]

    topo = extract_topology(_to_schematic(trimmed, juncs))
    assert topo.point_to_net[(0, 128)] == topo.point_to_net[(256, 128)] == topo.point_to_net[(128, 32)]


def test_2_wire_l_corner_single_and_double_overshoot_trimmed_with_zero_dot():
    """Overshoots past a 2-wire L-corner trim to an exact 90-degree bend with ZERO junction dot."""
    # Single overshoot on horizontal arm
    single_raw = [
        (0, 128, 144, 128, "N1"),
        (128, 32, 128, 128, "N1"),
    ]
    pins = {(0, 128), (128, 32)}
    pin_map = {pt: "N1" for pt in pins}

    trimmed_single = _trim_junction_overshoot_stubs(single_raw, pins, pin_points=pins)
    juncs_single = _emit_clean_same_net_junctions(trimmed_single, pin_map)

    assert sorted(trimmed_single) == [
        (0, 128, 128, 128, "N1"),
        (128, 32, 128, 128, "N1"),
    ]
    assert juncs_single == []

    topo_s = extract_topology(_to_schematic(trimmed_single, juncs_single))
    assert topo_s.point_to_net[(0, 128)] == topo_s.point_to_net[(128, 32)]

    # Double overshoot on BOTH horizontal (+16) and vertical (+32) arms
    double_raw = [
        (0, 128, 144, 128, "N1"),
        (128, 32, 128, 160, "N1"),
    ]
    trimmed_double = _trim_junction_overshoot_stubs(double_raw, pins, pin_points=pins)
    juncs_double = _emit_clean_same_net_junctions(trimmed_double, pin_map)

    assert sorted(trimmed_double) == [
        (0, 128, 128, 128, "N1"),
        (128, 32, 128, 128, "N1"),
    ]
    assert juncs_double == []

    topo_d = extract_topology(_to_schematic(trimmed_double, juncs_double))
    assert topo_d.point_to_net[(0, 128)] == topo_d.point_to_net[(128, 32)]


def test_4_wire_connected_junction_preserves_all_four_arms():
    """A true 4-wire connected cross where all 4 arms lead to real pins keeps all 4 arms and 1 dot."""
    raw_wires = [
        (0, 128, 256, 128, "VCC"),
        (128, 0, 128, 256, "VCC"),
    ]
    pins = {(0, 128), (256, 128), (128, 0), (128, 256)}
    pin_map = {pt: "VCC" for pt in pins}

    trimmed = _trim_junction_overshoot_stubs(raw_wires, pins, pin_points=pins)
    juncs = _emit_clean_same_net_junctions(trimmed, pin_map)

    assert sorted(trimmed) == [
        (0, 128, 256, 128, "VCC"),
        (128, 0, 128, 256, "VCC"),
    ]
    assert [(j.x, j.y) for j in juncs] == [(128, 128)]

    topo = extract_topology(_to_schematic(trimmed, juncs))
    nets = {topo.point_to_net[pt] for pt in pins}
    assert len(nets) == 1


def test_protected_net_and_ground_labels_never_orphaned():
    """Short arms anchored by a ground or net label MUST NOT be trimmed away."""
    raw_wires = [
        (0, 128, 256, 128, "0"),
        (128, 32, 128, 144, "0"),  # (128, 144) carries a protected GND label!
        (192, 32, 192, 144, "0"),  # (192, 144) has NO label -> MUST trim!
    ]
    pins = {(0, 128), (256, 128), (128, 32), (192, 32)}
    gnd_label = NetLabelModel(id="lbl1", name="0", x=128, y=144)
    protected = pins | {(128, 144)}
    pin_map = {pt: "0" for pt in pins}

    trimmed = _trim_junction_overshoot_stubs(raw_wires, protected, pin_points=pins)
    juncs = _emit_clean_same_net_junctions(trimmed, pin_map)

    assert (128, 32, 128, 144, "0") in trimmed, "Protected ground label arm was wrongly trimmed!"
    assert (192, 32, 192, 128, "0") in trimmed, "Unprotected overshoot stub was not trimmed!"
    assert {(j.x, j.y) for j in juncs} == {(128, 128), (192, 128)}

    topo = extract_topology(_to_schematic(trimmed, juncs, labels=[gnd_label]))
    assert topo.point_to_net[(128, 144)] == "0"
    for pt in pins:
        assert topo.point_to_net[pt] == "0"


def test_insulated_cross_net_crossing_stays_isolated_during_trimming():
    """Trimming a same-net T-junction stub never creates a false short at an insulated crossing."""
    raw_wires = [
        (0, 128, 256, 128, "NET_A"),
        (192, 32, 192, 144, "NET_A"),  # 16u overshoot on NET_A
        (128, 0, 128, 256, "NET_B"),   # Insulated crossing at (128, 128)
    ]
    pins = {(0, 128), (256, 128), (192, 32), (128, 0), (128, 256)}
    pin_map = {
        (0, 128): "NET_A",
        (256, 128): "NET_A",
        (192, 32): "NET_A",
        (128, 0): "NET_B",
        (128, 256): "NET_B",
    }

    trimmed = _trim_junction_overshoot_stubs(raw_wires, pins, pin_points=pins)
    juncs = _emit_clean_same_net_junctions(trimmed, pin_map)

    assert (192, 32, 192, 128, "NET_A") in trimmed
    assert [(j.x, j.y) for j in juncs] == [(192, 128)]  # No dot at insulated crossing (128, 128)

    topo = extract_topology(_to_schematic(trimmed, juncs))
    assert topo.point_to_net[(0, 128)] == topo.point_to_net[(192, 32)]
    assert topo.point_to_net[(128, 0)] == topo.point_to_net[(128, 256)]
    assert topo.point_to_net[(0, 128)] != topo.point_to_net[(128, 0)]


def test_two_pin_body_intrusion_and_crossbar_whisker_cleaned():
    """16u body intrusions into a 2-pin symbol and dead-end crossbar/whisker smudges trim cleanly."""
    # Cap with pins at (224, 384) and (288, 384); wire from left intrudes 16u to (240, 384)
    # Plus straight wire has a 16u perpendicular whisker at (192, 384)->(192, 400)
    raw_wires = [
        (160, 384, 240, 384, "IN"),
        (192, 384, 192, 400, "IN"),
    ]
    pins = {(160, 384), (224, 384)}
    bodies = [((224, 384), (288, 384))]

    trimmed = _trim_junction_overshoot_stubs(
        raw_wires,
        pins,
        two_pin_bodies=bodies,
        pin_points=pins,
    )
    juncs = _emit_clean_same_net_junctions(trimmed, {pt: "IN" for pt in pins})

    assert trimmed == [(160, 384, 224, 384, "IN")]
    assert juncs == []


def test_dead_end_l_hook_overshoot_past_corner_trimmed_cleanly():
    """A 2-segment dead-end L-hook protruding past an L-corner (e.g. 1-cell pin shift) trims to a clean corner."""
    raw_wires = [
        (560, 448, 672, 448, "N005"),
        (560, 432, 560, 464, "N005"),
        (656, 448, 656, 464, "N005"),
        (672, 448, 672, 480, "N005"),  # Dead-end L-hook (656,448)->(672,448)->(672,480)
    ]
    pins = {(560, 432), (560, 464), (656, 464)}
    pin_map = {pt: "N005" for pt in pins}

    trimmed = _trim_junction_overshoot_stubs(raw_wires, pins, pin_points=pins)
    juncs = _emit_clean_same_net_junctions(trimmed, pin_map)

    assert sorted(trimmed) == [
        (560, 432, 560, 464, "N005"),
        (560, 448, 656, 448, "N005"),
        (656, 448, 656, 464, "N005"),
    ]
    # Only the true T-junction at (560, 448) has a dot; (656, 448) is now a crisp 0-dot L-corner!
    assert [(j.x, j.y) for j in juncs] == [(560, 448)]

    topo = extract_topology(_to_schematic(trimmed, juncs))
    assert len({topo.point_to_net[pt] for pt in pins}) == 1


def test_project_trace_to_schematic_grid_large_sheet_path_smooth_junctions():
    """Large-sheet projection path (`project_trace_to_schematic_grid`) trims T/L overshoots & preserves 4-way crosses."""
    # Build a synthetic 3-resistor circuit on the 16-unit grid:
    #   R1 (R0) at (112, 64) -> pins (128, 80) top, (128, 160) bot
    #   R2 (R0) at (240, 64) -> pins (256, 80) top, (256, 160) bot
    #   R3 (R0) at (368, 64) -> pins (384, 80) top, (384, 160) bot
    # Top rail y=48 with +16u right overshoot past L-corner (384, 48)->(400, 48)
    # Bottom GND rail y=192 with +16u downward T-overshoot at R2 (256, 160)->(256, 208)
    # and +16u right overshoot at R3 (384, 192)->(400, 192), plus GND symbol at (256, 192).
    comps = [
        ComponentModel(id="c1", refdes="R1", type="res", value="1k", x=112, y=64, rotation="R0"),
        ComponentModel(id="c2", refdes="R2", type="res", value="2k", x=240, y=64, rotation="R0"),
        ComponentModel(id="c3", refdes="R3", type="res", value="3k", x=368, y=64, rotation="R0"),
    ]
    comp_els = [
        DetectedElement(id="e1", comp_type="res", bbox=(116, 80, 24, 80), cx=128.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e2", comp_type="res", bbox=(244, 80, 24, 80), cx=256.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e3", comp_type="res", bbox=(372, 80, 24, 80), cx=384.0, cy=120.0, rotation="R0"),
    ]
    gnd_el = DetectedElement(
        id="g1",
        comp_type="gnd",
        bbox=(246, 192, 20, 18),
        cx=256.0,
        cy=200.0,
        ports=[{"name": "gnd", "x": 256.0, "y": 192.0, "side": "T"}],
    )
    segs = [
        # Top VCC rail with 16u right overshoot past (384, 48)
        TraceSegment(id=1, orient="H", x1=128.0, y1=48.0, x2=400.0, y2=48.0, hw=2.0, net_name="VCC"),
        TraceSegment(id=2, orient="V", x1=128.0, y1=48.0, x2=128.0, y2=80.0, hw=2.0, net_name="VCC"),
        TraceSegment(id=3, orient="V", x1=256.0, y1=32.0, x2=256.0, y2=80.0, hw=2.0, net_name="VCC"),  # +16u up overshoot!
        TraceSegment(id=4, orient="V", x1=384.0, y1=48.0, x2=384.0, y2=80.0, hw=2.0, net_name="VCC"),
        # Bottom GND rail with T-overshoot at x=256 and L-overshoot at x=384
        TraceSegment(id=5, orient="H", x1=128.0, y1=192.0, x2=400.0, y2=192.0, hw=2.0, net_name="0"),
        TraceSegment(id=6, orient="V", x1=128.0, y1=160.0, x2=128.0, y2=192.0, hw=2.0, net_name="0"),
        TraceSegment(id=7, orient="V", x1=256.0, y1=160.0, x2=256.0, y2=208.0, hw=2.0, net_name="0"),  # +16u down overshoot!
        TraceSegment(id=8, orient="V", x1=384.0, y1=160.0, x2=384.0, y2=192.0, hw=2.0, net_name="0"),
    ]
    trace = GraphTraceResult(
        element_pin_nets={
            "e1": {"1": "VCC", "2": "0"},
            "e2": {"1": "VCC", "2": "0"},
            "e3": {"1": "VCC", "2": "0"},
        },
        comp_touches={
            0: [PinTouch(128.0, 80.0, "VCC"), PinTouch(128.0, 160.0, "0")],
            1: [PinTouch(256.0, 80.0, "VCC"), PinTouch(256.0, 160.0, "0")],
            2: [PinTouch(384.0, 80.0, "VCC"), PinTouch(384.0, 160.0, "0")],
        },
        traced_segments=segs,
        valid_gnd_elements=[gnd_el],
        comp_elements=comp_els,
        net_to_comp_indices={"VCC": {0, 1, 2}, "0": {0, 1, 2}},
        two_pin_is_horiz={0: False, 1: False, 2: False},
    )

    sch_wires, sch_juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=comp_els,
        components=comps,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )

    sch = SchematicModel(components=comps, wires=sch_wires, junctions=sch_juncs, labels=labels)
    stats = _analyze_wire_graph(sch)
    assert stats["collinear_overshoots_64"] == [], f"Leftover overshoots: {stats['collinear_overshoots_64']}"
    assert stats["any_junc_stubs_64"] == []
    assert stats["dead_tips_32"] == []
    assert stats["bogus_l_corner_junctions"] == []

    # Only the two true T-junctions at (256, 48) and (256, 192) should carry dots; L-corners have 0 dots!
    assert {(j.x, j.y) for j in sch_juncs} == {(256, 48), (256, 192)}

    # Ground label anchored cleanly at (256, 192) and ALL pins retain exact connectivity!
    assert any(l.name == "0" and (l.x, l.y) == (256, 192) for l in labels)
    topo = extract_topology(sch)
    assert {topo.component_pin_nets[c.id]["2"] for c in comps} == {"0"}
    assert len({topo.component_pin_nets[c.id]["1"] for c in comps}) == 1


def test_ce_preamp_sample_gif_zero_dangling_stubs_and_preserved_nets():
    """1974 Common-Emitter Audio Preamp sample GIF: 0 dangling overshoot stubs, 0 bogus L-dots, intact GND/VCC."""
    ref_sch = SAMPLE_CIRCUITS["ce_preamp"]["builder"]()
    gif_bytes = render_vintage_schematic_gif(ref_sch)

    res = extract_schematic_from_gif(gif_bytes, filename="ce_preamp_1974.gif")
    sch: SchematicModel = res["schematic"]

    stats = _analyze_wire_graph(sch)
    assert stats["collinear_overshoots_64"] == [], f"Unexpected overshoots: {stats['collinear_overshoots_64']}"
    assert stats["any_junc_stubs_64"] == [], f"Unexpected junction stubs: {stats['any_junc_stubs_64']}"
    assert stats["dead_hook_chains_64"] == [], f"Unexpected dead-end L-hook tails: {stats['dead_hook_chains_64']}"
    assert stats["body_intrusions"] == [], f"Unexpected 2-pin body intrusions: {stats['body_intrusions']}"
    assert stats["bogus_l_corner_junctions"] == [], (
        f"Bogus junction dots on L-corners: {stats['bogus_l_corner_junctions']}"
    )

    # Bottom ground rail must have clean T-junctions (no downward tails) and preserve GND connectivity
    topo = extract_topology(sch)
    assert len(topo.net_to_pins.get("0", [])) >= 5
    assert len(sch.junctions) >= 4

    # LTspice .asc round-trip stays valid
    asc = export_ltspice_asc(sch)
    rt = import_ltspice_asc(asc)
    assert len(rt.components) == len(sch.components)


@pytest.mark.parametrize(
    "filename",
    [
        "te_PhaseShiftOsc-2.gif",
        "esp_p06-f1.gif",
        "te_BuckRegulator.gif",
    ],
)
def test_real_vintage_gifs_zero_short_junction_overshoot_stubs(filename: str):
    """Real vintage GIFs must have ZERO short overshoot stubs past T-junctions/L-corners and 0 bogus L-dots."""
    path = REAL_DIR / filename
    assert path.exists(), f"Missing real circuit fixture: {path}"
    res = extract_schematic_from_gif(path.read_bytes(), filename=filename)
    sch: SchematicModel = res["schematic"]

    stats = _analyze_wire_graph(sch)
    assert stats["collinear_overshoots_64"] == [], (
        f"{filename}: leftover collinear overshoots <=64u: {stats['collinear_overshoots_64']}"
    )
    assert stats["any_junc_stubs_32"] == [], (
        f"{filename}: leftover junction stubs <=32u: {stats['any_junc_stubs_32']}"
    )
    assert stats["bogus_l_corner_junctions"] == [], (
        f"{filename}: bogus junction dots on L-corners: {stats['bogus_l_corner_junctions']}"
    )
    assert len(sch.wires) >= 15


def test_frontend_canvas_uses_round_wire_joins_and_caps():
    """Verify frontend canvas wire renderer applies round lineCap & lineJoin for smooth corners."""
    src = CANVAS_JS.read_text(encoding="utf-8")
    assert 'ctx.lineCap = "round"' in src
    assert 'ctx.lineJoin = "round"' in src
