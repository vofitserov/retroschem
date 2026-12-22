"""
Regression & Integration Tests for Phase 1 (Wire-Track-First Component Snapping,
Co-Linear Bus Unification, IC Pin Track Anchoring, Micro-Elbow Straightening) and
Phase 4 (Objective Pin & Routing Quality Audit in Golden Eval).
"""

from __future__ import annotations

from pathlib import Path

from backend.cv_pipeline import extract_schematic_from_gif
from backend.models import CVOptions, ComponentModel, SchematicModel, WireModel
from backend.netlist import extract_topology
from training.pipeline.golden_eval import (
    _resolve_repo_path,
    audit_schematic_routing_quality,
    load_golden_manifest,
)
from backend.vector_decomp.graph_tracer import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    _build_snapped_wire_tracks,
    project_trace_to_schematic_grid,
)
from backend.vector_decomp.layers import _update_component_type_preserving_pins
from backend.vector_decomp.schema import DetectedElement
from backend.vintage_library import get_world_pins, snap_to_grid


def test_collinear_wire_bus_snapping_unifies_wobbly_tracks():
    """Nearly-collinear same-net segments unify onto one 16u bus without merging distinct nets."""
    segs = [
        # Same net N1 horizontal rail with 5px scan wobble that would split 144 vs 160
        TraceSegment(id=1, orient="H", x1=40.0, y1=148.0, x2=320.0, y2=148.0, hw=2.0, net_name="N1"),
        TraceSegment(id=2, orient="H", x1=324.0, y1=153.0, x2=420.0, y2=153.0, hw=2.0, net_name="N1"),
        # Distinct net N2 sitting 16px lower must stay strictly separate
        TraceSegment(id=3, orient="H", x1=40.0, y1=169.0, x2=420.0, y2=169.0, hw=2.0, net_name="N2"),
    ]
    grid_map = _build_snapped_wire_tracks(segs, lambda x, y: (snap_to_grid(x), snap_to_grid(y)))
    assert grid_map[1][1] == grid_map[2][1], f"Same-net wobble split across tracks: {grid_map[1]} vs {grid_map[2]}"
    assert grid_map[1][1] == 144  # Dominant longer segment (len 280 vs 96) wins!
    assert grid_map[3][1] == 176
    assert grid_map[3][1] != grid_map[1][1]


def test_transistor_2axis_wire_track_lock_and_stage5_type_refinement():
    """
    1. A transistor placed 16u/32u off its vertical C/E wire and horizontal B wire snaps
       squarely onto both wire tracks with zero off-axis elbows.
    2. Stage 5 `pjf -> npn` refinement locks C/E & B onto the old D/S & G tracks with zero stubs.
    """
    # NPN R0 pins at (x, y): C=(x+64, y), B=(x, y+48), E=(x+64, y+96)
    # Intentionally misplace Q1 by (-16, +16) from wires at x_CE=320 and y_B=208!
    q1 = ComponentModel(id="c1", refdes="Q1", type="npn", value="2SC1312", x=240, y=176, rotation="R0")
    r_top = ComponentModel(id="c2", refdes="R1", type="res", value="10k", x=304, y=32, rotation="R0")
    r_bot = ComponentModel(id="c3", refdes="R2", type="res", value="1k", x=304, y=304, rotation="R0")
    r_base = ComponentModel(id="c4", refdes="R3", type="res", value="47k", x=112, y=224, rotation="R270")

    comps = [q1, r_top, r_bot, r_base]
    els = [
        DetectedElement(id="e1", comp_type="npn", bbox=(240, 176, 64, 96), cx=272.0, cy=224.0, rotation="R0"),
        DetectedElement(id="e2", comp_type="res", bbox=(308, 48, 24, 80), cx=320.0, cy=88.0, rotation="R0"),
        DetectedElement(id="e3", comp_type="res", bbox=(308, 320, 24, 80), cx=320.0, cy=360.0, rotation="R0"),
        DetectedElement(id="e4", comp_type="res", bbox=(128, 196, 80, 24), cx=168.0, cy=208.0, rotation="R270"),
    ]
    segs = [
        TraceSegment(id=1, orient="V", x1=320.0, y1=128.0, x2=320.0, y2=160.0, hw=2.0, net_name="NET_C"),
        TraceSegment(id=2, orient="V", x1=320.0, y1=256.0, x2=320.0, y2=320.0, hw=2.0, net_name="NET_E"),
        TraceSegment(id=3, orient="H", x1=208.0, y1=208.0, x2=256.0, y2=208.0, hw=2.0, net_name="NET_B"),
    ]
    trace = GraphTraceResult(
        element_pin_nets={
            "e1": {"C": "NET_C", "E": "NET_E", "B": "NET_B"},
            "e2": {"2": "NET_C"},
            "e3": {"1": "NET_E"},
            "e4": {"2": "NET_B"},
        },
        comp_touches={
            0: [
                PinTouch(320.0, 160.0, "NET_C", "C", "T", 0, True),
                PinTouch(320.0, 256.0, "NET_E", "E", "B", 0, True),
                PinTouch(256.0, 208.0, "NET_B", "B", "L", 0, True),
            ],
            1: [PinTouch(320.0, 128.0, "NET_C", "p1", "B", 0, True)],
            2: [PinTouch(320.0, 320.0, "NET_E", "p0", "T", 0, True)],
            3: [PinTouch(208.0, 208.0, "NET_B", "p1", "R", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"NET_C": {0, 1}, "NET_E": {0, 2}, "NET_B": {0, 3}},
        two_pin_is_horiz={1: False, 2: False, 3: True},
    )

    sch_wires, sch_juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=els,
        components=comps,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )
    q1_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins(q1.type, q1.x, q1.y, q1.rotation)}
    assert q1_pins["C"][0] == 320 and q1_pins["E"][0] == 320, f"C/E did not lock onto x=320: {q1_pins}"
    assert q1_pins["B"][1] == 208, f"B did not lock onto y=208: {q1_pins}"

    sch = SchematicModel(components=comps, wires=sch_wires, junctions=sch_juncs, labels=labels)
    topo = extract_topology(sch)
    rq = audit_schematic_routing_quality(sch, topo)
    assert rq["off_axis_elbows_by_family"]["transistor"] == 0, f"Unexpected transistor elbows: {rq}"
    assert rq["transistor_distinct_3net"] == 1

    # Stage 5 type refinement check: pjf M270 on straight wires -> npn M270 adds ZERO elbows!
    q_ref = ComponentModel(id="qref", refdes="Q13", type="pjf", value="2SK30", x=384, y=480, rotation="M270")
    pjf_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("pjf", q_ref.x, q_ref.y, q_ref.rotation)}
    ref_wires = [
        WireModel(id="w1", x1=304, y1=pjf_pins["S"][1], x2=pjf_pins["S"][0], y2=pjf_pins["S"][1]),
        WireModel(id="w2", x1=pjf_pins["D"][0], y1=pjf_pins["D"][1], x2=640, y2=pjf_pins["D"][1]),
        WireModel(id="w3", x1=pjf_pins["G"][0], y1=128, x2=pjf_pins["G"][0], y2=pjf_pins["G"][1]),
    ]
    _update_component_type_preserving_pins(q_ref, "npn", "M270", wires=ref_wires)
    npn_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("npn", q_ref.x, q_ref.y, q_ref.rotation)}
    assert npn_pins["C"][1] == pjf_pins["S"][1] and npn_pins["E"][1] == pjf_pins["D"][1]
    assert npn_pins["B"][0] == pjf_pins["G"][0]


def test_ext_port_snaps_inline_zero_stub_and_pass_through():
    """External ports 16u/32u off a straight wire snap directly inline with 0 elbows."""
    r1 = ComponentModel(id="c1", refdes="R1", type="res", value="1k", x=112, y=176, rotation="R270")
    r2 = ComponentModel(id="c2", refdes="R2", type="res", value="1k", x=416, y=176, rotation="R270")
    # Place ext_port 16u below the straight y=160 wire between R1 and R2
    ep = ComponentModel(id="c3", refdes="PIN_25", type="ext_port", value="25", x=304, y=176, rotation="R0")

    comps = [r1, r2, ep]
    els = [
        DetectedElement(id="e1", comp_type="res", bbox=(128, 148, 80, 24), cx=168.0, cy=160.0, rotation="R270"),
        DetectedElement(id="e2", comp_type="res", bbox=(432, 148, 80, 24), cx=472.0, cy=160.0, rotation="R270"),
        DetectedElement(id="e3", comp_type="ext_port", bbox=(294, 166, 20, 20), cx=304.0, cy=176.0, rotation="R0"),
    ]
    segs = [
        TraceSegment(id=1, orient="H", x1=208.0, y1=160.0, x2=432.0, y2=160.0, hw=2.0, net_name="PIN_25"),
    ]
    trace = GraphTraceResult(
        element_pin_nets={"e1": {"2": "PIN_25"}, "e2": {"1": "PIN_25"}, "e3": {"1": "PIN_25"}},
        comp_touches={
            0: [PinTouch(208.0, 160.0, "PIN_25", "p1", "R", 0, True)],
            1: [PinTouch(432.0, 160.0, "PIN_25", "p0", "L", 0, True)],
            2: [PinTouch(304.0, 160.0, "PIN_25", "1", "C", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"PIN_25": {0, 1, 2}},
        two_pin_is_horiz={0: True, 1: True},
    )

    sch_wires, sch_juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=els,
        components=comps,
        net_flags=[{"name": "PIN_25", "cx": 304.0, "cy": 176.0, "is_ground": False, "is_external_port": True}],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )
    assert ep.y == 160, f"Expected ext_port to snap inline onto y=160, got ({ep.x}, {ep.y})"
    sch = SchematicModel(components=comps, wires=sch_wires, junctions=sch_juncs, labels=labels)
    topo = extract_topology(sch)
    rq = audit_schematic_routing_quality(sch, topo)
    assert rq["ext_port_straight_rate"] == 1.0
    assert rq["off_axis_elbows_by_family"]["ext_port"] == 0


def test_ic_custom_pins_anchor_to_incoming_wire_tracks():
    """IC custom_pins align directly onto incoming wire grid tracks with zero wall-skimming elbows."""
    ic_el = DetectedElement(
        id="e_ic",
        comp_type="ic",
        bbox=(200, 200, 160, 96),
        cx=280.0,
        cy=248.0,
        rotation="R0",
        annotations={
            "ic_pins": [
                {"pin": "1", "side": "T", "x": 236.0, "y": 200.0, "connected": True},
                {"pin": "2", "side": "T", "x": 260.0, "y": 200.0, "connected": True},
                {"pin": "3", "side": "B", "x": 252.0, "y": 296.0, "connected": True},
                {"pin": "4", "side": "R", "x": 360.0, "y": 244.0, "connected": True},
            ]
        },
    )
    ic_comp = ComponentModel(
        id="c1", refdes="IC1", type="ic", value="HA1137", x=288, y=256, rotation="R0",
        annotations=dict(ic_el.annotations),
    )
    r1 = ComponentModel(id="c2", refdes="R1", type="res", value="1k", x=240, y=64, rotation="R0")
    r2 = ComponentModel(id="c3", refdes="R2", type="res", value="1k", x=256, y=64, rotation="R0")
    r3 = ComponentModel(id="c4", refdes="R3", type="res", value="1k", x=240, y=352, rotation="R0")
    r4 = ComponentModel(id="c5", refdes="R4", type="res", value="1k", x=432, y=256, rotation="R270")

    comps = [ic_comp, r1, r2, r3, r4]
    els = [
        ic_el,
        DetectedElement(id="e2", comp_type="res", bbox=(244, 80, 24, 80), cx=256.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e3", comp_type="res", bbox=(260, 80, 24, 80), cx=272.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e4", comp_type="res", bbox=(244, 368, 24, 80), cx=256.0, cy=408.0, rotation="R0"),
        DetectedElement(id="e5", comp_type="res", bbox=(448, 228, 80, 24), cx=488.0, cy=240.0, rotation="R270"),
    ]
    # Note pins 1 & 2 arrive on vertical wires 16u apart (x=256 and x=272), shifted from raw 240/256!
    segs = [
        TraceSegment(id=1, orient="V", x1=256.0, y1=160.0, x2=256.0, y2=200.0, hw=2.0, net_name="N1"),
        TraceSegment(id=2, orient="V", x1=272.0, y1=160.0, x2=272.0, y2=200.0, hw=2.0, net_name="N2"),
        TraceSegment(id=3, orient="V", x1=256.0, y1=296.0, x2=256.0, y2=368.0, hw=2.0, net_name="N3"),
        TraceSegment(id=4, orient="H", x1=360.0, y1=240.0, x2=448.0, y2=240.0, hw=2.0, net_name="N4"),
    ]
    trace = GraphTraceResult(
        element_pin_nets={
            "e_ic": {"1": "N1", "2": "N2", "3": "N3", "4": "N4"},
            "e2": {"2": "N1"},
            "e3": {"2": "N2"},
            "e4": {"1": "N3"},
            "e5": {"1": "N4"},
        },
        comp_touches={
            0: [
                PinTouch(236.0, 200.0, "N1", "pin1", "T", 0, True),
                PinTouch(260.0, 200.0, "N2", "pin2", "T", 0, True),
                PinTouch(252.0, 296.0, "N3", "pin3", "B", 0, True),
                PinTouch(360.0, 244.0, "N4", "pin4", "R", 0, True),
            ],
            1: [PinTouch(256.0, 160.0, "N1", "p1", "B", 0, True)],
            2: [PinTouch(272.0, 160.0, "N2", "p1", "B", 0, True)],
            3: [PinTouch(256.0, 368.0, "N3", "p0", "T", 0, True)],
            4: [PinTouch(448.0, 240.0, "N4", "p0", "L", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"N1": {0, 1}, "N2": {0, 2}, "N3": {0, 3}, "N4": {0, 4}},
        two_pin_is_horiz={1: False, 2: False, 3: False, 4: True},
    )

    sch_wires, sch_juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=els,
        components=comps,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )
    ic_wpins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("ic", ic_comp.x, ic_comp.y, ic_comp.rotation, custom_pins=ic_comp.custom_pins)}
    assert ic_wpins["1"][0] == 256 and ic_wpins["2"][0] == 272, f"Top IC pins missed wire tracks: {ic_wpins}"
    assert ic_wpins["3"][0] == 256, f"Bottom IC pin missed wire track: {ic_wpins}"
    assert ic_wpins["4"][1] == 240, f"Right IC pin missed wire track: {ic_wpins}"

    sch = SchematicModel(components=comps, wires=sch_wires, junctions=sch_juncs, labels=labels)
    topo = extract_topology(sch)
    rq = audit_schematic_routing_quality(sch, topo)
    assert rq["ic_pins_wired"] == 4 and rq["ic_pin_wired_rate"] == 1.0
    assert rq["off_axis_elbows_by_family"]["ic"] == 0


def test_real_pioneer_and_yamaha_routing_quality_audit():
    """Verify real held-out Pioneer & Yamaha Golden tiles pass Phase 1 & Phase 4 routing benchmarks."""
    manifest = load_golden_manifest()
    by_id = {t["tile_id"]: t for t in manifest["tiles"]}

    # Pioneer tile_01 (Q13 pjf->npn Stage 5 refinement + passives)
    t1 = by_id["tile_01_mic_preamp"]
    res1 = extract_schematic_from_gif(_resolve_repo_path(t1["image_path"]).read_bytes(), filename="t1.png", options=CVOptions())
    sch1 = res1["schematic"]
    rq1 = audit_schematic_routing_quality(sch1, extract_topology(sch1))
    assert rq1["transistor_3pin_wired"] == 1 and rq1["transistor_distinct_3net"] == 1
    assert rq1["off_axis_elbows_by_family"]["transistor"] == 0
    assert rq1["off_axis_elbows_by_family"]["passive"] == 0

    # Yamaha IC702/IC704 driver tile (2 multi-pin op-amps + 7 external ports)
    t3 = by_id["yamaha_val_03_driver_ic702_ic704"]
    res3 = extract_schematic_from_gif(_resolve_repo_path(t3["image_path"]).read_bytes(), filename="t3.png", options=CVOptions())
    sch3 = res3["schematic"]
    rq3 = audit_schematic_routing_quality(sch3, extract_topology(sch3))
    assert rq3["ext_port_straight_rate"] == 1.0
    assert rq3["off_axis_elbows_by_family"]["ic"] == 0
    assert rq3["ic_pin_wired_rate"] >= 0.75


def test_two_pin_micro_elbow_to_gnd_label_and_body_shift_straightening():
    """
    Verify post-projection micro-elbow straightener fixes:
      1. A 2-pin resistor with a 1-step (16u) horizontal micro-elbow into a degree-1 GND ('0')
         label (the R103 pattern) -> collapses to one straight vertical wire and shifts GND cleanly.
      2. A 2-pin capacitor sitting 16u off its bottom vertical wire with its top pin on a
         horizontal rail -> shifts the 2-pin body cleanly +16u onto the wire track with 0 elbows.
    """
    from backend.models import NetLabelModel
    from backend.vector_decomp.graph_tracer import _straighten_pin_micro_elbows

    # Case 1: Vertical R103 at x=352 (pins at (368, 864) and (368, 944)), bottom pin has 16u elbow to GND at (384, 992)
    r103 = ComponentModel(id="c1", refdes="R103", type="res", value="6.8k", x=352, y=848, rotation="R0")
    wires1 = [
        (368, 816, 368, 864, "N1"),
        (368, 944, 384, 944, "0"),
        (384, 944, 384, 992, "0"),
    ]
    labels1 = [NetLabelModel(id="l1", name="0", x=384, y=992)]
    pin_tnet1 = {(368, 864): "N1", (368, 944): "0"}
    tnet_pins1 = {"N1": [(368, 864)], "0": [(368, 944)]}
    bodies1 = [((368, 864), (368, 944))]
    out1 = _straighten_pin_micro_elbows(
        wires1,
        components=[r103],
        comp_pin_tnet={"c1": {"1": "N1", "2": "0"}},
        labels=labels1,
        ic_world_boxes=[],
        two_pin_bodies=bodies1,
        pin_coord_to_tnet=pin_tnet1,
        tnet_to_pin_coords=tnet_pins1,
    )
    assert (labels1[0].x, labels1[0].y) == (368, 992), f"GND label did not align onto R103 axis: {labels1}"
    assert any((x1, y1, x2, y2) in ((368, 944, 368, 992), (368, 992, 368, 944)) for x1, y1, x2, y2, _ in out1)
    assert not any(y1 == y2 == 944 for _, y1, _, y2, _ in out1), f"Micro-elbow remained: {out1}"

    # Case 2: Vertical C1 at x=144 (pins (160, 160) & (160, 224)): top pin sits on rail (160,160)->(320,160),
    # bottom pin steps 16u right to (176, 224) -> fixed resistor R2 top pin at (176, 320).
    # Shifting C1 +16u aligns C1 directly with R2 with 0 elbows!
    c1 = ComponentModel(id="c2", refdes="C1", type="cap", value="10n", x=144, y=160, rotation="R0")
    r2 = ComponentModel(id="c3", refdes="R2", type="res", value="10k", x=160, y=304, rotation="R0")  # pins (176,320) & (176,400)
    wires2 = [
        (160, 160, 320, 160, "N1"),
        (160, 224, 176, 224, "N2"),
        (176, 224, 176, 320, "N2"),
    ]
    labels2: list[NetLabelModel] = []
    pin_tnet2 = {(160, 160): "N1", (160, 224): "N2", (176, 320): "N2", (176, 400): "0"}
    tnet_pins2 = {"N1": [(160, 160)], "N2": [(160, 224), (176, 320)], "0": [(176, 400)]}
    bodies2 = [((160, 160), (160, 224)), ((176, 320), (176, 400))]
    out2 = _straighten_pin_micro_elbows(
        wires2,
        components=[c1, r2],
        comp_pin_tnet={"c2": {"1": "N1", "2": "N2"}, "c3": {"1": "N2", "2": "0"}},
        labels=labels2,
        ic_world_boxes=[],
        two_pin_bodies=bodies2,
        pin_coord_to_tnet=pin_tnet2,
        tnet_to_pin_coords=tnet_pins2,
    )
    c1_pins = [(int(p["x"]), int(p["y"])) for p in get_world_pins(c1.type, c1.x, c1.y, c1.rotation)]
    assert c1_pins == [(176, 160), (176, 224)], f"Expected C1 shifted +16u onto track x=176, got {c1_pins}"
    sch2 = SchematicModel(
        components=[c1, r2],
        wires=[WireModel(id=f"w{i}", x1=a, y1=b, x2=c, y2=d) for i, (a, b, c, d, _) in enumerate(out2, 1)],
        labels=labels2,
    )
    rq2 = audit_schematic_routing_quality(sch2, extract_topology(sch2))
    assert rq2["off_axis_elbows_by_family"]["passive"] == 0, f"Unexpected 2-pin elbow after shift: {out2}"


def test_tiled_layered_seam_jog_straightening_and_collinear_merge():
    """Verify seam jog straightening, degree-2 collinear seam merging, and global grid-phase alignment."""
    from backend.models import NetLabelModel
    from backend.vector_decomp.tiled_layered import (
        OFFSET,
        _merge_collinear_at_crossings,
        _snap,
        _straighten_seam_jogs,
    )

    # 1. Global grid phase identity across arbitrary tile origins:
    # snap_to_grid((gx - x0)*RS + OFFSET + (x0*RS - Tx)) + Tx == _snap(gx*RS + OFFSET)
    RS = 0.82568
    for gx in (4120.4, 4920.0, 5028.7, 7811.2):
        ref = _snap(gx * RS + OFFSET)
        for x0 in (0, 968, 1936, 3872, 4061):
            Tx = _snap(x0 * RS)
            phase = float(x0 * RS - Tx)
            got = snap_to_grid((gx - x0) * RS + OFFSET + phase) + Tx
            assert got == ref, f"Grid phase mismatch for gx={gx}, x0={x0}: {got} != {ref}"

    # 2. Seam jog straightening: horizontal seam y=208 with 16u jog (160,208)->(176,208) into degree-1 GND
    r_top = ComponentModel(id="c1", refdes="R1", type="res", value="1k", x=144, y=96, rotation="R0")  # bottom pin (160, 192)
    lbl_gnd = NetLabelModel(id="l1", name="0", x=176, y=256)
    wires = [
        (160, 192, 160, 208),
        (160, 208, 176, 208),  # 16u seam jog on y=208
        (176, 208, 176, 256),  # stub into GND
    ]
    out_w, n_fixed = _straighten_seam_jogs(wires, [("y", 208, 160, 176)], [r_top], [], [lbl_gnd])
    assert n_fixed == 1
    assert (lbl_gnd.x, lbl_gnd.y) == (160, 256)
    assert not any(y1 == y2 == 208 for _, y1, _, y2 in out_w)

    # 3. Collinear merge combines BOTH dotless '+' crossings AND pure degree-2 seam splits,
    #    while keeping protected pin/label/junction splits intact!
    merged = _merge_collinear_at_crossings(
        [
            (160, 192, 160, 208),
            (160, 208, 160, 256),  # pure deg-2 seam split at (160, 208)
            (100, 320, 208, 320),
            (208, 320, 320, 320),  # dotless '+' crossing at (208, 320)
            (208, 256, 208, 384),  # crossing vertical wire
        ],
        seed_junctions=[],
        protected_pts=[(160, 192), (160, 256)],
    )
    assert (160, 192, 160, 256) in merged, f"Pure deg-2 seam split was not merged: {merged}"
    assert (100, 320, 320, 320) in merged, f"Dotless '+' crossing split was not merged: {merged}"
