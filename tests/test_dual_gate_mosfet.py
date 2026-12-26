"""Tests for 4-terminal Dual-Gate RF MOSFET (`nmos_dg`, e.g. 3SK40 / 3SK45 / 3SK35) full-stack support."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.common.part_registry import lookup_part_spice_model, match_part_number
from backend.erc_validator import run_erc
from backend.ltspice_asc import (
    export_ltspice_asc,
    export_ltspice_asy_files,
    import_ltspice_asc,
)
from backend.models import ComponentModel, NetLabelModel, SchematicModel, SimulationRequest, WireModel
from backend.netlist import extract_topology, generate_spice_netlist
from backend.recognition.core.types import Element, Pin, PolarityInfo
from backend.recognition.verifiers.dual_gate_mosfet import verify_dual_gate_mosfet
from backend.recognition.verifiers.transistor_pins import resolve_dual_gate_mosfet_pins
from backend.recognition.wires.schema import PinTouch
from backend.simulator import run_simulation
from backend.vintage_library import SYMBOL_LIBRARY


# ---------------------------------------------------------------------------
# 1. Part Registry & SPICE Model Cards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_part", "exp_disp", "exp_hint", "exp_model"),
    [
        ("3SK40", "3SK40", "nmos_dg", "3SK40"),
        ("3SK40-M", "3SK40-M", "nmos_dg", "3SK40"),
        ("3SK45", "3SK45", "nmos_dg", "3SK45"),
        ("3SK35-GR", "3SK35-GR", "nmos_dg", "3SK35"),
        ("3SK59", "3SK59", "nmos_dg", "3SK59"),
        ("3SK73", "3SK73", "nmos_dg", "3SK73"),
        ("40673", "40673", "nmos_dg", "40673"),
        ("BF981", "BF981", "nmos_dg", None),
        ("3SK122", "3SK122", "nmos_dg", None),
    ],
)
def test_dual_gate_part_registry_and_subckt_cards(
    raw_part: str,
    exp_disp: str,
    exp_hint: str,
    exp_model: str | None,
) -> None:
    matched = match_part_number(raw_part)
    assert matched == (exp_disp, exp_hint, exp_model)
    card = lookup_part_spice_model(raw_part, comp_type="nmos_dg")
    assert card is not None
    assert card.startswith(f".subckt {raw_part} D G2 G1 S")
    assert card.endswith(f".ends {raw_part}")


# ---------------------------------------------------------------------------
# 2. Stage 3 Visual Dual-Gate Detector (Positive & Negative Controls)
# ---------------------------------------------------------------------------


def _draw_synthetic_mosfet(dual_gate: bool, *, rot_deg: int = 0) -> tuple[np.ndarray, Element]:
    """Render a crisp synthetic circled MOSFET (single- or dual-gate) in `work_px`."""
    img = np.full((240, 240), 255, dtype=np.uint8)
    cx, cy, r = 120, 120, 48
    cv2.circle(img, (cx, cy), r, 0, 3)
    # Channel bar & D/S right-side exits
    cv2.line(img, (cx + 8, cy - 30), (cx + 8, cy + 30), 0, 4)
    cv2.line(img, (cx + 8, cy - 18), (cx + r + 35, cy - 18), 0, 3)  # D
    cv2.line(img, (cx + 8, cy + 18), (cx + r + 35, cy + 18), 0, 3)  # S
    if dual_gate:
        # Two clearly separated gate leads & insulated gate bars on the left
        cv2.line(img, (cx - r - 35, cy - 18), (cx - 6, cy - 18), 0, 3)  # G2
        cv2.line(img, (cx - 6, cy - 30), (cx - 6, cy - 6), 0, 3)
        cv2.line(img, (cx - r - 35, cy + 18), (cx - 6, cy + 18), 0, 3)  # G1
        cv2.line(img, (cx - 6, cy + 6), (cx - 6, cy + 30), 0, 3)
        g_kp = (float(cx - r), float(cy + 14))
    else:
        # Single gate lead entering lower-left
        cv2.line(img, (cx - r - 35, cy + 18), (cx - 6, cy + 18), 0, 3)
        cv2.line(img, (cx - 6, cy - 26), (cx - 6, cy + 20), 0, 3)
        g_kp = (float(cx - r), float(cy + 18))

    if rot_deg == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
        d_kp = (float(239 - (cx + r)), float(239 - (cy - 18)))
        s_kp = (float(239 - (cx + r)), float(239 - (cy + 18)))
        g_kp = (float(239 - g_kp[0]), float(239 - g_kp[1]))
    else:
        d_kp = (float(cx + r), float(cy - 18))
        s_kp = (float(cx + r), float(cy + 18))

    el = Element(
        id="vis_mos",
        comp_type="nmos",
        bbox=(cx - r - 2, cy - r - 2, 2 * r + 4, 2 * r + 4),
        cx=float(cx),
        cy=float(cy),
        rotation="R180" if rot_deg == 180 else "R0",
        pins=[
            Pin(name="G", x=g_kp[0], y=g_kp[1], side="R" if rot_deg == 180 else "L", source="vision", conf=0.95),
            Pin(name="D", x=d_kp[0], y=d_kp[1], side="L" if rot_deg == 180 else "R", source="vision", conf=0.95),
            Pin(name="S", x=s_kp[0], y=s_kp[1], side="L" if rot_deg == 180 else "R", source="vision", conf=0.95),
        ],
        polarity=PolarityInfo(body_ring=[float(cx), float(cy), float(r), 3.0]),
    )
    return img, el


def test_visual_verifier_distinguishes_dual_gate_from_single_gate() -> None:
    # Dual-gate R0 -> promoted to nmos_dg with 4 snapped pins
    img_dg, el_dg = _draw_synthetic_mosfet(dual_gate=True, rot_deg=0)
    assert verify_dual_gate_mosfet(el_dg, img_dg) is True
    assert el_dg.comp_type == "nmos_dg"
    assert el_dg.rotation == "R0"
    by_name = {p.name: p for p in el_dg.pins}
    assert set(by_name) == {"D", "G2", "G1", "S"}
    assert by_name["G2"].y < by_name["G1"].y - 20.0
    assert by_name["D"].y < by_name["S"].y - 20.0

    # Dual-gate R180 -> promoted with R180 rotation (gates on right, D lower-left, S upper-left)
    img_180, el_180 = _draw_synthetic_mosfet(dual_gate=True, rot_deg=180)
    assert verify_dual_gate_mosfet(el_180, img_180) is True
    assert el_180.comp_type == "nmos_dg"
    assert el_180.rotation == "R180"

    # Negative control: single-gate NMOS must NOT be promoted to nmos_dg
    img_sg, el_sg = _draw_synthetic_mosfet(dual_gate=False, rot_deg=0)
    assert verify_dual_gate_mosfet(el_sg, img_sg) is False
    assert el_sg.comp_type == "nmos"


# ---------------------------------------------------------------------------
# 3. Stage 6 4-Pin Binding Never Steals Opposite-Quadrant Nets
# ---------------------------------------------------------------------------


def test_resolve_dual_gate_pins_never_shorts_unconnected_source_to_drain() -> None:
    ring = [100.0, 100.0, 50.0, 4.0]
    pins = [
        Pin(name="D", x=148.0, y=82.0, side="R", source="vision", conf=0.98),
        Pin(name="G2", x=52.0, y=82.0, side="L", source="vision", conf=0.98),
        Pin(name="G1", x=52.0, y=118.0, side="L", source="vision", conf=0.98),
        Pin(name="S", x=148.0, y=118.0, side="R", source="vision", conf=0.98),
    ]
    # Simulate Source having no Stage 5 touch while D, G2, G1 are connected
    touches = [
        PinTouch(x=148.0, y=82.0, net_name="VDD", port_name="D", side="R", from_keypoint=True),
        PinTouch(x=52.0, y=82.0, net_name="BIAS", port_name="G2", side="L", from_keypoint=True),
        PinTouch(x=52.0, y=118.0, net_name="RF_IN", port_name="G1", side="L", from_keypoint=True),
    ]
    assigned, rot = resolve_dual_gate_mosfet_pins(
        (100.0, 100.0), 100.0, touches, pins, lambda _: True, "R0", ring=ring
    )
    assert rot == "R0"
    assert assigned == {"D": "VDD", "G2": "BIAS", "G1": "RF_IN"}
    assert "S" not in assigned


# ---------------------------------------------------------------------------
# 4. Stage 8 SPICE Netlist, LTspice .asc/.asy Export, ERC & MNA Simulation
# ---------------------------------------------------------------------------


def _build_3sk40_rf_amp_schematic() -> SchematicModel:
    """Build a valid biased 3SK40 dual-gate RF amplifier schematic for SPICE, LTspice, ERC & MNA tests."""
    # Q1 (nmos_dg at (256, 160), R0): D=(352,192), G2=(256,192), G1=(256,224), S=(352,224)
    # Vdd (voltage at (480, 112), R0): +=(480,128), -=(480,208)
    # Vg2 (voltage at (128, 176), R0): +=(128,192), -=(128,272)
    # Vin (voltage at (64, 208), R0): +=(64,224), -=(64,304)
    # Rd (res at (336, 96), R0): 1=(352,112), 2=(352,192)
    # Rs (res at (336, 208), R0): 1=(352,224), 2=(352,304)
    comps = [
        ComponentModel(id="q1", refdes="Q1", type="nmos_dg", value="3SK40", model="3SK40", x=256, y=160, rotation="R0"),
        ComponentModel(id="rd", refdes="R1", type="res", value="1k", x=336, y=96, rotation="R0"),
        ComponentModel(id="rs", refdes="R2", type="res", value="220", x=336, y=208, rotation="R0"),
        ComponentModel(id="vdd", refdes="V1", type="voltage", value="12", x=480, y=112, rotation="R0"),
        ComponentModel(id="vg2", refdes="V2", type="voltage", value="3", x=128, y=176, rotation="R0"),
        ComponentModel(id="vin", refdes="V3", type="voltage", value="AC 1", x=64, y=208, rotation="R0"),
    ]
    wires = [
        WireModel(id="w1", x1=352, y1=112, x2=480, y2=112),
        WireModel(id="w2", x1=480, y1=112, x2=480, y2=128),
        WireModel(id="w3", x1=128, y1=192, x2=256, y2=192),
        WireModel(id="w4", x1=64, y1=224, x2=256, y2=224),
    ]
    labels = [
        NetLabelModel(id="l1", name="0", x=480, y=208),
        NetLabelModel(id="l2", name="0", x=128, y=272),
        NetLabelModel(id="l3", name="0", x=64, y=304),
        NetLabelModel(id="l4", name="0", x=352, y=304),
        NetLabelModel(id="l5", name="OUT", x=352, y=192),
    ]
    return SchematicModel(title="3SK40 RF Amp", components=comps, wires=wires, labels=labels)


def test_3sk40_spice_ltspice_erc_and_mna_simulation() -> None:
    assert "nmos_dg" in SYMBOL_LIBRARY
    sch = _build_3sk40_rf_amp_schematic()

    erc = run_erc(sch)
    assert erc.error_count == 0, f"Unexpected ERC errors: {erc.issues}"

    cir = generate_spice_netlist(sch)
    assert "XQ1 OUT " in cir and " 3SK40" in cir
    assert ".subckt 3SK40 D G2 G1 S" in cir

    asc = export_ltspice_asc(sch)
    asy_map = export_ltspice_asy_files(sch)
    assert "nmos_dg.asy" in asy_map
    assert "CIRCLE Normal 16 16 80 80" in asy_map["nmos_dg.asy"]
    assert "SYMBOL nmos_dg 256 160 R0" in asc
    assert "!.subckt 3SK40 D G2 G1 S\\n" in asc

    reimp = import_ltspice_asc(asc)
    re_q1 = next(c for c in reimp.components if c.refdes == "Q1")
    assert re_q1.type == "nmos_dg"
    assert re_q1.value == "3SK40"

    sim = run_simulation(SimulationRequest(schematic=sch, analysis="ac", ac_input_source="V3"))
    assert sim["success"] is True
    assert sim["op"]["converged"] is True
    v_out = sim["op"]["node_voltages"]["OUT"]
    assert 2.0 < v_out < 11.5, f"Expected active biased drain voltage, got {v_out}V"
    q1_row = next(r for r in sim["op"]["devices"] if r["refdes"] == "Q1")
    assert q1_row["type"] == "Dual-Gate NMOS"
    assert q1_row["current_ma"] > 0.5
    assert sim["ac"]["metrics"]["OUT"]["peak_db"] > 0.0


# ---------------------------------------------------------------------------
# 5. End-to-End Real Vintage Receiver Tile Regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tile_rel", "min_count", "expected_val"),
    [
        ("training/sources/tiles/images/yamaha_cr600_tr_008.png", 2, "3SK40"),
        ("training/sources/tiles/images/pioneer_sx626_tr_005.png", 1, "3SK45"),
        ("training/sources/tiles/images/toshiba_sa500_tr_001.png", 1, "3SK35-GR"),
        ("training/sources/tiles/images/yamaha_cr800_tr_002.png", 2, "3SK40"),
        ("training/sources/tiles/images/yamaha_cr1020_tr_003.png", 1, "3SK45"),
    ],
)
def test_real_vintage_tiles_recognize_4pin_dual_gate_mosfets(
    tile_rel: str,
    min_count: int,
    expected_val: str,
) -> None:
    from backend.recognition import recognize

    tp = Path(tile_rel)
    if not tp.exists():
        pytest.skip(f"Fixture missing: {tile_rel}")

    sch = recognize(tp.read_bytes(), filename=tp.name).schematic
    topo = extract_topology(sch)
    dgs = [c for c in sch.components if c.type == "nmos_dg"]
    assert len(dgs) >= min_count, f"Expected >= {min_count} nmos_dg in {tp.name}, found {dgs}"

    # Verify non-border-clipped dual-gate MOSFETs carry 4 distinct nets, R0, and the expected 3SK* part
    full_dgs = [c for c in dgs if len(set(topo.component_pin_nets.get(c.id, {}).values())) == 4]
    assert len(full_dgs) >= min_count, (
        f"Expected >= {min_count} fully 4-pin-wired nmos_dg in {tp.name}: "
        f"{[(c.id, c.refdes, c.value, topo.component_pin_nets.get(c.id)) for c in dgs]}"
    )
    for c in full_dgs:
        assert c.rotation == "R0", f"Expected R0 on {tp.name} {c.id}, got {c.rotation}"
        assert (c.value or "").upper() == expected_val.upper(), (
            f"Expected {expected_val} on {tp.name} {c.id}, got {c.value!r}"
        )

    # Extra topology check on Pioneer SX-626 Q1: Drain & Source connect cleanly across C25 and S grounds to GND
    if tp.name == "pioneer_sx626_tr_005.png":
        q1 = full_dgs[0]
        c25 = next((c for c in sch.components if c.refdes == "C25"), None)
        assert c25 is not None
        q1_nets = topo.component_pin_nets[q1.id]
        c25_nets = set(topo.component_pin_nets[c25.id].values())
        assert {q1_nets["D"], q1_nets["S"]} == c25_nets, (
            f"Q1 D/S ({q1_nets}) must bridge C25 ({c25_nets})"
        )
        assert q1_nets["S"] == "0", f"Q1.S / C25.2 must connect to GND ('0'), got {q1_nets}"
        assert any(
            l.name == "0" and abs(l.x - (c25.x + 16)) <= 32 and l.y > c25.y + 64
            for l in sch.labels
        ), f"Expected drawn GND label under C25 ({c25.x},{c25.y}), labels={sch.labels}"


def test_cap_body_mask_stops_at_thin_lead_neck_before_adjacent_junction_dot() -> None:
    """Capacitor plate expansion must stop at a thin lead neck and never swallow an adjacent junction dot."""
    from backend.recognition.wires.body_masks import _paint_two_pin_body
    from backend.recognition.wires.profiles import get_element_wire_profile

    solid_bin = np.zeros((160, 120), dtype=np.uint8)
    # Vertical capacitor centered at x=60, plates at y=46..54 and y=64..72 (width 40px)
    solid_bin[46:55, 40:81] = 255
    solid_bin[64:73, 40:81] = 255
    # Thin vertical leads (4px wide) above y=46 and below y=73
    solid_bin[20:46, 58:62] = 255
    solid_bin[73:140, 58:62] = 255
    # Horizontal T-wire + big junction dot at y=79..91 right below the 6px thin lead neck
    solid_bin[81:85, 25:65] = 255
    cv2.circle(solid_bin, (60, 84), 8, 255, -1)

    # Bbox slightly loose at bottom (by+bh=80, touching edge of the junction dot)
    cap_el = Element(
        id="c_test",
        comp_type="cap",
        bbox=(39, 39, 43, 41),  # y in [39..80]
        cx=60.5,
        cy=59.5,
        rotation="R0",
    )
    prof = get_element_wire_profile(cap_el)
    mask = _paint_two_pin_body(cap_el, solid_bin, False, stroke_w=4.5, pad_stroke=2, prof=prof)
    # Must cover both plates (46..72) while leaving the junction dot & T-wire (y>=79) completely uncovered!
    assert mask.y0 <= 46 and mask.y1 >= 73
    assert mask.y1 <= 76, f"Capacitor body mask swallowed adjacent junction dot: y1={mask.y1}"
