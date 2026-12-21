"""Targeted unit & regression tests for:
1. 3-pin ceramic crystal filter rescue (`Z101 10.7MM` / `Z102` style), 2-pin vs 3-pin
   pixel terminal verification (`T103` vs `F1/F2/F3/CF103/CF104`), Pass-2 text-remover
   giant-symbol guard, and crystal RefDes/frequency OCR (`GF104 -> CF104`, `10.7 MM`).
2. Inline-collector / inline-emitter transistor geometry (`BL CR ED`, `BL CU ER`,
   `BL CR ER`, `BR CL ED`, `BL CD ER`), 8-transform rotational invariance, polarity-flip
   pin preservation, LTspice `.asc`/`.asy` export, and real Toshiba SA-725 E2E checks.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
from backend.models import CVOptions, ComponentModel, SchematicModel, WireModel
from backend.netlist import extract_topology
from backend.ocr.classify import classify_text_token
from backend.vector_decomp.graph_tracer import TraceSegment
from backend.vector_decomp.layers import _update_component_type_preserving_pins
from backend.vector_decomp.ocr_recall_config import OCRRecallConfig
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.text_remover import (
    TextRemovalBox,
    _box_overlaps_any_pass1,
    should_erase_box,
)
from backend.vector_decomp.transistor_pins import (
    detect_inline_transistor_pins,
    rotation_preserving_roles,
)
from backend.vintage_library import (
    build_inline_transistor_custom_pins,
    get_component_world_bbox,
    get_component_world_pins,
    get_world_pins,
    is_inline_transistor,
    transform_side,
)
from backend.vision_model.fusion import (
    _rescue_3pin_piezo_crystals_pixel,
    _verify_crystal_terminals_pixel,
)

TOSHIBA_PATH = Path(__file__).resolve().parent.parent / "schematics" / "toshiba_sa725.jpg"
VAL_XTAL_001 = Path(__file__).resolve().parent.parent / "training" / "tiles_1000" / "images" / "toshiba_sa725_val_001_xtal.png"


def _side_of(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "R" if dx > 0 else "L"
    return "D" if dy > 0 else "U"


def _pred_sides(comp: ComponentModel) -> dict[str, str]:
    pins = get_component_world_pins(comp)
    bb = get_component_world_bbox(comp)
    assert bb is not None
    cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
    role_map = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
    return {role_map[p["name"]]: _side_of(p["x"] - cx, p["y"] - cy) for p in pins}


def _draw_3pin_piezo_filter(h: int = 360, w: int = 360, rotate_ccw: int = 0) -> np.ndarray:
    """Draw a clean synthetic Z101-style 3-pin ceramic crystal filter (`┴ ┴ / [ ] / ┬`)."""
    bin_img = np.zeros((h, w), dtype=np.uint8)
    # Top horizontal signal wires turning down into two top T-electrodes
    cv2.line(bin_img, (40, 120), (140, 120), 255, 4)
    cv2.line(bin_img, (140, 120), (140, 146), 255, 4)
    cv2.line(bin_img, (120, 146), (162, 146), 255, 5)  # left top plate

    cv2.line(bin_img, (220, 120), (320, 120), 255, 4)
    cv2.line(bin_img, (220, 120), (220, 146), 255, 4)
    cv2.line(bin_img, (198, 146), (240, 146), 255, 5)  # right top plate

    # Floating hollow horizontal rectangular piezo slab (white gap above & below!)
    cv2.rectangle(bin_img, (124, 162), (236, 200), 255, 4)

    # Bottom centered T-electrode going down to ground
    cv2.line(bin_img, (156, 216), (204, 216), 255, 5)
    cv2.line(bin_img, (180, 216), (180, 274), 255, 4)
    cv2.line(bin_img, (158, 274), (202, 274), 255, 4)

    if rotate_ccw == 90:
        return cv2.rotate(bin_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rotate_ccw == 180:
        return cv2.rotate(bin_img, cv2.ROTATE_180)
    if rotate_ccw == 270:
        return cv2.rotate(bin_img, cv2.ROTATE_90_CLOCKWISE)
    return bin_img


# ---------------------------------------------------------------------------
# 1. Crystal rescue, 2/3-pin verification, text-remover guard, and OCR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rot_ccw,exp_rot", [(0, "R0"), (180, "R180"), (90, "R270"), (270, "R90")])
def test_rescue_3pin_piezo_crystal_all_orientations_and_cap_eviction(rot_ccw, exp_rot):
    """Floating hollow piezo slab + 2 split T-electrodes + 1 GND T-electrode rescues 3-pin crystal and evicts fake plate cap."""
    bin_img = _draw_3pin_piezo_filter(360, 360, rotate_ccw=rot_ccw)
    elements: list[DetectedElement] = []
    if rot_ccw == 0:
        # Simulate YOLO misdetecting the right top electrode plate as a vertical `cap` (exact Z101 failure!)
        elements.append(
            DetectedElement(
                id="vis_cap_fp",
                comp_type="cap",
                bbox=(194, 136, 52, 34),
                cx=220.0,
                cy=153.0,
                rotation="R0",
                confidence=0.58,
            )
        )
    n_rescued = _rescue_3pin_piezo_crystals_pixel(bin_img, elements, stroke_w=4.0)
    assert n_rescued == 1
    assert len(elements) == 1
    xtal = elements[0]
    assert xtal.comp_type == "crystal"
    assert xtal.rotation == exp_rot
    assert xtal.annotations.get("crystal_terminals") == 3
    pnames = {p["name"] for p in xtal.ports}
    assert pnames == {"p0", "p1", "gnd"}


def test_verify_crystal_terminals_demotes_2pin_quartz_and_promotes_3pin_filter():
    """Pixel lead check demotes 2-pin quartz with hallucinated gnd kpt (T103) and promotes 3-pin filter with weak gnd kpt (F2/CF104)."""
    # Case A: Horizontal 2-pin quartz crystal (`—|[ ]|—`) with NO top/bottom leads, but hallucinated `gnd` kpt
    q_bin = np.zeros((240, 320), dtype=np.uint8)
    cv2.line(q_bin, (30, 120), (110, 120), 255, 4)     # left lead
    cv2.line(q_bin, (110, 90), (110, 150), 255, 5)     # left plate
    cv2.rectangle(q_bin, (128, 92), (172, 148), 255, 4)  # quartz slab
    cv2.line(q_bin, (190, 90), (190, 150), 255, 5)     # right plate
    cv2.line(q_bin, (190, 120), (280, 120), 255, 4)    # right lead

    t103 = DetectedElement(
        id="t103",
        comp_type="crystal",
        bbox=(95, 80, 110, 80),
        cx=150.0,
        cy=120.0,
        rotation="R0",
        confidence=0.65,
        ports=[
            {"name": "p0", "x": 108.0, "y": 120.0, "conf": 0.98, "side": "L"},
            {"name": "p1", "x": 192.0, "y": 120.0, "conf": 0.98, "side": "R"},
            {"name": "gnd", "x": 150.0, "y": 156.0, "conf": 0.85, "side": "B"},
        ],
        annotations={"crystal_terminals": 3},
        vector_evidence={"crystal_terminals": 3},
    )
    _verify_crystal_terminals_pixel(q_bin, [t103], stroke_w=4.0)
    assert t103.annotations["crystal_terminals"] == 2
    assert t103.rotation == "R270"
    assert all(p["name"] != "gnd" for p in t103.ports)

    # Case B: 3-pin ceramic filter box (Pioneer F2/F3 / Yamaha CF104 style) where YOLO `gnd` kpt fell to 0.09
    f_bin = np.zeros((280, 280), dtype=np.uint8)
    cv2.rectangle(f_bin, (100, 90), (180, 170), 255, 4)
    cv2.line(f_bin, (30, 125), (100, 125), 255, 4)     # left lead
    cv2.line(f_bin, (180, 125), (250, 125), 255, 4)    # right lead
    cv2.line(f_bin, (140, 170), (140, 235), 255, 4)    # bottom GND lead

    f2 = DetectedElement(
        id="f2",
        comp_type="crystal",
        bbox=(94, 86, 92, 88),
        cx=140.0,
        cy=130.0,
        rotation="R270",
        confidence=0.72,
        ports=[
            {"name": "p0", "x": 100.0, "y": 125.0, "conf": 0.98, "side": "L"},
            {"name": "p1", "x": 180.0, "y": 125.0, "conf": 0.98, "side": "R"},
        ],
        annotations={
            "crystal_terminals": 2,
            "crystal_raw_gnd_kp": {"x": 140.0, "y": 172.0, "conf": 0.09},
        },
        vector_evidence={"crystal_terminals": 2},
    )
    _verify_crystal_terminals_pixel(f_bin, [f2], stroke_w=4.0)
    assert f2.annotations["crystal_terminals"] == 3
    assert f2.rotation == "R0"
    assert any(p["name"] == "gnd" and p["side"] == "B" for p in f2.ports)


def test_pass2_text_remover_blocks_giant_symbol_hallucination_over_crystals():
    """Pass-2 giant 282x165 'MH' hallucination grazing 'F3' must NOT inherit overlaps_pass1 or erase crystals."""
    p1_boxes = [(39, 311, 99, 369), (204, 315, 264, 372)]
    assert _box_overlaps_any_pass1(3, 361, 285, 526, p1_boxes) is False

    giant_mh = TextRemovalBox(
        x0=3,
        y0=361,
        x1=285,
        y1=526,
        raw_text="MH",
        score=0.90,
        det_conf=0.45,
        direction="H",
        source="pass2_yolo",
        is_prose=False,
        is_red_ink=False,
        has_domain_token=False,
        domain_roles=(),
        has_hinted_value=False,
        overlaps_pass1=False,
    )
    ok, _ = should_erase_box(giant_mh, 1088, 1088, OCRRecallConfig(), stroke_w=4.0, is_pass2=True, med_char_h=42.0)
    assert ok is False

    # Genuine Pass-2 domain RefDes still erases cleanly
    real_ref = TextRemovalBox(
        x0=200,
        y0=310,
        x1=265,
        y1=355,
        raw_text="F3",
        score=0.95,
        det_conf=0.48,
        direction="H",
        source="pass2_yolo",
        has_domain_token=True,
        domain_roles=("refdes",),
    )
    ok_ref, _ = should_erase_box(real_ref, 1088, 1088, OCRRecallConfig(), stroke_w=4.0, is_pass2=True, med_char_h=42.0)
    assert ok_ref is True


def test_crystal_ocr_classification_repairs_gf_and_frequencies():
    """Verify crystal RefDes (incl. GF104->CF104) and ceramic filter frequency tokens classify cleanly."""
    assert classify_text_token("GF104")["text"] == "CF104"
    assert classify_text_token("GF104")["role"] == "refdes"
    assert classify_text_token("GF104")["comp_hint"] == "crystal"
    for raw, exp in (("10.7MM", "10.7MHz"), ("10.7 MM", "10.7MHz"), ("455KC", "455kHz"), ("455 kHz", "455kHz")):
        info = classify_text_token(raw)
        assert info["role"] == "value" and info["comp_hint"] == "crystal" and info["text"] == exp


# ---------------------------------------------------------------------------
# 2. Inline-collector / inline-emitter (`BL CR ED`) transistors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctype", ["npn", "pnp", "njf", "pjf"])
@pytest.mark.parametrize("rot", ["R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270"])
@pytest.mark.parametrize("inl_c,inl_e", [(True, False), (False, True), (True, True)])
def test_inline_transistor_geometry_strict_sides_all_8_rotations(ctype, rot, inl_c, inl_e):
    """Inline-C/E custom pins keep exact cardinal sides across all 8 LTspice transforms and transform_side matches."""
    cpins, cbbox = build_inline_transistor_custom_pins(ctype, inline_c=inl_c, inline_e=inl_e)
    comp = ComponentModel(
        id="q1",
        refdes="Q1",
        type=ctype,
        x=320,
        y=320,
        rotation=rot,
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations={"bjt_inline_c": inl_c, "bjt_inline_e": inl_e},
    )
    assert is_inline_transistor(comp)
    sides = _pred_sides(comp)
    wpins = get_component_world_pins(comp)
    side_to_card = {"T": "U", "B": "D", "L": "L", "R": "R"}
    opp = {"L": "R", "R": "L", "U": "D", "D": "U"}
    role_map = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}

    for wp in wpins:
        assert wp["x"] % 16 == 0 and wp["y"] % 16 == 0
        r = role_map[wp["name"]]
        assert side_to_card[wp["side"]] == sides[r], f"{ctype} {rot} ({inl_c},{inl_e}) {wp} vs {sides}"

    if inl_c:
        assert sides["C"] == opp[sides["B"]]
    else:
        assert sides["C"] not in (sides["B"], opp[sides["B"]])
    if inl_e:
        assert sides["E"] == opp[sides["B"]]
    else:
        assert sides["E"] not in (sides["B"], opp[sides["B"]])


def test_detect_inline_transistor_pins_rules_and_overhead_rail_guard():
    """Detect BL CR ED, BL CU ER, BL CR ER while keeping canonical transistors (even with overhead bus or short E stub) stock."""
    def _touch(x, y, net):
        return SimpleNamespace(x=x, y=y, net_name=net, port_name=None, from_keypoint=False)

    def _seg(orient, x1, y1, x2, y2, net):
        return TraceSegment(id=0, orient=orient, x1=x1, y1=y1, x2=x2, y2=y2, hw=2.0, net_name=net)

    center = (500.0, 500.0)
    size = 160.0
    ring = (500.0, 500.0, 74.0, 6.0)
    pin_nets = {"B": "NB", "C": "NC", "E": "NE"}

    # 1. BL CR ED (Toshiba Q101 style): C leaves right (H) at -0.90r, E goes down 15px into R105 + branches right
    touches = [_touch(410, 500, "NB"), _touch(562, 434, "NC"), _touch(555, 574, "NE")]
    segs = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("H", 562, 434, 740, 434, "NC"),
        _seg("V", 555, 574, 555, 592, "NE"),  # 18px vertical stub to R105
        _seg("H", 555, 585, 650, 585, "NE"),  # bypass cap branch
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches, segs, ring=ring) == (True, False)

    # 2. Canonical BL CU ED with an overhead horizontal supply rail passing across the top of the transistor!
    segs_bus = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("H", 300, 434, 740, 434, "NC"),  # crosses over x=500 onto Base side -> NOT inline!
        _seg("V", 555, 574, 555, 660, "NE"),
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches, segs_bus, ring=ring) == (False, False)

    # 3. BL CU ER (inline emitter only)
    segs_e = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("V", 562, 320, 562, 434, "NC"),
        _seg("H", 555, 570, 690, 570, "NE"),
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches, segs_e, ring=ring) == (False, True)

    # 4. BL CR ER (both C and E inline right, e.g. Toshiba SA-304 TR03)
    segs_ce = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("H", 562, 434, 720, 434, "NC"),
        _seg("H", 555, 570, 690, 570, "NE"),
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches, segs_ce, ring=ring) == (True, True)

    # 5. Canonical BL CD EU / BR CU ED with tight 90-deg elbow OUTSIDE circle pole (> 1.05r, e.g. Yamaha TR115/TR110) -> MUST NOT trigger inline!
    touches_elbow = [_touch(410, 500, "NB"), _touch(548, 412, "NC"), _touch(555, 574, "NE")]
    segs_elbow = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("H", 545, 404, 650, 404, "NC"),  # y = -1.30r (outside circle top pole!) at x = +0.61r -> canonical elbow!
        _seg("V", 555, 574, 555, 660, "NE"),
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches_elbow, segs_elbow, ring=ring) == (False, False)

    # 6. Direct component abutment inline collector (no intermediate wire seg, outer touch at (+1.20r, -0.50r), e.g. Yamaha TR1 -> R1)
    touches_abut = [_touch(410, 500, "NB"), _touch(589, 463, "NC"), _touch(535, 592, "NE")]
    segs_abut = [
        _seg("H", 260, 500, 410, 500, "NB"),
        _seg("V", 535, 592, 535, 680, "NE"),
    ]
    assert detect_inline_transistor_pins("npn", "R0", center, size, pin_nets, touches_abut, segs_abut, ring=ring) == (True, False)


def test_inline_bjt_polarity_flip_and_ltspice_export():
    """Flipping an inline npn R0 -> pnp M180 keeps all 3 world pins identical; LTspice exports native npn + bridge wire."""
    cpins, cbbox = build_inline_transistor_custom_pins("npn", inline_c=True, inline_e=False)
    comp = ComponentModel(
        id="c1",
        refdes="Q101",
        type="npn",
        value="2SC1923",
        model="2SC1923",
        x=320,
        y=320,
        rotation="R0",
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations={"bjt_inline_c": True, "bjt_inline_e": False},
    )
    before_pins = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(comp)}
    assert before_pins == {"B": (320, 368), "C": (416, 336), "E": (384, 416)}

    # Verify LTspice export uses native `SYMBOL npn` + bridge wires (NO bogus .asy block!)
    sch = SchematicModel(
        components=[comp],
        wires=[
            WireModel(id="w1", x1=256, y1=368, x2=320, y2=368),
            WireModel(id="w2", x1=416, y1=336, x2=512, y2=336),
            WireModel(id="w3", x1=384, y1=416, x2=384, y2=480),
        ],
    )
    asc = export_ltspice_asc(sch)
    asy = export_ltspice_asy_files(sch)
    assert "SYMBOL npn 320 320 R0" in asc
    assert "WIRE 384 320 384 336" in asc and "WIRE 384 336 416 336" in asc
    assert asy == {}

    # Now flip npn -> pnp via _update_component_type_preserving_pins: every pin stays pinned!
    new_rot = rotation_preserving_roles("npn", "R0", "pnp")
    assert new_rot == "M180"
    _update_component_type_preserving_pins(comp, "pnp", new_rot)
    after_pins = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(comp)}
    assert comp.type == "pnp" and comp.rotation == "M180"
    assert after_pins == before_pins
    assert _pred_sides(comp) == {"B": "L", "C": "R", "E": "D"}


@pytest.mark.skipif(not TOSHIBA_PATH.is_file(), reason="Toshiba SA-725 schematic not present")
def test_toshiba_sa725_z101_tight_crop_and_q101_inline_collector_e2e():
    """Regression test for user screenshot region: tight crop of R101 + Z101 10.7MM + Q101 inline collector."""
    img = cv2.imread(str(TOSHIBA_PATH), cv2.IMREAD_COLOR)
    assert img is not None

    # 1. Tight crop around R101 + Z101 10.7MM + R103 (where YOLO alone misses Z101 and predicts vertical cap!)
    sub = img[1500:2250, 4450:5150]
    res = extract_schematic_from_gif(cv2.imencode(".png", sub)[1].tobytes(), filename="z101_tight.png", options=CVOptions())
    sch = res["schematic"]
    topo = extract_topology(sch)

    xtals = [c for c in sch.components if c.type == "crystal"]
    assert len(xtals) == 1, f"Expected Z101 3-pin crystal rescued on tight crop, got {[c.type for c in sch.components]}"
    z101 = xtals[0]
    assert z101.refdes == "Z101"
    assert z101.value == "10.7MHz"
    assert z101.rotation == "R0"
    assert len(z101.custom_pins or ()) == 3
    z_nets = topo.component_pin_nets.get(z101.id, {})
    assert set(z_nets.keys()) == {"1", "2", "GND"}
    assert z_nets["GND"] == "0"
    assert z_nets["1"] != z_nets["2"] and z_nets["1"] != "0" and z_nets["2"] != "0"
    # Verify R101 is NOT truncated to R1 and wires cleanly into Z101 pin 1
    r101 = next((c for c in sch.components if c.type == "res" and c.refdes == "R101"), None)
    assert r101 is not None and r101.value == "1k"
    assert z_nets["1"] in topo.component_pin_nets.get(r101.id, {}).values()
    assert not any(c.type == "cap" for c in sch.components), "False plate capacitor was not evicted"

    # 2. Full val_001_xtal region (Z101 + Q101 inline-collector BL CR ED)
    val1 = img[900:2244, 4500:5844]
    res_v = extract_schematic_from_gif(cv2.imencode(".png", val1)[1].tobytes(), filename="toshiba_val1.png", options=CVOptions())
    sch_v = res_v["schematic"]
    q101 = next((c for c in sch_v.components if c.type == "npn"), None)
    assert q101 is not None
    assert is_inline_transistor(q101)
    assert _pred_sides(q101) == {"B": "L", "C": "R", "E": "D"}
