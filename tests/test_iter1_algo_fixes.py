"""Regression tests for Iteration 1 algorithmic fixes (Targets 1-4)."""
from __future__ import annotations

import cv2
import numpy as np

from backend.erc_validator import run_erc
from backend.models import ComponentModel, SchematicModel, WireModel
from backend.netlist import generate_spice_netlist
from backend.vector_decomp.external_ports import _is_gnd_hatch_77, detect_external_edge_ports
from backend.vector_decomp.graph_tracer import GraphTraceResult, PinTouch, _assign_2pin_along_world_axis
from backend.vector_decomp.ic_pin_extractor import (
    _clean_wide_dip_tb_symmetry,
    _fit_opamp_triangle_geom,
    extract_ic_pins_and_numbers,
)
from backend.vector_decomp.layers import (
    BackgroundLayer,
    ComponentsLayer,
    DetectedElement,
    LineLayer,
    TextLayer,
    label_circuit_from_layers,
)
from backend.vector_decomp.vectorizer import VectorGraph
from backend.vector_decomp.ocr_annotator import (
    AnnotatedTextToken,
    annotate_elements_with_ocr,
    classify_text_token,
)


def test_vintage_ocr_values_and_dc_callout_filtering():
    """Target 1: vintage cap formats, semiconductor lists, and DC voltage callout filtering."""
    cap_cases = [
        ("0.047", "47n"),
        ("Q.047", "47n"),
        ("0.022", "22n"),
        ("0.022D", "22n"),
        ("0.001", "1n"),
        ("0.0039", "3.9n"),
        ("100/6.3", "100u"),
        ("000/6.3", "100u"),
        ("47/50", "47u"),
    ]
    for raw, expected in cap_cases:
        info = classify_text_token(raw)
        assert info["role"] == "value", f"{raw} -> {info}"
        assert info["text"] == expected, f"{raw} expected {expected}, got {info}"

    # Vintage diode & multi-transistor headers
    slp = classify_text_token("SLP141×2")
    assert slp["role"] == "part_number", slp
    assert slp["comp_hint"] == "diode", slp
    assert "SLP141" in slp["text"], slp

    tr_multi = classify_text_token("2SC458C,D×3")
    assert tr_multi["role"] == "part_number", tr_multi
    assert tr_multi["comp_hint"] == "npn", tr_multi
    assert "2SC458" in tr_multi["text"], tr_multi

    # DC bias voltage callouts must be flagged as dc_voltage_callout / dc_voltage_note
    # and never attached as values to non-voltage components
    for v_raw in ("3.1V", "2.4V", "1.5V", "5.6V"):
        info = classify_text_token(v_raw)
        assert (info.get("extra") or {}).get("dc_voltage_callout") is True, f"{v_raw} -> {info}"
    for v_raw in ("-20V", "0.4", "0.6"):
        info = classify_text_token(v_raw)
        assert info["role"] not in ("value", "refdes"), f"DC callout {v_raw} misclassified as {info}"

    # Verify annotate_elements_with_ocr does NOT attach '3.1V' onto a nearby transistor/resistor
    q_el = DetectedElement(id="q1", comp_type="npn", bbox=(100, 100, 48, 48), cx=124.0, cy=124.0, rotation="R0")
    v_info = classify_text_token("3.1V")
    v_tok = AnnotatedTextToken(
        text=v_info["text"],
        raw_text="3.1V",
        role=v_info["role"],
        comp_hint=v_info["comp_hint"],
        parsed_value=v_info.get("parsed_value"),
        bbox=(152, 110, 36, 16),
        cx=170.0,
        cy=118.0,
        score=0.95,
    )
    annotate_elements_with_ocr([q_el], [v_tok])
    assert not q_el.value, f"DC voltage callout attached to transistor: {q_el.value!r}"


def test_no_placeholder_value_stamping_and_erc_spice_compatibility():
    """Target 1: unlabeled components get empty value='' (no fake defaults), while ERC & SPICE stay clean."""
    # Empty value must not emit ERC errors and SPICE netlist must still use simulation-time fallbacks
    sch = SchematicModel(
        components=[
            ComponentModel(id="c1", type="res", refdes="R1", value="", x=160, y=160, rotation="R0"),
            ComponentModel(id="c2", type="cap", refdes="C1", value="", x=320, y=160, rotation="R90"),
            ComponentModel(id="c3", type="npn", refdes="Q1", value="", x=480, y=160, rotation="R0"),
            ComponentModel(id="c4", type="gnd", refdes="GND1", value="", x=320, y=288, rotation="R0"),
        ],
        wires=[
            WireModel(id="w1", x1=208, y1=160, x2=320, y2=160),
            WireModel(id="w2", x1=320, y1=208, x2=320, y2=288),
        ],
    )
    erc_items = run_erc(sch)
    invalid_val_errors = [
        item for item in erc_items if getattr(item, "code", "") == "INVALID_VALUE" and getattr(item, "severity", "") == "error"
    ]
    assert not invalid_val_errors, f"Empty component value triggered ERC error: {invalid_val_errors}"

    netlist_txt = generate_spice_netlist(sch)
    assert "R1 " in netlist_txt
    assert "C1 " in netlist_txt

    # Verify label_circuit_from_layers never stamps hardcoded defaults onto unlabeled components
    gray = np.full((256, 256), 255, dtype=np.uint8)
    binary = np.zeros((256, 256), dtype=np.uint8)
    bg = BackgroundLayer(
        orig_gray=gray,
        orig_binary=binary,
        orig_bgr=None,
        clean_gray=gray.copy(),
        clean_binary=binary.copy(),
        clean_bgr=None,
        dotted_mask=np.zeros_like(binary),
        stroke_width=2.0,
    )
    tl = TextLayer(
        tokens=[],
        text_mask=np.zeros_like(binary),
        no_text_binary=binary.copy(),
        no_text_gray=gray.copy(),
        no_text_bgr=None,
    )
    el_r = DetectedElement(id="e1", comp_type="res", bbox=(40, 40, 40, 20), cx=60.0, cy=50.0, rotation="R0")
    el_q = DetectedElement(id="e2", comp_type="npn", bbox=(120, 40, 48, 48), cx=144.0, cy=64.0, rotation="R0")
    el_u = DetectedElement(id="e3", comp_type="opamp", bbox=(40, 120, 64, 64), cx=72.0, cy=152.0, rotation="R0")
    cl = ComponentsLayer(
        vector_graph=VectorGraph(width=256, height=256),
        elements=[el_r, el_q, el_u],
        grounds=[],
    )
    comp_models = [
        ComponentModel(id="c1", type="res", refdes="", value="", x=64, y=64, rotation="R0", annotations={"element_id": "e1"}),
        ComponentModel(id="c2", type="npn", refdes="", value="", x=144, y=64, rotation="R0", annotations={"element_id": "e2"}),
        ComponentModel(id="c3", type="opamp", refdes="", value="", x=64, y=160, rotation="R0", annotations={"element_id": "e3"}),
    ]
    line_layer = LineLayer(
        components=comp_models,
        comp_elements=[el_r, el_q, el_u],
        wires=[],
        junctions=[],
        labels=[],
        trace_result=GraphTraceResult(),
        grid_scale=1.0,
        offset_x=0.0,
        offset_y=0.0,
        px_to_sch=lambda x, y: (int(round(x)), int(round(y))),
    )
    labeled_comps, _, _, _ = label_circuit_from_layers(bg, tl, cl, line_layer, enable_ocr=False)
    for cm in labeled_comps:
        assert cm.value == "", f"Placeholder stamped on {cm.type}: {cm.value!r}"
        assert cm.model is None, f"Placeholder model stamped on {cm.type}: {cm.model!r}"


def test_unique_refdes_enforcement_in_ocr_annotator():
    """Target 1: annotate_elements_with_ocr must never assign duplicate RefDes to two components."""
    e1 = DetectedElement(id="r1", comp_type="res", bbox=(100, 100, 40, 20), cx=120.0, cy=110.0, rotation="R0")
    e2 = DetectedElement(id="r2", comp_type="res", bbox=(200, 100, 40, 20), cx=220.0, cy=110.0, rotation="R0")
    tok1 = AnnotatedTextToken(
        text="R101", raw_text="R101", role="refdes", comp_hint="res",
        bbox=(105, 75, 32, 16), cx=121.0, cy=83.0, score=0.95,
    )
    tok2 = AnnotatedTextToken(
        text="R101", raw_text="R101", role="refdes", comp_hint="res",
        bbox=(205, 75, 32, 16), cx=221.0, cy=83.0, score=0.80,
    )
    annotate_elements_with_ocr([e1, e2], [tok1, tok2])
    assigned = [e.refdes for e in (e1, e2) if e.refdes]
    assert len(assigned) == len(set(assigned)), f"Duplicate RefDes assigned: {assigned}"
    assert e1.refdes == "R101"


def test_gnd_hatch_77_rejection_and_interior_fake_ext_port_guards():
    """Target 2: GND '77' hatch strokes and large hollow interior squares must never become ext_ports."""
    gnd_boxes = [(300, 300, 26, 20)]
    assert _is_gnd_hatch_77("77", "PIN_77", 315.0, 320.0, gnd_boxes) is True
    assert _is_gnd_hatch_77("777", None, 310.0, 310.0, gnd_boxes) is True
    assert _is_gnd_hatch_77("77", "PIN_77", 900.0, 900.0, gnd_boxes) is False
    assert _is_gnd_hatch_77("12", "PIN_12", 315.0, 320.0, gnd_boxes) is False

    # Build a synthetic schematic image containing:
    #  - a 62x62 hollow interior square box (like ceramic filter CF102) at center (400, 400)
    #  - a tiny solid interior dot (r=5) at (260, 260)
    # Neither should be emitted as an external port!
    binary = np.zeros((800, 800), dtype=np.uint8)
    cv2.rectangle(binary, (370, 370), (432, 432), 255, 2)
    cv2.line(binary, (400, 300), (400, 370), 255, 2)
    cv2.line(binary, (400, 432), (400, 500), 255, 2)
    cv2.circle(binary, (260, 260), 5, 255, -1)
    cv2.line(binary, (200, 260), (320, 260), 255, 2)
    cv2.line(binary, (260, 200), (260, 320), 255, 2)
    gray = 255 - binary

    ports = detect_external_edge_ports(
        gray=gray,
        binary=binary,
        ocr_tokens=[],
        elements=[],
        dotted_mask=None,
    )
    for pt in ports:
        assert not (360 <= pt.center_x <= 442 and 360 <= pt.center_y <= 442), f"Fake ext_port on 62x62 filter box: {pt}"
        assert not (245 <= pt.center_x <= 275 and 245 <= pt.center_y <= 275), f"Fake ext_port on solid dot: {pt}"


def test_single_touch_2pin_does_not_self_short():
    """Target 3: a 2-pin passive touched on only ONE side must never self-short by copying net1 to net0."""
    el = DetectedElement(id="r102", comp_type="res", bbox=(100, 100, 40, 20), cx=120.0, cy=110.0, rotation="R0")
    p0 = {"name": "1", "x": 100.0, "y": 110.0}
    p1 = {"name": "2", "x": 140.0, "y": 110.0}
    # Touch ONLY on pos_side (+x side near pin 2)
    touches = [PinTouch(net_name="N005", x=142.0, y=110.0, dist=2, port_name="2", from_keypoint=True)]
    assigned = _assign_2pin_along_world_axis(el, p0, p1, touches, {})
    assert assigned.get("2") == "N005"
    assert assigned.get("1") != "N005", f"Single-touch 2-pin passive self-shorted: {assigned}"

    # Touch ONLY on neg_side (-x side near pin 1)
    touches_neg = [PinTouch(net_name="N007", x=98.0, y=110.0, dist=2, port_name="1", from_keypoint=True)]
    assigned_neg = _assign_2pin_along_world_axis(el, p0, p1, touches_neg, {})
    assert assigned_neg.get("1") == "N007"
    assert assigned_neg.get("2") != "N007", f"Single-touch 2-pin passive self-shorted: {assigned_neg}"


def test_wide_dip_tb_symmetry_suppresses_endwall_and_repairs_corner_pin():
    """Target 4: wide T/B DIPs drop phantom L/R end-wall leaks & repair missing corner pin 16 on T."""
    frame = (100, 200, 400, 100)  # aspect 4.0 > 2.2
    clean_bin = np.zeros((500, 600), dtype=np.uint8)

    # Case A: 8 OCR-verified B pins (1..8) + 1 un-OCR'd corner outlier on B + 7 T pins (9..15) + 1 phantom R leak
    leads_a = [
        {"side": "B", "x": 118.0, "y": 300.0, "ocr_pin": None, "pin": "", "connected": True},  # outlier
        {"side": "R", "x": 500.0, "y": 240.0, "ocr_pin": None, "pin": "", "connected": True},  # phantom R wall
    ]
    for idx, x in enumerate([160.0, 200.0, 240.0, 280.0, 320.0, 360.0, 400.0, 440.0], start=1):
        leads_a.append({"side": "B", "x": x, "y": 300.0, "ocr_pin": idx, "pin": str(idx), "connected": True})
    for pin_num, x in zip(range(15, 8, -1), [200.0, 240.0, 280.0, 320.0, 360.0, 400.0, 440.0]):
        leads_a.append({"side": "T", "x": x, "y": 200.0, "ocr_pin": pin_num, "pin": str(pin_num), "connected": True})

    cleaned_a = _clean_wide_dip_tb_symmetry(leads_a, frame, clean_bin)
    assert all(ld["side"] in ("T", "B") for ld in cleaned_a), "Phantom R end-wall lead survived!"
    assert sum(1 for ld in cleaned_a if ld["side"] == "B") == 8
    assert sum(1 for ld in cleaned_a if ld["side"] == "T") == 8
    t_pins = {ld.get("pin") for ld in cleaned_a if ld["side"] == "T"}
    assert "16" in t_pins, f"Missing corner pin 16 on T: {cleaned_a}"

    # Case B: exact 8 B pins (1..8) vs 7 T pins (9..15) — single missing left-corner NC pin 16
    leads_b = [ld for ld in leads_a if ld["side"] in ("T", "B") and ld["x"] >= 150.0]
    cleaned_b = _clean_wide_dip_tb_symmetry(leads_b, frame, clean_bin)
    assert sum(1 for ld in cleaned_b if ld["side"] == "B") == 8
    assert sum(1 for ld in cleaned_b if ld["side"] == "T") == 8
    assert any(ld["side"] == "T" and ld.get("pin") == "16" for ld in cleaned_b)


def test_opamp_apex_orientation_right_pointing():
    """Target 4: right-pointing op-amp triangle resolves apex='R' cleanly."""
    binary = np.zeros((400, 400), dtype=np.uint8)
    pts = np.array([[100, 100], [100, 260], [280, 180]], dtype=np.int32)
    cv2.polylines(binary, [pts], isClosed=True, color=255, thickness=3)
    _, _, _, apex_dir, _, _, _ = _fit_opamp_triangle_geom(binary, (96, 96, 190, 170))
    assert apex_dir == "R", f"Expected apex_dir='R', got {apex_dir!r}"

    # Also test a slightly clipped/wider right-pointing triangle where fallback runs
    binary_clip = binary.copy()
    binary_clip[172:188, 274:286] = 0  # small apex gap
    _, _, _, apex_dir2, _, _, _ = _fit_opamp_triangle_geom(binary_clip, (96, 96, 190, 170))
    assert apex_dir2 == "R", f"Expected clipped fallback apex_dir='R', got {apex_dir2!r}"


def test_opamp_hungarian_deduplicates_duplicate_pin_tokens():
    """Target 4: duplicate OCR tokens for the same pin ('5') must never cause adjacent pin swap (Q302 1 & 5)."""
    # Draw crisp right-pointing op-amp with 7 leads matching Q302 geometry (L: 2,3; T: 4; R: 6; B: 1,5,7)
    binary = np.zeros((400, 400), dtype=np.uint8)
    pts = np.array([[100, 100], [100, 260], [290, 180]], dtype=np.int32)
    cv2.polylines(binary, [pts], isClosed=True, color=255, thickness=3)
    # Base L leads (2, 3)
    cv2.line(binary, (50, 130), (100, 130), 255, 2)
    cv2.line(binary, (50, 230), (100, 230), 255, 2)
    # Apex R lead (6)
    cv2.line(binary, (290, 180), (340, 180), 255, 2)
    # Top sloped wall lead (4) at x=240, y=159
    cv2.line(binary, (240, 110), (240, 159), 255, 2)
    # Bottom sloped wall leads (1 at x=150, 5 at x=200, 7 at x=245)
    cv2.line(binary, (150, 239), (150, 295), 255, 2)
    cv2.line(binary, (200, 218), (200, 295), 255, 2)
    cv2.line(binary, (245, 199), (245, 295), 255, 2)
    gray = 255 - binary

    el = DetectedElement(id="q302", comp_type="opamp2", bbox=(94, 94, 204, 174), cx=196.0, cy=181.0, rotation="R0")
    # Provide OCR tokens where '5' is duplicated 1.5px apart (the exact Q302 bug!) and '1' is 38px from B0
    ocr_toks = [
        AnnotatedTextToken(text="2", raw_text="2", role="other", bbox=(70, 110, 14, 18), cx=77.0, cy=119.0, score=0.95),
        AnnotatedTextToken(text="3", raw_text="3", role="other", bbox=(70, 235, 14, 18), cx=77.0, cy=244.0, score=0.95),
        AnnotatedTextToken(text="4", raw_text="4", role="other", bbox=(222, 125, 14, 18), cx=229.0, cy=134.0, score=0.95),
        AnnotatedTextToken(text="6", raw_text="6", role="other", bbox=(296, 155, 14, 18), cx=303.0, cy=164.0, score=0.95),
        AnnotatedTextToken(text="1", raw_text="1", role="other", bbox=(122, 260, 14, 18), cx=129.0, cy=269.0, score=0.95),
        AnnotatedTextToken(text="5", raw_text="5", role="other", bbox=(173, 244, 14, 18), cx=180.0, cy=253.0, score=0.95),
        AnnotatedTextToken(text="5", raw_text="5", role="other", bbox=(174, 245, 14, 18), cx=181.5, cy=254.5, score=0.95),
        AnnotatedTextToken(text="7", raw_text="7", role="other", bbox=(222, 218, 14, 18), cx=229.0, cy=227.0, score=0.95),
    ]
    _, pins = extract_ic_pins_and_numbers(gray, binary, el, ocr_tokens=ocr_toks, snap_bbox=False)
    b_pins = sorted([p for p in pins if p["side"] == "B"], key=lambda p: p["x"])
    assert [p["pin"] for p in b_pins] == ["1", "5", "7"], f"Bottom op-amp pins swapped: {b_pins}"
