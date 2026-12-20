"""Regression tests for Iteration 3 algorithmic fixes (Targets 1-3)."""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import _preprocess_vintage_image, extract_schematic_from_gif
from backend.models import CVOptions
from backend.netlist import extract_topology
from backend.vector_decomp.graph_tracer import (
    _build_component_body_masks,
    _extract_runs_from_axis_mask,
    trace_pin_connectivity,
)
from backend.vector_decomp.ic_pin_extractor import (
    enrich_ic_elements_with_pins,
    extract_ic_pins_and_numbers,
)
from backend.vector_decomp.ocr_annotator import (
    AnnotatedTextToken,
    _extract_tokens_from_raw_box,
    annotate_elements_with_ocr,
    classify_text_token,
)
from backend.vector_decomp.schema import DetectedElement, VecCircle
from backend.vector_decomp.vectorizer import VectorGraph
from backend.vector_decomp.wire_repair import build_dotted_dashed_outline_mask
from backend.vintage_library import normalize_vintage_value
from backend.vision_model.fusion import _crystal_has_physical_gnd_lead, _vision_det_to_element
from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint


def _make_nn_ic_pin(px: float, py: float, ex: float, ey: float, conf: float = 0.90) -> VisionDetection:
    x0 = int(round(min(px, ex) - 8))
    y0 = int(round(min(py, ey) - 8))
    bw = max(16, int(round(abs(px - ex) + 16)))
    bh = max(16, int(round(abs(py - ey) + 16)))
    return VisionDetection(
        class_id=CLASS_TO_ID["ic_pin"],
        comp_type="ic_pin",
        bbox=(x0, y0, bw, bh),
        cx=float(px),
        cy=float(py),
        confidence=float(conf),
        keypoints=[
            VisionKeypoint(name="pin_pt", x=float(px), y=float(py), conf=float(conf)),
            VisionKeypoint(name="ext_pt", x=float(ex), y=float(ey), conf=float(conf)),
        ],
    )


def test_triangular_multi_pin_ic_promotion_and_rect_dip_preservation():
    """Target 1: 16-pin triangular `15:ic` (TA-7054P style) promotes to ic_shape='triangle' leaving neighbor C307 untouched; rect DIP stays rect."""
    # Case A: 16-pin right-pointing triangular IC (like Toshiba TA-7054P) with 8 top-slant & 8 bottom-slant pins
    h, w = 640, 760
    clean_bin = np.zeros((h, w), dtype=np.uint8)
    v_top = (120, 100)
    v_bot = (120, 500)
    v_apex = (600, 300)
    tri_pts = np.array([v_top, v_bot, v_apex], dtype=np.int32)
    cv2.polylines(clean_bin, [tri_pts], isClosed=True, color=255, thickness=4)

    # Draw 8 vertical exiting leads along the top slant and 8 along the bottom slant
    nn_pins = []
    for k in range(8):
        t = 0.10 + k * (0.76 / 7.0)
        lx = int(round(v_top[0] + t * (v_apex[0] - v_top[0])))
        ty = int(round(v_top[1] + t * (v_apex[1] - v_top[1])))
        by = int(round(v_bot[1] + t * (v_apex[1] - v_bot[1])))
        cv2.line(clean_bin, (lx, ty), (lx, ty - 55), 255, 3)
        cv2.line(clean_bin, (lx, by), (lx, by + 55), 255, 3)
        # Provide only partial NN pins (5 top + 5 bottom) to also verify triangular hybrid completion
        if k < 5:
            nn_pins.append(_make_nn_ic_pin(lx, ty, lx, ty - 24))
            nn_pins.append(_make_nn_ic_pin(lx, by, lx, by + 24))
    gray = 255 - clean_bin

    tri_ic = DetectedElement(
        id="vis_ta7054",
        comp_type="ic",
        bbox=(120, 100, 480, 400),
        cx=360.0,
        cy=300.0,
        rotation="R0",
    )
    # Neighbor capacitor C307 sitting in the upper-right empty corner of the bbox (outside the triangle!)
    c307 = DetectedElement(
        id="vis_c307",
        comp_type="polcap",
        bbox=(510, 120, 44, 48),
        cx=532.0,
        cy=144.0,
        rotation="R0",
    )
    elements = [tri_ic, c307]
    enrich_ic_elements_with_pins(gray, clean_bin, elements, [], vision_ic_pins=nn_pins)

    assert tri_ic.comp_type == "ic", "Triangular multi-pin IC must preserve comp_type='ic'"
    assert tri_ic.annotations.get("ic_shape") == "triangle"
    assert tri_ic.annotations.get("apex_dir") == "R"
    assert len(tri_ic.annotations.get("tri_vertices") or []) == 3
    assert len(tri_ic.annotations.get("ic_pins") or []) == 16

    # Body mask must use the triangle polygon, leaving C307's center strictly unmasked
    body_mask, _, _ = _build_component_body_masks(
        h, w, [tri_ic], [], VectorGraph(width=w, height=h), clean_bin, 3.0
    )
    assert body_mask[144, 532] == 0, "Triangular IC body mask swallowed neighbor C307!"
    assert body_mask[300, 300] > 0, "Triangular IC interior should be masked"

    # Case B: Rectangular 16-pin DIP must NEVER flip to triangle
    dip_bin = np.zeros((420, 640), dtype=np.uint8)
    cv2.rectangle(dip_bin, (120, 150), (520, 250), 255, 3)
    dip_nn = []
    for k in range(8):
        lx = 150 + k * 48
        cv2.line(dip_bin, (lx, 150), (lx, 95), 255, 3)
        cv2.line(dip_bin, (lx, 250), (lx, 305), 255, 3)
        dip_nn.append(_make_nn_ic_pin(lx, 150, lx, 125))
        dip_nn.append(_make_nn_ic_pin(lx, 250, lx, 275))
    dip_el = DetectedElement(id="vis_dip", comp_type="ic", bbox=(120, 150, 400, 100), cx=320.0, cy=200.0, rotation="R0")
    enrich_ic_elements_with_pins(255 - dip_bin, dip_bin, [dip_el], [], vision_ic_pins=dip_nn)
    assert dip_el.annotations.get("ic_shape") != "triangle", "Rectangular DIP falsely flipped to triangle!"
    assert len(dip_el.annotations.get("ic_pins") or []) == 16


def test_phantom_ic_pin_pruning_and_opamp_apex_verification():
    """Target 1: prune hallucinated un-wired apex pins, deep-interior/inset text pins, and keep YOLO op-amp apex orientation."""
    # Case A: Triangular op-amp with 6 real pins + 1 hallucinated un-wired apex pin (like yamaha_cr1020 IC101)
    clean_bin = np.zeros((460, 520), dtype=np.uint8)
    tri = np.array([[100, 100], [100, 340], [340, 220]], dtype=np.int32)
    cv2.polylines(clean_bin, [tri], isClosed=True, color=255, thickness=4)
    # 2 real left-base wires, 2 top-slant wires, 2 bottom-slant wires — NO wire exiting right apex (340, 220)!
    real_coords = [
        (100, 170, 50, 170),
        (100, 270, 50, 270),
        (180, 140, 180, 85),
        (260, 180, 260, 125),
        (180, 300, 180, 355),
        (260, 260, 260, 315),
    ]
    nn_pins = []
    for px, py, ex, ey in real_coords:
        cv2.line(clean_bin, (px, py), (ex, ey), 255, 3)
        nn_pins.append(_make_nn_ic_pin(px, py, (px + ex) / 2.0, (py + ey) / 2.0, conf=0.88))
    # Hallucinated apex pin right at (340, 220) with NO black exiting wire beyond x=340!
    nn_pins.append(_make_nn_ic_pin(340, 220, 365, 220, conf=0.52))
    op_el = DetectedElement(id="ic101", comp_type="opamp2", bbox=(100, 100, 240, 240), cx=220.0, cy=220.0, rotation="R0")
    _, pins = extract_ic_pins_and_numbers(255 - clean_bin, clean_bin, op_el, [], vision_ic_pins=nn_pins)
    assert len(pins) == 6, f"Hallucinated un-wired apex pin survived: got {len(pins)} pins ({pins})"
    assert all(p["side"] != "R" for p in pins)

    # Case B: Compact square IC with 5 real pins + 1 deep-interior phantom + 1 un-wired unnumbered side phantom
    sq_bin = np.zeros((420, 420), dtype=np.uint8)
    cv2.rectangle(sq_bin, (130, 130), (270, 270), 255, 3)
    sq_wires = [
        (130, 165, 80, 165),
        (130, 235, 80, 235),
        (270, 165, 320, 165),
        (270, 235, 320, 235),
        (200, 270, 200, 320),
    ]
    sq_nn = []
    for px, py, ex, ey in sq_wires:
        cv2.line(sq_bin, (px, py), (ex, ey), 255, 3)
        sq_nn.append(_make_nn_ic_pin(px, py, (px + ex) / 2.0, (py + ey) / 2.0, conf=0.85))
    # Deep interior phantom (like internal op-amp triangle vertex inside TA7061AP Q6)
    sq_nn.append(_make_nn_ic_pin(200, 200, 215, 200, conf=0.45))
    # Un-wired phantom right-wall middle pin (no ink, no OCR digit)
    sq_nn.append(_make_nn_ic_pin(270, 200, 295, 200, conf=0.40))
    sq_el = DetectedElement(id="q6", comp_type="ic", bbox=(130, 130, 140, 140), cx=200.0, cy=200.0, rotation="R0")
    _, sq_pins = extract_ic_pins_and_numbers(255 - sq_bin, sq_bin, sq_el, [], vision_ic_pins=sq_nn)
    assert len(sq_pins) == 5, f"Phantom interior/un-wired pins not pruned on square IC: got {len(sq_pins)} ({sq_pins})"


def test_2pin_vs_3pin_crystal_physical_lead_guard():
    """Target 1: 2-pin crystal (T103) with spurious weak gnd keypoint stays 2-pin; 3-pin filter (Z101) with real bottom ink stays 3-pin."""
    # Case A: 2-pin horizontal quartz crystal with NO bottom GND lead ink
    bin_2p = np.zeros((300, 340), dtype=np.uint8)
    # Left & right wires entering crystal body (120..220, 110..190)
    cv2.line(bin_2p, (40, 150), (135, 150), 255, 3)
    cv2.line(bin_2p, (205, 150), (300, 150), 255, 3)
    cv2.rectangle(bin_2p, (145, 125), (195, 175), 255, 3)
    ports_2p = [
        {"name": "p0", "x": 120.0, "y": 150.0, "conf": 0.92},
        {"name": "p1", "x": 220.0, "y": 150.0, "conf": 0.90},
        {"name": "gnd", "x": 170.0, "y": 190.0, "conf": 0.48},
    ]
    assert _crystal_has_physical_gnd_lead(bin_2p, (120, 110, 100, 80), ports_2p) is False
    det_2p = VisionDetection(
        class_id=CLASS_TO_ID["crystal"],
        comp_type="crystal",
        bbox=(120, 110, 100, 80),
        cx=170.0,
        cy=150.0,
        confidence=0.88,
        keypoints=[
            VisionKeypoint(name="p0", x=120.0, y=150.0, conf=0.92),
            VisionKeypoint(name="p1", x=220.0, y=150.0, conf=0.90),
            VisionKeypoint(name="gnd", x=170.0, y=190.0, conf=0.48),
        ],
    )
    vg_x = VectorGraph(width=340, height=300)
    el_2p = _vision_det_to_element(det_2p, None, vg_x, binary=bin_2p)
    assert el_2p.annotations.get("crystal_terminals") == 2
    assert all(p.get("name") != "gnd" for p in (el_2p.ports or []))

    # Case B: 3-pin ceramic filter (Z101 style) WITH real vertical bottom GND lead exiting y=190..265
    bin_3p = bin_2p.copy()
    cv2.line(bin_3p, (170, 175), (170, 265), 255, 3)
    assert _crystal_has_physical_gnd_lead(bin_3p, (120, 110, 100, 80), ports_2p) is True
    el_3p = _vision_det_to_element(det_2p, None, vg_x, binary=bin_3p)
    assert el_3p.annotations.get("crystal_terminals") == 3
    assert any(p.get("name") == "gnd" for p in (el_3p.ports or []))


def test_blurry_binarizer_pin_separation_and_shield_can_dashed_box():
    """Target 2: blurry-scan binarizer separates closely spaced IC pins without bridging; shield-can dashed walls are masked."""
    # Case A: Blurry low-contrast scan with 4 parallel closely spaced IC pin leads (16px pitch)
    img = np.full((700, 700, 3), 216, dtype=np.uint8)
    for x in (200, 216, 232, 248):
        cv2.line(img, (x, 120), (x, 420), (40, 40, 40), 3)
    blurry = cv2.GaussianBlur(img, (5, 5), 1.35)
    _, binary, _, _, is_dense = _preprocess_vintage_image(blurry, CVOptions())
    assert is_dense is False
    # Each of the 4 vertical leads must remain a SEPARATE connected component (not bridged into a blob!)
    n_cc, _ = cv2.connectedComponents(binary[150:390, 180:270])
    assert n_cc - 1 == 4, f"Blurry binarizer bridged closely spaced parallel IC pin wires: got {n_cc - 1} CCs!"

    # Case B: Rectangular IF-transformer shield box with horizontal dashed top cap, vertical dashed
    # side walls, and bottom dashed closure (like Pioneer SX-626 T5 shield box!)
    sh_bin = np.zeros((420, 420), dtype=np.uint8)
    # Top dashed cap: y=100, x=120..280 (dashes of 16px, gaps of 10px)
    for x in range(120, 275, 26):
        cv2.line(sh_bin, (x, 100), (min(280, x + 15), 100), 255, 2)
    # Left & right vertical dashed walls: x=120 and x=280, y=120..280
    for y in range(120, 275, 26):
        cv2.line(sh_bin, (120, y), (120, min(280, y + 15)), 255, 2)
        cv2.line(sh_bin, (280, y), (280, min(280, y + 15)), 255, 2)
    # Bottom dashed closure: y=290, x=120..280
    for x in range(120, 275, 26):
        cv2.line(sh_bin, (x, 290), (min(280, x + 15), 290), 255, 2)
    # Real solid horizontal crossing wire through left wall at y=200 (must survive!)
    cv2.line(sh_bin, (40, 200), (170, 200), 255, 3)

    dd = build_dotted_dashed_outline_mask(sh_bin)
    dd_mask = dd[0] if isinstance(dd, tuple) else dd
    assert np.count_nonzero(dd_mask[96:104, 120:280]) > 40, "Top dashed shield cap not masked"
    assert np.count_nonzero(dd_mask[118:282, 276:284]) > 30, "Right vertical dashed shield wall not masked"
    assert np.count_nonzero(dd_mask[286:294, 120:280]) > 30, "Bottom dashed shield closure not masked"
    # Solid crossing wire outside the shield wall must remain intact
    assert np.count_nonzero(dd_mask[198:203, 50:105]) == 0, "Real crossing wire falsely masked!"


def test_hairline_margin_pcb_wall_suppression_and_border_lead_promotion():
    """Target 2: 1px hairlines & margin wires suppressed; thick PCB wall through hollow posts stripped; border-exiting lead promoted."""
    # Case A: 1px residual hairline (35px) & border-hugging margin wire at x=2 on thick scan (stroke_w=3.2)
    h_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(h_mask, (40, 80), (75, 80), 255, 1)  # 1px hairline (span=36 <= 80) -> drop
    cv2.line(h_mask, (20, 130), (140, 130), 255, 3)  # real 3px wire -> keep
    cv2.line(h_mask, (20, 2), (140, 2), 255, 3)  # border-hugging margin wire yc=2 -> drop
    segs, _ = _extract_runs_from_axis_mask(h_mask, "H", min_run=10, max_bus_t=16, border_tracks=[], next_id=0, stroke_w=3.2)
    assert len(segs) == 1 and abs(segs[0].y1 - 130.0) <= 1.5, f"Unexpected H segments: {segs}"

    # Case B: Ultra-thick vertical PCB boundary wall passing through 2 large hollow terminal posts
    # (Toshiba SA-304 +B1 vs GND separation) AND a border-exiting resistor lead (SA-725 R104.2)
    h, w = 520, 520
    wire_bin = np.zeros((h, w), dtype=np.uint8)
    # 10px-thick vertical PCB boundary wall at x=260, interrupted by 2 large hollow terminal posts (r=20)
    cv2.rectangle(wire_bin, (255, 40), (265, 118), 255, -1)
    cv2.rectangle(wire_bin, (255, 162), (265, 318), 255, -1)
    cv2.rectangle(wire_bin, (255, 362), (265, 480), 255, -1)
    cv2.circle(wire_bin, (260, 140), 20, 255, 3)
    cv2.circle(wire_bin, (260, 340), 20, 255, 3)
    # Distinct 4px horizontal electrical wires connecting R1 to post 1 (y=140) and R2 to post 2 (y=340)
    cv2.line(wire_bin, (110, 140), (240, 140), 255, 4)
    cv2.line(wire_bin, (110, 340), (240, 340), 255, 4)
    # Border-exiting vertical lead from R3 straight down to bottom border (y=410..519)
    cv2.line(wire_bin, (400, 410), (400, 519), 255, 4)

    r1 = DetectedElement(id="r1", comp_type="res", bbox=(70, 128, 40, 24), cx=90.0, cy=140.0, rotation="R90")
    r2 = DetectedElement(id="r2", comp_type="res", bbox=(70, 328, 40, 24), cx=90.0, cy=340.0, rotation="R90")
    r3 = DetectedElement(id="r3", comp_type="res", bbox=(388, 350, 24, 60), cx=400.0, cy=380.0, rotation="R0")
    vg = VectorGraph(
        width=w,
        height=h,
        avg_stroke_width=4.0,
        circles=[
            VecCircle(id=1, cx=260.0, cy=140.0, radius=20.0, fill_ratio=0.15, is_filled_dot=False),
            VecCircle(id=2, cx=260.0, cy=340.0, radius=20.0, fill_ratio=0.15, is_filled_dot=False),
        ],
    )
    res_trace = trace_pin_connectivity(wire_bin, vg, [r1, r2, r3])
    r1_nets = {t.net_name for t in res_trace.comp_touches.get(0, [])}
    r2_nets = {t.net_name for t in res_trace.comp_touches.get(1, [])}
    assert r1_nets and r2_nets and r1_nets.isdisjoint(r2_nets), (
        f"Thick PCB wall shorted R1 ({r1_nets}) to R2 ({r2_nets})!"
    )
    # Verify R3's bottom border-exiting lead was promoted to an EXT_B* port
    ext_b_names = [
        f.get("name", "")
        for f in (res_trace.promoted_boundary_flags or [])
        if str(f.get("name", "")).startswith("EXT_B")
    ]
    assert ext_b_names, f"Border-exiting lead from R3 not promoted to EXT_B*: {res_trace.promoted_boundary_flags}"


def test_target3_ocr_toshiba_refdes_ic_coils_jis_ranks_and_shared_bjt():
    """Target 3: zero-padded Toshiba RefDes, hyphenated/clipped ICs, coil uH/mH units, JIS gain-rank suffixes, and shared BJT propagation."""
    # 1. Zero-padded Toshiba RefDes accepted; invalid leading-zero garbage rejected
    for raw, exp_text, exp_hint in (
        ("TR03", "Q03", "npn"),
        ("TR04", "Q04", "npn"),
        ("TRO9", "Q09", "npn"),
        ("L05", "L05", "ind"),
        ("L07", "L07", "ind"),
        ("CF02", "CF02", "crystal"),
        ("C08", "C08", "cap"),
        ("C09", "C09", "cap"),
        ("D05", "D05", "diode"),
        ("F01", "F01", "crystal"),
        ("IC01", "IC01", "ic"),
    ):
        info = classify_text_token(raw)
        assert info["role"] == "refdes" and info["text"] == exp_text and info["comp_hint"] == exp_hint, (
            f"{raw!r} -> {info}"
        )
    for bad in ("J0Q", "D001L", "C0", "C010"):
        assert classify_text_token(bad)["role"] != "refdes", f"Invalid {bad!r} accepted as refdes"

    # 2. Hyphenated & clipped IC part numbers + 2SC4580 -> 2SC458C
    for raw, exp_pn, exp_hint in (
        ("TA-7054P", "TA-7054P", "ic"),
        ("TA-7046P", "TA-7046P", "ic"),
        ("uPC16C", "uPC16C", "ic"),
        ("A1201", "HA1201", "ic"),
        ("2SC4580", "2SC458C", "npn"),
    ):
        info = classify_text_token(raw)
        assert info["role"] == "part_number" and info["text"] == exp_pn and info["comp_hint"] == exp_hint, (
            f"{raw!r} -> {info}"
        )

    # 3. Coil microhenry / millihenry units preserved in BOTH OCR and vintage_library
    for raw, exp_val in (
        ("2.2uH", "2.2uH"),
        ("18uH", "18uH"),
        ("100uH", "100uH"),
        ("4.7mH", "4.7mH"),
        ("560μL", "560uH"),
    ):
        info = classify_text_token(raw)
        assert info["role"] == "value" and info["comp_hint"] == "ind" and info["text"] == exp_val, f"{raw!r} -> {info}"
        assert normalize_vintage_value(info["text"], "ind") == exp_val

    # Non-E24 55k / 5.5k -> 56k / 5.6k
    assert classify_text_token("55K")["text"] == "56k"
    assert classify_text_token("5.5K")["text"] == "5.6k"

    # 4. Clean single hyphenated JIS hFE gain-rank suffixes preserved (with SPICE model intact),
    #    while comma & parenthetical rank lists still strip cleanly!
    for raw, exp_pn, exp_hint, exp_spice in (
        ("2SC1923-O", "2SC1923-O", "npn", None),
        ("2SC1815-GR", "2SC1815-GR", "npn", None),
        ("2SA733-P", "2SA733-P", "pnp", "2SA733"),
        ("2SC945-Y", "2SC945-Y", "npn", "2SC945"),
        ("2SC380A-O", "2SC380A-O", "npn", None),
        ("2SC496-Y", "2SC496-Y", "npn", None),
        ("2SC458C,D", "2SC458C", "npn", None),
    ):
        info = classify_text_token(raw)
        assert info["role"] == "part_number" and info["text"] == exp_pn and info["comp_hint"] == exp_hint, (
            f"{raw!r} -> {info}"
        )
        if exp_spice is not None:
            assert info["spice_model"] == exp_spice
    paren_toks = _extract_tokens_from_raw_box("2SC1815 (Y,GR) x2", 10, 10, 200, 40, 0.90)
    assert any(t.role == "part_number" and t.text == "2SC1815" for t in paren_toks)

    # 5. Shared BJT stage-pair propagation (same polarity propagates; opposite polarity push-pull does NOT!)
    q104 = DetectedElement(id="q104", comp_type="npn", bbox=(100, 100, 80, 80), cx=140.0, cy=140.0)
    q103 = DetectedElement(id="q103", comp_type="npn", bbox=(210, 100, 80, 80), cx=250.0, cy=140.0)
    q15 = DetectedElement(id="q15", comp_type="npn", bbox=(520, 100, 80, 80), cx=560.0, cy=140.0)
    q16 = DetectedElement(id="q16", comp_type="pnp", bbox=(630, 100, 80, 80), cx=670.0, cy=140.0)
    # Also test Pass 4b res->ind grabbing adjacent L6 and Pass 4c bare 560 -> 560uH on L05
    l6_as_res = DetectedElement(id="l6", comp_type="res", bbox=(100, 360, 36, 68), cx=118.0, cy=394.0)
    l05 = DetectedElement(id="l05", comp_type="ind", bbox=(360, 360, 80, 36), cx=400.0, cy=378.0)
    toks = [
        AnnotatedTextToken("Q104", "TR104", 140.0, 195.0, (110, 182, 60, 26), 0.98, "refdes", "npn"),
        AnnotatedTextToken("Q103", "TR103", 250.0, 195.0, (220, 182, 60, 26), 0.98, "refdes", "npn"),
        AnnotatedTextToken("2SC1815", "2SC1815", 195.0, 228.0, (145, 212, 100, 32), 0.98, "part_number", "npn"),
        AnnotatedTextToken("Q15", "Q15", 560.0, 195.0, (535, 182, 50, 26), 0.98, "refdes", "npn"),
        AnnotatedTextToken("Q16", "Q16", 670.0, 195.0, (645, 182, 50, 26), 0.98, "refdes", "pnp"),
        AnnotatedTextToken("2SD313", "2SD313", 560.0, 228.0, (515, 212, 90, 32), 0.98, "part_number", "npn"),
        AnnotatedTextToken("L6", "L6", 82.0, 370.0, (66, 354, 32, 32), 0.98, "refdes", "ind"),
        AnnotatedTextToken("2.2uH", "2.2μH", 74.0, 406.0, (44, 390, 60, 32), 0.98, "value", "ind", parsed_value=2.2e-6),
        AnnotatedTextToken("L05", "L05", 330.0, 378.0, (306, 364, 48, 28), 0.96, "refdes", "ind"),
        AnnotatedTextToken("560", "560", 468.0, 378.0, (444, 364, 48, 28), 0.98, "value", None, parsed_value=560.0),
    ]
    annotate_elements_with_ocr([q104, q103, q15, q16, l6_as_res, l05], toks)
    assert q104.part_number == "2SC1815"
    assert q103.part_number == "2SC1815", f"Shared BJT 2SC1815 failed to propagate to Q103: {q103.part_number!r}"
    assert q15.part_number == "2SD313"
    assert q16.part_number is None, f"Opposite-polarity NPN 2SD313 falsely propagated to PNP Q16: {q16.part_number!r}"
    assert l6_as_res.comp_type == "ind" and l6_as_res.refdes == "L6" and l6_as_res.value == "2.2uH"
    assert l05.refdes == "L05" and l05.value == "560uH"


def _find_eval_tile(tile_id: str) -> Path | None:
    for pat in (f"training/layout_eval_tiles/**/{tile_id}.*", f"training/tiles_1000/**/{tile_id}.*"):
        for m in glob.glob(pat, recursive=True):
            if m.endswith((".png", ".jpg")):
                return Path(m)
    return None


def test_real_eval_tiles_iter3_targets():
    """End-to-end spot checks on the key Iteration-3 real schematic tiles when present on disk."""
    # 1. TA-7054P triangular 16-pin IC + C307 intact
    p_ta = _find_eval_tile("toshiba_sa400_val_004_ic")
    if p_ta is not None:
        res = extract_schematic_from_gif(p_ta.read_bytes())
        comps = res["schematic"].components
        ta_ics = [c for c in comps if c.type == "ic" and (c.annotations or {}).get("ic_shape") == "triangle"]
        assert ta_ics, "TA-7054P was not promoted to ic_shape='triangle'"
        ta = ta_ics[0]
        assert (ta.annotations or {}).get("apex_dir") == "R"
        assert len((ta.annotations or {}).get("ic_pins") or []) == 16
        assert ta.part_number == "TA-7054P"
        assert any(c.refdes == "C307" for c in comps), "Neighbor capacitor C307 was swallowed!"

    # 2. T103 stays 2-pin crystal; Z101 stays 3-pin + Q101 2SC1923-O + R104 bottom EXT_B*
    p_t103 = _find_eval_tile("toshiba_sa725_val_007_xtal")
    if p_t103 is not None:
        res = extract_schematic_from_gif(p_t103.read_bytes())
        xtals = [c for c in res["schematic"].components if c.type == "crystal"]
        assert xtals and all((c.params or {}).get("terminals", 2) == 2 for c in xtals), (
            f"T103 promoted to 3-pin: {[(c.refdes, c.params) for c in xtals]}"
        )
    p_z101 = _find_eval_tile("toshiba_sa725_val_001_xtal")
    if p_z101 is not None:
        res = extract_schematic_from_gif(p_z101.read_bytes())
        comps = res["schematic"].components
        z101 = next((c for c in comps if c.type == "crystal"), None)
        assert z101 is not None and (z101.params or {}).get("terminals") == 3
        q101 = next((c for c in comps if c.refdes == "Q101"), None)
        assert q101 is not None and q101.part_number == "2SC1923-O"
        assert any(l.name.startswith("EXT_B") for l in res["schematic"].labels), "R104 bottom edge port missing!"

    # 3. yamaha_cr800 IC101 not shorted to GND & IC102 apex=R
    p_cr800 = _find_eval_tile("yamaha_cr800_val_003_opamp")
    if p_cr800 is not None:
        res = extract_schematic_from_gif(p_cr800.read_bytes())
        sch = res["schematic"]
        tri_ics = [c for c in sch.components if c.type in ("ic", "opamp", "opamp2")]
        assert len(tri_ics) >= 2
        assert all((c.annotations or {}).get("apex_dir") == "R" for c in tri_ics), (
            f"IC101/IC102 flipped horizontally: {[(c.refdes, (c.annotations or {}).get('apex_dir')) for c in tri_ics]}"
        )
        ic101 = min(tri_ics, key=lambda c: c.x)
        gnd_pin_cnt = sum(1 for p in ((ic101.annotations or {}).get("ic_pins") or []) if p.get("net") == "0")
        assert gnd_pin_cnt <= 3, f"Yamaha CR-800 IC101 still shorted to GND ({gnd_pin_cnt} pins on net 0)!"

    # 4. yamaha_cr1020 IC101 exact 6 pins (no phantom apex pin)
    p_cr1020 = _find_eval_tile("yamaha_cr1020_val_002_ic")
    if p_cr1020 is not None:
        res = extract_schematic_from_gif(p_cr1020.read_bytes())
        ics = [c for c in res["schematic"].components if c.type in ("ic", "opamp", "opamp2")]
        assert ics and len((ics[0].annotations or {}).get("ic_pins") or []) == 6
