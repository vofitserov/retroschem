"""
Comprehensive unit & integration tests for:
  1. 26-class unified YOLOv11n-Pose schema (`24: ic_pin`, `25: crystal`) and backward-compatible
     23/24/26-class ONNX output decoding in `VisionDetector`.
  2. NN-native IC + IC-pin extraction (`ic_pin_source == "nn"`), circled badge detection &
     OCR, exiting wire verification, frame snapping, and legacy fallback when <2 NN pins exist.
  3. Full-stack 2-pin & 3-pin `crystal` / ceramic filter support across vision fusion, OCR
     (RefDes `Z101`/`X1`/`Y1`/`CF1`/`XTAL1`/`T103` & frequencies `10.7MM`/`10.7MHz`/`10.7M`/
     `455K`/`455kHz`/`3.58M`/`19K`/`4.5M`), wire graph tracing, grid projection, netlist/ERC/
     LTspice `.asc` + `.asy` export, simulator, and frontend `symbols.js`.
  4. Synthetic dataset generation of 2-pin & 3-pin crystals (all 4 rotations + halftone bands)
     and class-24 `ic_pin` boxes + `(pin, exit)` keypoints on synthetic DIP ICs & op-amps.
"""

from __future__ import annotations

import math
import random
import shutil
import subprocess
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

from backend.erc_validator import run_erc
from backend.ltspice_asc import export_ltspice_asc, export_ltspice_asy_files, import_ltspice_asc
from backend.models import ComponentModel, NetLabelModel, SchematicModel, SimulationRequest, WireModel
from backend.netlist import extract_topology, generate_spice_netlist
from backend.simulator import run_simulation
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.recognition.ic.nn_pins import enrich_ic_elements_with_pins, extract_ic_pins_and_numbers
from backend.ocr.associate import annotate_elements_with_ocr
from backend.ocr.classify import classify_text_token
from backend.recognition.core import Element, Pin
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.vintage_library import (
    SYMBOL_LIBRARY,
    build_crystal_3pin_custom_pins,
    format_frequency_hz,
    get_component_world_bbox,
    get_component_world_pins,
    is_3pin_crystal,
    parse_crystal_frequency_hz,
    snap_to_grid,
)
from backend.vision_model.detector import (
    DEFAULT_WEIGHTS_PATH,
    VisionDetector,
    infer_rotation_from_keypoints,
)
from backend.recognition.stages.fusion import fuse_vision_and_vector_geometry
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    COMPONENT_CLASS_IDS,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    KPT_DIMS,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    VisionDetection,
    VisionKeypoint,
    VisionResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMBOLS_JS = REPO_ROOT / "frontend" / "js" / "symbols.js"


# ---------------------------------------------------------------------------
# 1. 26-Class Schema & Backward-Compatible 23/24/26-Class Detector Decoding
# ---------------------------------------------------------------------------

def test_schema_26_classes_preserves_0_to_23_bit_for_bit():
    assert NUM_CLASSES == 27
    expected_prefix = (
        "res", "cap", "polcap", "ind", "transformer", "antenna",
        "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos",
        "opamp", "ic", "voltage", "gnd", "junction", "crossing",
        "varres", "varcap", "cap_plus", "ext_port",
    )
    assert CLASS_NAMES[:24] == expected_prefix
    assert CLASS_NAMES[24] == "ic_pin"
    assert CLASS_NAMES[25] == "crystal"
    assert CLASS_NAMES[26] == "switch_pin"
    assert IC_PIN_CLASS_ID == 24
    assert CRYSTAL_CLASS_ID == 25
    assert CLASS_TO_ID["ic_pin"] == 24
    assert CLASS_TO_ID["crystal"] == 25
    assert CLASS_PIN_NAMES["ic_pin"] == ("pin", "exit")
    assert CLASS_PIN_NAMES["crystal"] == ("p0", "p1", "gnd")
    assert CRYSTAL_CLASS_ID in COMPONENT_CLASS_IDS
    assert IC_PIN_CLASS_ID not in COMPONENT_CLASS_IDS
    assert CAP_PLUS_CLASS_ID not in COMPONENT_CLASS_IDS


def test_detector_decodes_23_24_and_26_class_raw_tensors_seamlessly():
    det = VisionDetector(conf_threshold=0.25, ic_pin_conf_threshold=0.25)
    kpt_ch = NUM_KEYPOINTS * KPT_DIMS

    # (a) 23-class tensor (C=39)
    raw23 = np.zeros((1, 4 + 23 + kpt_ch, 2), dtype=np.float32)
    raw23[0, 0:4, 0] = [100.0, 120.0, 40.0, 20.0]
    raw23[0, 4 + 0, 0] = 0.91  # res
    raw23[0, 4 + 23 : 4 + 23 + 6, 0] = [80.0, 120.0, 0.9, 120.0, 120.0, 0.9]
    b23, s23, c23, k23 = det._decode_raw_output(raw23, 1.0, 1.0, 0, 0, 0.0, 0.0, 0.25)
    res23 = det._postprocess_raw(
        b23, s23, c23, k23,
        img_w=640, img_h=640, comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.30, model_name="m23.onnx", elapsed_ms=1.0, tiled=False,
    )
    assert len(res23.detections) == 1 and res23.detections[0].comp_type == "res"
    assert res23.ic_pins == []

    # (b) 24-class tensor (C=40) with res + ext_port
    raw24 = np.zeros((1, 4 + 24 + kpt_ch, 2), dtype=np.float32)
    raw24[0, 0:4, 0] = [200.0, 150.0, 22.0, 22.0]
    raw24[0, 4 + EXT_PORT_CLASS_ID, 0] = 0.86
    raw24[0, 4 + 24 : 4 + 24 + 3, 0] = [200.0, 150.0, 0.95]
    b24, s24, c24, k24 = det._decode_raw_output(raw24, 1.0, 1.0, 0, 0, 0.0, 0.0, 0.25)
    res24 = det._postprocess_raw(
        b24, s24, c24, k24,
        img_w=640, img_h=640, comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.30, model_name="m24.onnx", elapsed_ms=1.0, tiled=False,
    )
    assert len(res24.ext_ports) == 1
    assert res24.ic_pins == []

    # (c) 26-class tensor (C=42) with IC + two close ic_pins + 2-pin crystal + 3-pin crystal
    raw26 = np.zeros((1, 4 + 26 + kpt_ch, 5), dtype=np.float32)
    # Anchor 0: IC box
    raw26[0, 0:4, 0] = [300.0, 300.0, 180.0, 90.0]
    raw26[0, 4 + 15, 0] = 0.94  # ic
    # Anchor 1 & 2: Two close adjacent ic_pins on top wall (separated by 18px)
    raw26[0, 0:4, 1] = [250.0, 255.0, 16.0, 16.0]
    raw26[0, 4 + IC_PIN_CLASS_ID, 1] = 0.88
    raw26[0, 4 + 26 : 4 + 26 + 6, 1] = [250.0, 255.0, 0.95, 250.0, 245.0, 0.92]

    raw26[0, 0:4, 2] = [268.0, 255.0, 16.0, 16.0]
    raw26[0, 4 + IC_PIN_CLASS_ID, 2] = 0.85
    raw26[0, 4 + 26 : 4 + 26 + 6, 2] = [268.0, 255.0, 0.94, 268.0, 245.0, 0.91]

    # Anchor 3: Horizontal 2-pin crystal (`T103` style: p0 left, p1 right, gnd conf=0.02)
    raw26[0, 0:4, 3] = [100.0, 100.0, 56.0, 32.0]
    raw26[0, 4 + CRYSTAL_CLASS_ID, 3] = 0.90
    raw26[0, 4 + 26 : 4 + 26 + 9, 3] = [72.0, 100.0, 0.92, 128.0, 100.0, 0.91, 0.0, 0.0, 0.02]

    # Anchor 4: Upright 3-pin ceramic crystal filter (`Z101` style: p0 top-left, p1 top-right, gnd bottom)
    raw26[0, 0:4, 4] = [500.0, 120.0, 68.0, 56.0]
    raw26[0, 4 + CRYSTAL_CLASS_ID, 4] = 0.92
    raw26[0, 4 + 26 : 4 + 26 + 9, 4] = [480.0, 94.0, 0.95, 520.0, 94.0, 0.94, 500.0, 146.0, 0.96]

    b26, s26, c26, k26 = det._decode_raw_output(raw26, 1.0, 1.0, 0, 0, 0.0, 0.0, 0.25)
    res26 = det._postprocess_raw(
        b26, s26, c26, k26,
        img_w=640, img_h=640, comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.30, model_name="m26.onnx", elapsed_ms=2.0, tiled=False,
    )
    assert len(res26.ic_pins) == 2, f"Expected 2 adjacent ic_pins kept, got {len(res26.ic_pins)}"
    assert all(ip.comp_type == "ic_pin" for ip in res26.ic_pins)
    assert all(d.comp_type != "ic_pin" for d in res26.detections)
    assert res26.to_summary_dict()["ic_pins"] == 2

    crystals = [d for d in res26.detections if d.comp_type == "crystal"]
    assert len(crystals) == 2
    c2 = next(d for d in crystals if d.cx < 200)
    c3 = next(d for d in crystals if d.cx > 400)
    assert c2.rotation in ("R90", "R270")
    assert len(c2.to_ports(min_conf=0.25)) == 2
    assert c3.rotation == "R0"
    assert len(c3.to_ports(min_conf=0.25)) == 3
    assert any(p["name"] == "gnd" for p in c3.to_ports(min_conf=0.25))


def test_crystal_rotation_inference_all_4_rotations():
    # 3-pin crystal: R0 (gnd down), R90 (gnd left), R180 (gnd up), R270 (gnd right)
    bbox = (100, 100, 60, 60)
    assert infer_rotation_from_keypoints(
        "crystal",
        [VisionKeypoint("p0", 112, 102, 0.9), VisionKeypoint("p1", 148, 102, 0.9), VisionKeypoint("gnd", 130, 158, 0.9)],
        bbox,
    ) == "R0"
    assert infer_rotation_from_keypoints(
        "crystal",
        [VisionKeypoint("p0", 158, 112, 0.9), VisionKeypoint("p1", 158, 148, 0.9), VisionKeypoint("gnd", 102, 130, 0.9)],
        bbox,
    ) == "R90"
    assert infer_rotation_from_keypoints(
        "crystal",
        [VisionKeypoint("p0", 112, 158, 0.9), VisionKeypoint("p1", 148, 158, 0.9), VisionKeypoint("gnd", 130, 102, 0.9)],
        bbox,
    ) == "R180"
    assert infer_rotation_from_keypoints(
        "crystal",
        [VisionKeypoint("p0", 102, 112, 0.9), VisionKeypoint("p1", 102, 148, 0.9), VisionKeypoint("gnd", 158, 130, 0.9)],
        bbox,
    ) == "R270"


def test_existing_24class_onnx_loads_and_runs_cleanly():
    if not DEFAULT_WEIGHTS_PATH.is_file():
        pytest.skip("Production ONNX weights not present")
    det = VisionDetector(weights_path=DEFAULT_WEIGHTS_PATH)
    blank = np.full((320, 320, 3), 255, dtype=np.uint8)
    res = det.detect(blank)
    assert res is not None
    assert isinstance(res.ic_pins, list)


# ---------------------------------------------------------------------------
# 2. NN-Native IC + IC-Pin Association, Badge Detection, OCR & Legacy Fallback
# ---------------------------------------------------------------------------

def _make_circled_badge_dip_image():
    """Draw a crisp Toshiba-style DIP IC with 4 circled pin badges (3 wired, 1 NC)."""
    img = np.full((320, 420), 255, dtype=np.uint8)
    # IC rectangle
    cv2.rectangle(img, (100, 110), (320, 210), 0, 3)
    # 4 circled pin badges: (150, 110)='1', (270, 110)='2', (150, 210)='3' (NC), (270, 210)='4'
    r = 16
    badges = [
        (150, 110, "1", "T", True),
        (270, 110, "2", "T", True),
        (150, 210, "3", "B", False),
        (270, 210, "4", "B", True),
    ]
    nn_pins: List[VisionDetection] = []
    for bx, by, num, sd, wired in badges:
        ey = (by - r - 8) if sd == "T" else (by + r + 8)
        if wired:
            end_y = 30 if sd == "T" else 290
            cv2.line(img, (bx, by - r if sd == "T" else by + r), (bx, end_y), 0, 3)
        cv2.circle(img, (bx, by), r, 255, -1)
        cv2.circle(img, (bx, by), r, 0, 2)
        cv2.putText(img, num, (bx - 6, by + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2, cv2.LINE_AA)
        nn_pins.append(
            VisionDetection(
                class_id=IC_PIN_CLASS_ID,
                comp_type="ic_pin",
                bbox=(bx - r - 2, by - r - 2, 2 * r + 4, 2 * r + 4),
                cx=float(bx),
                cy=float(by),
                confidence=0.92,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("pin", float(bx), float(by), 0.96),
                    VisionKeypoint("exit", float(bx), float(ey), 0.93),
                ],
            )
        )
    binary = (img < 180).astype(np.uint8) * 255
    return img, binary, nn_pins


def test_nn_ic_pins_drive_primary_extraction_without_legacy_perimeter_scan(monkeypatch):
    gray, binary, nn_pins = _make_circled_badge_dip_image()
    el = Element(
        id="ic_1",
        comp_type="ic",
        bbox=(104, 114, 212, 92),
        cx=210.0,
        cy=160.0,
        rotation="R0",
        confidence=0.95,
    )

    def _forbid(*args, **kwargs):
        raise AssertionError("Legacy ad-hoc perimeter scanner must NOT be called when >=2 NN ic_pins exist!")

    from backend.recognition.ic import hybrid_pins

    monkeypatch.setattr(hybrid_pins, "_detect_rect_perimeter_leads", _forbid)

    enriched = enrich_ic_elements_with_pins(gray, binary, [el], ocr_tokens=[], vision_ic_pins=nn_pins)
    assert enriched == 1
    assert el.ic is not None
    assert el.ic.ic_pin_source == "nn"
    assert el.ic.has_circled_badges is True
    pins = el.ic.ic_pins or []
    assert len(pins) == 4
    # Every badge got badge_radius > 0 for kissing-badge masking in graph_tracer
    assert all(float(p.badge_radius or 0.0) >= 10.0 for p in pins)
    # Side inference from (pin -> exit) vector
    top_pins = [p for p in pins if p.side == "T"]
    bot_pins = [p for p in pins if p.side == "B"]
    assert len(top_pins) == 2 and len(bot_pins) == 2
    # Connected vs NC verified on wire ink
    conn_count = sum(1 for p in pins if p.connected)
    nc_count = sum(1 for p in pins if not p.connected)
    assert conn_count == 3 and nc_count == 1
    # Wired ports emitted with NN source & exact exit coordinates
    assert len(el.pins) == 3
    assert all(p.source == "nn_ic_pin" for p in el.pins)


def test_nn_ic_pins_on_triangular_opamp_and_hybrid_completion():
    img = np.full((260, 300), 255, dtype=np.uint8)
    tri = np.array([[80, 70], [80, 190], [210, 130]], dtype=np.int32)
    cv2.polylines(img, [tri], True, 0, 3)
    # Wires on base inputs & apex output
    cv2.line(img, (25, 100), (80, 100), 0, 3)
    cv2.line(img, (25, 160), (80, 160), 0, 3)
    cv2.line(img, (210, 130), (275, 130), 0, 3)
    binary = (img < 180).astype(np.uint8) * 255

    nn_op_pins = [
        VisionDetection(IC_PIN_CLASS_ID, "ic_pin", (68, 88, 24, 24), 80.0, 100.0, 0.91,
                        keypoints=[VisionKeypoint("pin", 80.0, 100.0, 0.95), VisionKeypoint("exit", 68.0, 100.0, 0.92)]),
        VisionDetection(IC_PIN_CLASS_ID, "ic_pin", (68, 148, 24, 24), 80.0, 160.0, 0.90,
                        keypoints=[VisionKeypoint("pin", 80.0, 160.0, 0.94), VisionKeypoint("exit", 68.0, 160.0, 0.91)]),
        VisionDetection(IC_PIN_CLASS_ID, "ic_pin", (198, 118, 24, 24), 210.0, 130.0, 0.93,
                        keypoints=[VisionKeypoint("pin", 210.0, 130.0, 0.96), VisionKeypoint("exit", 222.0, 130.0, 0.93)]),
    ]
    el_nn = Element("op_nn", "opamp", (80, 70, 130, 120), 145.0, 130.0, "R0", 0.92)
    _, pins_nn = extract_ic_pins_and_numbers(img, binary, el_nn, vision_ic_pins=nn_op_pins)
    assert el_nn.ic is not None
    assert el_nn.ic.ic_pin_source == "nn"
    assert el_nn.ic.ic_shape == "triangle"
    assert len(pins_nn) == 3
    assert {p.side for p in pins_nn} == {"L", "R"}
    assert all(p.connected for p in pins_nn)

    # Partial NN pins (2 of 3) still recover the missed 3rd wired lead via hybrid completion
    el_partial = Element("op_part", "opamp", (80, 70, 130, 120), 145.0, 130.0, "R0", 0.92)
    _, pins_part = extract_ic_pins_and_numbers(img, binary, el_partial, vision_ic_pins=nn_op_pins[:2])
    assert el_partial.ic is not None and el_partial.ic.ic_pin_source == "nn"
    assert len(pins_part) == 3

    # Zero-NN op-amp: retired zero-NN legacy fallback returns [] cleanly
    el_zero = Element("op_zero", "opamp", (80, 70, 130, 120), 145.0, 130.0, "R0", 0.92)
    _, pins_zero = extract_ic_pins_and_numbers(img, binary, el_zero, vision_ic_pins=None)
    assert pins_zero == []


# ---------------------------------------------------------------------------
# 3. Full-Stack 2-Pin & 3-Pin Crystal Support (Fusion, OCR, Graph, Export, JS)
# ---------------------------------------------------------------------------

def test_crystal_ocr_refdes_and_frequency_classification():
    for ref in ("Z101", "X1", "Y2", "CF1", "XTAL1"):
        info = classify_text_token(ref)
        assert info["role"] == "refdes", f"{ref} -> {info}"
        assert info["comp_hint"] == "crystal", f"{ref} -> {info}"

    # Explicit frequency units (including vintage `10.7MM`, `10.7MC`, `455KC`)
    for raw_f, exp_txt, exp_hz in (
        ("10.7MM", "10.7MHz", 10.7e6),
        ("10.7MHz", "10.7MHz", 10.7e6),
        ("455kHz", "455kHz", 455e3),
        ("3.58MHz", "3.58MHz", 3.58e6),
        ("19kHz", "19kHz", 19e3),
        ("4.5MHz", "4.5MHz", 4.5e6),
    ):
        info = classify_text_token(raw_f)
        assert info["role"] == "value" and info["comp_hint"] == "crystal", f"{raw_f} -> {info}"
        assert info["text"] == exp_txt
        assert math.isclose(info["parsed_value"], exp_hz, rel_tol=1e-4)

    # End-to-end OCR annotation: `T103` + `455K` bind to 2-pin crystal, `Z101` + `10.7MM` bind to 3-pin crystal,
    # while `Q1` stays on transistor (never stolen by crystal!)
    xtal_2 = Element("e_x2", "crystal", (100, 120, 60, 32), 130.0, 136.0, "R90", 0.90)
    xtal_3 = Element("e_x3", "crystal", (300, 120, 68, 56), 334.0, 148.0, "R0", 0.92)
    q1 = Element("e_q1", "npn", (460, 120, 48, 48), 484.0, 144.0, "R0", 0.92)

    toks = [
        AnnotatedTextToken("T103", "T103", 130.0, 96.0, (110, 86, 40, 20), 0.95, "refdes", comp_hint="transformer"),
        AnnotatedTextToken("455k", "455K", 130.0, 172.0, (110, 162, 40, 20), 0.95, "value", comp_hint="res", parsed_value=455e3),
        AnnotatedTextToken("Z101", "Z101", 334.0, 86.0, (314, 76, 40, 20), 0.96, "refdes", comp_hint="crystal"),
        AnnotatedTextToken("10.7MHz", "10.7MM", 334.0, 106.0, (304, 96, 60, 20), 0.95, "value", comp_hint="crystal", parsed_value=10.7e6),
        AnnotatedTextToken("Q1", "Q1", 484.0, 96.0, (472, 86, 24, 20), 0.96, "refdes", comp_hint="npn"),
    ]
    annotate_elements_with_ocr([xtal_2, xtal_3, q1], toks)
    assert xtal_2.refdes == "T103" and xtal_2.value == "455kHz" and xtal_2.comp_type == "crystal"
    assert xtal_3.refdes == "Z101" and xtal_3.value == "10.7MHz" and xtal_3.comp_type == "crystal"
    assert q1.refdes == "Q1" and q1.comp_type == "npn"


def test_crystal_vision_fusion_graph_tracing_and_exporters():
    # 1. Vision fusion preserves 2-pin & 3-pin crystals cleanly
    d2 = VisionDetection(
        CRYSTAL_CLASS_ID, "crystal", (100, 80, 56, 32), 128.0, 96.0, 0.91, "R270",
        keypoints=[VisionKeypoint("p0", 100.0, 96.0, 0.92), VisionKeypoint("p1", 156.0, 96.0, 0.93), VisionKeypoint("gnd", 0.0, 0.0, 0.01)],
    )
    d3 = VisionDetection(
        CRYSTAL_CLASS_ID, "crystal", (260, 80, 64, 56), 292.0, 108.0, 0.93, "R0",
        keypoints=[VisionKeypoint("p0", 274.0, 80.0, 0.95), VisionKeypoint("p1", 310.0, 80.0, 0.95), VisionKeypoint("gnd", 292.0, 136.0, 0.96)],
    )
    vres = VisionResult(detections=[d2, d3], image_width=440, image_height=260)
    vg = VectorGraph(width=440, height=260, avg_stroke_width=2.0)
    geom = fuse_vision_and_vector_geometry(vision_res=vres, vg=vg)
    assert len(geom.elements) == 2
    by_terms = {int(el.crystal_terminals or 0): el for el in geom.elements}
    assert set(by_terms.keys()) == {2, 3}
    assert all(el.comp_type == "crystal" for el in geom.elements)

    # 2. Graph tracing on a clean synthetic 3-pin crystal (`Z101`) + 2-pin crystal (`T103`) circuit!
    canvas = np.full((320, 480), 255, dtype=np.uint8)
    # 2-pin horizontal crystal at (120, 120), bbox (96, 102, 48, 36)
    cv2.line(canvas, (30, 120), (104, 120), 0, 3)   # left wire
    cv2.line(canvas, (104, 106), (104, 134), 0, 3)  # left bar
    cv2.rectangle(canvas, (112, 108), (128, 132), 0, 2)  # piezo rect
    cv2.line(canvas, (136, 106), (136, 134), 0, 3)  # right bar
    cv2.line(canvas, (136, 120), (240, 120), 0, 3)  # mid wire to 3-pin crystal!

    # 3-pin ceramic crystal filter at (290, 150), bbox (258, 120, 64, 60)
    cv2.line(canvas, (240, 120), (274, 120), 0, 3)  # input wire to top-left pin
    cv2.line(canvas, (274, 120), (274, 134), 0, 3)
    cv2.line(canvas, (262, 134), (284, 134), 0, 3)  # left top bar
    cv2.line(canvas, (296, 134), (318, 134), 0, 3)  # right top bar
    cv2.line(canvas, (306, 134), (306, 120), 0, 3)
    cv2.line(canvas, (306, 120), (430, 120), 0, 3)  # output wire from top-right pin
    cv2.rectangle(canvas, (264, 142), (316, 158), 0, 2)  # wide piezo rect
    cv2.line(canvas, (276, 166), (304, 166), 0, 3)  # bottom center bar
    cv2.line(canvas, (290, 166), (290, 260), 0, 3)  # ground wire down!

    bin_img = (canvas < 180).astype(np.uint8) * 255
    el2 = Element(
        "e_t103", "crystal", (96, 102, 48, 36), 120.0, 120.0, "R270", 0.92,
        pins=[
            Pin(name="p0", x=96.0, y=120.0, side="L", source="vision"),
            Pin(name="p1", x=144.0, y=120.0, side="R", source="vision"),
        ],
        crystal_terminals=2,
    )
    el3 = Element(
        "e_z101", "crystal", (258, 120, 64, 60), 290.0, 150.0, "R0", 0.93,
        pins=[
            Pin(name="p0", x=274.0, y=120.0, side="T", source="vision"),
            Pin(name="p1", x=306.0, y=120.0, side="T", source="vision"),
            Pin(name="gnd", x=290.0, y=180.0, side="B", source="vision"),
        ],
        crystal_terminals=3,
    )
    crystal_flags = [
        {"name": "IN", "cx": 30.0, "cy": 120.0, "is_ground": False, "is_external_port": True},
        {"name": "OUT", "cx": 430.0, "cy": 120.0, "is_ground": False, "is_external_port": True},
        {"name": "0", "cx": 290.0, "cy": 260.0, "is_ground": True, "is_external_port": False},
    ]
    trace = trace_pin_connectivity(
        bin_img,
        VectorGraph(width=480, height=320, avg_stroke_width=3.0),
        [el2, el3],
        net_flags=crystal_flags,
    )
    # Verify 3 distinct wire nets exist (left input, middle coupling, right output, bottom GND -> 4 distinct nets, ZERO shorts!)
    t_el2 = {t.net_name for t in trace.comp_touches.get(0, [])}
    t_el3 = {t.net_name for t in trace.comp_touches.get(1, [])}
    assert len(t_el2) == 2, f"Expected 2 distinct nets on 2-pin crystal, got {t_el2}"
    assert len(t_el3) == 3, f"Expected 3 distinct nets on 3-pin crystal, got {t_el3}"
    assert len(t_el2 & t_el3) == 1, "Expected exactly 1 shared coupling net between T103 and Z101"

    # Verify grid projection assigns exact 2-pin & 3-pin crystal nets cleanly on the 16u grid
    cp3_proj, cb3_proj = build_crystal_3pin_custom_pins()
    comp_x2_p = ComponentModel(id="p1", refdes="T103", type="crystal", value="455kHz", x=112, y=128, rotation="R270", params={"terminals": 2})
    comp_x3_p = ComponentModel(id="p2", refdes="Z101", type="crystal", value="10.7MHz", x=256, y=112, rotation="R0", custom_pins=cp3_proj, custom_bbox=cb3_proj, params={"terminals": 3})
    p_wires, p_juncs, p_labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=[el2, el3],
        components=[comp_x2_p, comp_x3_p],
        net_flags=crystal_flags,
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )
    assert len(p_wires) >= 1
    assert set(trace.element_pin_nets.get("e_z101", {}).keys()) == {"p0", "p1", "gnd"}
    assert set(trace.element_pin_nets.get("e_t103", {}).keys()) == {"p0", "p1"}
    proj_topo = extract_topology(
        SchematicModel(components=[comp_x2_p, comp_x3_p], wires=p_wires, junctions=p_juncs, labels=p_labels)
    )
    assert set(proj_topo.component_pin_nets["p2"].keys()) == {"1", "2", "GND"}
    assert set(proj_topo.component_pin_nets["p1"].keys()) == {"1", "2"}
    # Coupling net connects T103 pin 2 to Z101 pin 1!
    assert proj_topo.component_pin_nets["p1"]["2"] == proj_topo.component_pin_nets["p2"]["1"]

    # 3. Full-stack SchematicModel -> Topology -> ERC -> SPICE -> LTspice .asc + .asy -> Simulator
    cp3, cb3 = build_crystal_3pin_custom_pins()
    c_src = ComponentModel(id="v1", refdes="V1", type="voltage", value="SINE(0 1 10.7Meg) AC 1", x=64, y=160, rotation="R0")
    c_x2 = ComponentModel(id="x1", refdes="T103", type="crystal", value="455kHz", x=128, y=192, rotation="R270", params={"terminals": 2})
    c_x3 = ComponentModel(
        id="x2", refdes="Z101", type="crystal", value="10.7MHz", x=256, y=176, rotation="R0",
        custom_pins=cp3, custom_bbox=cb3, params={"terminals": 3},
    )
    c_rload = ComponentModel(id="r1", refdes="R1", type="res", value="1k", x=352, y=160, rotation="R0")
    # Wire V1(+) (64,176) -> T103.1 (128,176); T103.2 (192,176) -> Z101.1 (272,176);
    # Z101.2 (304,176) -> R1.1 (368,176); GND at V1(-)(64,256), Z101.GND(288,240), R1.2(368,256)
    wires = [
        WireModel(id="w1", x1=64, y1=176, x2=128, y2=176),
        WireModel(id="w2", x1=192, y1=176, x2=272, y2=176),
        WireModel(id="w3", x1=304, y1=176, x2=368, y2=176),
        WireModel(id="w4", x1=64, y1=256, x2=288, y2=256),
        WireModel(id="w5", x1=288, y1=240, x2=288, y2=256),
        WireModel(id="w6", x1=288, y1=256, x2=368, y2=256),
    ]
    sch = SchematicModel(
        title="Crystal Filter Smoke Test",
        components=[c_src, c_x2, c_x3, c_rload],
        wires=wires,
        labels=[NetLabelModel(id="g1", name="0", x=64, y=256)],
    )
    assert is_3pin_crystal(c_x3) and not is_3pin_crystal(c_x2)
    assert len(get_component_world_pins(c_x2)) == 2
    assert len(get_component_world_pins(c_x3)) == 3
    assert get_component_world_bbox(c_x3) == (256, 176, 320, 240)

    topo = extract_topology(sch)
    assert len(topo.unconnected_pins) == 0, f"Unconnected pins: {topo.unconnected_pins}"
    assert topo.component_pin_nets["x2"]["GND"] == "0"

    erc = run_erc(sch, topo)
    assert not any(i.code == "INVALID_VALUE" for i in erc.issues), f"Unexpected INVALID_VALUE: {erc.issues}"

    cir = generate_spice_netlist(sch, topo)
    assert "2-Pin Quartz Crystal T103 (455kHz)" in cir
    assert "3-Pin Ceramic Crystal Filter Z101 (10.7MHz)" in cir

    asc = export_ltspice_asc(sch)
    assert "SYMBOL xtal " in asc
    asy_files = export_ltspice_asy_files(sch)
    assert any("10_7MHz" in k or "Z101" in k for k in asy_files)
    # Round-trip 2-pin xtal through import_ltspice_asc
    sch_rt = import_ltspice_asc(asc)
    assert any(c.type == "crystal" for c in sch_rt.components)

    # Simulator handles crystals without crashing
    sim_res = run_simulation(SimulationRequest(schematic=sch, analysis="all", ac_points_per_dec=5, tran_steps=20))
    assert sim_res.get("success") is True, f"Simulation failed: {sim_res}"
    assert sim_res.get("op") is not None
    assert sim_res.get("ac") is not None


def test_frontend_symbols_js_crystal_2pin_and_3pin():
    sym_src = SYMBOLS_JS.read_text(encoding="utf-8")
    assert 'ct === "crystal"' in sym_src
    assert "isThreePinCrystal" in sym_src

    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
    runner = str(jsc) if jsc.is_file() else shutil.which("node")
    if not runner:
        pytest.skip("Neither jsc nor node available")

    if runner.endswith("jsc"):
        js_code = """
        let src = read(arguments[0]);
        src = src.replace(/^\\s*import\\s+[\\s\\S]*?from\\s+["'][^"']+["']\\s*;?/gm, "");
        src = src.replace(/^\\s*export\\s+(default\\s+)?(?=(function|async\\s+function|class|const|let|var)\\b)/gm, "");
        const mod = (new Function(src + "; return { getWorldPins, getWorldBBox, FALLBACK_SYMBOLS };"))();
        if (!mod.FALLBACK_SYMBOLS.crystal) throw new Error("Missing FALLBACK_SYMBOLS.crystal");
        const c2 = { type: "crystal", x: 100, y: 100, rotation: "R0", params: { terminals: 2 } };
        const p2 = mod.getWorldPins(c2, {});
        if (p2.length !== 2 || p2[0].x !== 116 || p2[0].y !== 100 || p2[1].y !== 164) {
          throw new Error("Bad 2-pin crystal pins: " + JSON.stringify(p2));
        }
        const c3 = { type: "crystal", x: 200, y: 100, rotation: "R0", params: { terminals: 3 } };
        const p3 = mod.getWorldPins(c3, {});
        if (p3.length !== 3 || p3[0].x !== 216 || p3[1].x !== 248 || p3[2].x !== 232 || p3[2].y !== 164) {
          throw new Error("Bad 3-pin crystal pins: " + JSON.stringify(p3));
        }
        const bb3 = mod.getWorldBBox(c3, {});
        if (bb3.x0 !== 200 || bb3.x1 !== 264 || bb3.y0 !== 100 || bb3.y1 !== 164) {
          throw new Error("Bad 3-pin crystal bbox: " + JSON.stringify(bb3));
        }
        print("CRYSTAL_JS_OK");
        """
        proc = subprocess.run([runner, "-e", js_code, "--", str(SYMBOLS_JS)], capture_output=True, text=True, check=False)
    else:
        js_code = """
        const fs = require("fs");
        const src = fs.readFileSync(process.argv[1], "utf8")
          .replace(/export\\s+const\\s+/g, "const ")
          .replace(/export\\s+function\\s+/g, "function ");
        const fn = new Function(src + "; return { getWorldPins, getWorldBBox, FALLBACK_SYMBOLS };");
        const { getWorldPins, getWorldBBox, FALLBACK_SYMBOLS } = fn();
        if (!FALLBACK_SYMBOLS.crystal) throw new Error("Missing FALLBACK_SYMBOLS.crystal");
        const c2 = { type: "crystal", x: 100, y: 100, rotation: "R0", params: { terminals: 2 } };
        const p2 = getWorldPins(c2, {});
        if (p2.length !== 2 || p2[0].x !== 116 || p2[0].y !== 100 || p2[1].y !== 164) {
          throw new Error("Bad 2-pin crystal pins: " + JSON.stringify(p2));
        }
        const c3 = { type: "crystal", x: 200, y: 100, rotation: "R0", params: { terminals: 3 } };
        const p3 = getWorldPins(c3, {});
        if (p3.length !== 3 || p3[0].x !== 216 || p3[1].x !== 248 || p3[2].x !== 232 || p3[2].y !== 164) {
          throw new Error("Bad 3-pin crystal pins: " + JSON.stringify(p3));
        }
        const bb3 = getWorldBBox(c3, {});
        if (bb3.x0 !== 200 || bb3.x1 !== 264 || bb3.y0 !== 100 || bb3.y1 !== 164) {
          throw new Error("Bad 3-pin crystal bbox: " + JSON.stringify(bb3));
        }
        console.log("CRYSTAL_JS_OK");
        """
        proc = subprocess.run([runner, "-e", js_code, str(SYMBOLS_JS)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "CRYSTAL_JS_OK" in proc.stdout, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 4. Synthetic Dataset Generator: 2-Pin & 3-Pin Crystals + Class-24 `ic_pin`
# ---------------------------------------------------------------------------

def test_synth_dataset_renders_2pin_3pin_crystals_and_ic_pins():
    from training.datagen.synth.synth_circuits import (
        format_yolo_pose_lines,
        generate_scene,
        render_crystal,
        render_ic,
        render_opamp,
    )

    # (a) 2-pin & 3-pin crystals in all 4 rotations
    for n_terms in (2, 3):
        for rot in (0, 90, 180, 270):
            img = np.full((240, 240, 3), 255, dtype=np.uint8)
            rng = random.Random(1000 + n_terms * 100 + rot)
            sym = render_crystal(img, 120.0, 120.0, "pioneer", 2, (15, 15, 15), rng, terminals=n_terms, rot_deg=rot)
            assert sym.comp_type == "crystal"
            assert len(sym.pins) == n_terms
            assert sym.x2 > sym.x1 + 12 and sym.y2 > sym.y1 + 12
            assert int((img < 200).sum()) > 120, f"Crystal ({n_terms}-pin, rot={rot}) drew too little ink"

    # (b) Synthetic DIP IC & OpAmp emit class-24 `ic_pin` annotations with BOTH (pin, exit) keypoints!
    saw_ic_pins = 0
    saw_opamp_pins = 0
    for seed in range(12):
        rng = random.Random(4200 + seed)
        img_ic = np.full((640, 800, 3), 255, dtype=np.uint8)
        sym_ic = render_ic(img_ic, 400.0, 320.0, "pioneer", 2, (15, 15, 15), rng)
        assert len(sym_ic.ic_pin_anns) >= 4, f"DIP IC seed={seed} missing ic_pin annotations"
        for a in sym_ic.ic_pin_anns:
            assert a.class_id == IC_PIN_CLASS_ID
            assert a.keypoints[0][2] == KPT_VIS_VISIBLE and a.keypoints[1][2] == KPT_VIS_VISIBLE
            assert a.keypoints[2][2] == KPT_VIS_UNUSED and a.keypoints[3][2] == KPT_VIS_UNUSED
            assert math.hypot(a.keypoints[1][0] - a.keypoints[0][0], a.keypoints[1][1] - a.keypoints[0][1]) >= 4.0
        saw_ic_pins += len(sym_ic.ic_pin_anns)

        img_op = np.full((520, 640, 3), 255, dtype=np.uint8)
        sym_op = render_opamp(img_op, 320.0, 260.0, "pioneer", 2, (15, 15, 15), rng)
        assert len(sym_op.ic_pin_anns) >= 3, f"OpAmp seed={seed} missing ic_pin annotations"
        for a in sym_op.ic_pin_anns:
            assert a.class_id == IC_PIN_CLASS_ID
            assert a.keypoints[0][2] == KPT_VIS_VISIBLE and a.keypoints[1][2] == KPT_VIS_VISIBLE
        saw_opamp_pins += len(sym_op.ic_pin_anns)
    assert saw_ic_pins >= 80 and saw_opamp_pins >= 36

    # (c) Full generated scenes emit valid YOLO-Pose lines containing both class 24 & class 25
    total_24 = 0
    total_25 = 0
    for s in range(20):
        im, anns = generate_scene(9000 + s, archetype="pioneer" if s % 2 == 0 else "mixed_dense")
        lines = format_yolo_pose_lines(anns, im.shape[1], im.shape[0])
        assert len(lines) == len(anns)
        for line in lines:
            parts = line.split()
            assert len(parts) == 5 + NUM_KEYPOINTS * KPT_DIMS
            cid = int(parts[0])
            assert 0 <= cid < NUM_CLASSES
            if cid == IC_PIN_CLASS_ID:
                total_24 += 1
            elif cid == CRYSTAL_CLASS_ID:
                total_25 += 1
    assert total_24 >= 10, f"Expected synthetic scenes to emit class 24 ic_pin labels, got {total_24}"
    assert total_25 >= 1, f"Expected synthetic scenes to emit class 25 crystal labels, got {total_25}"
