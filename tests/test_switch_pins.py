"""Unit tests for switch & socket terminal-pin schema, extraction, cluster labeling, and A1 Stage-5 isolation."""

from __future__ import annotations

import math

import cv2
import numpy as np

from backend.models import ComponentModel, NetLabelModel, WireModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.recognition.layout.placement import place_components_on_grid
from backend.recognition.ports.nn_ports import ExternalPort, detect_external_edge_ports
from backend.recognition.ports.switch_pins import label_switch_pin_clusters
from backend.recognition.stages.s5_wires import prune_disconnected_ext_ports
from backend.recognition.wires.body_masks import _build_component_body_masks
from backend.recognition.wires.schema import GraphTraceResult, TraceSegment
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.vision_model.schema import (
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    NUM_CLASSES,
    SWITCH_PIN_CLASS_ID,
    VisionDetection,
    VisionKeypoint,
    VisionResult,
)


def _make_tok(text: str, cx: float, cy: float) -> AnnotatedTextToken:
    return AnnotatedTextToken(
        text=text,
        raw_text=text,
        bbox=(int(cx - 12), int(cy - 8), 24, 16),
        cx=cx,
        cy=cy,
        score=0.95,
        role="refdes",
    )


def _make_sp_det(px: float, py: float, ex: float, ey: float, r: float = 11.0, conf: float = 0.85) -> VisionDetection:
    half = r + 5.0
    return VisionDetection(
        class_id=SWITCH_PIN_CLASS_ID,
        comp_type="switch_pin",
        bbox=(int(px - half), int(py - half), int(2 * half), int(2 * half)),
        cx=px,
        cy=py,
        confidence=conf,
        keypoints=[
            VisionKeypoint("pin", px, py, 0.95),
            VisionKeypoint("exit", ex, ey, 0.92),
        ],
    )


def test_switch_pin_schema_constants():
    assert SWITCH_PIN_CLASS_ID == 26
    assert NUM_CLASSES == 27
    assert CLASS_NAMES[SWITCH_PIN_CLASS_ID] == "switch_pin"
    assert CLASS_TO_ID["switch_pin"] == 26
    assert CLASS_PIN_NAMES["switch_pin"] == ("pin", "exit")
    vr = VisionResult()
    assert vr.switch_pins == []
    assert vr.to_summary_dict()["switch_pins"] == 0


def test_extract_switch_pins_wired_only_and_solid_dot_guard():
    # Draw a 400x300 slide switch with 2 wired circles + 1 unwired spare circle + 1 solid junction dot
    gray = np.full((300, 400), 255, dtype=np.uint8)
    # Wires exiting UP from pin 1 (120, 150) and pin 2 (180, 150); pin 3 (240, 150) has NO wire
    cv2.line(gray, (120, 40), (120, 150), 0, 3)
    cv2.line(gray, (180, 40), (180, 150), 0, 3)
    # Thick black shorting bar touching bottom of pin 1 & pin 2
    cv2.rectangle(gray, (112, 162), (188, 172), 0, -1)
    # Hollow circles for pins 1, 2, 3
    for cx in (120, 180, 240):
        cv2.circle(gray, (cx, 150), 11, 255, -1)
        cv2.circle(gray, (cx, 150), 11, 0, 3)
    # Solid black wire junction dot at (310, 150) with wire going up
    cv2.line(gray, (310, 40), (310, 150), 0, 3)
    cv2.circle(gray, (310, 150), 8, 0, -1)

    binary = (gray < 180).astype(np.uint8) * 255
    # Synthetic 6-ch wire_field (half-res 150x200): ch 1 = wire_v on the two real vertical wires only
    wf = np.zeros((6, 150, 200), dtype=np.uint8)
    wf[1, 20:70, 59:62] = 255  # wire above pin 1 (x=120 -> 60)
    wf[1, 20:70, 89:92] = 255  # wire above pin 2 (x=180 -> 90)
    wf[1, 20:70, 154:157] = 255  # wire above solid dot

    dets = [
        _make_sp_det(120, 150, 120, 128),  # wired pin 1 -> KEEP
        _make_sp_det(180, 150, 180, 128),  # wired pin 2 -> KEEP
        _make_sp_det(240, 150, 240, 128),  # unwired spare lug -> DROP (A2)
        _make_sp_det(310, 150, 310, 128),  # solid black dot -> DROP
    ]
    toks = [_make_tok("S6b", 150.0, 205.0)]
    ports = detect_external_edge_ports(
        gray,
        binary,
        elements=[],
        ocr_tokens=toks,
        dotted_mask=np.zeros_like(binary),
        border_tracks=[],
        vision_ext_ports=[],
        vision_switch_pins=dets,
        neural_probs_u8=wf,
        enable_local_ocr=False,
    )
    sw_ports = [p for p in ports if p.kind == "switch_pin"]
    assert len(sw_ports) == 2
    assert sorted(p.label_name for p in sw_ports) == ["S6B_1", "S6B_2"]
    assert all(p.wire_dir == "T" for p in sw_ports)


def test_label_switch_pin_clusters_rotary_and_uniqueness():
    # Two clusters both near "DIN" tokens -> MUST produce globally unique labels!
    p1 = ExternalPort(x=100, y=100, pin_number=None, label_name="", kind="switch_pin", center_x=100, center_y=100, radius=14)
    p2 = ExternalPort(x=160, y=100, pin_number=None, label_name="", kind="switch_pin", center_x=160, center_y=100, radius=14)
    p3 = ExternalPort(x=600, y=100, pin_number=None, label_name="", kind="switch_pin", center_x=600, center_y=100, radius=14)
    p4 = ExternalPort(x=660, y=100, pin_number=None, label_name="", kind="switch_pin", center_x=660, center_y=100, radius=14)

    toks = [
        _make_tok("DIN", 130, 150),
        _make_tok("3", 100, 100),  # circled pin digit inside p1
        _make_tok("5", 160, 100),  # circled pin digit inside p2
        _make_tok("DIN", 630, 150),
        _make_tok("3", 600, 100),  # duplicate digit "3" on second DIN socket!
        _make_tok("5", 660, 100),
    ]
    label_switch_pin_clusters([p1, p2, p3, p4], toks, sym_px=64.0)
    names = [p.label_name for p in (p1, p2, p3, p4)]
    assert len(set(names)) == 4, f"Duplicate switch pin labels would short in LTspice: {names}"
    assert names[0] == "DIN_3"
    assert names[1] == "DIN_5"
    assert names[2].startswith("DIN_3_")
    assert names[3].startswith("DIN_5_")


def test_stage5_open_pin_isolation_across_shorting_bar():
    # End-to-end Stage 5 check for A1: two switch pins joined by a thick solid black shorting bar
    # MUST connect to their own external resistors and MUST NOT short onto the same traced net!
    h, w = 360, 420
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Left resistor vertical at x=120, y=60..120; wire from bottom pin (120, 120) down to switch pin 1 (120, 220)
    cv2.rectangle(gray, (112, 60), (128, 120), 0, 2)
    cv2.line(gray, (120, 120), (120, 220), 0, 3)
    # Right resistor vertical at x=200, y=60..120; wire from bottom pin (200, 120) down to switch pin 2 (200, 220)
    cv2.rectangle(gray, (192, 60), (208, 120), 0, 2)
    cv2.line(gray, (200, 120), (200, 220), 0, 3)
    # Thick solid black slide-switch shorting bar physically bridging switch pin 1 (120, 220) and pin 2 (200, 220)!
    cv2.rectangle(gray, (110, 231), (210, 241), 0, -1)
    for cx in (120, 200):
        cv2.circle(gray, (cx, 220), 11, 255, -1)
        cv2.circle(gray, (cx, 220), 11, 0, 3)

    solid_bin = (gray < 180).astype(np.uint8) * 255
    r1 = Element(
        id="r1", comp_type="res", bbox=(110, 60, 20, 60), cx=120.0, cy=90.0, rotation="R0",
        pins=[Pin(name="p0", x=120.0, y=60.0, side="T"), Pin(name="p1", x=120.0, y=120.0, side="B")],
    )
    r2 = Element(
        id="r2", comp_type="res", bbox=(190, 60, 20, 60), cx=200.0, cy=90.0, rotation="R0",
        pins=[Pin(name="p0", x=200.0, y=60.0, side="T"), Pin(name="p1", x=200.0, y=120.0, side="B")],
    )
    sw1 = ExternalPort(
        x=120.0, y=220.0, pin_number="1", label_name="S3_1", edge_side="SWITCH",
        wire_dir="T", kind="switch_pin", center_x=120.0, center_y=220.0, radius=11.0, source="vision",
    ).to_element(1)
    sw2 = ExternalPort(
        x=200.0, y=220.0, pin_number="2", label_name="S3_2", edge_side="SWITCH",
        wire_dir="T", kind="switch_pin", center_x=200.0, center_y=220.0, radius=11.0, source="vision",
    ).to_element(2)

    comp_els = [r1, r2, sw1, sw2]
    # Verify body mask stamps circular exclusion disks at both switch_pins!
    cb_mask, el_masks, _ = _build_component_body_masks(h, w, comp_els, [], solid_bin, stroke_w=3.0)
    assert cb_mask[220, 120] == 255
    assert cb_mask[220, 200] == 255
    assert cb_mask[170, 120] == 0  # wire above pin 1 stays open!

    vg = VectorGraph(width=w, height=h, avg_stroke_width=3.0)
    trace = trace_pin_connectivity(
        solid_bin,
        vg,
        comp_els,
        gray=gray,
        net_flags=[],
        ocr_tokens=[],
    )
    pin_net = dict(trace.element_pin_nets)
    assert pin_net["r1"]["p1"] == pin_net["ext_port_1"]["1"], f"r1.p1 must connect to S3_1: {pin_net}"
    assert pin_net["r2"]["p1"] == pin_net["ext_port_2"]["1"], f"r2.p1 must connect to S3_2: {pin_net}"
    assert pin_net["ext_port_1"]["1"] != pin_net["ext_port_2"]["1"], (
        f"A1 VIOLATION: S3_1 and S3_2 shorted across drawn shorting bar! pin_net={pin_net}"
    )


def test_stage5_open_pin_isolation_across_closed_toggle_blade():
    # End-to-end Stage 5 check for A1: toggle switch (like S901/S902) with a closed diagonal blade
    # connecting two hollow circles MUST isolate left and right nets cleanly!
    h, w = 260, 420
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Left horizontal resistor (40..100, y=130) wired right to toggle pin 1 (160, 130)
    cv2.rectangle(gray, (40, 122), (100, 138), 0, 2)
    cv2.line(gray, (100, 130), (160, 130), 0, 3)
    # Right horizontal resistor (310..370, y=130) wired left to toggle pin 2 (230, 130)
    cv2.rectangle(gray, (310, 122), (370, 138), 0, 2)
    cv2.line(gray, (230, 130), (310, 130), 0, 3)
    # Closed toggle blade physically joining pin 1 (160, 130) to pin 2 (230, 130)!
    cv2.line(gray, (168, 128), (222, 122), 0, 3)
    for cx in (160, 230):
        cv2.circle(gray, (cx, 130), 9, 255, -1)
        cv2.circle(gray, (cx, 130), 9, 0, 3)

    solid_bin = (gray < 180).astype(np.uint8) * 255
    r1 = Element(
        id="r1", comp_type="res", bbox=(40, 120, 60, 20), cx=70.0, cy=130.0, rotation="R90",
        pins=[Pin(name="p0", x=40.0, y=130.0, side="L"), Pin(name="p1", x=100.0, y=130.0, side="R")],
    )
    r2 = Element(
        id="r2", comp_type="res", bbox=(310, 120, 60, 20), cx=340.0, cy=130.0, rotation="R90",
        pins=[Pin(name="p0", x=310.0, y=130.0, side="L"), Pin(name="p1", x=370.0, y=130.0, side="R")],
    )
    sw1 = ExternalPort(
        x=160.0, y=130.0, pin_number="1", label_name="S902_1", edge_side="SWITCH",
        wire_dir="L", kind="switch_pin", center_x=160.0, center_y=130.0, radius=9.0, source="vision",
    ).to_element(1)
    sw2 = ExternalPort(
        x=230.0, y=130.0, pin_number="2", label_name="S902_2", edge_side="SWITCH",
        wire_dir="R", kind="switch_pin", center_x=230.0, center_y=130.0, radius=9.0, source="vision",
    ).to_element(2)

    vg = VectorGraph(width=w, height=h, avg_stroke_width=3.0)
    trace = trace_pin_connectivity(
        solid_bin, vg, [r1, r2, sw1, sw2], gray=gray, net_flags=[], ocr_tokens=[]
    )
    pin_net = dict(trace.element_pin_nets)
    assert pin_net["r1"]["p1"] == pin_net["ext_port_1"]["1"], f"r1.p1 must connect to S902_1: {pin_net}"
    assert pin_net["r2"]["p0"] == pin_net["ext_port_2"]["1"], f"r2.p0 must connect to S902_2: {pin_net}"
    assert pin_net["ext_port_1"]["1"] != pin_net["ext_port_2"]["1"], (
        f"A1 VIOLATION: S902_1 and S902_2 shorted across toggle blade! pin_net={pin_net}"
    )


def test_extract_circled_rotary_switch_pins_wired_only_and_spare_lug_suppression():
    # Synthetic 12-position rotary wafer (R=145px) with 3 wired contacts (3 -> R, 6 -> short B+90° R stub, 10 -> L)
    # and 9 unwired spare lugs (plus inward rotor arrows pointing at unwired lugs).
    h, w = 640, 640
    gray = np.full((h, w), 255, dtype=np.uint8)
    rcx, rcy, R, pr = 320.0, 320.0, 145.0, 20.0
    # Central wafer hub + inward arrows toward unwired positions (1, 9) and wired position (3)
    cv2.circle(gray, (int(rcx), int(rcy)), 42, 0, 3)
    toks = [_make_tok("S1", 505.0, 345.0)]
    wf = np.zeros((6, h // 2, w // 2), dtype=np.uint8)

    centers = {}
    for pos in range(1, 13):
        # Clock-like arrangement: 12 at top (-90°), 3 at right (0°), 6 at bottom (+90°), 9 at left (180°)
        ang = math.radians(-90.0 + (pos % 12) * 30.0)
        cx = rcx + R * math.cos(ang)
        cy = rcy + R * math.sin(ang)
        centers[pos] = (cx, cy)
        cv2.circle(gray, (int(round(cx)), int(round(cy))), int(pr), 0, 3)
        # Draw crisp digit text inside circle + matching OCR token
        lbl = str(pos)
        tw = 18 if len(lbl) == 2 else 11
        toks.append(
            AnnotatedTextToken(
                text=lbl,
                raw_text=lbl,
                bbox=(int(round(cx - tw * 0.5)), int(round(cy - 10)), tw, 20),
                cx=cx,
                cy=cy,
                score=0.99,
                role="other",
            )
        )
        # Draw inward rotor pointer lines from central hub toward several circles (must NOT fool A2!)
        if pos in (1, 3, 9, 10):
            ux, uy = math.cos(ang), math.sin(ang)
            cv2.line(
                gray,
                (int(round(rcx + 44 * ux)), int(round(rcy + 44 * uy))),
                (int(round(cx - (pr + 4) * ux)), int(round(cy - (pr + 4) * uy))),
                0,
                3,
            )

    # Wire pin 3 outward RIGHT (long horizontal wire + strong wf ch 0 = wire_h)
    c3x, c3y = centers[3]
    cv2.line(gray, (int(round(c3x + pr)), int(round(c3y))), (w - 40, int(round(c3y))), 0, 3)
    wf[0, int(c3y // 2) - 1 : int(c3y // 2) + 2, int((c3x + pr + 2) // 2) : (w - 40) // 2] = 255

    # Wire pin 10 outward LEFT (long horizontal wire + strong wf ch 0 = wire_h)
    c10x, c10y = centers[10]
    cv2.line(gray, (40, int(round(c10y))), (int(round(c10x - pr)), int(round(c10y))), 0, 3)
    wf[0, int(c10y // 2) - 1 : int(c10y // 2) + 2, 20 : int((c10x - pr - 2) // 2)] = 255

    # Wire pin 6 with a SHORT 10px downward stub turning 90° RIGHT (tests short L-bend rotary support!)
    c6x, c6y = centers[6]
    y_bend = int(round(c6y + pr + 10))
    cv2.line(gray, (int(round(c6x)), int(round(c6y + pr))), (int(round(c6x)), y_bend), 0, 3)
    cv2.line(gray, (int(round(c6x)), y_bend), (w - 60, y_bend), 0, 3)
    wf[1, int((c6y + pr + 2) // 2) : (y_bend + 2) // 2, int(c6x // 2) - 1 : int(c6x // 2) + 2] = 220

    binary = (gray < 180).astype(np.uint8) * 255
    ports = detect_external_edge_ports(
        gray,
        binary,
        elements=[],
        ocr_tokens=toks,
        dotted_mask=np.zeros_like(binary),
        border_tracks=[],
        vision_ext_ports=[],
        vision_switch_pins=[],
        neural_probs_u8=wf,
        enable_local_ocr=False,
    )
    assert len(ports) == 3, f"Expected strictly 3 wired rotary pins (0 unwired spare lugs), got {[p.label_name for p in ports]}"
    by_lbl = {p.label_name: p for p in ports}
    assert set(by_lbl.keys()) == {"S1_3", "S1_6", "S1_10"}
    assert by_lbl["S1_3"].wire_dir == "R"
    assert by_lbl["S1_6"].wire_dir == "B"
    assert by_lbl["S1_10"].wire_dir == "L"
    assert all(p.kind == "switch_pin" for p in ports)


def test_stage6_switch_pin_stays_anchored_on_contact_circle():
    # Regression guard: a switch_pin at (464, 240) with wire_dir='R' leading to a vertical wire bend
    # +48u right at x=512 MUST stay anchored at x=464 (not slide +48u onto the wire corner!).
    sw_el = ExternalPort(
        x=464.0, y=240.0, pin_number="1", label_name="S3_1", edge_side="SWITCH",
        wire_dir="R", kind="switch_pin", center_x=464.0, center_y=240.0, radius=11.0, source="vision",
    ).to_element(1)
    sw_comp = ComponentModel(
        id="ext_port_1",
        type="ext_port",
        refdes="S3_1",
        value="1",
        x=464,
        y=240,
        rotation="R0",
        annotations={"port_kind": "switch_pin", "wire_dir": "R"},
    )
    trace = GraphTraceResult(
        element_pin_nets={"ext_port_1": {"1": "N001"}},
        traced_segments=[
            TraceSegment(id=0, orient="H", x1=464.0, y1=240.0, x2=512.0, y2=240.0, hw=1.5, net_name="N001"),
            TraceSegment(id=1, orient="V", x1=512.0, y1=240.0, x2=512.0, y2=112.0, hw=1.5, net_name="N001"),
        ],
    )
    place_components_on_grid(trace, [sw_el], [sw_comp], px_to_sch=lambda x, y: (int(round(x / 16.0) * 16), int(round(y / 16.0) * 16)))
    assert sw_comp.x == 464, f"switch_pin slid off contact circle onto wire corner: x={sw_comp.x}"
    assert sw_comp.y == 240


def test_prune_disconnected_ext_ports_drops_orphan_net_labels():
    ep_conn = ComponentModel(id="ext_port_1", type="ext_port", refdes="S1_3", value="3", x=160, y=160, rotation="R0")
    ep_drop = ComponentModel(id="ext_port_2", type="ext_port", refdes="PIN_9", value="9", x=320, y=160, rotation="R0")
    el_conn = ExternalPort(x=160.0, y=160.0, pin_number="3", label_name="S1_3").to_element(1)
    el_drop = ExternalPort(x=320.0, y=160.0, pin_number="9", label_name="PIN_9").to_element(2)
    wires = [WireModel(id="w1", x1=160, y1=160, x2=160, y2=64)]
    labels = [
        NetLabelModel(id="l1", name="S1_3", x=160, y=160),
        NetLabelModel(id="l2", name="PIN_9", x=320, y=160),
        NetLabelModel(id="l3", name="VCC", x=160, y=64),
    ]
    trace = GraphTraceResult()
    kept_c, kept_e = prune_disconnected_ext_ports(
        [ep_conn, ep_drop], [el_conn, el_drop], 0, wires, trace, labels=labels
    )
    assert [c.id for c in kept_c] == ["ext_port_1"]
    assert [e.id for e in kept_e] == ["ext_port_1"]
    assert [lbl.name for lbl in labels] == ["S1_3", "VCC"]

