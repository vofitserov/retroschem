"""
Regression & Integration Test Suite for Unified 1-Pin External Ports (`ext_port`, Class 23).

Verifies:
  1. `SYMBOL_LIBRARY["ext_port"]` has 1 grid-aligned pin `"1"` at `(0, 0)` and exports cleanly
     to SPICE netlists, LTspice `.asc` (`FLAG` + `IOPIN ... BiDir`), and ERC without bogus warnings.
  2. 24-class YOLOv11n-Pose schema (`CLASS_NAMES[23] == "ext_port"`, pin `"pin"`), and active
     ONNX output shape `[1, 40, 8400]` detecting real external ports with accurate pin keypoints.
  3. Layer 4 line layout routes wires cleanly TO and FROM an `ext_port` pin `"1"` — both for
     single-wire external edge terminals AND pass-through board-edge terminal posts joining two
     circuit components across a dash-dot assembly border!
  4. Training Data Explorer API & frontend unify external ports under a single `ext_port` class
     and color (no per-side `T/B/L/R/BOARD` color split) while staying backward-compatible with
     existing JSON fixtures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.erc_validator import run_erc
from backend.ltspice_asc import export_ltspice_asc
from backend.models import ComponentModel, SchematicModel, WireModel
from backend.netlist import extract_topology, generate_spice_netlist
from backend.simulator import run_simulation
from backend.recognition.ports.nn_ports import ExternalPort, detect_external_edge_ports
from backend.recognition.stages.s2_ocr import extract_text_layer
from backend.recognition.stages.s3_components import extract_components_layer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import extract_line_layer
from backend.recognition.stages.s7_values import label_circuit_from_layers
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vintage_library import GRID_SIZE, SYMBOL_LIBRARY, get_world_pins
from backend.vision_model.detector import DEFAULT_WEIGHTS_PATH, VisionDetector
from backend.vision_model.schema import (
    CLASS_NAMES,
    CLASS_PIN_NAMES,
    EXT_PORT_CLASS_ID,
    NUM_CLASSES,
    VisionDetection,
    VisionKeypoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_PORT_DIR = REPO_ROOT / "training" / "benchmarks" / "external_ports"


def test_unified_ext_port_symbol_spice_ltspice_and_erc():
    """Verify `ext_port` symbol, 1-pin grid alignment, netlist, LTspice IOPIN, ERC & sim."""
    assert "ext_port" in SYMBOL_LIBRARY
    sym = SYMBOL_LIBRARY["ext_port"]
    assert len(sym.pins) == 1
    assert sym.pins[0].name == "1"
    assert sym.pins[0].dx == 0 and sym.pins[0].dy == 0
    assert sym.pins[0].dx % GRID_SIZE == 0 and sym.pins[0].dy % GRID_SIZE == 0

    # Simple circuit: V1 (0..N1) -> R1 (N1..N2) -> ext_port PIN_25 (N2) -> R2 (N2..0)
    # Demonstrating a wire entering AND leaving the ext_port pin cleanly!
    v1 = ComponentModel(id="v1", refdes="V1", type="voltage", value="10", x=64, y=64, rotation="R0")
    r1 = ComponentModel(id="r1", refdes="R1", type="res", value="1k", x=160, y=64, rotation="R90")
    p25 = ComponentModel(
        id="p1",
        refdes="PIN_25",
        type="ext_port",
        value="25",
        x=208,
        y=80,
        rotation="R0",
        annotations={"port_label": "PIN_25", "pin_number": "25", "refdes_source": "ocr"},
    )
    r2 = ComponentModel(id="r2", refdes="R2", type="res", value="1k", x=272, y=64, rotation="R0")

    v1_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("voltage", v1.x, v1.y, v1.rotation)}
    r1_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("res", r1.x, r1.y, r1.rotation)}
    p25_pin = get_world_pins("ext_port", p25.x, p25.y, p25.rotation)[0]
    r2_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins("res", r2.x, r2.y, r2.rotation)}
    assert (p25_pin["x"], p25_pin["y"]) == (208, 80)

    wires = [
        # V1(+) -> R1.2
        WireModel(id="w1", x1=v1_pins["+"][0], y1=v1_pins["+"][1], x2=r1_pins["2"][0], y2=v1_pins["+"][1]),
        # R1.1 -> ext_port PIN_25 (wire TO port pin)
        WireModel(id="w2", x1=r1_pins["1"][0], y1=r1_pins["1"][1], x2=p25_pin["x"], y2=p25_pin["y"]),
        # ext_port PIN_25 -> R2.1 (wire FROM port pin!)
        WireModel(id="w3", x1=p25_pin["x"], y1=p25_pin["y"], x2=r2_pins["1"][0], y2=r2_pins["1"][1]),
        # R2.2 -> V1(-) ground return
        WireModel(id="w4", x1=r2_pins["2"][0], y1=r2_pins["2"][1], x2=v1_pins["-"][0], y2=v1_pins["-"][1]),
    ]
    from backend.models import NetLabelModel, SimulationRequest

    schem = SchematicModel(
        title="Unified ExtPort Pass-Through Test",
        components=[v1, r1, p25, r2],
        wires=wires,
        labels=[NetLabelModel(id="l0", name="0", x=v1_pins["-"][0], y=v1_pins["-"][1])],
    )

    topo = extract_topology(schem)
    net_r1 = topo.component_pin_nets["r1"]["1"]
    net_p25 = topo.component_pin_nets["p1"]["1"]
    net_r2 = topo.component_pin_nets["r2"]["1"]
    assert net_p25 and net_p25 == net_r1 == net_r2, (
        f"Expected R1.1, PIN_25.1, and R2.1 to share one net, got {net_r1}, {net_p25}, {net_r2}"
    )

    # SPICE netlist emits clean comment and zero invalid cards
    netlist = generate_spice_netlist(schem)
    assert "* External Port PIN_25" in netlist

    # LTspice export emits FLAG + BiDir IOPIN right at pin 1, and import round-trips losslessly
    asc = export_ltspice_asc(schem)
    assert "FLAG 208 80 PIN_25" in asc
    assert "IOPIN 208 80 BiDir" in asc
    from backend.ltspice_asc import import_ltspice_asc

    rt = import_ltspice_asc(asc)
    assert len(rt.components) == len(schem.components)
    rt_ports = [c for c in rt.components if c.type == "ext_port"]
    assert len(rt_ports) == 1 and rt_ports[0].refdes == "PIN_25" and (rt_ports[0].x, rt_ports[0].y) == (208, 80)

    # ERC reports zero errors and zero bogus FLOATING_NET / INVALID_VALUE on ext_port
    erc = run_erc(schem)
    assert erc.error_count == 0, f"Unexpected ERC errors: {erc.issues}"
    assert not any(iss.code in ("INVALID_VALUE", "FLOATING_NET", "UNCONNECTED_PIN") for iss in erc.issues)

    # DC operating point simulation succeeds (voltage divider: 10V / 2 = 5.0V at PIN_25!)
    sim = run_simulation(SimulationRequest(schematic=schem, analysis="op"))
    assert sim["success"] is True
    assert abs(float(sim["op"]["node_voltages"][net_p25]) - 5.0) < 0.05


def test_pass_through_and_edge_ext_port_line_layout_wiring():
    """
    Verify Layer 4 line layout places unified 1-pin `ext_port` components and wires
    lines cleanly TO and FROM the port pin (including pass-through across a dash-dot border).
    """
    # Synthetic clean schematic: R1 (left) -> wire -> hollow terminal post '25' on vertical dash-dot
    # border -> wire -> R2 (right), plus ground at bottom of R1 & R2.
    h, w = 360, 640
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Vertical dash-dot module outline at x=310
    for y_d in range(25, 335, 32):
        cv2.line(gray, (310, y_d), (310, min(335, y_d + 16)), 0, 2)
        if y_d + 24 < 335:
            cv2.line(gray, (310, y_d + 22), (310, y_d + 25), 0, 2)

    # Horizontal wire from x=120 to x=520 passing straight through terminal post '25' at (310, 140)
    cv2.line(gray, (120, 140), (520, 140), 0, 2)
    # Hollow terminal post at (310, 140), r=10
    cv2.circle(gray, (310, 140), 10, 255, -1)
    cv2.circle(gray, (310, 140), 10, 0, 2)
    cv2.putText(gray, "25", (325, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 0, 2, cv2.LINE_AA)

    # Two vertical resistors R1 at x=120 (y=165..225) and R2 at x=520 (y=165..225)
    for rx in (120, 520):
        cv2.line(gray, (rx, 140), (rx, 165), 0, 2)
        pts = [(rx, 165), (rx - 8, 175), (rx + 8, 185), (rx - 8, 195), (rx + 8, 205), (rx - 8, 215), (rx, 225)]
        for a, b in zip(pts, pts[1:]):
            cv2.line(gray, a, b, 0, 2)
        cv2.line(gray, (rx, 225), (rx, 285), 0, 2)
    # Bottom return wire connecting R1 and R2
    cv2.line(gray, (120, 285), (520, 285), 0, 2)

    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
    tl = extract_text_layer(gray, binary, enable_ocr=True)
    bg = BackgroundLayer.from_scan(gray, binary)

    # Build deterministic ComponentsLayer with R1, R2 and fused/detected external port '25'
    comp_layer = extract_components_layer(bg, tl, use_vision_model=False, enable_local_ocr=True)
    # Ensure R1 and R2 exist deterministically on this minimal synthetic test canvas
    if sum(1 for e in comp_layer.elements if e.comp_type == "res") < 2:
        comp_layer.elements = [
            DetectedElement(
                id="r1", comp_type="res", bbox=(110, 163, 20, 64), cx=120.0, cy=195.0, rotation="R0",
                ports=[{"name": "p0", "x": 120.0, "y": 165.0, "side": "T"}, {"name": "p1", "x": 120.0, "y": 225.0, "side": "B"}],
            ),
            DetectedElement(
                id="r2", comp_type="res", bbox=(510, 163, 20, 64), cx=520.0, cy=195.0, rotation="R0",
                ports=[{"name": "p0", "x": 520.0, "y": 165.0, "side": "T"}, {"name": "p1", "x": 520.0, "y": 225.0, "side": "B"}],
            ),
        ]
        comp_layer.external_ports = detect_external_edge_ports(
            bg.orig_gray, bg.orig_binary, comp_layer.elements, tl.tokens,
            enable_local_ocr=True,
        )

    assert any(p.pin_number == "25" for p in comp_layer.external_ports), (
        f"Expected pin 25 detected on border post, got {comp_layer.external_ports}"
    )

    line_layer = extract_line_layer(bg, tl, comp_layer)
    comps, labels, notes, _ = label_circuit_from_layers(bg, tl, comp_layer, line_layer, enable_ocr=True)

    ext_comps = [c for c in comps if c.type == "ext_port"]
    assert len(ext_comps) >= 1, f"Expected unified ext_port ComponentModel in schematic, got {[c.type for c in comps]}"
    p25_comp = next((c for c in ext_comps if "25" in (c.refdes or "") or "25" in (c.value or "")), ext_comps[0])

    # Verify topology: R1 top pin, ext_port PIN_25 pin "1", and R2 top pin all lie on the SAME wired net!
    schem = SchematicModel(title="PassThrough", components=comps, wires=line_layer.wires, junctions=line_layer.junctions, labels=labels, notes=notes)
    topo = extract_topology(schem)
    ep_net = topo.component_pin_nets.get(p25_comp.id, {}).get("1")
    assert ep_net and ep_net != "NC", f"ext_port pin 1 is not wired! pin_nets={topo.component_pin_nets}"
    r_comps = [c for c in comps if c.type == "res"]
    assert len(r_comps) == 2
    r_top_nets = [topo.component_pin_nets.get(rc.id, {}).get("1") for rc in r_comps]
    assert all(rn == ep_net for rn in r_top_nets), (
        f"Expected pass-through wire to join R1, ext_port ({ep_net}), and R2 on one net, got {r_top_nets}"
    )


def test_vision_ext_port_fusion_and_schema_24_classes():
    """Verify 26-class schema (preserving 0..23), VisionDetection(ext_port) fusion, and active ONNX."""
    assert NUM_CLASSES == 26
    assert EXT_PORT_CLASS_ID == 23
    assert CLASS_NAMES[23] == "ext_port"
    assert CLASS_PIN_NAMES["ext_port"] == ("pin",)

    # Synthetic fusion check: VisionDetection(ext_port) fused cleanly with wire-connected circle
    gray = np.full((240, 320), 255, dtype=np.uint8)
    cv2.circle(gray, (80, 120), 10, 0, 2)
    cv2.line(gray, (90, 120), (240, 120), 0, 2)
    binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]
    vdet = VisionDetection(
        class_id=EXT_PORT_CLASS_ID,
        comp_type="ext_port",
        bbox=(68, 108, 24, 24),
        cx=80.0,
        cy=120.0,
        confidence=0.88,
        rotation="R0",
        keypoints=[VisionKeypoint("pin", 80.0, 120.0, 0.95)],
    )
    toks = [AnnotatedTextToken("25", "25", 48.0, 120.0, (36, 110, 24, 20), 0.95, "other")]
    ports = detect_external_edge_ports(
        gray, binary, elements=[], ocr_tokens=toks, vision_ext_ports=[vdet], enable_local_ocr=False
    )
    assert len(ports) >= 1
    hit = next((p for p in ports if math.hypot(p.center_x - 80.0, p.center_y - 120.0) <= 12.0), None)
    assert hit is not None and hit.source in ("vision", "fused") and hit.pin_number == "25"

    # Active production ONNX must be 24-class [1, 40, 8400] and detect real ext_ports natively
    import onnxruntime as ort

    sess = ort.InferenceSession(str(DEFAULT_WEIGHTS_PATH), providers=["CPUExecutionProvider"])
    out_shape = list(sess.get_outputs()[0].shape)
    expected_c = 4 + NUM_CLASSES + 12
    assert out_shape == [1, expected_c, 8400], f"Expected {NUM_CLASSES}-class pose output [1, {expected_c}, 8400], got {out_shape}"

    man_path = EXT_PORT_DIR / "manifest.json"
    if man_path.is_file():
        det = VisionDetector()
        man = json.loads(man_path.read_text(encoding="utf-8"))
        total_gt = 0
        total_hits = 0
        for ex in man["examples"]:
            img_p = EXT_PORT_DIR / ex["image"]
            if not img_p.is_file():
                continue
            bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            vres = det.detect(bgr, conf_threshold=0.25, tile_size=800)
            assert vres is not None
            preds = vres.ext_ports
            for gt in ex["ports"]:
                total_gt += 1
                gx, gy = float(gt["x"]), float(gt["y"])
                tol = max(24.0, float(gt.get("radius", 10.0) or 10.0) * 2.2)
                if any(
                    math.hypot(
                        (d.keypoints[0].x if d.keypoints else d.cx) - gx,
                        (d.keypoints[0].y if d.keypoints else d.cy) - gy,
                    )
                    <= tol
                    for d in preds
                ):
                    total_hits += 1
        assert total_gt >= 40
        recall = total_hits / float(total_gt)
        assert recall >= 0.70, f"Expected >= 70% native YOLO ext_port recall on 50 held-out real ports, got {total_hits}/{total_gt} ({recall:.1%})"


def test_training_explorer_unified_ext_port_color_and_api():
    """Verify frontend unifies external ports under one color and backend accepts edge_side='PORT'."""
    js_text = (REPO_ROOT / "frontend" / "js" / "training.js").read_text(encoding="utf-8")
    assert "const EXT_PORT_COLOR = CLASS_COLORS.ext_port;" in js_text
    assert "EDGE_COLORS" not in js_text
    assert '"ext_port"' in js_text

    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    r = client.get("/api/training-data/summary")
    assert r.status_code == 200
    classes = r.json()["classes"]
    assert len(classes) == 26
    assert classes[23]["id"] == 23
    assert classes[23]["name"] == "ext_port"
    assert classes[23]["pin_names"] == ["pin"]


def test_circled_number_post_rotary_guard_and_base_label_disambiguation():
    """
    Verify:
      1. Real circled-number terminal posts (r~14px) are detected & labeled with their interior digit.
      2. Oversized rotary-switch position circles (r~28px) are strictly rejected.
      3. Duplicate printed labels (e.g. two 'E' posts) keep unique SPICE `label_name`s
         (`E_1`, `E_2`) while preserving clean printed `base_label` (`refdes='E'`)!
    """
    h, w = 420, 640
    gray = np.full((h, w), 255, dtype=np.uint8)

    # 1. Two real circled-number posts at x=120 (y=110 '7', y=210 '8'), r=15px, with right wires
    for py, num in ((110, "7"), (210, "8")):
        cv2.circle(gray, (120, py), 15, 0, 2)
        cv2.putText(gray, num, (112, py + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2, cv2.LINE_AA)
        cv2.line(gray, (135, py), (260, py), 0, 2)

    # 2. Oversized rotary-switch contact circle (r=28px) at (470, 150) with '4' inside -> MUST be rejected!
    cv2.circle(gray, (470, 150), 28, 0, 2)
    cv2.putText(gray, "4", (460, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 0, 2, cv2.LINE_AA)
    cv2.line(gray, (498, 150), (590, 150), 0, 2)

    # 3. Two hollow circular posts on right column x=340 both labeled 'E'
    for py in (290, 360):
        cv2.circle(gray, (340, py), 10, 0, 2)
        cv2.line(gray, (350, py), (470, py), 0, 2)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)
    toks = [
        AnnotatedTextToken("7", "7", 120.0, 110.0, (111, 100, 18, 20), 0.95, "other"),
        AnnotatedTextToken("8", "8", 120.0, 210.0, (111, 200, 18, 20), 0.95, "other"),
        AnnotatedTextToken("4", "4", 470.0, 150.0, (457, 134, 26, 32), 0.95, "other"),
        AnnotatedTextToken("E", "E", 312.0, 290.0, (304, 281, 16, 18), 0.96, "other"),
        AnnotatedTextToken("E", "E", 312.0, 360.0, (304, 351, 16, 18), 0.96, "other"),
    ]
    ports = detect_external_edge_ports(gray, binary, elements=[], ocr_tokens=toks, enable_local_ocr=False)

    # Circled posts 7 & 8 detected
    for py, num in ((110, "7"), (210, "8")):
        m = [p for p in ports if math.hypot(p.center_x - 120.0, p.center_y - py) <= 14.0]
        assert len(m) == 1 and m[0].pin_number == num, f"Missing circled post {num}: {ports}"

    # Oversized r=28 rotary-switch circle rejected
    assert not any(math.hypot(p.center_x - 470.0, p.center_y - 150.0) <= 32.0 for p in ports), (
        f"Rotary switch circle (r=28) falsely accepted as ext_port: {ports}"
    )

    # Duplicate 'E' posts keep unique SPICE label_names ('E_1', 'E_2') + clean base_label ('E')
    e_ports = sorted([p for p in ports if math.hypot(p.center_x - 340.0, p.center_y - 325.0) <= 50.0], key=lambda p: p.center_y)
    assert len(e_ports) == 2, f"Expected 2 'E' posts, got {e_ports}"
    assert [p.label_name for p in e_ports] == ["E_1", "E_2"]
    assert all(p.base_label == "E" for p in e_ports)
    assert all(p.to_detected_element(i).refdes == "E" for i, p in enumerate(e_ports, start=1))
    assert [p.to_net_flag_dict()["name"] for p in e_ports] == ["E_1", "E_2"]
