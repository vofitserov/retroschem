"""Regression tests for Iteration 2 algorithmic fixes (Targets 1-5)."""
from __future__ import annotations

import cv2
import numpy as np

from backend.models import CVOptions
from backend.recognition.stages.s1_scan import _preprocess_vintage_image
from backend.recognition.ports.nn_ports import detect_external_edge_ports
from backend.recognition.layout.placement import _assign_3pin_crystal_pins
from backend.recognition.wires.schema import PinTouch
from backend.recognition.ic.nn_pins import (
    _associate_vision_ic_pins,
    _detect_nn_pin_circular_badge,
    enrich_ic_elements_with_pins,
    extract_ic_pins_and_numbers,
)
from backend.ocr.associate import annotate_elements_with_ocr
from backend.ocr.classify import classify_text_token
from backend.ocr.common import _set_token_extra
from backend.vector_decomp.schema import AnnotatedTextToken
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.vectorizer import VectorGraph
from backend.vision_model.fusion import _filter_and_dedup_vision_detections
from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint


def _make_nn_ic_pin(px: float, py: float, ex: float, ey: float, conf: float = 0.92) -> VisionDetection:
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


def test_nn_ic_pin_slanted_triangle_and_valid_frame_association():
    """Target 1: associate slanted triangle op-amp NN pins & keep valid DIP frames tight."""
    # Case A: right-pointing triangular op-amp with pins on its slanted top/bottom edges
    clean_bin = np.zeros((500, 500), dtype=np.uint8)
    tri = np.array([[100, 100], [100, 340], [340, 220]], dtype=np.int32)
    cv2.polylines(clean_bin, [tri], isClosed=True, color=255, thickness=4)
    # Slanted top-edge midpoint (220, 160) is 60px inside the rectangular bbox top edge (y=100)!
    # Slanted bottom-edge midpoint (220, 280) is 60px inside the rectangular bbox bottom edge (y=340)!
    op_el = DetectedElement(
        id="op1", comp_type="opamp", bbox=(100, 100, 240, 240), cx=220.0, cy=220.0, rotation="R0"
    )
    nn_pins = [
        _make_nn_ic_pin(100, 160, 75, 160),   # left base
        _make_nn_ic_pin(100, 280, 75, 280),   # left base
        _make_nn_ic_pin(340, 220, 365, 220),  # right apex
        _make_nn_ic_pin(220, 160, 220, 130),  # slanted top edge
        _make_nn_ic_pin(220, 280, 220, 310),  # slanted bottom edge
    ]
    assoc = _associate_vision_ic_pins(op_el, op_el.bbox, nn_pins, [op_el], clean_bin=clean_bin)
    assert len(assoc) == 5, f"Expected all 5 op-amp triangle pins associated, got {len(assoc)}"

    # Case B: validated 4-walled DIP rectangle must reject stray NN pins 150px away
    dip_bin = np.zeros((400, 700), dtype=np.uint8)
    cv2.rectangle(dip_bin, (220, 140), (540, 220), 255, 3)
    dip_el = DetectedElement(
        id="ic1", comp_type="ic", bbox=(220, 140, 320, 80), cx=380.0, cy=180.0, rotation="R0"
    )
    dip_pins = [
        _make_nn_ic_pin(260, 140, 260, 115),
        _make_nn_ic_pin(340, 140, 340, 115),
        _make_nn_ic_pin(420, 140, 420, 115),
        _make_nn_ic_pin(500, 140, 500, 115),
        _make_nn_ic_pin(70, 140, 70, 115),  # stray pin 150px outside valid frame!
    ]
    assoc_dip = _associate_vision_ic_pins(dip_el, dip_el.bbox, dip_pins, [dip_el], clean_bin=dip_bin)
    assert len(assoc_dip) == 4, f"Stray far pin leaked into valid DIP frame: got {len(assoc_dip)}"


def test_nn_badge_detector_and_dip_hybrid_completion_monotonic_ordering():
    """Target 1: plain DIP wires must not trigger badges=True, hybrid fills missed leads & orders monotonically."""
    # Draw a crisp 16-pin wide DIP (8 top leads, 8 bottom leads)
    h, w = 420, 660
    clean_bin = np.zeros((h, w), dtype=np.uint8)
    x0, y0, bw, bh = 120, 160, 420, 100
    cv2.rectangle(clean_bin, (x0, y0), (x0 + bw, y0 + bh), 255, 3)
    xs = [150 + i * 50 for i in range(8)]
    for lx in xs:
        cv2.line(clean_bin, (lx, y0), (lx, y0 - 70), 255, 3)
        cv2.line(clean_bin, (lx, y0 + bh), (lx, y0 + bh + 70), 255, 3)
    gray = 255 - clean_bin

    # Plain straight DIP lead must NOT be misclassified as a circular pin badge
    is_badge_plain, _, _ = _detect_nn_pin_circular_badge(
        gray, clean_bin, float(xs[2]), float(y0), (xs[2] - 12, y0 - 20, 24, 32)
    )
    assert is_badge_plain is False, "Plain DIP wire falsely triggered circular badge detection!"

    # Genuine hollow circular pin badge MUST be detected
    badge_bin = np.zeros((220, 220), dtype=np.uint8)
    cv2.circle(badge_bin, (110, 110), 16, 255, 3)
    cv2.line(badge_bin, (110, 126), (110, 180), 255, 3)
    badge_gray = 255 - badge_bin
    is_badge_real, badge_r, _ = _detect_nn_pin_circular_badge(
        badge_gray, badge_bin, 110.0, 110.0, (90, 90, 40, 40)
    )
    assert is_badge_real is True and 12.0 <= badge_r <= 20.0, f"Missed genuine circular badge: {(is_badge_real, badge_r)}"

    # Supply only a PARTIAL subset of NN pins (6 of 8 on top, 5 of 8 on bottom -> 11/16)
    partial_nn = [_make_nn_ic_pin(lx, y0, lx, y0 - 25) for lx in xs[:6]] + [
        _make_nn_ic_pin(lx, y0 + bh, lx, y0 + bh + 25) for lx in xs[3:]
    ]
    # Add interior OCR digits anchoring T: 1..8 and B: 16..9 (or standard DIP 9..16)
    ocr_tokens = []
    for i, lx in enumerate(xs):
        # Top row 1..8 left-to-right
        ocr_tokens.append(
            AnnotatedTextToken(
                text=str(i + 1), raw_text=str(i + 1), role="other", comp_hint=None,
                bbox=(lx - 7, y0 + 8, 14, 18), cx=float(lx), cy=float(y0 + 17), score=0.95,
            )
        )
        # Bottom row 9..16 left-to-right
        ocr_tokens.append(
            AnnotatedTextToken(
                text=str(i + 9), raw_text=str(i + 9), role="other", comp_hint=None,
                bbox=(lx - 9, y0 + bh - 26, 18, 18), cx=float(lx), cy=float(y0 + bh - 17), score=0.95,
            )
        )

    el = DetectedElement(
        id="ic_dip16", comp_type="ic", bbox=(x0, y0, bw, bh), cx=x0 + bw / 2.0, cy=y0 + bh / 2.0, rotation="R0"
    )
    _, pins = extract_ic_pins_and_numbers(
        gray, clean_bin, el, ocr_tokens, vision_ic_pins=partial_nn
    )
    assert el.annotations.get("ic_pin_source") == "nn"
    assert not el.annotations.get("has_circled_badges")
    assert len(pins) == 16, f"Hybrid completion expected 16 pins, got {len(pins)}: {pins}"
    t_nums = [int(p["pin"]) for p in sorted([p for p in pins if p["side"] == "T"], key=lambda p: p["x"])]
    b_nums = [int(p["pin"]) for p in sorted([p for p in pins if p["side"] == "B"], key=lambda p: p["x"])]
    assert t_nums == list(range(1, 9)), f"Top DIP wall not monotonic 1..8: {t_nums}"
    assert b_nums == list(range(9, 17)), f"Bottom DIP wall not monotonic 9..16: {b_nums}"


def test_tiny_single_circle_badge_ic_rejected():
    """Target 2: tiny 40x36 circular terminal badge misdetected as `ic` must be rejected."""
    clean_bin = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(clean_bin, (150, 150), 14, 255, 2)
    cv2.line(clean_bin, (150, 164), (150, 240), 255, 2)
    gray = 255 - clean_bin

    fake_ic = DetectedElement(
        id="vec_1", comp_type="ic", bbox=(132, 132, 36, 36), cx=150.0, cy=150.0, rotation="R0"
    )
    elements = [fake_ic]
    enrich_ic_elements_with_pins(gray, clean_bin, elements, [], vision_ic_pins=[])
    assert all(e.id != "vec_1" for e in elements), f"Tiny single-circle badge IC was not rejected: {elements}"


def test_cross_class_nms_crystal_and_stacked_cap_dedup():
    """Target 2: enclosing crystal beats plate-cap sub-box; same-size higher-conf polcap & ic beat false crystal; stacked caps dedup."""
    vg = VectorGraph(width=1200, height=1200)

    def _det(ctype: str, bbox: tuple[int, int, int, int], conf: float) -> VisionDetection:
        x, y, bw, bh = bbox
        return VisionDetection(
            class_id=CLASS_TO_ID[ctype],
            comp_type=ctype,
            bbox=bbox,
            cx=x + 0.5 * bw,
            cy=y + 0.5 * bh,
            confidence=conf,
        )

    # Case A: Z101 3-pin crystal (152x169, conf=0.45) strictly enclosing smaller plate-cap (62x40, conf=0.70)
    z101 = _det("crystal", (244, 834, 152, 169), 0.45)
    plate_cap = _det("cap", (331, 858, 62, 40), 0.70)
    kept_a = _filter_and_dedup_vision_detections([plate_cap, z101], vg, 0.25)
    assert [d.comp_type for d, _ in kept_a] == ["crystal"], f"Enclosing crystal failed to suppress plate cap: {kept_a}"

    # Case B: Same-size higher-conf polcap (67x64, conf=0.72) vs lower-conf false crystal (65x72, conf=0.48)
    real_polcap = _det("polcap", (950, 1063, 67, 64), 0.72)
    fake_xtal = _det("crystal", (949, 1061, 65, 72), 0.48)
    kept_b = _filter_and_dedup_vision_detections([real_polcap, fake_xtal], vg, 0.25)
    assert [d.comp_type for d, _ in kept_b] == ["polcap"], f"Lower-conf crystal overrode same-size polcap: {kept_b}"

    # Case C: Higher-conf DIP IC (304x62, conf=0.76) overlapping lower-conf false crystal (129x98, conf=0.41)
    ic_det = _det("ic", (50, 395, 304, 62), 0.76)
    ic_xtal = _det("crystal", (225, 374, 129, 98), 0.41)
    kept_c = _filter_and_dedup_vision_detections([ic_det, ic_xtal], vg, 0.25)
    assert [d.comp_type for d, _ in kept_c] == ["ic"], f"False crystal survived on top of DIP IC: {kept_c}"

    # Case D: Stacked duplicate cap/polcap detections on blurry scans deduplicate to 1
    c_hi = _det("cap", (400, 400, 48, 44), 0.78)
    c_lo = _det("polcap", (406, 405, 46, 42), 0.45)
    kept_d = _filter_and_dedup_vision_detections([c_hi, c_lo], vg, 0.25)
    assert len(kept_d) == 1 and kept_d[0][0].comp_type == "cap", f"Stacked cap/polcap not deduplicated: {kept_d}"


def test_3pin_crystal_pin_assignment_ignores_extra_gnd_rim_touch():
    """Target 3: extra non-keypoint GND-side rim touch must NEVER steal crystal pin 1 onto GND."""
    el = DetectedElement(
        id="z101",
        comp_type="crystal",
        bbox=(200, 840, 160, 160),
        cx=280.0,
        cy=920.0,
        rotation="R0",
        annotations={"crystal_terminals": 3},
    )
    wpins = [
        {"name": "1", "x": 200.0, "y": 890.0},
        {"name": "2", "x": 360.0, "y": 890.0},
        {"name": "GND", "x": 280.0, "y": 1000.0},
    ]
    touches = [
        PinTouch(net_name="N001", x=198.0, y=890.0, dist=2.0, port_name="1", from_keypoint=True),
        PinTouch(net_name="N002", x=362.0, y=890.0, dist=2.0, port_name="2", from_keypoint=True),
        PinTouch(net_name="0", x=280.0, y=1002.0, dist=2.0, port_name="GND", from_keypoint=True),
        # Extra non-keypoint rim touch near the bottom GND rim (like Z101's rim leak!)
        PinTouch(net_name="0", x=255.0, y=998.0, dist=5.0, port_name=None, from_keypoint=False),
    ]
    assigned = _assign_3pin_crystal_pins(el, wpins, touches, {})
    assert assigned == {"1": "N001", "2": "N002", "GND": "0"}, f"Wrong 3-pin crystal assignment: {assigned}"


def test_blurry_low_contrast_scan_avoids_dense_sheet_upscale():
    """Target 3: blurry low-contrast gray scans must not trigger dense-sheet 1.8x upscaling & confetti binarization."""
    img = np.full((900, 900, 3), 218, dtype=np.uint8)
    # Draw crisp schematic-like dark-gray grid of wires, then Gaussian blur like a low-DPI scan
    for y in range(120, 820, 120):
        cv2.line(img, (80, y), (820, y), (45, 45, 45), 3)
    for x in range(120, 820, 140):
        cv2.line(img, (x, 80), (x, 820), (45, 45, 45), 3)
    blurry = cv2.GaussianBlur(img, (5, 5), 1.4)

    _, binary, resize_scale, _, is_dense_sheet = _preprocess_vintage_image(blurry, CVOptions())
    assert is_dense_sheet is False, "Blurry low-contrast scan falsely triggered is_dense_sheet=True!"
    assert resize_scale <= 1.05, f"Blurry low-contrast scan should not upscale: resize_scale={resize_scale}"
    # Confirm wires survived as a clean connected grid (not shredded into hundreds of specks)
    n_cc, _ = cv2.connectedComponents(binary)
    assert n_cc <= 10, f"Blurry scan wires fragmented into {n_cc} CCs!"


def test_external_ports_reject_passive_values_and_tiny_interior_loops():
    """Target 4: passive values & tiny r<8.5 interior circles must not become ext_ports."""
    h, w = 800, 800
    binary = np.zeros((h, w), dtype=np.uint8)
    # Border wire entering from the left edge at y=200 with a passive value '47n' nearby
    cv2.line(binary, (0, 200), (220, 200), 255, 2)
    # Tiny interior loop (r=7 < 8.5) far from borders with attached wire
    cv2.circle(binary, (420, 420), 7, 255, 2)
    cv2.line(binary, (420, 427), (420, 520), 255, 2)
    gray = 255 - binary

    cap_val_tok = AnnotatedTextToken(
        text="47n", raw_text="0.047", role="value", comp_hint="cap", parsed_value=4.7e-8,
        bbox=(45, 168, 42, 20), cx=66.0, cy=178.0, score=0.95,
    )
    ports = detect_external_edge_ports(
        gray=gray, binary=binary, ocr_tokens=[cap_val_tok], elements=[], dotted_mask=None
    )
    for pt in ports:
        assert pt.label_name != "47n", f"Passive capacitor value stolen as ext_port label: {pt}"
        assert not (405 <= pt.center_x <= 435 and 405 <= pt.center_y <= 435), (
            f"Tiny r=7 interior loop falsely emitted as ext_port: {pt}"
        )


def test_ocr_crystal_dc_voltage_filter_bad_cap_rkm_and_vertical_pair():
    """Target 5: reject merged cap RKM ('1390P01'), block DC voltage & <15kHz on crystals, pair inline vertical RefDes+Value."""
    # 1. Merged adjacent-component token '1390P01' ('390' + '0.01') must NOT parse as 1.39n
    bad_cap = classify_text_token("1390P01")
    assert bad_cap["role"] != "value", f"Merged token '1390P01' parsed as value: {bad_cap}"

    # 2. Pioneer ceramic filter RefDes 'F1' -> crystal; fuse rating 'F1A' -> NOT refdes
    f1_info = classify_text_token("F1")
    assert f1_info["role"] == "refdes" and f1_info["comp_hint"] == "crystal", f1_info
    f1a_info = classify_text_token("F1A")
    assert f1a_info["role"] != "refdes", f"Fuse rating 'F1A' misclassified as refdes: {f1a_info}"

    # 3. Crystal F1 must reject '1.5V' (dc_voltage_callout) & '1.5K' (< 15kHz) while accepting '10.7M' -> '10.7MHz'
    el_f1 = DetectedElement(id="x1", comp_type="crystal", bbox=(200, 200, 120, 120), cx=260.0, cy=260.0, rotation="R0")
    t_f1 = AnnotatedTextToken(
        text="F1", raw_text="F1", role="refdes", comp_hint="crystal",
        bbox=(240, 155, 40, 32), cx=260.0, cy=171.0, score=0.96,
    )
    v15_info = classify_text_token("1.5V")
    t_15v = AnnotatedTextToken(
        text=v15_info["text"], raw_text="1.5V", role=v15_info["role"], comp_hint=v15_info["comp_hint"],
        parsed_value=v15_info.get("parsed_value"), bbox=(328, 195, 56, 30), cx=356.0, cy=210.0,
        score=0.95,
    )
    _set_token_extra(t_15v, dict(v15_info.get("extra") or {}))
    k15_info = classify_text_token("1.5K")
    t_15k = AnnotatedTextToken(
        text=k15_info["text"], raw_text="1.5K", role=k15_info["role"], comp_hint=k15_info["comp_hint"],
        parsed_value=k15_info.get("parsed_value"), bbox=(328, 235, 56, 30), cx=356.0, cy=250.0,
        score=0.95,
    )
    _set_token_extra(t_15k, dict(k15_info.get("extra") or {}))
    annotate_elements_with_ocr([el_f1], [t_f1, t_15v, t_15k])
    assert el_f1.refdes == "F1"
    assert not el_f1.value, f"Crystal F1 falsely bound DC voltage / <15kHz value: {el_f1.value!r}"

    # Verify genuine shorthand crystal frequency '10.7M' still binds cleanly as '10.7MHz'
    el_z1 = DetectedElement(id="x2", comp_type="crystal", bbox=(200, 200, 120, 120), cx=260.0, cy=260.0, rotation="R0")
    m107 = classify_text_token("10.7M")
    t_107 = AnnotatedTextToken(
        text=m107["text"], raw_text="10.7M", role=m107["role"], comp_hint=m107["comp_hint"],
        parsed_value=m107.get("parsed_value"), bbox=(225, 160, 72, 30), cx=261.0, cy=175.0,
        score=0.96,
    )
    _set_token_extra(t_107, dict(m107.get("extra") or {}))
    annotate_elements_with_ocr([el_z1], [t_107])
    assert el_z1.value == "10.7MHz", f"Expected '10.7MHz' on crystal, got {el_z1.value!r}"

    # 4. Inline vertical paired label ('R16' + '330' rotated 90-deg CCW) wins over unpaired floating '1.5K'
    el_r16 = DetectedElement(id="r16", comp_type="res", bbox=(769, 411, 43, 63), cx=790.5, cy=442.5, rotation="R0")
    t_r16 = AnnotatedTextToken(
        text="R16", raw_text="R16", role="refdes", comp_hint="res",
        bbox=(726, 594, 59, 65), cx=755.5, cy=626.5, score=0.96, direction="V",
    )
    t_330 = AnnotatedTextToken(
        text="330", raw_text="330", role="value", comp_hint=None, parsed_value=330.0,
        bbox=(730, 523, 50, 73), cx=755.0, cy=559.5, score=0.95, direction="V",
    )
    t_float_15k = AnnotatedTextToken(
        text="1.5k", raw_text="1.5K", role="value", comp_hint="res", parsed_value=1500.0,
        bbox=(784, 334, 90, 59), cx=829.0, cy=363.5, score=0.95, direction="H",
    )
    annotate_elements_with_ocr([el_r16], [t_r16, t_330, t_float_15k], search_radius=160.0)
    assert el_r16.refdes == "R16"
    assert el_r16.value == "330", f"Paired vertical 'R16 330' lost to floating '1.5K': got {el_r16.value!r}"
