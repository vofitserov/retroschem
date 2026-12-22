"""
Comprehensive unit and real-tile tests for:
  1. Dotted, short/medium/bold dashed, and dash-dot non-wire outline suppression
     (`backend/vector_decomp/wire_repair.py` + `layers.py` + `graph_tracer.py`),
  2. External edge-pin / board-terminal recognition + pin-number OCR
     (`backend/vector_decomp/external_ports.py`), and
  3. Pass-2 disconnected/floating wire & unconnected-pin targeted local line
     re-detection and zero-short reconnection (`repair_disconnected_wires_and_pins`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.cv_pipeline import _preprocess_vintage_image
from backend.models import CVOptions
from backend.vector_decomp.external_ports import ExternalPort, detect_external_edge_ports
from backend.vector_decomp.graph_tracer import PinTouch, TraceSegment, _extract_trace_wire_segments
from backend.vector_decomp.layers import extract_background_layer
from backend.vector_decomp.ocr_annotator import extract_ocr_tokens
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vector_decomp.wire_repair import (
    DottedDashedResult,
    build_dotted_dashed_outline_mask,
    detect_dotted_dashed_outlines,
    repair_disconnected_wires_and_pins,
)

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "schematics"
PIONEER_HIRES_DIR = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
PIONEER_ICS_DIR = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_ics"
MULTI_BRAND_DIR = ROOT / "training" / "multi_brand_tiles" / "images"
EXT_PORT_DIR = ROOT / "training" / "external_port_examples"


# ---------------------------------------------------------------------------
# Helpers for crisp synthetic schematic test canvases
# ---------------------------------------------------------------------------

def _blank_canvas(w: int = 560, h: int = 420) -> np.ndarray:
    """White background (255) grayscale canvas."""
    return np.full((h, w), 255, dtype=np.uint8)


def _binarize_clean(gray: np.ndarray, thresh: int = 180) -> np.ndarray:
    return np.where(gray < thresh, 255, 0).astype(np.uint8)


def _draw_dotted_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    *,
    dot_len: int = 3,
    gap: int = 11,
    thickness: int = 2,
    color: int = 0,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    if y1 == y2:
        x = min(x1, x2)
        end = max(x1, x2)
        while x <= end:
            cv2.rectangle(img, (x, y1 - thickness // 2), (min(end, x + dot_len - 1), y1 + thickness // 2), color, -1)
            x += dot_len + gap
    else:
        y = min(y1, y2)
        end = max(y1, y2)
        while y <= end:
            cv2.rectangle(img, (x1 - thickness // 2, y), (x1 + thickness // 2, min(end, y + dot_len - 1)), color, -1)
            y += dot_len + gap


def _draw_dashed_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    *,
    dash_len: int = 16,
    gap: int = 10,
    thickness: int = 2,
    color: int = 0,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    if y1 == y2:
        x = min(x1, x2)
        end = max(x1, x2)
        while x <= end:
            cv2.line(img, (x, y1), (min(end, x + dash_len - 1), y1), color, thickness)
            x += dash_len + gap
    else:
        y = min(y1, y2)
        end = max(y1, y2)
        while y <= end:
            cv2.line(img, (x1, y), (x1, min(end, y + dash_len - 1)), color, thickness)
            y += dash_len + gap


def _draw_dash_dot_line(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    *,
    long_dash: int = 36,
    dot_len: int = 4,
    gap: int = 9,
    thickness: int = 2,
    color: int = 0,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    if y1 == y2:
        x = min(x1, x2)
        end = max(x1, x2)
        is_long = True
        while x <= end:
            seg = long_dash if is_long else dot_len
            cv2.line(img, (x, y1), (min(end, x + seg - 1), y1), color, thickness)
            x += seg + gap
            is_long = not is_long
    else:
        y = min(y1, y2)
        end = max(y1, y2)
        is_long = True
        while y <= end:
            seg = long_dash if is_long else dot_len
            cv2.line(img, (x1, y), (x1, min(end, y + seg - 1)), color, thickness)
            y += seg + gap
            is_long = not is_long


def _draw_resistor_zigzag(
    img: np.ndarray, x0: int, y: int, width: int = 48, amp: int = 9, peaks: int = 6, thickness: int = 2
) -> None:
    pts = [(x0, y)]
    step = width / float(peaks + 1)
    for i in range(1, peaks + 1):
        px = int(round(x0 + i * step))
        py = y + (amp if i % 2 == 1 else -amp)
        pts.append((px, py))
    pts.append((x0 + width, y))
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, 0, thickness)


def _draw_capacitor_h(img: np.ndarray, cx: int, cy: int, gap: int = 8, plate_h: int = 26, thickness: int = 2) -> None:
    x_l = cx - gap // 2
    x_r = cx + gap // 2
    cv2.line(img, (x_l, cy - plate_h // 2), (x_l, cy + plate_h // 2), 0, thickness)
    cv2.line(img, (x_r, cy - plate_h // 2), (x_r, cy + plate_h // 2), 0, thickness)


def _draw_bjt_symbol(img: np.ndarray, cx: int, cy: int, r: int = 18, thickness: int = 2) -> None:
    cv2.circle(img, (cx, cy), r, 0, thickness)
    # Internal vertical base bar + collector/emitter diagonals + leads
    cv2.line(img, (cx - 6, cy - 10), (cx - 6, cy + 10), 0, thickness + 1)
    cv2.line(img, (cx - r - 25, cy), (cx - 6, cy), 0, thickness)
    cv2.line(img, (cx - 6, cy - 4), (cx + 8, cy - 13), 0, thickness)
    cv2.line(img, (cx + 8, cy - 13), (cx + 8, cy - r - 22), 0, thickness)
    cv2.line(img, (cx - 6, cy + 4), (cx + 8, cy + 13), 0, thickness)
    cv2.line(img, (cx + 8, cy + 13), (cx + 8, cy + r + 22), 0, thickness)
    cv2.arrowedLine(img, (cx - 2, cy + 7), (cx + 8, cy + 13), 0, thickness, tipLength=0.55)


# ===========================================================================
# PART 1: Dotted, Short/Medium/Bold Dashed & Dash-Dot Outline Suppression
# ===========================================================================

def test_dotted_dashed_and_dash_dot_excluded_from_wires_preserving_crossings():
    """
    Verify ALL three non-wire outline types (dotted, short-dashed shield box,
    dash-dot PCB frame) are 100% masked out of Layer-1 `clean_binary` and
    Layer-4 traced wire segments, recorded in `border_segments`, while crossing
    solid electrical wires and enclosed solid resistor/capacitor symbols remain 100% intact!
    """
    gray = _blank_canvas(680, 500)

    # 1. Horizontal & vertical DOTTED lines (`· · · · ·`)
    _draw_dotted_line(gray, (50, 60), (310, 60), dot_len=3, gap=12, thickness=3)
    _draw_dotted_line(gray, (620, 70), (620, 340), dot_len=3, gap=12, thickness=3)

    # 2. Short-DASHED shield box (`- - - - -`) enclosing a real resistor + solid crossing wires!
    _draw_dashed_line(gray, (120, 140), (360, 140), dash_len=16, gap=10, thickness=2)
    _draw_dashed_line(gray, (120, 310), (360, 310), dash_len=16, gap=10, thickness=2)
    _draw_dashed_line(gray, (120, 140), (120, 310), dash_len=16, gap=10, thickness=2)
    _draw_dashed_line(gray, (360, 140), (360, 310), dash_len=16, gap=10, thickness=2)

    # Real solid electrical wire entering left wall, passing through resistor inside box, exiting right wall!
    cv2.line(gray, (40, 225), (210, 225), 0, 2)
    _draw_resistor_zigzag(gray, 210, 225, width=54, amp=10, peaks=6, thickness=2)
    cv2.line(gray, (264, 225), (460, 225), 0, 2)
    # Real vertical solid wire crossing straight through top & bottom dashed walls!
    cv2.line(gray, (295, 90), (295, 370), 0, 2)

    # 3. DASH-DOT-DASH PCB boundary line (`— · — · —`) along the bottom
    _draw_dash_dot_line(gray, (50, 430), (610, 430), long_dash=38, dot_len=4, gap=10, thickness=2)

    binary = _binarize_clean(gray)
    dd = detect_dotted_dashed_outlines(binary)

    assert dd.counts_by_kind["dotted"] >= 2, f"Expected >=2 dotted tracks, got {dd.counts_by_kind}"
    assert dd.counts_by_kind["dashed"] >= 4, f"Expected >=4 dashed box walls, got {dd.counts_by_kind}"
    assert dd.counts_by_kind["dash_dot"] >= 1, f"Expected >=1 dash-dot track, got {dd.counts_by_kind}"

    # Verify crossing solid wires are STRICTLY preserved (NOT severed by dd.mask!)
    assert np.all(dd.mask[224:227, 119:122] == 0), "Left horizontal crossing wire was cut by dashed wall mask!"
    assert np.all(dd.mask[224:227, 359:362] == 0), "Right horizontal crossing wire was cut by dashed wall mask!"
    assert np.all(dd.mask[139:142, 294:297] == 0), "Top vertical crossing wire was cut by dashed wall mask!"
    assert np.all(dd.mask[309:312, 294:297] == 0), "Bottom vertical crossing wire was cut by dashed wall mask!"
    # Resistor zigzag interior MUST be 100% untouched
    assert int(np.sum(dd.mask[210:240, 208:266] > 0)) == 0, "Resistor zigzag touched by dotted/dashed mask!"

    # Verify Layer-1 background masking + Layer-4 wire extraction cleanly excludes ALL
    # dotted/dashed/dash-dot outlines while preserving real solid electrical wires!
    bg = extract_background_layer(gray, binary)
    assert len(bg.border_segments) >= 6
    wire_segs = _extract_trace_wire_segments(bg.clean_binary, bg.dotted_tracks, bg.stroke_width)

    # Zero wire segments should lie collinearly on any of the dotted/dashed/dash-dot tracks
    for ws in wire_segs:
        if ws.orient == "H":
            ym = 0.5 * (ws.y1 + ws.y2)
            assert abs(ym - 60.0) > 5.0, f"Dotted line leaked into wire segments: {ws}"
            assert abs(ym - 140.0) > 5.0, f"Top dashed box wall leaked into wire segments: {ws}"
            assert abs(ym - 310.0) > 5.0, f"Bottom dashed box wall leaked into wire segments: {ws}"
            assert abs(ym - 430.0) > 5.0, f"Dash-dot border leaked into wire segments: {ws}"
        elif ws.orient == "V":
            xm = 0.5 * (ws.x1 + ws.x2)
            assert abs(xm - 620.0) > 5.0, f"Vertical dotted line leaked into wire segments: {ws}"
            assert abs(xm - 120.0) > 5.0, f"Left dashed box wall leaked into wire segments: {ws}"
            assert abs(xm - 360.0) > 5.0, f"Right dashed box wall leaked into wire segments: {ws}"

    # Verify real horizontal & vertical electrical wires ARE present and disjoint from dotted_mask!
    has_h_wire = any(ws.orient == "H" and abs(0.5 * (ws.y1 + ws.y2) - 225.0) <= 4.0 for ws in wire_segs)
    has_v_wire = any(ws.orient == "V" and abs(0.5 * (ws.x1 + ws.x2) - 295.0) <= 4.0 for ws in wire_segs)
    assert has_h_wire, "Real horizontal electrical wire missing from traced wire segments!"
    assert has_v_wire, "Real vertical electrical wire missing from traced wire segments!"
    assert int(np.sum(cv2.bitwise_and(bg.clean_binary, bg.dotted_mask) > 0)) == 0, (
        "clean_binary overlaps dotted/dashed outline mask!"
    )


def test_dotted_dashed_safety_guard_never_strips_real_symbols_or_solid_wires():
    """
    CRITICAL SAFETY GUARD: series capacitors, series resistors, solid wires with
    tiny 2px scan dropouts (duty > 0.90), ground rakes, and solid junction dots
    must produce ZERO masked pixels.
    """
    gray = _blank_canvas(640, 380)

    # 1. Three horizontal capacitors in series along y=90 (same Y axis, aligned gaps!)
    cv2.line(gray, (40, 90), (146, 90), 0, 2)
    _draw_capacitor_h(gray, 150, 90, gap=8, plate_h=28, thickness=2)
    cv2.line(gray, (154, 90), (266, 90), 0, 2)
    _draw_capacitor_h(gray, 270, 90, gap=8, plate_h=28, thickness=2)
    cv2.line(gray, (274, 90), (386, 90), 0, 2)
    _draw_capacitor_h(gray, 390, 90, gap=8, plate_h=28, thickness=2)
    cv2.line(gray, (394, 90), (560, 90), 0, 2)

    # 2. Two resistors in series along y=190
    cv2.line(gray, (40, 190), (140, 190), 0, 2)
    _draw_resistor_zigzag(gray, 140, 190, width=56, amp=10, peaks=6, thickness=2)
    cv2.line(gray, (196, 190), (320, 190), 0, 2)
    _draw_resistor_zigzag(gray, 320, 190, width=56, amp=10, peaks=6, thickness=2)
    cv2.line(gray, (376, 190), (560, 190), 0, 2)

    # 3. Solid electrical wire with two tiny 2px dropouts (duty ~ 0.97 >> 0.78) + solid junction dot
    cv2.line(gray, (40, 290), (180, 290), 0, 2)
    cv2.line(gray, (183, 290), (350, 290), 0, 2)
    cv2.line(gray, (353, 290), (560, 290), 0, 2)
    cv2.circle(gray, (260, 290), 4, 0, -1)
    cv2.line(gray, (260, 290), (260, 345), 0, 2)
    # Ground bars at bottom
    cv2.line(gray, (246, 345), (274, 345), 0, 2)
    cv2.line(gray, (251, 352), (269, 352), 0, 2)
    cv2.line(gray, (256, 359), (264, 359), 0, 2)

    binary = _binarize_clean(gray)
    mask = build_dotted_dashed_outline_mask(binary)
    assert isinstance(mask, np.ndarray) and mask.shape == binary.shape
    assert int(np.sum(mask > 0)) == 0, f"Safety guard failed: masked {int(np.sum(mask > 0))} real circuit pixels!"


def test_real_tiles_dotted_dashed_suppression_across_three_brands():
    """Verify dotted/dashed suppression on real Pioneer, Yamaha, Toshiba tiles + zero FP on clean vintage GIF."""
    opts = CVOptions()

    # 1. Clean vintage GIF (`te_PhaseShiftOsc-2.gif`) -> 0 false dotted/dashed tracks
    gif_path = REAL_DIR / "te_PhaseShiftOsc-2.gif"
    bgr_gif = cv2.cvtColor(np.array(Image.open(gif_path).convert("RGB")), cv2.COLOR_RGB2BGR)
    _, bin_gif, *_ = _preprocess_vintage_image(bgr_gif, opts)
    dd_gif = detect_dotted_dashed_outlines(bin_gif)
    assert len(dd_gif.tracks) == 0, f"False dotted/dashed track on clean GIF: {dd_gif.tracks}"

    # 2. Pioneer SX-550 AF Muting (`tile_08_af_muting.png`) -> 3-sided dash-dot PCB border caught
    p8 = PIONEER_HIRES_DIR / "tile_08_af_muting.png"
    if p8.exists():
        gray8, bin8, *_ = _preprocess_vintage_image(cv2.imread(str(p8)), opts)
        dd8 = detect_dotted_dashed_outlines(bin8)
        assert dd8.counts_by_kind["dash_dot"] >= 3
        bg8 = extract_background_layer(gray8, bin8)
        assert len(bg8.border_segments) >= 3
        assert int(np.sum(cv2.bitwise_and(bg8.clean_binary, bg8.dotted_mask) > 0)) == 0

    # 3. Pioneer SX-550 FM IF (`tile_05_fm_if_disc.png`) -> T5 vertical dashed shield walls caught
    p5 = PIONEER_HIRES_DIR / "tile_05_fm_if_disc.png"
    if p5.exists():
        _, bin5, *_ = _preprocess_vintage_image(cv2.imread(str(p5)), opts)
        dd5 = detect_dotted_dashed_outlines(bin5)
        assert dd5.counts_by_kind["dashed"] >= 2

    # 4. Toshiba SA-725 (`toshiba_tr_h13_if_t101_top.png`) -> bold module dashed lines + T101 shield walls
    t13 = MULTI_BRAND_DIR / "toshiba_tr_h13_if_t101_top.png"
    if t13.exists():
        _, bin13, *_ = _preprocess_vintage_image(cv2.imread(str(t13)), opts)
        dd13 = detect_dotted_dashed_outlines(bin13)
        assert dd13.counts_by_kind["dashed"] >= 4

    # 5. Yamaha CR-620 (`yamaha_tr_05_if_ic101_t101.png`) -> all 4 walls of T101 dashed box, 0 dotted FPs
    y5 = MULTI_BRAND_DIR / "yamaha_tr_05_if_ic101_t101.png"
    if y5.exists():
        _, bin_y5, *_ = _preprocess_vintage_image(cv2.imread(str(y5)), opts)
        dd_y5 = detect_dotted_dashed_outlines(bin_y5)
        assert dd_y5.counts_by_kind["dashed"] == 4
        assert dd_y5.counts_by_kind["dotted"] == 0


# ===========================================================================
# PART 2: External Edge-Pin / Board-Terminal Detection & Pin-Number OCR
# ===========================================================================

def test_synthetic_terminal_posts_square_pad_and_transistor_rejection():
    """
    Synthetic partial schematic with:
      - 3 hollow circular edge terminal posts (`○`) on a left dash-dot PCB border
        labeled `14`, `25`, `37`,
      - 1 hollow square terminal pad (`□`) labeled `N901`,
      - 1 circled NPN transistor inside (must NOT be mistaken for a terminal post!).
    Verify all 4 external ports are detected, accurately OCR'd, have unique
    LTspice-safe `to_net_flag_dict()` entries, and the transistor circle is rejected!
    """
    gray = _blank_canvas(680, 480)
    # Left dash-dot PCB border at x=120
    _draw_dash_dot_line(gray, (120, 20), (120, 460), long_dash=34, dot_len=4, gap=8, thickness=2)

    # 3 hollow circular terminal posts (`○`, r=10) at y=95, 195, 295 with inward horizontal wires
    posts_gt = [(120, 95, "14"), (120, 195, "25"), (120, 295, "37")]
    for px, py, num_txt in posts_gt:
        cv2.circle(gray, (px, py), 10, 255, -1)
        cv2.circle(gray, (px, py), 10, 0, 2)
        cv2.line(gray, (px + 10, py), (px + 180, py), 0, 2)
        cv2.putText(gray, num_txt, (px - 52, py + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.80, 0, 2, cv2.LINE_AA)

    # 1 hollow square terminal pad (`□`) at (120, 395) labeled "N901"
    cv2.rectangle(gray, (110, 385), (130, 405), 255, -1)
    cv2.rectangle(gray, (110, 385), (130, 405), 0, 2)
    cv2.line(gray, (130, 395), (300, 395), 0, 2)
    cv2.putText(gray, "N901", (28, 403), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 0, 2, cv2.LINE_AA)

    # Real NPN transistor circle inside the schematic at (430, 210) — MUST NOT be detected as terminal post!
    _draw_bjt_symbol(gray, 430, 210, r=20, thickness=2)

    binary = _binarize_clean(gray)
    # Pass NO pre-existing ocr_tokens so local padded RapidOCR micro-crop is exercised!
    ports = detect_external_edge_ports(gray, binary, elements=[], ocr_tokens=[], enable_local_ocr=True)

    # Transistor circle must NEVER appear in ports
    for p in ports:
        assert math.hypot(p.center_x - 430.0, p.center_y - 210.0) > 30.0, (
            f"Transistor circle falsely detected as external port: {p}"
        )

    # All 3 circular terminal posts + square pad N901 must be detected & OCR'd accurately!
    for gx, gy, expected_num in posts_gt:
        matches = [p for p in ports if math.hypot(p.center_x - gx, p.center_y - gy) <= 12.0]
        assert len(matches) == 1, f"Missing terminal post {expected_num} at ({gx},{gy}); got {ports}"
        p = matches[0]
        assert p.kind == "terminal_post"
        assert p.pin_number == expected_num, f"Expected pin_number={expected_num}, got {p}"
        assert p.label_name == f"PIN_{expected_num}"
        nf = p.to_net_flag_dict()
        assert nf["name"] == f"PIN_{expected_num}" and nf["is_external_port"] is True and nf["is_ground"] is False

    sq_matches = [p for p in ports if math.hypot(p.center_x - 120.0, p.center_y - 395.0) <= 14.0]
    assert len(sq_matches) == 1, f"Missing square pad N901; got {ports}"
    assert sq_matches[0].kind == "square_pad"
    assert sq_matches[0].pin_number == "N901" and sq_matches[0].label_name == "N901"


def test_synthetic_boundary_exiting_wires_with_ocr_port_labels():
    """
    Partial schematic / cropped tile where wires run straight to outer left/right
    tile edges carrying OCR pin numbers (`14`, `25`) and rail/signal labels (`IN`, `+B`).
    """
    gray = _blank_canvas(540, 360)

    # Left boundary wires entering from x=0
    cv2.line(gray, (0, 80), (200, 80), 0, 2)
    cv2.line(gray, (0, 220), (200, 220), 0, 2)
    # Right boundary wires exiting to x=539
    cv2.line(gray, (340, 120), (539, 120), 0, 2)
    cv2.line(gray, (340, 260), (539, 260), 0, 2)

    binary = _binarize_clean(gray)
    # Provide clean OCR tokens near each boundary wire tip (simulating Stage 4a OCR)
    ocr_tokens = [
        AnnotatedTextToken("IN", "IN", 36.0, 62.0, (20, 52, 32, 20), 0.96, "net"),
        AnnotatedTextToken("14", "14", 34.0, 202.0, (20, 192, 28, 20), 0.94, "other"),
        AnnotatedTextToken("+B", "+B", 502.0, 102.0, (486, 92, 32, 20), 0.95, "net"),
        AnnotatedTextToken("25", "25", 504.0, 242.0, (490, 232, 28, 20), 0.93, "other"),
        # Distractor component RefDes near wire — must NOT become an external port!
        AnnotatedTextToken("R12", "R12", 180.0, 62.0, (165, 52, 30, 20), 0.97, "refdes"),
    ]

    ports = detect_external_edge_ports(
        gray, binary, elements=[], ocr_tokens=ocr_tokens, enable_local_ocr=False
    )
    by_label = {p.label_name: p for p in ports}
    assert "IN" in by_label and by_label["IN"].edge_side == "L" and by_label["IN"].wire_dir == "R"
    assert "PIN_14" in by_label and by_label["PIN_14"].pin_number == "14" and by_label["PIN_14"].edge_side == "L"
    assert "+B" in by_label and by_label["+B"].edge_side == "R" and by_label["+B"].wire_dir == "L"
    assert "PIN_25" in by_label and by_label["PIN_25"].pin_number == "25" and by_label["PIN_25"].edge_side == "R"
    assert "R12" not in by_label


def test_real_pioneer_yamaha_toshiba_external_edge_ports():
    """
    Verify real-world external edge-pin detection & OCR on real Pioneer SX-550,
    Toshiba SA-725, and Yamaha CR-620 crops.
    """
    # 1. Always-present Pioneer SX-550 IC tiles (`25 S.MET` / `26 MUT` on ic_01, `20 MET` / `31` / `28 IND` on ic_03)
    ic01 = PIONEER_ICS_DIR / "ic_01_fm_if_ha1137.png"
    assert ic01.exists()
    bgr1 = cv2.imread(str(ic01))
    gray1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
    bin1 = cv2.adaptiveThreshold(gray1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
    toks1, _ = extract_ocr_tokens(gray1, bin1, is_dense_sheet=False)
    ports1 = detect_external_edge_ports(gray1, bin1, [], toks1, enable_local_ocr=True, max_local_ocr_crops=12)
    pnums1 = {p.pin_number for p in ports1 if p.pin_number}
    assert "25" in pnums1 and "26" in pnums1, f"Expected pins 25 & 26 on HA1137 tile, got {ports1}"

    ic03 = PIONEER_ICS_DIR / "ic_03_mpx_ha1156w.png"
    assert ic03.exists()
    bgr3 = cv2.imread(str(ic03))
    gray3 = cv2.cvtColor(bgr3, cv2.COLOR_BGR2GRAY)
    bin3 = cv2.adaptiveThreshold(gray3, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
    toks3, _ = extract_ocr_tokens(gray3, bin3, is_dense_sheet=False)
    ports3 = detect_external_edge_ports(gray3, bin3, [], toks3, enable_local_ocr=True, max_local_ocr_crops=12)
    pnums3 = {p.pin_number for p in ports3 if p.pin_number}
    assert {"20", "31", "28"}.issubset(pnums3), f"Expected pins 20, 31, 28 on HA1156W tile, got {ports3}"

    # 2. Curated multi-brand external-port fixtures (if present on disk)
    man_path = EXT_PORT_DIR / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text())
        for ex_id, min_hits, expected_sub in [
            ("pioneer_mut_pins_20_26", 6, {"25", "26", "27", "34", "20", "31"}),
            ("toshiba_ant_j001_300_75_g", 4, {"G", "AM_EXT"}),
            ("yamaha_main_right_edge_posts", 4, {"AL", "AR"}),
        ]:
            ex = next((e for e in man["examples"] if e["id"] == ex_id), None)
            if ex is None:
                continue
            bgr = cv2.imread(str(EXT_PORT_DIR / ex["image"]))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
            toks, _ = extract_ocr_tokens(gray, binary, is_dense_sheet=False)
            ports = detect_external_edge_ports(gray, binary, [], toks, enable_local_ocr=True, max_local_ocr_crops=18)

            hits = 0
            for gt in ex["ports"]:
                if any(math.hypot(p.center_x - gt["x"], p.center_y - gt["y"]) <= max(36.0, float(gt.get("radius", 10)) * 2.5) for p in ports):
                    hits += 1
            assert hits >= min_hits, f"{ex_id}: expected >= {min_hits} hits, got {hits} ({ports})"

            found_tokens = {p.pin_number for p in ports if p.pin_number} | {p.label_name for p in ports}
            for req in expected_sub:
                assert any(req in ft for ft in found_tokens), f"{ex_id}: missing {req} in {found_tokens}"


# ===========================================================================
# PART 3: Pass-2 Disconnected-Line & Unconnected-Pin Repair (Zero-Short Guard)
# ===========================================================================

def test_pass2_reconnects_faint_floating_wire_and_unconnected_pins():
    """
    Verify Pass-2 targeted local re-detection recovers:
      (a) a floating wire tip separated by a 40px faint gray line (gray=205)
          missed by Pass-1 binarization from an anchored bus,
      (b) an unconnected resistor pin connected via a 35px faint gray straight lead,
      (c) an unconnected pin connected via a faint gray 1-bend L-lead, and
      (d) two facing unconnected pins joined by a direct faint gray wire!
    """
    gray = _blank_canvas(620, 440)

    # Strong black wires (caught by Pass-1 binarization at thresh=150)
    # 1. Anchored horizontal bus seg 1: (60, 80) -> (210, 80)
    cv2.line(gray, (60, 80), (210, 80), 0, 2)
    # Faint gray bridge (gray=205, invisible to binary thresh=150!) across 40px gap: (210, 80) -> (250, 80)
    cv2.line(gray, (210, 80), (250, 80), 205, 2)
    # Floating wire segment seg 2: (250, 80) -> (380, 80) (0 Pass-1 pin touches!)
    cv2.line(gray, (250, 80), (380, 80), 0, 2)

    # 2. Anchored bus seg 3 at y=190: (250, 190) -> (420, 190)
    cv2.line(gray, (250, 190), (420, 190), 0, 2)
    # Faint gray lead (gray=208) from unconnected pin R1.p1 (210, 190) -> (250, 190)
    cv2.line(gray, (210, 190), (250, 190), 208, 2)

    # 3. Anchored vertical bus seg 4 at x=490: (490, 160) -> (490, 320)
    cv2.line(gray, (490, 160), (490, 320), 0, 2)
    # Faint gray L-bend from unconnected pin R2.p1 (450, 280) -> (472, 280) -> (472, 250) -> wait: 1-bend hits x=490!
    # Horizontal out from R2.p1 (450, 280) -> (472, 280) then straight up to seg 5? Let's make seg 5 horizontal at y=245:
    cv2.line(gray, (450, 245), (560, 245), 0, 2)
    cv2.line(gray, (430, 285), (465, 285), 205, 2)
    cv2.line(gray, (465, 285), (465, 245), 205, 2)

    # 4. Direct faint gray wire between two facing unconnected pins R3.p1 (150, 360) <-> R4.p0 (230, 360)
    cv2.line(gray, (150, 360), (230, 360), 208, 2)

    # Pass-1 binarization misses ALL gray=205/208 faint lines!
    binary = _binarize_clean(gray, thresh=150)
    assert int(np.sum(binary[78:83, 215:245] > 0)) == 0, "Faint bridge should be absent in Pass-1 binary"

    traced_segs = [
        TraceSegment(id=1, orient="H", x1=60.0, y1=80.0, x2=210.0, y2=80.0, hw=1.5, net_name="N001"),
        TraceSegment(id=2, orient="H", x1=250.0, y1=80.0, x2=380.0, y2=80.0, hw=1.5, net_name="N002"),  # floating!
        TraceSegment(id=3, orient="H", x1=250.0, y1=190.0, x2=420.0, y2=190.0, hw=1.5, net_name="N003"),
        TraceSegment(id=5, orient="H", x1=450.0, y1=245.0, x2=560.0, y2=245.0, hw=1.5, net_name="N005"),
    ]

    comp_elements = [
        # comp 0: anchors seg 1 (N001) on left, has unconnected right pin p1 at (210, 190) -> faint lead to seg 3!
        DetectedElement(
            id="r0", comp_type="res", bbox=(160, 178, 50, 24), cx=185.0, cy=190.0,
            ports=[
                {"name": "p0", "side": "L", "x": 160.0, "y": 190.0, "source": "vision"},
                {"name": "p1", "side": "R", "x": 210.0, "y": 190.0, "source": "vision"},
            ],
        ),
        # comp 1: anchors seg 3 & seg 5 via dummy touched pin; unconnected right pin at (430, 285) -> faint L-bend to seg 5!
        DetectedElement(
            id="r1", comp_type="res", bbox=(380, 273, 50, 24), cx=405.0, cy=285.0,
            ports=[
                {"name": "p0", "side": "L", "x": 380.0, "y": 285.0, "source": "vision"},
                {"name": "p1", "side": "R", "x": 430.0, "y": 285.0, "source": "vision"},
            ],
        ),
        # comp 2 & comp 3: facing unconnected pins joined by direct faint wire at y=360
        DetectedElement(
            id="r2", comp_type="res", bbox=(100, 348, 50, 24), cx=125.0, cy=360.0,
            ports=[
                {"name": "p0", "side": "L", "x": 100.0, "y": 360.0, "source": "vision"},
                {"name": "p1", "side": "R", "x": 150.0, "y": 360.0, "source": "vision"},
            ],
        ),
        DetectedElement(
            id="r3", comp_type="res", bbox=(230, 348, 50, 24), cx=255.0, cy=360.0,
            ports=[
                {"name": "p0", "side": "L", "x": 230.0, "y": 360.0, "source": "vision"},
                {"name": "p1", "side": "R", "x": 280.0, "y": 360.0, "source": "vision"},
            ],
        ),
    ]

    comp_touches = {
        0: [PinTouch(x=60.0, y=80.0, net_name="N001", port_name="p0", side="L", from_keypoint=True)],
        1: [
            PinTouch(x=420.0, y=190.0, net_name="N003", port_name="p0", side="L", from_keypoint=True),
            PinTouch(x=560.0, y=245.0, net_name="N005", port_name="extra", side="R", from_keypoint=True),
        ],
        2: [PinTouch(x=100.0, y=360.0, net_name="N010", port_name="p0", side="L", from_keypoint=True)],
        3: [PinTouch(x=280.0, y=360.0, net_name="N011", port_name="p1", side="R", from_keypoint=True)],
    }

    body_mask = np.zeros_like(binary)
    for el in comp_elements:
        bx, by, bw, bh = el.bbox
        cv2.rectangle(body_mask, (bx + 2, by + 2), (bx + bw - 2, by + bh - 2), 255, -1)

    res = repair_disconnected_wires_and_pins(
        traced_segs,
        comp_elements,
        comp_touches,
        gray=gray,
        binary=binary,
        comp_body_mask=body_mask,
        stroke_w=2.0,
        max_gap_px=60.0,
    )

    assert 2 in res.floating_seg_ids, f"Segment 2 should be flagged as floating: {res}"
    assert res.repaired_floating_wires >= 1, f"Floating seg 2 should be bridged to seg 1: {res}"
    assert (1, 2) in res.segment_unions or (2, 1) in res.segment_unions, f"Expected union (1,2), got {res.segment_unions}"
    assert res.reconnected_pins >= 4, f"Expected >=4 reconnected pins (r0.p1, r1.p1, r2.p1, r3.p0), got {res}"

    # Verify r0.p1 connected to seg 3, r1.p1 L-bent to seg 5, and r2.p1 + r3.p0 linked via direct repaired segment
    by_comp_port = {(lk.comp_idx, lk.port_name): lk for lk in res.reconnected_pin_links}
    assert by_comp_port[(0, "p1")].seg_id == 3
    assert by_comp_port[(1, "p1")].seg_id == 5
    assert by_comp_port[(2, "p1")].repaired_seg_idx is not None
    assert by_comp_port[(2, "p1")].repaired_seg_idx == by_comp_port[(3, "p0")].repaired_seg_idx


def test_pass2_strictly_refuses_foreign_wire_shorts_bodies_dotted_and_white_gaps():
    """
    ZERO-SHORT SAFETY GUARD: Pass-2 MUST refuse to bridge:
      1. Across a foreign vertical wire sitting in the gap (even if faint ink exists!),
      2. Through a foreign component body sitting in the gap,
      3. Along a `dotted_mask` dashed outline, and
      4. Across clean white paper between two distinct already-anchored nets!
    """
    gray = _blank_canvas(600, 440)

    # Case 1 (y=70): floating seg 10 (60..180) -> faint ink -> seg 11 (230..360), BLOCKED by foreign V wire seg 99 at x=205!
    cv2.line(gray, (60, 70), (180, 70), 0, 2)
    cv2.line(gray, (180, 70), (230, 70), 205, 2)
    cv2.line(gray, (230, 70), (360, 70), 0, 2)
    cv2.line(gray, (205, 30), (205, 115), 0, 2)

    # Case 2 (y=170): floating seg 20 (60..180) -> faint ink -> seg 21 (230..360), BLOCKED by component body at x=192..218!
    cv2.line(gray, (60, 170), (180, 170), 0, 2)
    cv2.line(gray, (180, 170), (230, 170), 205, 2)
    cv2.line(gray, (230, 170), (360, 170), 0, 2)

    # Case 3 (y=260): floating seg 30 (60..180) -> faint ink -> seg 31 (230..360), BLOCKED by dotted_mask!
    cv2.line(gray, (60, 260), (180, 260), 0, 2)
    cv2.line(gray, (180, 260), (230, 260), 205, 2)
    cv2.line(gray, (230, 260), (360, 260), 0, 2)

    # Case 4 (y=350): two DIFFERENT already-anchored nets seg 40 (60..180) & seg 41 (192..340) separated by pure white gap (12px)!
    cv2.line(gray, (60, 350), (180, 350), 0, 2)
    cv2.line(gray, (192, 350), (340, 350), 0, 2)

    binary = _binarize_clean(gray, thresh=150)

    dotted_mask = np.zeros_like(binary)
    cv2.line(dotted_mask, (182, 260), (228, 260), 255, 3)

    body_mask = np.zeros_like(binary)
    cv2.rectangle(body_mask, (192, 155), (218, 185), 255, -1)

    traced_segs = [
        TraceSegment(id=10, orient="H", x1=60, y1=70, x2=180, y2=70, hw=1.5, net_name="F10"),
        TraceSegment(id=11, orient="H", x1=230, y1=70, x2=360, y2=70, hw=1.5, net_name="N11"),
        TraceSegment(id=99, orient="V", x1=205, y1=30, x2=205, y2=115, hw=1.5, net_name="N99_FOREIGN"),
        TraceSegment(id=20, orient="H", x1=60, y1=170, x2=180, y2=170, hw=1.5, net_name="F20"),
        TraceSegment(id=21, orient="H", x1=230, y1=170, x2=360, y2=170, hw=1.5, net_name="N21"),
        TraceSegment(id=30, orient="H", x1=60, y1=260, x2=180, y2=260, hw=1.5, net_name="F30"),
        TraceSegment(id=31, orient="H", x1=230, y1=260, x2=360, y2=260, hw=1.5, net_name="N31"),
        TraceSegment(id=40, orient="H", x1=60, y1=350, x2=180, y2=350, hw=1.5, net_name="N40"),
        TraceSegment(id=41, orient="H", x1=192, y1=350, x2=340, y2=350, hw=1.5, net_name="N41"),
    ]

    # Anchor N11, N99_FOREIGN, N21, N31, N40, N41 (leaving F10, F20, F30 floating!)
    comp_elements = [
        DetectedElement(id="c_anchor", comp_type="ic", bbox=(500, 30, 40, 340), cx=520.0, cy=200.0, ports=[]),
    ]
    comp_touches = {
        0: [
            PinTouch(x=360, y=70, net_name="N11"),
            PinTouch(x=205, y=30, net_name="N99_FOREIGN"),
            PinTouch(x=360, y=170, net_name="N21"),
            PinTouch(x=360, y=260, net_name="N31"),
            PinTouch(x=60, y=350, net_name="N40"),
            PinTouch(x=340, y=350, net_name="N41"),
        ]
    }

    res = repair_disconnected_wires_and_pins(
        traced_segs,
        comp_elements,
        comp_touches,
        gray=gray,
        binary=binary,
        dotted_mask=dotted_mask,
        comp_body_mask=body_mask,
        stroke_w=2.0,
        max_gap_px=60.0,
    )

    assert len(res.added_segments) == 0, f"Safety guard breached! Added forbidden bridges: {res.added_segments}"
    assert len(res.segment_unions) == 0, f"Safety guard breached! Added forbidden unions: {res.segment_unions}"
    assert res.repaired_floating_wires == 0
