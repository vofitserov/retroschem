"""
Unit and multi-brand real-schematic tests for vertical OCR improvements:
1. Red-highlight, long-wire, and border-tooth crop cleaning.
2. Domain-scored dual-orientation (0° vs 180°) recognition (e.g. Yamaha WZ-061 vs 190ZM).
3. Pixel-level decimal-dot recovery (47M -> 4.7M, 82K -> 8.2K, 8 2K -> 8.2K; no false dots on 27K/430K).
4. Lowered-subscript baseline alignment and vertical OCR repair rules (Im->1Meg, R220K->220k, R6430K->R6+430k, R554.3K->R55+4.3k, 1/5V->1u, 0807->D807).
5. Parallel orientation affinity in global OCR assignment.
6. Component-anchored flanking-strip vertical OCR rescue on real Pioneer & Yamaha schematics.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.ocr.associate import annotate_elements_with_ocr
from backend.ocr.classify import classify_text_token
from backend.ocr.raw_box import _extract_tokens_from_raw_box
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.ocr.vertical_ocr import (
    align_lowered_subscript_crop,
    clean_vertical_text_crop,
    recognize_vertical_crops_dual_orientation,
    recover_missing_decimal_dot,
    strip_red_highlights_for_ocr,
)

ROOT = Path(__file__).resolve().parent.parent
HIRES_TILES = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_TILES = ROOT / "training" / "multi_brand_tiles" / "images"


# ---------------------------------------------------------------------------
# 1. Synthetic Unit Tests: Cleaning, Dual-Orientation, Decimal Dot, Subscript
# ---------------------------------------------------------------------------

def test_strip_red_highlights_preserves_black_text():
    bgr = np.full((60, 120, 3), 255, dtype=np.uint8)
    # Thick red Yamaha highlight ribbon across middle
    cv2.line(bgr, (0, 30), (120, 30), (135, 140, 240), 20)
    # Crisp black text on top of red ribbon
    cv2.putText(bgr, "8.2K", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 2)
    cleaned = strip_red_highlights_for_ocr(bgr, bgr)
    # Red ribbon background pixels became white while black text stays dark
    assert int(cleaned[30, 5, 0]) == 255
    assert int(cleaned[30, 5, 2]) == 255
    assert int(np.min(cleaned[:, 16:100])) < 50


def test_clean_vertical_text_crop_erases_intruding_resistor_teeth():
    crop = np.full((50, 90, 3), 255, dtype=np.uint8)
    # Intruding resistor zig-zag teeth along top border y=0..9
    for tx in (14, 34, 54, 74):
        cv2.fillPoly(crop, [np.array([[tx - 6, 0], [tx + 6, 0], [tx, 9]], np.int32)], (10, 10, 10))
    # Real text band in middle y=16..38
    cv2.putText(crop, "110K", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (10, 10, 10), 2)
    _, tight = clean_vertical_text_crop(crop, return_tight_unpadded=True)
    # Top teeth should be completely removed so tight height matches text (~22-28px), not 45px
    assert tight.shape[0] <= 32


def test_dual_orientation_prefers_domain_zener_over_upside_down_gibberish(monkeypatch):
    monkeypatch.setattr("backend.ocr.electronics_ocr.is_electronics_ocr_available", lambda: True)
    dummy_crop = np.full((32, 80, 3), 255, dtype=np.uint8)
    cv2.putText(dummy_crop, "WZ 061", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 2)

    # First half (0°): returns 'WZ 061' (0.72); second half (180°): returns '190ZM' (0.76)
    monkeypatch.setattr(
        "backend.ocr.electronics_ocr.recognize_general_ocr_crops",
        lambda imgs, **kwargs: [("WZ 061", 0.72), ("190ZM", 0.76)],
    )
    out = recognize_vertical_crops_dual_orientation(None, [dummy_crop], classify_text_token)
    assert len(out) == 1
    assert out[0][0] == "WZ 061"

    # Reverse case: if 0° reads upside-down gibberish '190ZM' (0.76) and 180° reads 'WZ 061' (0.72),
    # domain-scored dual-orientation MUST pick 'WZ 061'!
    monkeypatch.setattr(
        "backend.ocr.electronics_ocr.recognize_general_ocr_crops",
        lambda imgs, **kwargs: [("190ZM", 0.76), ("WZ 061", 0.72)],
    )
    out2 = recognize_vertical_crops_dual_orientation(None, [dummy_crop], classify_text_token)
    assert out2[0][0] == "WZ 061"


def test_pixel_decimal_dot_recovery_true_vs_false_controls():
    # True decimal: '4.7M' drawn cleanly with baseline dot between '4' and '7'
    img_dot = np.full((44, 92, 3), 255, dtype=np.uint8)
    cv2.putText(img_dot, "4", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.circle(img_dot, (30, 33), 2, (10, 10, 10), -1)  # explicit low-baseline decimal dot
    cv2.putText(img_dot, "7", (36, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.putText(img_dot, "M", (58, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    assert recover_missing_decimal_dot("47M", img_dot) == "4.7M"

    # True widened gap with explicit CRNN space ('8 2K' -> '8.2K')
    img_gap = np.full((44, 96, 3), 255, dtype=np.uint8)
    cv2.putText(img_gap, "8", (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.putText(img_gap, "2", (38, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    cv2.putText(img_gap, "K", (60, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    assert recover_missing_decimal_dot("8 2K", img_gap) == "8.2K"

    # Negative control: normal tightly-kerned '47K' with NO dot must stay '47K'!
    img_no_dot = np.full((44, 80, 3), 255, dtype=np.uint8)
    cv2.putText(img_no_dot, "47K", (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    assert recover_missing_decimal_dot("47K", img_no_dot) == "47K"


def test_align_lowered_subscript_crop_detects_lowered_digit():
    img = np.full((52, 60, 3), 255, dtype=np.uint8)
    # Tall capital 'R' at y=6..36, small lowered subscript '2' at y=28..46
    cv2.putText(img, "R", (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 2)
    cv2.putText(img, "2", (34, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 10, 10), 2)
    aligned = align_lowered_subscript_crop(img)
    assert aligned is not None
    assert aligned.shape[0] >= 36


# ---------------------------------------------------------------------------
# 2. Vertical OCR Token Repair & Glued RefDes+Value Splitting Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected_roles_texts",
    [
        ("Im", [("value", "1Meg")]),
        ("IM", [("value", "1Meg")]),
        ("R220K", [("value", "220k")]),
        ("Rs22K", [("value", "22k")]),
        ("1/5V", [("value", "1u")]),
        ("1V/5V", [("value", "1u")]),
        ("WZ 061", [("part_number", "WZ-061")]),
        ("HZ 6C", [("part_number", "HZ6C")]),
        ("8 2K", [("value", "8.2k")]),
        ("R6430K", [("refdes", "R6"), ("value", "430k")]),
        ("R6411K", [("refdes", "R64"), ("value", "11k")]),
        ("R554.3K", [("refdes", "R55"), ("value", "4.3k")]),
        ("R603.6K", [("refdes", "R60"), ("value", "3.6k")]),
        ("IR4 M", [("refdes", "R4"), ("value", "1Meg")]),
    ],
)
def test_vertical_ocr_repairs_and_glued_splits(raw: str, expected_roles_texts):
    toks = _extract_tokens_from_raw_box(raw, 10, 10, 50, 90, 0.80)
    got = [(t.role, t.text) for t in toks if t.role != "other"]
    assert got == expected_roles_texts


def test_parallel_orientation_affinity_binds_vertical_to_vertical_and_horiz_to_horiz():
    # Vertical resistor and horizontal resistor at identical distance (~24px) from one vertical
    # value ('110k') and one horizontal value ('220k'): parallel-orientation affinity must match each!
    el_v = DetectedElement(id="ev", comp_type="res", bbox=(100, 100, 30, 60), cx=115.0, cy=130.0, rotation="R0")
    el_h = DetectedElement(id="eh", comp_type="res", bbox=(155, 115, 60, 30), cx=185.0, cy=130.0, rotation="R90")
    # Put both tokens symmetrically between them so only orientation breaks the tie
    t_vert = AnnotatedTextToken(
        text="110k", raw_text="110K", cx=142.0, cy=130.0, bbox=(132, 102, 20, 56),
        score=0.80, role="value", comp_hint="res", parsed_value=110e3,
    )
    t_horiz = AnnotatedTextToken(
        text="220k", raw_text="220K", cx=142.0, cy=130.0, bbox=(114, 120, 56, 20),
        score=0.80, role="value", comp_hint="res", parsed_value=220e3,
    )
    els, _, _ = annotate_elements_with_ocr([el_v, el_h], [t_vert, t_horiz])
    by_id = {e.id: e for e in els}
    assert by_id["ev"].value == "110k"
    assert by_id["eh"].value == "220k"


def test_diode_refdes_0807_recovered_as_d807():
    z = DetectedElement(id="z1", comp_type="zener", bbox=(100, 100, 44, 44), cx=122.0, cy=122.0, rotation="R0")
    tok = AnnotatedTextToken(
        text="0807", raw_text="0807", cx=162.0, cy=122.0, bbox=(150, 96, 24, 52),
        score=0.73, role="other", comp_hint=None, parsed_value=None,
    )
    els, _, _ = annotate_elements_with_ocr([z], [tok])
    assert els[0].refdes == "D807"


# ---------------------------------------------------------------------------
# 3. Real Multi-Brand Schematic Vertical OCR Integration Tests
# ---------------------------------------------------------------------------

def _extract(path: Path):
    if not path.exists():
        pytest.skip(f"Fixture not available: {path}")
    return extract_schematic_from_gif(path.read_bytes(), path.name, CVOptions())["schematic"]


def test_pioneer_tile08_vertical_resistors_all_nine_exact_values():
    sch = _extract(HIRES_TILES / "tile_08_af_muting.png")
    res_vals = sorted(c.value for c in sch.components if c.type == "res")
    # All 9 resistors on Pioneer SX-550 AF Muting: 4.7M x2, 430k x2, 1M, 470k, 220k, 110k, 22k!
    assert res_vals == sorted(["4.7Meg", "4.7Meg", "430k", "430k", "1Meg", "470k", "220k", "110k", "22k"])
    # No bogus 'R220K' RefDes
    assert all(c.refdes != "R220K" for c in sch.components)


def test_pioneer_tile12_glued_vertical_resistors_split_cleanly():
    sch = _extract(HIRES_TILES / "tile_12_psu_reg.png")
    by_ref = {c.refdes: c.value for c in sch.components if c.type == "res"}
    assert by_ref.get("R55") == "4.3k"
    assert by_ref.get("R60") == "3.6k"
    assert by_ref.get("R64") == "11k"
    assert any(c.type == "res" and c.value == "3.9k" for c in sch.components)


def test_yamaha_val06_vertical_8k2_d807_d804_and_all_resistors():
    sch = _extract(MULTI_BRAND_TILES / "yamaha_val_06_power_supply_reg.png")
    by_ref = {c.refdes: c for c in sch.components}
    # Vertical 8.2K (previously misread 10x high as 82k!)
    assert by_ref["R805"].value == "8.2k"
    # Vertical R806..R813 exact values + R810 preserved intact
    assert by_ref["R806"].value == "18k"
    assert by_ref["R807"].value == "47k"
    assert by_ref["R808"].value == "3.9k"
    assert by_ref["R809"].value == "27k"
    assert by_ref["R810"].value == "3.9k"
    assert by_ref["R811"].value == "22k"
    assert by_ref["R813"].value == "100"
    # Vertical D807 (previously 0807 -> fallback D3) & D804
    assert by_ref["D807"].type == "zener"
    assert by_ref["D807"].part_number == "HZ6C"
    assert by_ref["D804"].type == "diode"
    assert by_ref["D804"].part_number == "W03B"
