"""
Comprehensive unit and multi-brand integration tests for diode, Zener diode,
diagonal bridge rectifier, polarity verification, and polcap disambiguation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.vector_decomp.diode_verifier import (
    cathode_dir_to_rotation,
    classify_diode_or_polcap,
    detect_diagonal_bridge_diodes,
    flip_rotation_180,
    rotation_to_cathode_dir,
    sync_diode_zener_rotation,
)
from backend.ocr.associate import _refine_comp_type_from_evidence
from backend.ocr.classify import classify_text_token
from backend.vector_decomp.schema import DetectedElement
from backend.vision_model.fusion import _reconcile_borderline_classes_with_ocr

ROOT = Path(__file__).resolve().parent.parent
HIRES_TILES = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_TILES = ROOT / "training" / "multi_brand_tiles" / "images"
REAL_GIFS = ROOT / "schematics"


# ---------------------------------------------------------------------------
# Synthetic Symbol Drawing Helpers
# ---------------------------------------------------------------------------

def _orient_canvas(img: np.ndarray, direction: str) -> np.ndarray:
    """Rotate a canonical downward ('D') vertical symbol canvas to D/U/R/L."""
    if direction == "D":
        return img
    if direction == "U":
        return cv2.flip(img, 0)
    if direction == "R":
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if direction == "L":
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    raise ValueError(direction)


def _draw_synthetic_diode(
    direction: str = "D",
    *,
    hollow: bool = False,
    zener: bool = False,
    size: int = 160,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    canvas = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    # Entering axial leads
    cv2.line(canvas, (c, 16), (c, c - 18), 255, 2)
    cv2.line(canvas, (c, c + 18), (c, size - 16), 255, 2)
    # Triangle pointing DOWN: base at c-18, apex at c+16
    tri = np.array([[c - 18, c - 18], [c + 18, c - 18], [c, c + 16]], np.int32)
    if hollow:
        cv2.polylines(canvas, [tri], True, 255, 2)
    else:
        cv2.fillPoly(canvas, [tri], 255)
    # Perpendicular cathode bar at c+17
    cv2.line(canvas, (c - 18, c + 17), (c + 18, c + 17), 255, 3)
    if zener:
        # Opposite-side Zener bent wings (left bends down/outward, right bends up/inward)
        cv2.line(canvas, (c - 18, c + 17), (c - 24, c + 25), 255, 3)
        cv2.line(canvas, (c + 18, c + 17), (c + 24, c + 9), 255, 3)
    out = _orient_canvas(canvas, direction)
    bbox = (c - 26, c - 26, 52, 52)
    return out, bbox


def _draw_synthetic_polcap(axis: str = "V", *, size: int = 160) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    canvas = np.zeros((size, size), dtype=np.uint8)
    c = size // 2
    # Entering vertical leads
    cv2.line(canvas, (c, 16), (c, c - 16), 255, 2)
    cv2.line(canvas, (c, c + 16), (c, size - 16), 255, 2)
    # Top hollow/hatched plate (equal full width)
    cv2.rectangle(canvas, (c - 18, c - 16), (c + 18, c - 5), 255, 2)
    # Pure white gap between plates
    # Bottom solid plate (equal full width)
    cv2.rectangle(canvas, (c - 18, c + 5), (c + 18, c + 14), 255, -1)
    if axis == "H":
        canvas = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    return canvas, (c - 24, c - 22, 48, 44)


# ---------------------------------------------------------------------------
# 1. Canonical Orientation & 180-Degree Flip Invariant Tests
# ---------------------------------------------------------------------------

def test_diode_zener_orientation_maps_are_exact_180_opposites():
    for d in ("U", "D", "L", "R"):
        d_rot = cathode_dir_to_rotation("diode", d)
        z_rot = cathode_dir_to_rotation("zener", d)
        assert rotation_to_cathode_dir("diode", d_rot) == d
        assert rotation_to_cathode_dir("zener", z_rot) == d
        assert flip_rotation_180(d_rot) == z_rot
        assert flip_rotation_180(z_rot) == d_rot


def test_ocr_and_fusion_diode_zener_refinement_preserves_cathode_polarity():
    # A diode pointing UP is R180; refining it to 'zener' MUST flip rotation to R0 (zener UP)!
    el1 = DetectedElement(
        id="e1",
        comp_type="diode",
        bbox=(100, 100, 32, 32),
        cx=116.0,
        cy=116.0,
        rotation="R180",
        confidence=0.85,
    )
    _refine_comp_type_from_evidence(el1, "zener", source="value")
    assert el1.comp_type == "zener"
    assert el1.rotation == "R0"
    assert rotation_to_cathode_dir(el1.comp_type, el1.rotation) == "U"

    # Reversing via part_number (e.g. '1S2473') MUST flip back from zener R0 -> diode R180!
    el1.part_number = "1S2473"
    _reconcile_borderline_classes_with_ocr([el1])
    assert el1.comp_type == "diode"
    assert el1.rotation == "R180"
    assert rotation_to_cathode_dir(el1.comp_type, el1.rotation) == "U"

    # Also verify horizontal Left/Right via sync_diode_zener_rotation
    el2 = DetectedElement(id="e2", comp_type="diode", bbox=(0, 0, 32, 32), cx=16.0, cy=16.0, rotation="R90")
    assert rotation_to_cathode_dir(el2.comp_type, el2.rotation) == "L"
    sync_diode_zener_rotation(el2, "zener")
    assert el2.comp_type == "zener"
    assert el2.rotation == "R270"
    assert rotation_to_cathode_dir(el2.comp_type, el2.rotation) == "L"


# ---------------------------------------------------------------------------
# 2. Synthetic Pixel Verifier Tests (Solid, Hollow, Zener, Polcap, Red Ink, 45° Bridge)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction", ["D", "U", "R", "L"])
def test_classify_synthetic_solid_diode_all_orientations(direction: str):
    canvas, bbox = _draw_synthetic_diode(direction, hollow=False, zener=False)
    res = classify_diode_or_polcap(canvas, bbox)
    assert res.verdict == "diode"
    assert res.cathode_dir == direction
    assert not res.has_zener_wings
    assert res.corr >= 0.96


@pytest.mark.parametrize("direction", ["D", "U", "R", "L"])
def test_classify_synthetic_hollow_diode_all_orientations(direction: str):
    canvas, bbox = _draw_synthetic_diode(direction, hollow=True, zener=False)
    res = classify_diode_or_polcap(canvas, bbox)
    assert res.verdict == "diode"
    assert res.is_hollow_triangle
    assert res.cathode_dir == direction


@pytest.mark.parametrize("direction", ["D", "U", "R", "L"])
def test_classify_synthetic_zener_diode_all_orientations(direction: str):
    canvas, bbox = _draw_synthetic_diode(direction, hollow=False, zener=True)
    res = classify_diode_or_polcap(canvas, bbox)
    assert res.verdict == "zener"
    assert res.has_zener_wings
    assert res.cathode_dir == direction


@pytest.mark.parametrize("axis", ["V", "H"])
def test_classify_synthetic_polcap_not_flipped_to_diode(axis: str):
    canvas, bbox = _draw_synthetic_polcap(axis)
    res = classify_diode_or_polcap(canvas, bbox)
    assert res.verdict == "polcap"


def test_red_highlighter_stripped_for_yamaha_style_diode():
    canvas, bbox = _draw_synthetic_diode("R", hollow=False, zener=False)
    # Build BGR image with white background, black diode, and thick Yamaha red highlight band
    bgr = np.full((160, 160, 3), 255, dtype=np.uint8)
    # Thick red signal-path stripe right along the horizontal wire (would break naive binary!)
    cv2.line(bgr, (0, 80), (160, 80), (140, 145, 240), 22)
    bgr[canvas > 0] = (15, 15, 15)
    # Naive binarization turns the red band into ink too
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = (gray < 210).astype(np.uint8) * 255
    res = classify_diode_or_polcap(binary, bbox, gray=gray, bgr=bgr)
    assert res.verdict == "diode"
    assert res.cathode_dir == "R"


def test_detect_synthetic_45deg_diamond_bridge_rectifier():
    # Draw an axis-aligned 4-diode square bridge, then rotate it -45° to form a diamond bridge!
    sq = np.zeros((360, 360), dtype=np.uint8)
    # Square wires from (100,100) to (260,260)
    cv2.rectangle(sq, (100, 100), (260, 260), 255, 3)
    # 4 corner dots
    for cx_d, cy_d in ((100, 100), (260, 100), (260, 260), (100, 260)):
        cv2.circle(sq, (cx_d, cy_d), 6, 255, -1)
    # Stamp 4 solid diodes onto the 4 sides (all pointing toward bottom-right DC+ vertex (260,260))
    # Top arm: points RIGHT
    cv2.fillPoly(sq, [np.array([[162, 84], [162, 116], [194, 100]], np.int32)], 255)
    cv2.line(sq, (196, 84), (196, 116), 255, 3)
    # Bottom arm: points RIGHT
    cv2.fillPoly(sq, [np.array([[162, 244], [162, 276], [194, 260]], np.int32)], 255)
    cv2.line(sq, (196, 244), (196, 276), 255, 3)
    # Left arm: points DOWN
    cv2.fillPoly(sq, [np.array([[84, 162], [116, 162], [100, 194]], np.int32)], 255)
    cv2.line(sq, (84, 196), (116, 196), 255, 3)
    # Right arm: points DOWN
    cv2.fillPoly(sq, [np.array([[244, 162], [276, 162], [260, 194]], np.int32)], 255)
    cv2.line(sq, (244, 196), (276, 196), 255, 3)

    # Rotate -45° CW so square becomes a classic 45° diamond bridge!
    M = cv2.getRotationMatrix2D((180.0, 180.0), -45.0, 1.0)
    diamond = cv2.warpAffine(sq, M, (360, 360), flags=cv2.INTER_NEAREST, borderValue=0)

    found = detect_diagonal_bridge_diodes(diamond, existing_elements=[])
    assert len(found) == 4
    assert all(el.comp_type == "diode" for el in found)
    assert all(len(el.ports) == 2 for el in found)


# ---------------------------------------------------------------------------
# 3. Japanese & Vintage Diode / Zener OCR Classification Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected_text,expected_hint",
    [
        ("ISI885", "1S1885", "diode"),
        ("IS1885", "1S1885", "diode"),
        ("1S2473", "1S2473", "diode"),
        ("IS2473", "1S2473", "diode"),
        ("02ZI5A", "02Z15A", "zener"),
        ("02Z15A", "02Z15A", "zener"),
        ("O2Z12A", "02Z12A", "zener"),
        ("M4C-41", "M4C-41", "diode"),
        ("STV-3H", "STV3H", "diode"),
        ("EQA01-15R", "EQA01-15R", "zener"),
        ("WZ-140", "WZ-140", "zener"),
        ("BZ-320", "BZ-320", "zener"),
        ("HZ6C", "HZ6C", "zener"),
        ("W03B", "W03B", "diode"),
    ],
)
def test_japanese_diode_and_zener_ocr_patterns(raw: str, expected_text: str, expected_hint: str):
    info = classify_text_token(raw)
    assert info["role"] == "part_number"
    assert info["text"] == expected_text
    assert info["comp_hint"] == expected_hint


# ---------------------------------------------------------------------------
# 4. Real Multi-Brand End-to-End Integration Tests
# ---------------------------------------------------------------------------

def _extract(path: Path):
    if not path.exists():
        pytest.skip(f"Fixture not available: {path}")
    return extract_schematic_from_gif(path.read_bytes(), path.name, CVOptions())["schematic"]


def test_pioneer_tile08_af_muting_d1_1s2473_not_polcap():
    sch = _extract(HIRES_TILES / "tile_08_af_muting.png")
    diodes = [c for c in sch.components if c.type == "diode"]
    polcaps = [c for c in sch.components if c.type == "polcap"]
    assert len(diodes) == 1
    assert diodes[0].refdes in ("", "D1")  # never auto-numbered when subscript D1 isn't read by OCR
    assert diodes[0].annotations.get("refdes_source") in ("none", "ocr")
    assert diodes[0].part_number == "1S2473"
    assert diodes[0].rotation == "R180"  # diode pointing UP
    assert len(polcaps) == 3  # C3, C4, C5 preserved intact


def test_pioneer_tile11_no_false_positive_vector_diode():
    sch = _extract(HIRES_TILES / "tile_11_pwr_diff_pair.png")
    diodes = [c for c in sch.components if c.type in ("diode", "zener")]
    assert len(diodes) == 3
    assert all(c.type == "diode" for c in diodes)


def test_pioneer_tile12_psu_all_five_diodes_and_zeners():
    sch = _extract(HIRES_TILES / "tile_12_psu_reg.png")
    diodes = [c for c in sch.components if c.type == "diode"]
    zeners = [c for c in sch.components if c.type == "zener"]
    polcaps = [c for c in sch.components if c.type == "polcap"]
    assert len(diodes) == 3  # D12 (L R90), D13 (U R180), D14 (U R180)
    assert sorted(d.rotation for d in diodes) == ["R180", "R180", "R90"]
    assert len(zeners) == 2  # ZD15 WZ-140 (U R0), D17 (D R180)
    assert any(z.part_number == "WZ-140" and z.rotation == "R0" for z in zeners)
    assert any(z.rotation == "R180" for z in zeners)
    assert len(polcaps) >= 8


def test_pioneer_val01_am_ic_both_antiparallel_1s2473_diodes():
    sch = _extract(MULTI_BRAND_TILES / "pioneer_val_01_am_ic_ha1138.png")
    diodes = [c for c in sch.components if c.type == "diode"]
    assert len(diodes) == 2  # D3 (DOWN R0) & D4 (UP R180), zero false positives
    assert sorted(d.rotation for d in diodes) == ["R0", "R180"]
    assert all(d.part_number == "1S2473" for d in diodes)


def test_pioneer_val06_psu_bz320_zener_recovered():
    sch = _extract(MULTI_BRAND_TILES / "pioneer_val_06_psu_reg.png")
    zeners = [c for c in sch.components if c.type == "zener"]
    diodes = [c for c in sch.components if c.type == "diode"]
    assert len(diodes) == 4
    assert len(zeners) == 2
    assert any(z.part_number == "WZ-140" and z.rotation == "R0" for z in zeners)
    assert any(z.part_number == "BZ-320" and z.rotation == "R180" for z in zeners)


def test_toshiba_val06_psu_1s1885_02z15a_and_45deg_bridge():
    sch = _extract(MULTI_BRAND_TILES / "toshiba_val_06_psu_reg.png")
    diodes = [c for c in sch.components if c.type == "diode"]
    zeners = [c for c in sch.components if c.type == "zener"]
    # D902 (1S1885 LEFT R90) + both visible D901 M4C-41 45° bridge arms
    assert any(d.refdes == "D902" and d.part_number == "1S1885" and d.rotation == "R90" for d in diodes)
    bridge_diodes = [d for d in diodes if (d.annotations or {}).get("diagonal_bridge_diode")]
    assert len(bridge_diodes) == 2
    assert any(d.part_number == "M4C-41" for d in bridge_diodes)
    # D907 (02Z15A Zener UP R0)
    assert any(z.refdes == "D907" and z.part_number == "02Z15A" and z.rotation == "R0" for z in zeners)


def test_yamaha_val06_psu_w03b_diode_and_hz6c_zener():
    sch = _extract(MULTI_BRAND_TILES / "yamaha_val_06_power_supply_reg.png")
    diodes = [c for c in sch.components if c.type == "diode"]
    zeners = [c for c in sch.components if c.type == "zener"]
    polcaps = [c for c in sch.components if c.type == "polcap"]
    assert any(d.part_number == "W03B" and d.rotation == "R270" for d in diodes)
    assert any(z.part_number == "HZ6C" and z.rotation == "R0" for z in zeners)
    assert len(polcaps) >= 9


def test_vintage_gif_buck_regulator_zener_points_up():
    sch = _extract(REAL_GIFS / "te_BuckRegulator.gif")
    zeners = [c for c in sch.components if c.type == "zener"]
    diodes = [c for c in sch.components if c.type == "diode"]
    assert len(zeners) == 1
    # 5.6V Zener has cathode at top (pointing UP -> zener R0, NOT upside-down R180!)
    assert zeners[0].rotation == "R0"
    assert any(d.part_number == "UF4004" and d.rotation == "R180" for d in diodes)
    assert any(d.rotation == "R0" for d in diodes)  # LED pointing DOWN
