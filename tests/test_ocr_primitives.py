"""Unit tests for unified OCR primitives and single-source part_registry wiring."""

from __future__ import annotations

import inspect
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

from backend.common import part_registry as reg
from backend.ocr import classify as ocr_classify
from backend.ocr import common as ocr_common
from backend.ocr import extract as ocr_extract
from backend.ocr import primitives as ocr_prim
from backend.vector_decomp import electronics_ocr, schematic_ocr_engine, subscript_refdes, vertical_ocr
from backend.vector_decomp.schema import DetectedElement


# ---------------------------------------------------------------------------
# 1. Single-Source part_registry Wiring (Zero Duplicate RefDes / E24 Tables)
# ---------------------------------------------------------------------------

def test_all_ocr_modules_single_source_part_registry_tables():
    # ocr/common.py directly aliases part_registry canonical tables
    assert ocr_common._REFDES_PREFIX_TO_HINT is reg.REFDES_PREFIX_TO_TYPE
    assert ocr_common._E24_BASE_MANTISSAS is reg.E24_TWO_DIGIT
    assert ocr_common._E24_BARE_RES_VALS is reg.E24_BARE_RES_VALS
    assert ocr_common._E24_RES_INT_VALS is reg.E24_RES_INT_VALS

    # ocr/extract.py and vertical_ocr.py derive E24 views directly from part_registry
    assert ocr_extract._E24_DECADE_VALUES == frozenset(reg.E24_MANTISSAS)
    assert vertical_ocr._E24_DECIMAL_PAIRS == frozenset(str(v) for v in reg.E24_TWO_DIGIT)

    # RefDes prefix tables in primitives / subscript_refdes match part_registry
    assert ocr_prim.REFDES_TWO_LETTER_PREFIXES == frozenset({"VR", "RV", "TC", "VC", "IC", "ZD", "TR", "CR"})
    assert subscript_refdes._TWO_LETTER_PREFIXES is ocr_prim.REFDES_TWO_LETTER_PREFIXES

    allowed, valid_full = ocr_prim.build_component_refdes_prefix_tables()
    assert valid_full["res"] == {"R", "VR", "RV"}
    assert allowed["res"] == ["R", "V"]
    assert valid_full["cap"] == {"C", "TC", "VC"}
    assert valid_full["polcap"] == {"C"}
    assert valid_full["diode"] == {"D", "CR", "ZD"}
    assert valid_full["ic"] == {"Q", "IC", "U"}
    assert valid_full["opamp"] == {"Q", "U", "IC"}
    assert allowed["ic"] == ["Q", "I", "U"]
    assert allowed["opamp"] == ["Q", "U", "I"]

    # Regexes match canonical RefDes prefixes from part_registry
    for ok in ("R57", "VR1", "C108", "Q4", "IC1A", "ZD12", "TR3", "CR2"):
        assert ocr_prim.RE_VALID_REFDES.fullmatch(ok), f"RE_VALID_REFDES rejected {ok!r}"
        assert ocr_prim.RE_CLEAN_REFDES.fullmatch(ok), f"RE_CLEAN_REFDES rejected {ok!r}"
    assert ocr_prim.RE_CLEAN_REFDES.fullmatch("S1")
    assert ocr_prim.RE_CLEAN_REFDES.fullmatch("X1")
    assert not ocr_prim.RE_VALID_REFDES.fullmatch("100K")

    # No inline duplicate E24 literals or inline red BGR channel slicing remain
    assert "10, 11, 12, 13" not in inspect.getsource(ocr_common)
    assert "1.0, 1.1, 1.2" not in inspect.getsource(ocr_extract)
    assert '"10", "11", "12"' not in inspect.getsource(vertical_ocr)
    sub_src = inspect.getsource(subscript_refdes)
    assert "(r_c - g_c)" not in sub_src
    assert "(r_c - b_c)" not in sub_src


# ---------------------------------------------------------------------------
# 2. Unified electronics_domain_bonus (Full + Compact Scales)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "token,exp_full,exp_compact",
    [
        ("", -0.50, -0.25),
        ("   ", -0.50, -0.25),
        ("2SC1815", 0.48, 0.20),
        ("WZ-061", 0.48, 0.20),
        ("WZ 061", 0.48, 0.20),
        ("HA1137", 0.48, 0.20),
        ("R57", 0.38, 0.18),
        ("IC1", 0.38, 0.18),
        ("100K", 0.36, 0.16),
        ("47/25", 0.36, 0.16),
        ("8 2K", 0.36, 0.16),
        ("12V", 0.36, 0.18),
        ("+12.4V", 0.22, 0.18),
        ("10.7MHz", 0.36, 0.18),
        ("GND", 0.22, 0.15),
        ("T.P.", 0.14, 0.15),
        ("100", 0.18, 0.08),
        ("14", 0.14, 0.08),
        ("-2.9", 0.14, 0.08),
        ("B", 0.10, 0.06),
        ("/25", 0.0, -0.06),
        ("10(", 0.18, -0.06),
        ("FOOBAR", 0.0, 0.02),
        ("---", 0.0, -0.15),
        # Compact mode stays strict (no OCR-repair credit) so clean reads beat garbled ones
        ("R6S", 0.38, 0.02),
        ("100J", 0.36, 0.02),
    ],
)
def test_electronics_domain_bonus_full_and_compact(token: str, exp_full: float, exp_compact: float):
    assert ocr_prim.electronics_domain_bonus(token) == pytest.approx(exp_full)
    assert ocr_prim.electronics_domain_bonus(token, compact=True) == pytest.approx(exp_compact)
    # All legacy wrappers delegate identically
    assert ocr_classify._quick_domain_bonus(token) == pytest.approx(exp_full)
    assert vertical_ocr._electronics_domain_bonus(token, ocr_classify.classify_text_token) == pytest.approx(exp_full)
    assert electronics_ocr._electronics_token_grammar_bonus(token) == pytest.approx(exp_compact)


# ---------------------------------------------------------------------------
# 3. Collapsed electronics_ocr Crop Recognizers
# ---------------------------------------------------------------------------

def test_electronics_and_general_crop_recognizers_share_single_implementation(monkeypatch):
    calls: List[Tuple[int, bool, int]] = []

    def _fake_infer(crops, *, weights_path=None, batch_size=32, strip_borders=False):
        calls.append((len(crops), strip_borders, batch_size))
        # One-timestep trivial CTC prob matrix emitting vocab[1] = '0'
        probs = np.zeros((2, 3), dtype=np.float32)
        probs[0, 1] = 0.95
        probs[1, 0] = 0.95
        return [probs for _ in crops], {"vocab": ["<blank>", "0", "1"], "blank_idx": 0}

    monkeypatch.setattr(electronics_ocr, "_infer_probs_batched", _fake_infer)

    crop = np.full((24, 48), 255, dtype=np.uint8)
    assert electronics_ocr.recognize_electronics_crops([]) == []
    assert electronics_ocr.recognize_general_ocr_crops([]) == []

    r1 = electronics_ocr.recognize_electronics_crops([crop], batch_size=16)
    r2 = electronics_ocr.recognize_general_ocr_crops([crop], batch_size=16)
    r3 = electronics_ocr.recognize_electronics_crops([crop], strip_borders=True, batch_size=8)

    assert r1 == r2 == r3 == [("0", pytest.approx(0.95))]
    assert calls == [
        (1, False, 16),  # recognize_electronics_crops default strip_borders=False
        (1, True, 16),   # recognize_general_ocr_crops default strip_borders=True
        (1, True, 8),    # explicit override
    ]


# ---------------------------------------------------------------------------
# 4. Unified Batched Dual-Orientation ("V" vs "V_DOWN") Runner
# ---------------------------------------------------------------------------

def test_recognize_dual_orientation_batch_single_pass_and_scoring():
    c_a = np.full((24, 60), 255, dtype=np.uint8)
    c_b = np.full((24, 60), 255, dtype=np.uint8)
    seen_batches: List[int] = []

    def _fake_rec(imgs, **kwargs):
        seen_batches.append(len(imgs))
        assert kwargs.get("strip_borders") is True
        # First half (0°): c_a='190ZM'@0.76 (gibberish), c_b='100'@0.88 (symmetric)
        # Second half (180°): c_a='WZ 061'@0.72 (zener PN!), c_b='100'@0.88 (identical)
        return [("190ZM", 0.76), ("100", 0.88), ("WZ 061", 0.72), ("100", 0.88)]

    res = ocr_prim.recognize_dual_orientation_batch(
        [c_a, c_b],
        _fake_rec,
        bonus_fn=lambda t: ocr_prim.electronics_domain_bonus(t, compact=True),
        prefer_0deg_prior=0.03,
        strip_borders=True,
    )
    assert seen_batches == [4]  # ONE single batched call for 2*N crops
    assert res[0] == ("WZ 061", 0.72, "V_DOWN")
    assert res[1] == ("100", 0.88, "V")  # +0.03 prior keeps "V" on symmetric tie

    # Empty input and protect_strong_0deg guard
    assert ocr_prim.recognize_dual_orientation_batch([], _fake_rec) == []
    res_prot = ocr_prim.recognize_dual_orientation_batch(
        [c_a],
        lambda imgs: [("R10", 0.85), ("2SC1815", 0.90)],
        bonus_fn=ocr_prim.electronics_domain_bonus,
        prefer_0deg_prior=0.06,
        protect_strong_0deg=True,
        return_bonuses=True,
    )
    assert res_prot[0][:3] == ("R10", 0.85, "V")
    assert res_prot[0][3] == pytest.approx(0.38)


# ---------------------------------------------------------------------------
# 5. Unified Colored-Highlight Stripping (BGR + Grayscale, Multi-Hue)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "ribbon_bgr",
    [
        (135, 140, 240),  # pink / red highlight
        (135, 235, 135),  # green highlighter
        (120, 235, 245),  # yellow highlighter
        (240, 175, 120),  # blue / cyan highlighter
    ],
)
def test_strip_colored_highlights_for_ocr_bgr_and_gray_multi_hue(ribbon_bgr):
    bgr = np.full((60, 120, 3), 255, dtype=np.uint8)
    cv2.line(bgr, (0, 30), (120, 30), ribbon_bgr, 18)
    cv2.putText(bgr, "R57", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    out_bgr = ocr_prim.strip_colored_highlights_for_ocr(bgr, bgr)
    out_gray = ocr_prim.strip_colored_highlights_for_ocr(gray, bgr)

    # Highlight background is whitened on both 3-channel and 2D targets
    assert tuple(int(v) for v in out_bgr[30, 5]) == (255, 255, 255)
    assert int(out_gray[30, 5]) == 255
    # Dark black text strokes survive cleanly inside the highlighted band
    assert int(np.min(out_bgr[:, 24:100])) < 50
    assert int(np.min(out_gray[:, 24:100])) < 50


# ---------------------------------------------------------------------------
# 6. Wire-Erased CC Text Extraction & Crop Border Stripping
# ---------------------------------------------------------------------------

def test_erase_long_wires_and_wire_erased_roi_mask():
    canvas = np.full((80, 120), 255, dtype=np.uint8)
    # Long horizontal wire at y=10 and long vertical wire at x=105
    cv2.line(canvas, (0, 10), (119, 10), 10, 2)
    cv2.line(canvas, (105, 0), (105, 79), 10, 2)
    # Compact text glyph 'R5' in middle
    cv2.putText(canvas, "R5", (28, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 10, 2)

    ink = (canvas < 180).astype(np.uint8) * 255
    erased, wire_mask, h_w, v_w = ocr_prim.erase_long_wires(ink, h_len=40, return_hv=True)
    assert int(np.count_nonzero(h_w)) > 80
    assert int(np.count_nonzero(v_w)) > 60
    assert int(np.count_nonzero(wire_mask)) > 120
    # Wire rows/cols removed while glyph ink in the center survives
    assert int(np.count_nonzero(erased[10, :20])) == 0
    assert int(np.count_nonzero(erased[32:62, 24:80])) > 60

    roi_mask = ocr_prim.extract_wire_erased_roi_mask(canvas, char_h=20.0)
    assert int(np.count_nonzero(roi_mask[10, :20])) == 0
    assert int(np.count_nonzero(roi_mask[32:62, 24:80])) > 60


def test_extract_cc_text_boxes_horizontal_and_vertical():
    # Horizontal strip with two separated words ('R57' and '100K')
    h_strip = np.full((48, 220), 255, dtype=np.uint8)
    cv2.putText(h_strip, "R57", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 15, 2)
    cv2.putText(h_strip, "100K", (118, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 15, 2)
    h_boxes = ocr_prim.extract_cc_text_boxes(h_strip, axis="H")
    assert len(h_boxes) == 2
    assert h_boxes[0][2] < h_boxes[1][0]

    # Vertical strip (90° CCW rotated text column)
    v_strip = cv2.rotate(h_strip[:, :95], cv2.ROTATE_90_COUNTERCLOCKWISE)
    v_boxes = vertical_ocr._extract_vertical_text_columns(v_strip)
    assert len(v_boxes) == 1
    vx0, vy0, vx1, vy1 = v_boxes[0]
    assert (vy1 - vy0) > (vx1 - vx0)


def test_border_stripping_reexports_and_helpers():
    # Re-exports remain identical function objects
    assert subscript_refdes.strip_crop_borders_smooth is ocr_prim.strip_crop_borders_smooth
    assert vertical_ocr.clean_vertical_text_crop is ocr_prim.clean_vertical_text_crop
    assert schematic_ocr_engine._extract_wire_erased_roi_mask is ocr_prim.extract_wire_erased_roi_mask

    assert ocr_prim.direction_to_angle("H") == 0.0
    assert ocr_prim.direction_to_angle("V") == 90.0
    assert ocr_prim.direction_to_angle("V_DOWN") == 270.0

    el_v = DetectedElement(id="r1", comp_type="res", bbox=(0, 0, 20, 60), cx=10.0, cy=30.0, rotation="R0")
    el_h = DetectedElement(id="r2", comp_type="res", bbox=(0, 0, 60, 20), cx=30.0, cy=10.0, rotation="R90")
    assert ocr_prim.is_vertical_element(el_v) is True
    assert ocr_prim.is_vertical_element(el_h) is False
