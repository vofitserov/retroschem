"""Regression tests for circled-badge IC/op-amp pin extraction, solid-dot
external-port rejection, and triangle-aware IC obstacle routing."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.recognition.ports.nn_ports import _is_solid_dot_not_hollow_post
from backend.vector_decomp.ic_geometry import (
    _clip_seg_outside_ic_boxes,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MB_IMAGES = REPO_ROOT / "training" / "multi_brand_tiles" / "images"


def test_solid_dot_vs_hollow_post_immune_to_adaptive_threshold_hollowing() -> None:
    """Adaptive thresholding hollows out large 30px solid black dots into fake
    white holes in `bin_u8`; `_is_solid_dot_not_hollow_post` must inspect `gray`
    directly so solid dots are always rejected and hollow posts always accepted."""
    # 1. Solid black dot (gray=0 at center) hollowed out in bin_u8 (bin_u8=0 at center)
    gray_solid = np.full((80, 80), 245, dtype=np.uint8)
    bin_hollowed = np.zeros((80, 80), dtype=np.uint8)
    yy, xx = np.ogrid[:80, :80]
    dist2 = (xx - 40) ** 2 + (yy - 40) ** 2
    gray_solid[dist2 <= 15 * 15] = 2
    # Ring in bin_u8 (center=0 due to adaptive threshold!)
    bin_hollowed[(dist2 <= 15 * 15) & (dist2 >= 9 * 9)] = 255
    assert _is_solid_dot_not_hollow_post(gray_solid, bin_hollowed, 40.0, 40.0, 15.0) is True

    # 2. Genuine hollow terminal post (bright white paper inside ring)
    gray_hollow = np.full((80, 80), 245, dtype=np.uint8)
    gray_hollow[(dist2 <= 15 * 15) & (dist2 >= 11 * 11)] = 10
    assert _is_solid_dot_not_hollow_post(gray_hollow, bin_hollowed, 40.0, 40.0, 15.0) is False


def test_triangle_aware_ic_obstacle_clips_interior_not_empty_corners() -> None:
    """Right-pointing op-amp triangle obstacle `(ix0, iy0, ix1, iy1, 'R', apex_y)`
    must NOT clip wires passing through its empty upper-right / lower-right corners
    (where feedback resistors like R431/R432 sit), while still clipping segments
    crossing the actual triangular body interior."""
    # Triangle vertices: (100, 100), (100, 300), apex (300, 200)
    tri_obs = [(100, 100, 300, 300, "R", 200)]

    # Empty upper-right corner (x=260, y=120) is strictly OUTSIDE the triangle!
    assert _pt_in_ic_interior(260, 120, tri_obs) is False
    # Empty lower-right corner (x=260, y=280) is strictly OUTSIDE the triangle!
    assert _pt_in_ic_interior(260, 280, tri_obs) is False
    # True interior point (x=150, y=200) IS inside the triangle!
    assert _pt_in_ic_interior(150, 200, tri_obs) is True

    # Horizontal wire across the empty upper-right corner (y=120, x=200..320) passes untouched
    # (at y=120, triangle right wall is at x = 100 + 200 * (20/100) = 140)
    assert _seg_hits_ic_interior(200, 120, 320, 120, tri_obs) is False
    assert _clip_seg_outside_ic_boxes(200, 120, 320, 120, tri_obs) == [(200, 120, 320, 120)]

    # Vertical wire down through the empty right corner (x=250, y=80..150) passes untouched
    # (at x=250, triangle spans y in [175, 225])
    assert _seg_hits_ic_interior(250, 80, 250, 150, tri_obs) is False

    # Horizontal wire cutting right through triangle middle (y=200, x=50..350) IS clipped
    assert _seg_hits_ic_interior(50, 200, 350, 200, tri_obs) is True
    clipped = _clip_seg_outside_ic_boxes(50, 200, 350, 200, tri_obs)
    assert clipped == [(50, 200, 100, 200), (300, 200, 350, 200)]

    # Backwards-compatibility with legacy 4-tuple rectangular obstacles
    rect_obs = [(100, 100, 300, 300)]
    assert _pt_in_ic_interior(260, 120, rect_obs) is True
    assert _seg_hits_ic_interior(200, 120, 320, 120, rect_obs) is True


@pytest.mark.skipif(
    not (MB_IMAGES / "toshiba_tr_h04_tone_rc4558_upper.png").exists(),
    reason="Toshiba Q401 tile not present",
)
def test_toshiba_q401_rc4558_exact_8_pins_distinct_nets_and_sloped_geometry() -> None:
    """Toshiba Q401 RC4558 pink-shaded triangular op-amp with circled badges:
    must extract exactly 8 pins 1..8, wire all 8 to 8 distinct nets (no short
    between kissing badges 7 & 1, or via red 0.03V arrow between 8 & 6, or
    crossing below pin 4 & 2), and place sloped T/B pins on the diagonal walls."""
    path = MB_IMAGES / "toshiba_tr_h04_tone_rc4558_upper.png"
    res = extract_schematic_from_gif(path.read_bytes(), filename=path.name)
    sch = res["schematic"].model_dump()

    opamps = [c for c in sch["components"] if c["type"] in ("opamp", "opamp2")]
    assert len(opamps) == 1
    q401 = opamps[0]

    cpins = q401.get("custom_pins") or []
    ipins = (q401.get("annotations") or {}).get("ic_pins") or []
    assert [p["name"] for p in cpins] == ["1", "2", "3", "4", "5", "6", "7", "8"]
    assert len(ipins) == 8

    nets = {p["pin"]: p.get("net") for p in ipins}
    assert all(nets[str(i)] for i in range(1, 9)), f"All 8 Q401 pins must be wired: {nets}"
    assert len(set(nets.values())) == 8, f"All 8 Q401 pins must be distinct nets: {nets}"
    assert nets["7"] != nets["1"]
    assert nets["8"] != nets["6"]
    assert nets["4"] != nets["2"]

    # Sloped top pins (8, 6, 7) must step monotonically down-right along the hypotenuse,
    # NOT sit flat on the outer bounding rectangle top edge!
    by_name = {p["name"]: p for p in cpins}
    assert by_name["8"]["dy"] < by_name["6"]["dy"] < by_name["7"]["dy"]
    # Sloped bottom pins (4, 2, 1) must step monotonically up-right along the hypotenuse!
    assert by_name["4"]["dy"] > by_name["2"]["dy"] > by_name["1"]["dy"]

    # No floating PIN_7 stubs!
    pin_labels = [l["name"] for l in sch.get("labels", []) if str(l.get("name", "")).startswith("PIN_")]
    assert "PIN_7" not in pin_labels


@pytest.mark.skipif(
    not (MB_IMAGES / "toshiba_tr_h02_if_ha11211_center.png").exists(),
    reason="Toshiba Q103 tile not present",
)
def test_toshiba_q103_ha11211_all_18_circled_pins_wired() -> None:
    """Toshiba Q103 HA11211 shaded rectangular DIP with circled badges on all 4 sides
    must recover all 18 pins 1..18 wired to 18 distinct nets."""
    path = MB_IMAGES / "toshiba_tr_h02_if_ha11211_center.png"
    res = extract_schematic_from_gif(path.read_bytes(), filename=path.name)
    sch = res["schematic"].model_dump()

    ics = [c for c in sch["components"] if c["type"] == "ic"]
    assert len(ics) >= 1
    q103 = max(ics, key=lambda c: len(c.get("custom_pins") or []))
    cpins = q103.get("custom_pins") or []
    ipins = (q103.get("annotations") or {}).get("ic_pins") or []

    assert [p["name"] for p in cpins] == [str(i) for i in range(1, 19)]
    nets = {p["pin"]: p.get("net") for p in ipins}
    assert all(nets.get(str(i)) for i in range(1, 19)), f"Missing nets on Q103: {nets}"
    assert len(set(nets.values())) == 18


@pytest.mark.skipif(
    not (MB_IMAGES / "toshiba_val_01_mpx_upc1161.png").exists(),
    reason="Toshiba Q201 tile not present",
)
def test_toshiba_q201_upc1161_all_16_circled_pins_exact_ocr() -> None:
    """Toshiba Q201 uPC1161 must extract all 16 circled pins 1..16 cleanly without
    stripping leading '1' off two-digit badges 13/15/16."""
    path = MB_IMAGES / "toshiba_val_01_mpx_upc1161.png"
    res = extract_schematic_from_gif(path.read_bytes(), filename=path.name)
    sch = res["schematic"].model_dump()

    ics = [c for c in sch["components"] if c["type"] == "ic"]
    q201 = max(ics, key=lambda c: len(c.get("custom_pins") or []))
    cpins = q201.get("custom_pins") or []
    assert [p["name"] for p in cpins] == [str(i) for i in range(1, 17)]


def test_pitch_gapped_dip_sequence_and_tri_edge_extrapolation() -> None:
    """Verify pitch-gap-aware DIP sequence fitting (missing NC pin 15 on HA1137) and
    conservative sloped-edge triangular IC pin extrapolation."""
    from backend.recognition.ic.legacy_pins import _extrapolate_tri_edge_sequence
    from backend.recognition.ic.pin_ocr import _fit_dip_pin_sequence

    # 1. Wide horizontal 16-pin DIP missing NC pin 15 on top row (pins 16, _, 14..9 left-to-right)
    frame = (100, 100, 320, 90)
    leads = [
        {"side": "T", "x": 120.0, "y": 100.0, "pin": "16", "ocr_pin": 16, "source": "ocr", "score": 0.95},
        # Gap of 2x pitch (80px instead of 40px) where NC pin 15 is absent!
        {"side": "T", "x": 200.0, "y": 100.0, "pin": "14", "ocr_pin": 14, "source": "ocr", "score": 0.96},
        {"side": "T", "x": 240.0, "y": 100.0, "pin": "13", "ocr_pin": 13, "source": "ocr", "score": 0.96},
        {"side": "T", "x": 280.0, "y": 100.0, "pin": None, "ocr_pin": None, "source": None, "score": 0.0},
        {"side": "T", "x": 320.0, "y": 100.0, "pin": "11", "ocr_pin": 11, "source": "ocr", "score": 0.95},
        {"side": "T", "x": 360.0, "y": 100.0, "pin": "10", "ocr_pin": 10, "source": "ocr", "score": 0.94},
        {"side": "T", "x": 400.0, "y": 100.0, "pin": "9", "ocr_pin": 9, "source": "ocr", "score": 0.95},
        # Bottom row 1..8 (regular 40px pitch)
        *[
            {"side": "B", "x": 120.0 + i * 40.0, "y": 190.0, "pin": str(i + 1), "ocr_pin": i + 1, "source": "ocr", "score": 0.95}
            for i in range(8)
        ],
    ]
    _fit_dip_pin_sequence(leads, frame)
    top_pins = [ld["pin"] for ld in sorted((l for l in leads if l["side"] == "T"), key=lambda d: d["x"])]
    assert top_pins == ["16", "14", "13", "12", "11", "10", "9"], (
        f"Pitch-gap DIP fitting shifted across missing NC slot: {top_pins}"
    )

    # 2. Triangular multi-pin IC sloped top edge: 14, 13, 12, 11 (OCR) + 10, 9 (unlabeled)
    tri_leads = [
        {"side": "T", "x": 100.0, "y": 100.0, "pin": "14", "ocr_pin": 14, "source": "ocr", "score": 0.95},
        {"side": "T", "x": 140.0, "y": 115.0, "pin": "13", "ocr_pin": 13, "source": "ocr", "score": 0.95},
        {"side": "T", "x": 180.0, "y": 130.0, "pin": "12", "ocr_pin": 12, "source": "ocr", "score": 0.95},
        {"side": "T", "x": 220.0, "y": 145.0, "pin": "11", "ocr_pin": 11, "source": "ocr", "score": 0.95},
        {"side": "T", "x": 260.0, "y": 160.0, "pin": None, "ocr_pin": None, "source": None, "score": 0.0},
        {"side": "T", "x": 300.0, "y": 175.0, "pin": None, "ocr_pin": None, "source": None, "score": 0.0},
    ]
    _extrapolate_tri_edge_sequence(tri_leads)
    assert [ld["pin"] for ld in tri_leads] == ["14", "13", "12", "11", "10", "9"]
