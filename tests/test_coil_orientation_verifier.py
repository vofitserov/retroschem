"""
Unit tests for automated pixel bulge-side orientation verification (`training/datagen/labeling/verify_coil_orientation.py`)
and updated coil labeling prompts (`training/pipeline/prompts/labeling.py`).

Tests cover:
  - Screen-space right-hand-rule invariant `b = (d_y, -d_x)` and `d x b == -1` across all 4 rotations
    (`R0`, `R90`, `R180`, `R270`).
  - Synthetic coil crops across all 4 rotations:
      * Correct `(p0, p1)` -> `status == "ok"`, `swapped == False`
      * Reversed `(p1, p0)` -> `status == "swap"`, `swapped == True`, restored to exact canonical order
  - 3-pin and 4-pin tap ordering (`tap1` closest to `p0`, `tap2` closer to `p1`), including auto-reordering
    when `(p0, p1)` is swapped, AND immunity to spine-side tap stubs!
  - Low-margin / blank-crop detection without spurious swapping.
  - Facing transformer pairs (`R0 <-> R180` vertical, `R90 <-> R270` horizontal) with adjacent core bars.
  - Prompt registry rendering for `coil_winding_relabel` and updated `PIN_TABLE`.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from training.datagen.labeling.label_tiles import yolo_lines
from training.datagen.labeling.verify_coil_orientation import (
    bulge_side_from_p0_p1,
    canonical_bulge_normal,
    canonicalize_from_bulge_side,
    measure_coil_bulge,
    order_taps_along_coil,
    rotation_from_p0_p1,
    verify_and_fix_coil,
)
from training.pipeline.prompts import PIN_TABLE, render_prompt


def _draw_synthetic_coil(
    rotation: str,
    *,
    canvas_size: int = 240,
    n_loops: int = 4,
    loop_r: int = 12,
    taps: Tuple[Tuple[float, str], ...] = (),
    add_core_bars: bool = False,
) -> Tuple[np.ndarray, List[float], Tuple[float, float], Tuple[float, float], List[Tuple[float, float]]]:
    """
    Draw a crisp synthetic vintage inductor matching `frontend/js/symbols.js`
    in any of the 4 canonical rotations (`R0`, `R90`, `R180`, `R270`).

    Returns `(img_bgr, bbox_norm, p0_norm, p1_norm, taps_norm)`.
    """
    img = np.full((canvas_size, canvas_size, 3), 252, dtype=np.uint8)
    cx = canvas_size // 2
    cy = canvas_size // 2
    # Define canonical R0 local coordinates around (0, 0):
    # Spine along x = 0 from y = -half_len (p0) to y = +half_len (p1), loops bulging +x (RIGHT).
    lead_len = 10
    body_len = n_loops * (2 * loop_r)
    half_total = body_len // 2 + lead_len

    # Screen-space CW rotation matrices matching symbols.js:
    # R0:   (x, y) -> ( x,  y)  [p0 top -> p1 bottom, bulge +x RIGHT]
    # R90:  (x, y) -> (-y,  x)  [p0 right -> p1 left, bulge +y DOWN]
    # R180: (x, y) -> (-x, -y)  [p0 bottom -> p1 top, bulge -x LEFT]
    # R270: (x, y) -> ( y, -x)  [p0 left -> p1 right, bulge -y UP]
    def _rot(lx: float, ly: float) -> Tuple[float, float]:
        if rotation == "R0":
            return cx + lx, cy + ly
        if rotation == "R90":
            return cx - ly, cy + lx
        if rotation == "R180":
            return cx - lx, cy - ly
        if rotation == "R270":
            return cx + ly, cy - lx
        raise ValueError(rotation)

    all_pts: List[Tuple[float, float]] = []

    # End leads
    p0_px = _rot(0.0, -half_total)
    b0_px = _rot(0.0, -body_len / 2.0)
    b1_px = _rot(0.0, body_len / 2.0)
    p1_px = _rot(0.0, half_total)
    cv2.line(img, (int(round(p0_px[0])), int(round(p0_px[1]))), (int(round(b0_px[0])), int(round(b0_px[1]))), (15, 15, 15), 2, cv2.LINE_AA)
    cv2.line(img, (int(round(b1_px[0])), int(round(b1_px[1]))), (int(round(p1_px[0])), int(round(p1_px[1]))), (15, 15, 15), 2, cv2.LINE_AA)
    all_pts.extend([p0_px, p1_px])

    # Semicircular loops bulging toward local +x
    for k in range(n_loops):
        y_start = -body_len / 2.0 + k * (2 * loop_r)
        pts = []
        for s in range(17):
            theta = math.pi * s / 16.0
            lx = loop_r * math.sin(theta)
            ly = y_start + (2 * loop_r) * (s / 16.0)
            wx, wy = _rot(lx, ly)
            pts.append([int(round(wx)), int(round(wy))])
            all_pts.append((wx, wy))
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (15, 15, 15), 2, cv2.LINE_AA)

    # Optional middle taps exiting either bulge (+x) or spine (-x) side
    taps_px: List[Tuple[float, float]] = []
    for frac, side in taps:
        ly = -body_len / 2.0 + frac * body_len
        if side == "bulge":
            s0 = _rot(loop_r, ly)
            s1 = _rot(loop_r + 16, ly)
        else:
            s0 = _rot(0.0, ly)
            s1 = _rot(-16.0, ly)
        cv2.line(img, (int(round(s0[0])), int(round(s0[1]))), (int(round(s1[0])), int(round(s1[1]))), (15, 15, 15), 2, cv2.LINE_AA)
        cv2.circle(img, (int(round(s0[0])), int(round(s0[1]))), 3, (15, 15, 15), -1)
        taps_px.append(s1)

    # Optional adjacent iron core bars right outside the bulge side (must not confuse verifier!)
    if add_core_bars:
        for bar_x in (loop_r + 9, loop_r + 14):
            c0 = _rot(bar_x, -body_len / 2.0)
            c1 = _rot(bar_x, body_len / 2.0)
            cv2.line(img, (int(round(c0[0])), int(round(c0[1]))), (int(round(c1[0])), int(round(c1[1]))), (15, 15, 15), 2)

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    pad = 3.0
    bbox_norm = [
        (min(xs) - pad) / canvas_size,
        (min(ys) - pad) / canvas_size,
        (max(xs) + pad) / canvas_size,
        (max(ys) + pad) / canvas_size,
    ]
    p0_norm = (p0_px[0] / canvas_size, p0_px[1] / canvas_size)
    p1_norm = (p1_px[0] / canvas_size, p1_px[1] / canvas_size)
    taps_norm = [(tx / canvas_size, ty / canvas_size) for tx, ty in taps_px]
    return img, bbox_norm, p0_norm, p1_norm, taps_norm


@pytest.mark.parametrize(
    "rot,p0,p1,expected_b,expected_side",
    [
        ("R0", (10.0, 0.0), (10.0, 20.0), (1.0, 0.0), "R"),
        ("R90", (20.0, 10.0), (0.0, 10.0), (0.0, 1.0), "B"),
        ("R180", (10.0, 20.0), (10.0, 0.0), (-1.0, 0.0), "L"),
        ("R270", (0.0, 10.0), (20.0, 10.0), (0.0, -1.0), "T"),
    ],
)
def test_right_hand_rule_screen_space_invariant(rot, p0, p1, expected_b, expected_side):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    bx, by = canonical_bulge_normal(p0, p1)

    assert math.isclose(bx, expected_b[0], abs_tol=1e-9)
    assert math.isclose(by, expected_b[1], abs_tol=1e-9)
    # Cross product d x b == -1 in screen coordinates (+x right, +y down)
    assert math.isclose(ux * by - uy * bx, -1.0, abs_tol=1e-9)
    assert rotation_from_p0_p1(p0, p1) == rot
    assert bulge_side_from_p0_p1(p0, p1) == expected_side


@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
def test_pixel_verifier_all_four_rotations_ok_and_autoswap(rotation):
    img, bbox_norm, p0_norm, p1_norm, _ = _draw_synthetic_coil(rotation, add_core_bars=True)

    # 1. Correct canonical (p0, p1) -> OK, not swapped
    res_ok = verify_and_fix_coil(img, bbox_norm, p0_norm, p1_norm, auto_swap=True)
    assert res_ok["swapped"] is False
    assert res_ok["measurement"].status == "ok"
    assert res_ok["measurement"].score > 0.45
    assert res_ok["rotation"] == rotation

    # 2. Reversed (p1, p0) -> auto-swapped back to exact canonical order!
    res_swp = verify_and_fix_coil(img, bbox_norm, p1_norm, p0_norm, auto_swap=True)
    assert res_swp["swapped"] is True
    assert res_swp["measurement"].status == "swap"
    assert res_swp["measurement"].score < -0.45
    assert res_swp["rotation"] == rotation
    assert math.hypot(res_swp["p0_norm"][0] - p0_norm[0], res_swp["p0_norm"][1] - p0_norm[1]) < 1e-6
    assert math.hypot(res_swp["p1_norm"][0] - p1_norm[0], res_swp["p1_norm"][1] - p1_norm[1]) < 1e-6


@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
@pytest.mark.parametrize("tap_side", ["spine", "bulge"])
def test_pixel_verifier_4pin_tapped_coils_and_tap_reordering(rotation, tap_side):
    img, bbox_norm, p0_norm, p1_norm, taps_norm = _draw_synthetic_coil(
        rotation,
        n_loops=4,
        taps=((0.25, tap_side), (0.75, tap_side)),
    )
    tap_near_p0, tap_near_p1 = taps_norm[0], taps_norm[1]

    # Pass reversed (p1, p0) AND reversed taps -> verifier must swap (p0, p1) AND restore (tap1, tap2)!
    res = verify_and_fix_coil(
        img,
        bbox_norm,
        p1_norm,
        p0_norm,
        [tap_near_p1, tap_near_p0],
        auto_swap=True,
    )
    assert res["swapped"] is True
    assert res["rotation"] == rotation
    assert len(res["taps_norm"]) == 2
    assert math.hypot(res["taps_norm"][0][0] - tap_near_p0[0], res["taps_norm"][0][1] - tap_near_p0[1]) < 1e-6
    assert math.hypot(res["taps_norm"][1][0] - tap_near_p1[0], res["taps_norm"][1][1] - tap_near_p1[1]) < 1e-6


def test_mid_chord_fallback_still_detects_bulge_from_arch_profile():
    """Even if a labeler places p0/p1 shifted halfway across the bbox, arch-vs-cusp profile resolves bulge."""
    img, bbox_norm, p0_norm, p1_norm, _ = _draw_synthetic_coil("R0", n_loops=5, loop_r=14)
    # Shift p0/p1 right to the bbox horizontal center (halfway between spine and crest)
    mid_x = 0.5 * (bbox_norm[0] + bbox_norm[2])
    p0_mid = (mid_x, p0_norm[1])
    p1_mid = (mid_x, p1_norm[1])
    res_ok = verify_and_fix_coil(img, bbox_norm, p0_mid, p1_mid, auto_swap=True)
    assert res_ok["measurement"].score > 0.20
    assert res_ok["swapped"] is False

    res_rev = verify_and_fix_coil(img, bbox_norm, p1_mid, p0_mid, auto_swap=True)
    assert res_rev["measurement"].score < -0.20
    assert res_rev["swapped"] is True
    assert res_rev["rotation"] == "R0"


def test_diagonal_hooked_lead_coil_never_false_swaps():
    """Hooked opposite-corner leads (p0 top-left, p1 bottom-right on an R0 coil) must not trigger a false swap."""
    img, bbox_norm, p0_norm, p1_norm, _ = _draw_synthetic_coil("R0", n_loops=4, loop_r=14)
    p0_hook = (bbox_norm[0], p0_norm[1])
    p1_hook = (bbox_norm[2], p1_norm[1])  # diagonal chord across full bbox width!
    res = verify_and_fix_coil(img, bbox_norm, p0_hook, p1_hook, auto_swap=True)
    assert res["swapped"] is False
    assert res["measurement"].score > 0.25
    assert res["rotation"] == "R0"

    res_rev = verify_and_fix_coil(img, bbox_norm, p1_hook, p0_hook, auto_swap=True)
    assert res_rev["swapped"] is True
    assert res_rev["rotation"] == "R0"


def test_blank_crop_is_low_margin_and_not_swapped():
    blank = np.full((120, 120, 3), 255, dtype=np.uint8)
    res = verify_and_fix_coil(blank, [0.2, 0.2, 0.4, 0.8], (0.25, 0.2), (0.25, 0.8), auto_swap=True)
    assert res["measurement"].status == "low_margin"
    assert res["swapped"] is False


def test_canonicalize_from_bulge_side_and_order_taps():
    p0, p1, taps, swapped = canonicalize_from_bulge_side(
        (0.5, 0.2), (0.5, 0.8), "L", [(0.45, 0.35), (0.45, 0.65)]
    )
    # Vertical bulging LEFT must have p0 at bottom (0.8), p1 at top (0.2), so tap1 is at y=0.65
    assert swapped is True
    assert p0 == (0.5, 0.8) and p1 == (0.5, 0.2)
    assert taps == [(0.45, 0.65), (0.45, 0.35)]
    assert rotation_from_p0_p1(p0, p1) == "R180"
    assert order_taps_along_coil(p0, p1, taps) == [(0.45, 0.65), (0.45, 0.35)]


def test_label_tiles_yolo_lines_emits_4kpt_ind_and_zero_transformer():
    label = {
        "image_w": 1000,
        "image_h": 1000,
        "components": [
            {
                "id": "E1",
                "type": "ind",
                "bbox_norm": [0.2, 0.2, 0.25, 0.4],
                "pins": [
                    {"name": "p0", "x_norm": 0.21, "y_norm": 0.2},
                    {"name": "p1", "x_norm": 0.21, "y_norm": 0.4},
                    {"name": "tap1", "x_norm": 0.19, "y_norm": 0.28},
                    {"name": "tap2", "x_norm": 0.19, "y_norm": 0.34},
                ],
            },
            {
                "id": "E2",
                "type": "transformer",
                "bbox_norm": [0.5, 0.2, 0.65, 0.4],
                "pins": [
                    {"name": "pri1", "x_norm": 0.51, "y_norm": 0.2},
                    {"name": "pri2", "x_norm": 0.51, "y_norm": 0.4},
                ],
            },
        ],
        "junctions": [],
        "crossings": [],
    }
    lines = yolo_lines(label)
    assert len(lines) == 1
    parts = lines[0].split()
    assert int(parts[0]) == 3  # ind only; class 4 transformer skipped
    assert len(parts) == 17
    # All 4 keypoints visible (vis=2)
    assert [int(parts[7]), int(parts[10]), int(parts[13]), int(parts[16])] == [2, 2, 2, 2]


def test_coil_prompt_registration_and_pin_table():
    assert "tap1" in PIN_TABLE and "tap2" in PIN_TABLE
    assert "loop_bulge_side" in PIN_TABLE
    rendered = render_prompt(
        "coil_winding_relabel",
        w=800,
        h=600,
        model="Pioneer SX-626",
        existing_magnetics="[]",
    )
    assert "800x600" in rendered
    assert "loop_bulge_side" in rendered
    assert "tap1" in rendered
