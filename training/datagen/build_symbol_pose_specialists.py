#!/usr/bin/env python3
"""
Shared specialist drawing primitives and 100%-labeled 26-class synthetic scene generators
for vintage crystals/ceramic filters and 45-deg diode bridges / zeners / polarized capacitors.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_TO_ID,
    CRYSTAL_CLASS_ID,
    JUNCTION_CLASS_ID,
)
from training.datagen.build_symbol_pose_labels import _objs_to_yolo_lines


# ---------------------------------------------------------------------------
# Shared Specialist Drawing Primitives
# ---------------------------------------------------------------------------

def _draw_halftone_strip(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
    *,
    tint: str = "gray",
) -> None:
    ih, iw = img.shape[:2]
    rx0, ry0 = max(0, min(x0, x1)), max(0, min(y0, y1))
    rx1, ry1 = min(iw - 1, max(x0, x1)), min(ih - 1, max(y0, y1))
    if rx1 - rx0 < 8 or ry1 - ry0 < 6:
        return
    step = rng.randint(5, 8)
    dot_r = rng.choice([1, 1, 2])
    if tint == "pink":
        col = (120, 95, 225)
    elif tint == "red":
        col = (65, 50, 205)
    else:
        v = rng.randint(40, 115)
        col = (v, v, v)
    row_i = 0
    for yy in range(ry0 + 2, ry1 - 1, step):
        xo = (step // 2) if (row_i % 2 == 1) else 0
        for xx in range(rx0 + 2 + xo, rx1 - 1, step):
            cv2.circle(img, (xx, yy), dot_r, col, -1, cv2.LINE_AA)
        row_i += 1


def _rot_pt(cx: float, cy: float, lx: float, ly: float, rot_deg: float) -> Tuple[float, float]:
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)


def _draw_dashed_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    col: Tuple[int, int, int],
    t: int,
    dash: int = 16,
    gap: int = 10,
) -> None:
    for (ax, ay), (bx, by) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dist = math.hypot(bx - ax, by - ay)
        if dist < 4:
            continue
        ux, uy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            e = min(dist, pos + dash)
            cv2.line(
                img,
                (int(round(ax + ux * pos)), int(round(ay + uy * pos))),
                (int(round(ax + ux * e)), int(round(ay + uy * e))),
                col,
                t,
            )
            pos = e + gap


def _rects_overlap(
    occupied: Sequence[Tuple[float, float, float, float]],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    pad: float = 24.0,
) -> bool:
    for ox0, oy0, ox1, oy1 in occupied:
        if max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1):
            return True
    return False


def _line_rot(
    img: np.ndarray,
    cx: float,
    cy: float,
    rot: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    ink: Tuple[int, int, int],
    t: int,
) -> None:
    p0 = _rot_pt(cx, cy, x0, y0, rot)
    p1 = _rot_pt(cx, cy, x1, y1, rot)
    cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)


def _rect_rot(
    img: np.ndarray,
    cx: float,
    cy: float,
    rot: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    ink: Tuple[int, int, int],
    t: int,
    fill: Optional[Tuple[int, int, int]] = None,
) -> None:
    pts = np.array(
        [
            _rot_pt(cx, cy, x0, y0, rot),
            _rot_pt(cx, cy, x1, y0, rot),
            _rot_pt(cx, cy, x1, y1, rot),
            _rot_pt(cx, cy, x0, y1, rot),
        ],
        dtype=np.int32,
    )
    if fill is not None:
        cv2.fillPoly(img, [pts], fill)
    cv2.polylines(img, [pts], True, ink, t)


# ---------------------------------------------------------------------------
# Specialist 1: Vintage Crystal / Ceramic Filter Scenes
# ---------------------------------------------------------------------------

def _draw_crystal_gnd(
    img: np.ndarray,
    gx: float,
    gy: float,
    sc: float,
    sw: int,
    ink: Tuple[int, int, int],
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    h, w = img.shape[:2]
    if gy + 45 * sc >= h - 10 or gx - 35 * sc <= 10 or gx + 35 * sc >= w - 10:
        return
    bar_w = rng.uniform(22.0, 34.0) * sc
    stem = rng.uniform(14.0, 24.0) * sc
    by = gy + stem
    cv2.line(img, (int(round(gx)), int(round(gy))), (int(round(gx)), int(round(by))), ink, sw)
    cv2.line(img, (int(round(gx - bar_w * 0.5)), int(round(by))), (int(round(gx + bar_w * 0.5)), int(round(by))), ink, max(2, sw))
    # Rake teeth (Toshiba/Yamaha style) or 3-bar (Pioneer style)
    if rng.random() < 0.65:
        for k in (-0.42, -0.14, 0.14, 0.42):
            tx = gx + k * bar_w
            cv2.line(img, (int(round(tx)), int(round(by))), (int(round(tx - 6 * sc)), int(round(by + 12 * sc))), ink, max(1, sw - 1))
        y2 = by + 13 * sc
    else:
        cv2.line(img, (int(round(gx - bar_w * 0.34)), int(round(by + 6 * sc))), (int(round(gx + bar_w * 0.34)), int(round(by + 6 * sc))), ink, sw)
        cv2.line(img, (int(round(gx - bar_w * 0.16)), int(round(by + 12 * sc))), (int(round(gx + bar_w * 0.16)), int(round(by + 12 * sc))), ink, sw)
        y2 = by + 14 * sc
    objs.append({
        "cid": CLASS_TO_ID["gnd"],
        "xyxy": (gx - bar_w * 0.55, gy, gx + bar_w * 0.55, y2),
        "kpts": [(gx, gy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0), (0.0, 0.0, 0)],
    })
    occupied.append((gx - bar_w * 0.6, gy - 4, gx + bar_w * 0.6, y2 + 6))


def _place_crystal_z101_or_twin(
    img: np.ndarray,
    st: str,
    cx: float,
    cy: float,
    sc: float,
    rot: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> bool:
    slab_w = rng.uniform(56.0, 92.0) * sc
    slab_h = rng.uniform(16.0, 28.0) * sc
    gap = rng.uniform(6.0, 12.0) * sc
    stub_t = rng.uniform(12.0, 24.0) * sc
    stub_b = rng.uniform(14.0, 28.0) * sc
    y_bt = -(slab_h * 0.5 + gap)
    y_bb = +(slab_h * 0.5 + gap)
    y_pt = y_bt - stub_t
    y_pb = y_bb + stub_b
    x_p0, x_p1 = -slab_w * 0.34, +slab_w * 0.34

    pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 0.64, slab_w * 0.64) for ly in (y_pt - 8, y_pb + 8)]
    bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
    bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
    if _rects_overlap(occupied, bx0, by0, bx1, by1, pad=45):
        return False

    # Authentic Toshiba SA-725 stipple band running straight along top horizontal signal bus!
    if rng.random() < 0.78:
        tint = "gray" if is_gray_view else rng.choice(["pink", "red", "gray"])
        if rng.random() < 0.70:
            # Continuous stipple band across top wire (exact Z101 look in user screenshot!)
            hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 1.4, slab_w * 1.4) for ly in (y_pt - 10 * sc, y_pt + 10 * sc)]
            _draw_halftone_strip(
                img,
                int(min(p[0] for p in hp)),
                int(min(p[1] for p in hp)),
                int(max(p[0] for p in hp)),
                int(max(p[1] for p in hp)),
                rng,
                tint=tint,
            )
        else:
            for side_s in (-1.0, 1.0):
                hp = [
                    _rot_pt(cx, cy, lx, ly, rot)
                    for lx in (side_s * slab_w * 0.25, side_s * (slab_w * 0.5 + 65 * sc))
                    for ly in (y_pt - 12 * sc, y_pt + 8 * sc)
                ]
                _draw_halftone_strip(
                    img,
                    int(min(p[0] for p in hp)),
                    int(min(p[1] for p in hp)),
                    int(max(p[0] for p in hp)),
                    int(max(p[1] for p in hp)),
                    rng,
                    tint=tint,
                )

    # Outward wires: elbows left/right + bottom ground wire
    _line_rot(img, cx, cy, rot, x_p0, y_pt, x_p0, y_bt, ink, sw)
    _line_rot(img, cx, cy, rot, x_p1, y_pt, x_p1, y_bt, ink, sw)
    _line_rot(img, cx, cy, rot, x_p0 - 75 * sc, y_pt, x_p0, y_pt, ink, sw)
    _line_rot(img, cx, cy, rot, x_p1, y_pt, x_p1 + 75 * sc, y_pt, ink, sw)
    _line_rot(img, cx, cy, rot, 0, y_bb, 0, y_pb + 24 * sc, ink, sw)

    # Split top electrode bars + center bottom electrode bar
    _line_rot(img, cx, cy, rot, -slab_w * 0.55, y_bt, -slab_w * 0.13, y_bt, ink, max(sw + 1, 3))
    _line_rot(img, cx, cy, rot, +slab_w * 0.13, y_bt, +slab_w * 0.55, y_bt, ink, max(sw + 1, 3))
    bot_half = slab_w * (0.48 if st == "3pin_twin_cf" else 0.30)
    _line_rot(img, cx, cy, rot, -bot_half, y_bb, +bot_half, y_bb, ink, max(sw + 1, 3))

    if st == "3pin_z101":
        _rect_rot(img, cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, ink, max(sw, 2), fill=(paper, paper, paper))
    else:
        mg = slab_w * 0.08
        _rect_rot(img, cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, -mg, slab_h * 0.5, ink, max(sw, 2), fill=(paper, paper, paper))
        _rect_rot(img, cx, cy, rot, +mg, -slab_h * 0.5, +slab_w * 0.5, slab_h * 0.5, ink, max(sw, 2), fill=(paper, paper, paper))

    p0 = _rot_pt(cx, cy, x_p0, y_pt, rot)
    p1 = _rot_pt(cx, cy, x_p1, y_pt, rot)
    pg = _rot_pt(cx, cy, 0, y_pb, rot)
    objs.append({
        "cid": CRYSTAL_CLASS_ID,
        "xyxy": (bx0, by0, bx1, by1),
        "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
    })
    occupied.append((bx0 - 15, by0 - 48, bx1 + 15, by1 + 25))

    # Optional ground symbol directly below bottom stem when rot == 0 (authentic Z101!)
    if rot == 0 and rng.random() < 0.70:
        _draw_crystal_gnd(img, pg[0], pg[1] + 20 * sc, sc, sw, ink, objs, occupied, rng)

    # Optional un-erased stacked text (`Z101` + `10.7MM`) right above top stipple wire!
    if not is_gray_view or rng.random() < 0.45:
        ref = rng.choice(["Z101", "Z102", "CF01", "CF02", "CF03", "CF1", "X101"])
        freq = rng.choice(["10.7MM", "10.7MHz", "10.7M", "455K", "455kHz"])
        cv2.putText(img, ref, (int(bx0 + 6), max(28, int(by0 - 30 * sc))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.65, 1.05) * min(1.2, sc), ink, max(1, sw - 1), cv2.LINE_AA)
        if rng.random() < 0.80:
            cv2.putText(img, freq, (int(max(8, bx0 - 10)), max(48, int(by0 - 6 * sc))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.58, 0.92) * min(1.2, sc), ink, max(1, sw - 1), cv2.LINE_AA)
    return True


def _place_crystal_2pin_t103(
    img: np.ndarray,
    cx: float,
    cy: float,
    sc: float,
    rot: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> bool:
    # Mix both standard `T103` and compact `—|[ ]|—` quartz crystals (no dashed box) vs polcap confusion!
    compact_q = rng.random() < 0.45
    slab_w = (rng.uniform(11.0, 20.0) if compact_q else rng.uniform(18.0, 32.0)) * sc
    slab_h = (rng.uniform(22.0, 36.0) if compact_q else rng.uniform(34.0, 52.0)) * sc
    gap = (rng.uniform(3.5, 7.0) if compact_q else rng.uniform(5.5, 10.5)) * sc
    bar_h = slab_h * rng.uniform(0.95, 1.15)
    stub = rng.uniform(11.0, 22.0) * sc
    x_bar = slab_w * 0.5 + gap
    x_pin = x_bar + stub
    pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 8, x_pin + 8) for ly in (-bar_h * 0.5 - 8, bar_h * 0.5 + 8)]
    bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
    bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
    if _rects_overlap(occupied, bx0, by0, bx1, by1, pad=34):
        return False
    if not compact_q and rng.random() < 0.72:
        tint = "gray" if is_gray_view else rng.choice(["pink", "red", "gray"])
        hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 45, x_pin + 45) for ly in (-slab_h * 0.35, slab_h * 0.55)]
        _draw_halftone_strip(
            img,
            int(min(p[0] for p in hp)),
            int(min(p[1] for p in hp)),
            int(max(p[0] for p in hp)),
            int(max(p[1] for p in hp)),
            rng,
            tint=tint,
        )
    if not compact_q and rng.random() < 0.42:
        _draw_dashed_rect(img, int(bx0 - 18), int(by0 - 20), int(bx1 + 18), int(by1 + 20), ink, max(2, sw - 1))
    _line_rot(img, cx, cy, rot, -x_bar - 55 * sc, 0, -x_bar, 0, ink, sw)
    _line_rot(img, cx, cy, rot, x_bar, 0, x_bar + 55 * sc, 0, ink, sw)
    _line_rot(img, cx, cy, rot, -x_bar, -bar_h * 0.5, -x_bar, bar_h * 0.5, ink, max(sw + 1, 3))
    _line_rot(img, cx, cy, rot, x_bar, -bar_h * 0.5, x_bar, bar_h * 0.5, ink, max(sw + 1, 3))
    _rect_rot(img, cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, ink, max(sw, 2), fill=(paper, paper, paper) if rng.random() < 0.55 else None)
    p0 = _rot_pt(cx, cy, -x_pin, 0, rot)
    p1 = _rot_pt(cx, cy, x_pin, 0, rot)
    objs.append({
        "cid": CRYSTAL_CLASS_ID,
        "xyxy": (bx0, by0, bx1, by1),
        "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
    })
    if not is_gray_view or rng.random() < 0.45:
        cv2.putText(img, rng.choice(["T103", "X1", "X201", "Y1", "XTAL", "CF1"]), (int(bx0), max(26, int(by0 - 12))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.58, 0.92), ink, max(1, sw - 1), cv2.LINE_AA)
    occupied.append((bx0 - 14, by0 - 30, bx1 + 14, by1 + 14))
    return True


def _place_crystal_yamaha_sq(
    img: np.ndarray,
    cx: float,
    cy: float,
    sc: float,
    rot: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> bool:
    h = img.shape[0]
    # Yamaha CR-620/600/800 hollow-square 3-pin ceramic filter (`CF101`..`CF104`, ~60x60 empty square,
    # L/R leads + bottom ground lead + red/pink signal highlight + optional small bypass cap across top!)
    side = rng.uniform(46.0, 74.0) * sc
    stub = rng.uniform(11.0, 18.0) * sc
    pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-side * 0.5 - stub, side * 0.5 + stub) for ly in (-side * 0.5 - 9, side * 0.5 + stub)]
    bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
    bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
    if _rects_overlap(occupied, bx0, by0, bx1, by1, pad=40):
        return False
    # Optional Yamaha red/pink signal highlight along the L/R signal line
    if not is_gray_view and rng.random() < 0.72:
        h_col = rng.choice([(105, 95, 235), (145, 130, 240), (95, 85, 220)])
        pL = _rot_pt(cx, cy, -side * 0.5 - 55 * sc, 0, rot)
        pR = _rot_pt(cx, cy, +side * 0.5 + 55 * sc, 0, rot)
        ov = img.copy()
        cv2.line(ov, (int(round(pL[0])), int(round(pL[1]))), (int(round(pR[0])), int(round(pR[1]))), h_col, max(8, int(round(11 * sc))), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.42, img, 0.58, 0.0, dst=img)
    _line_rot(img, cx, cy, rot, -side * 0.5 - 55 * sc, 0, -side * 0.5, 0, ink, sw)
    _line_rot(img, cx, cy, rot, +side * 0.5, 0, +side * 0.5 + 55 * sc, 0, ink, sw)
    _line_rot(img, cx, cy, rot, 0, +side * 0.5, 0, +side * 0.5 + 48 * sc, ink, sw)
    _rect_rot(img, cx, cy, rot, -side * 0.5, -side * 0.5, +side * 0.5, +side * 0.5, ink, max(sw, 2), fill=(paper, paper, paper))
    p0 = _rot_pt(cx, cy, -side * 0.5 - stub * 0.5, 0, rot)
    p1 = _rot_pt(cx, cy, +side * 0.5 + stub * 0.5, 0, rot)
    pg = _rot_pt(cx, cy, 0, +side * 0.5 + stub * 0.5, rot)
    objs.append({
        "cid": CRYSTAL_CLASS_ID,
        "xyxy": (bx0, by0, bx1, by1),
        "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
    })
    # Optional small bridging capacitor (`1p`) across the top of CF101..CF104 (properly labeled as `cap`!)
    if rot == 0 and rng.random() < 0.55 and by0 - 44 * sc > 24:
        cy_cap = by0 - 22 * sc
        lx_c, rx_c = cx - side * 0.5 - 22 * sc, cx + side * 0.5 + 22 * sc
        cv2.line(img, (int(lx_c), int(cy)), (int(lx_c), int(cy_cap)), ink, sw)
        cv2.line(img, (int(rx_c), int(cy)), (int(rx_c), int(cy_cap)), ink, sw)
        cv2.line(img, (int(lx_c), int(cy_cap)), (int(cx - 4 * sc), int(cy_cap)), ink, sw)
        cv2.line(img, (int(cx + 4 * sc), int(cy_cap)), (int(rx_c), int(cy_cap)), ink, sw)
        cv2.line(img, (int(cx - 4 * sc), int(cy_cap - 11 * sc)), (int(cx - 4 * sc), int(cy_cap + 11 * sc)), ink, max(2, sw))
        cv2.line(img, (int(cx + 4 * sc), int(cy_cap - 11 * sc)), (int(cx + 4 * sc), int(cy_cap + 11 * sc)), ink, max(2, sw))
        objs.append({
            "cid": 1,
            "xyxy": (cx - 16 * sc, cy_cap - 14 * sc, cx + 16 * sc, cy_cap + 14 * sc),
            "kpts": [(cx - 14 * sc, cy_cap, 2), (cx + 14 * sc, cy_cap, 2), (0, 0, 0), (0, 0, 0)],
        })
        occupied.append((lx_c - 8, cy_cap - 18 * sc, rx_c + 8, by1 + 18))
    else:
        occupied.append((bx0 - 15, by0 - 34, bx1 + 15, by1 + 22))
    if rot == 0 and rng.random() < 0.65:
        _draw_crystal_gnd(img, pg[0], pg[1] + 22 * sc, sc, sw, ink, objs, occupied, rng)
    if not is_gray_view or rng.random() < 0.45:
        lbl = rng.choice(["CF101", "CF102", "CF103", "CF104", "T201"])
        cv2.putText(img, lbl, (int(bx0 + 4), min(h - 10, int(by1 + 20))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.55, 0.85), ink, max(1, sw - 1), cv2.LINE_AA)
    return True


def _place_crystal_box_style(
    img: np.ndarray,
    is_vnotch: bool,
    cx: float,
    cy: float,
    sc: float,
    rot: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> bool:
    bw_b = (rng.uniform(46.0, 74.0) if is_vnotch else rng.uniform(48.0, 72.0)) * sc
    bh_b = (rng.uniform(60.0, 94.0) if is_vnotch else rng.uniform(28.0, 44.0)) * sc
    stub = rng.uniform(11.0, 18.0) * sc
    pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-bw_b * 0.5 - stub, bw_b * 0.5 + stub) for ly in (-bh_b * 0.5 - 9, bh_b * 0.5 + stub)]
    bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
    bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
    if _rects_overlap(occupied, bx0, by0, bx1, by1, pad=36):
        return False
    y_io = -bh_b * 0.20 if is_vnotch else 0.0
    _line_rot(img, cx, cy, rot, -bw_b * 0.5 - 45 * sc, y_io, -bw_b * 0.5, y_io, ink, sw)
    _line_rot(img, cx, cy, rot, bw_b * 0.5, y_io, bw_b * 0.5 + 45 * sc, y_io, ink, sw)
    _line_rot(img, cx, cy, rot, 0, bh_b * 0.5, 0, bh_b * 0.5 + 45 * sc, ink, sw)
    _rect_rot(img, cx, cy, rot, -bw_b * 0.5, -bh_b * 0.5, bw_b * 0.5, bh_b * 0.5, ink, max(sw, 2), fill=(paper, paper, paper))
    if is_vnotch:
        _line_rot(img, cx, cy, rot, -bw_b * 0.48, -bh_b * 0.48, -bw_b * 0.12, bh_b * 0.48, ink, max(2, sw - 1))
        _line_rot(img, cx, cy, rot, +bw_b * 0.48, -bh_b * 0.48, +bw_b * 0.12, bh_b * 0.48, ink, max(2, sw - 1))
    p0 = _rot_pt(cx, cy, -bw_b * 0.5 - stub * 0.6, y_io, rot)
    p1 = _rot_pt(cx, cy, +bw_b * 0.5 + stub * 0.6, y_io, rot)
    pg = _rot_pt(cx, cy, 0, bh_b * 0.5 + stub * 0.6, rot)
    objs.append({
        "cid": CRYSTAL_CLASS_ID,
        "xyxy": (bx0, by0, bx1, by1),
        "kpts": [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)],
    })
    if not is_gray_view or rng.random() < 0.45:
        lbl = rng.choice(["F1", "F2", "F3", "CF02"]) if is_vnotch else rng.choice(["CF101", "CF102", "T201"])
        cv2.putText(img, lbl, (int(bx0 + 6), max(24, int(by0 - 8))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.60, 0.90), ink, max(1, sw - 1), cv2.LINE_AA)
    occupied.append((bx0 - 12, by0 - 34, bx1 + 12, by1 + 16))
    return True


def _draw_crystal_contrast_passives(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Add labeled contrast plain caps (`cap`), `polcap`+`cap_plus`, and resistors (`res`)."""
    for _ in range(rng.randint(2, 4)):
        for _ in range(6):
            pcx, pcy = rng.uniform(90, w - 90), rng.uniform(90, h - 90)
            if _rects_overlap(occupied, pcx - 40, pcy - 40, pcx + 40, pcy + 40, pad=18):
                continue
            kind = rng.choice(["cap", "polcap", "res"])
            horiz = rng.random() < 0.5
            if kind == "cap":
                gap_c = rng.uniform(6.0, 10.0)
                ph = rng.uniform(22.0, 34.0)
                if horiz:
                    cv2.line(img, (int(pcx - 30), int(pcy)), (int(pcx - gap_c / 2), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + gap_c / 2), int(pcy)), (int(pcx + 30), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx - gap_c / 2), int(pcy - ph / 2)), (int(pcx - gap_c / 2), int(pcy + ph / 2)), ink, sw + 1)
                    cv2.line(img, (int(pcx + gap_c / 2), int(pcy - ph / 2)), (int(pcx + gap_c / 2), int(pcy + ph / 2)), ink, sw + 1)
                    objs.append({
                        "cid": 1,
                        "xyxy": (pcx - 20, pcy - ph / 2 - 4, pcx + 20, pcy + ph / 2 + 4),
                        "kpts": [(pcx - 18, pcy, 2), (pcx + 18, pcy, 2), (0, 0, 0), (0, 0, 0)],
                    })
                else:
                    cv2.line(img, (int(pcx), int(pcy - 30)), (int(pcx), int(pcy - gap_c / 2)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + gap_c / 2)), (int(pcx), int(pcy + 30)), ink, sw)
                    cv2.line(img, (int(pcx - ph / 2), int(pcy - gap_c / 2)), (int(pcx + ph / 2), int(pcy - gap_c / 2)), ink, sw + 1)
                    cv2.line(img, (int(pcx - ph / 2), int(pcy + gap_c / 2)), (int(pcx + ph / 2), int(pcy + gap_c / 2)), ink, sw + 1)
                    objs.append({
                        "cid": 1,
                        "xyxy": (pcx - ph / 2 - 4, pcy - 20, pcx + ph / 2 + 4, pcy + 20),
                        "kpts": [(pcx, pcy - 18, 2), (pcx, pcy + 18, 2), (0, 0, 0), (0, 0, 0)],
                    })
            elif kind == "polcap":
                flip = rng.choice([-1, 1])
                if horiz:
                    cv2.line(img, (int(pcx - 32), int(pcy)), (int(pcx - 6), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + 6), int(pcy)), (int(pcx + 32), int(pcy)), ink, sw)
                    p_x, n_x = (pcx - 6, pcx + 6) if flip > 0 else (pcx + 6, pcx - 6)
                    cv2.rectangle(img, (int(min(p_x, p_x - flip * 7)), int(pcy - 14)), (int(max(p_x, p_x - flip * 7)), int(pcy + 14)), ink, max(2, sw))
                    cv2.rectangle(img, (int(min(n_x, n_x + flip * 6)), int(pcy - 14)), (int(max(n_x, n_x + flip * 6)), int(pcy + 14)), ink, -1)
                    px_p, py_p = pcx - flip * 16, pcy - 16
                    cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                    cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                    objs.append({
                        "cid": 2,
                        "xyxy": (pcx - 22, pcy - 18, pcx + 22, pcy + 18),
                        "kpts": [(pcx - flip * 20, pcy, 2), (pcx + flip * 20, pcy, 2), (0, 0, 0), (0, 0, 0)],
                    })
                    objs.append({
                        "cid": CAP_PLUS_CLASS_ID,
                        "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                        "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
                    })
                else:
                    cv2.line(img, (int(pcx), int(pcy - 32)), (int(pcx), int(pcy - 6)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + 6)), (int(pcx), int(pcy + 32)), ink, sw)
                    p_y, n_y = (pcy - 6, pcy + 6) if flip > 0 else (pcy + 6, pcy - 6)
                    cv2.rectangle(img, (int(pcx - 14), int(min(p_y, p_y - flip * 7))), (int(pcx + 14), int(max(p_y, p_y - flip * 7))), ink, max(2, sw))
                    cv2.rectangle(img, (int(pcx - 14), int(min(n_y, n_y + flip * 6))), (int(pcx + 14), int(max(n_y, n_y + flip * 6))), ink, -1)
                    px_p, py_p = pcx + 16, pcy - flip * 16
                    cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                    cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                    objs.append({
                        "cid": 2,
                        "xyxy": (pcx - 18, pcy - 22, pcx + 18, pcy + 22),
                        "kpts": [(pcx, pcy - flip * 20, 2), (pcx, pcy + flip * 20, 2), (0, 0, 0), (0, 0, 0)],
                    })
                    objs.append({
                        "cid": CAP_PLUS_CLASS_ID,
                        "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                        "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
                    })
            else:
                pts_r = []
                n_z = 6
                if horiz:
                    cv2.line(img, (int(pcx - 42), int(pcy)), (int(pcx - 24), int(pcy)), ink, sw)
                    cv2.line(img, (int(pcx + 24), int(pcy)), (int(pcx + 42), int(pcy)), ink, sw)
                    pts_r.append((pcx - 24, pcy))
                    for k in range(n_z):
                        pts_r.append((pcx - 24 + (k + 0.5) * 48 / n_z, pcy + (9 if k % 2 == 0 else -9)))
                    pts_r.append((pcx + 24, pcy))
                    cv2.polylines(img, [np.array(pts_r, dtype=np.int32)], False, ink, sw)
                    objs.append({
                        "cid": 0,
                        "xyxy": (pcx - 28, pcy - 13, pcx + 28, pcy + 13),
                        "kpts": [(pcx - 26, pcy, 2), (pcx + 26, pcy, 2), (0, 0, 0), (0, 0, 0)],
                    })
                else:
                    cv2.line(img, (int(pcx), int(pcy - 42)), (int(pcx), int(pcy - 24)), ink, sw)
                    cv2.line(img, (int(pcx), int(pcy + 24)), (int(pcx), int(pcy + 42)), ink, sw)
                    pts_r.append((pcx, pcy - 24))
                    for k in range(n_z):
                        pts_r.append((pcx + (9 if k % 2 == 0 else -9), pcy - 24 + (k + 0.5) * 48 / n_z))
                    pts_r.append((pcx, pcy + 24))
                    cv2.polylines(img, [np.array(pts_r, dtype=np.int32)], False, ink, sw)
                    objs.append({
                        "cid": 0,
                        "xyxy": (pcx - 13, pcy - 28, pcx + 13, pcy + 28),
                        "kpts": [(pcx, pcy - 26, 2), (pcx, pcy + 26, 2), (0, 0, 0), (0, 0, 0)],
                    })
            occupied.append((pcx - 42, pcy - 42, pcx + 42, pcy + 42))
            break


def _draw_specialist_crystal_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic vintage crystal tiles (BOTH raw text-ful + stipple-band AND grayscale clean)
    covering ALL 5 vintage crystal/filter styles paired with labeled `res`, `cap`, `polcap`+`cap_plus`,
    `gnd`, `junction`, and `opamp`+`ic_pin` so crystal NEVER confuses with vertical `cap` plates!
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024, 1152])
    h = rng.choice([768, 896, 1024, 1152])
    is_gray_view = rng.random() < 0.35
    paper = rng.randint(242, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 32)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([2, 2, 3, 3, 4])

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    n_crystals = rng.randint(2, 4)
    styles = ["3pin_z101", "2pin_t103", "3pin_yamaha_sq", "3pin_twin_cf", "3pin_vnotch_f1", "3pin_plain_box"]
    weights = [0.34, 0.24, 0.16, 0.09, 0.10, 0.07]
    n_placed = 0
    # 30% of crystal tiles include a zoomed-in large-scale crystal (18-32% of image size -> fixes Z101 zoomed-crop collapse!)
    force_zoom_first = rng.random() < 0.32

    for _ in range(n_crystals * 5):
        if n_placed >= n_crystals:
            break
        st = rng.choices(styles, weights=weights, k=1)[0]
        cx = rng.uniform(155, w - 155)
        cy = rng.uniform(155, h - 185)
        sc = rng.uniform(1.85, 2.80) if (force_zoom_first and n_placed == 0) else rng.uniform(0.62, 1.62)
        rot = rng.choice([0, 0, 0, 90, 180, 270]) if st in ("3pin_z101", "3pin_yamaha_sq") else rng.choice([0, 90, 180, 270])

        if st in ("3pin_z101", "3pin_twin_cf"):
            placed = _place_crystal_z101_or_twin(img, st, cx, cy, sc, rot, paper, ink, sw, is_gray_view, objs, occupied, rng)
        elif st == "2pin_t103":
            placed = _place_crystal_2pin_t103(img, cx, cy, sc, rot, paper, ink, sw, is_gray_view, objs, occupied, rng)
        elif st == "3pin_yamaha_sq":
            placed = _place_crystal_yamaha_sq(img, cx, cy, sc, rot, paper, ink, sw, is_gray_view, objs, occupied, rng)
        else:
            placed = _place_crystal_box_style(img, st == "3pin_vnotch_f1", cx, cy, sc, rot, paper, ink, sw, is_gray_view, objs, occupied, rng)
        if placed:
            n_placed += 1

    _draw_crystal_contrast_passives(img, w, h, ink, sw, objs, occupied, rng)

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if is_gray_view:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


# ---------------------------------------------------------------------------
# Specialist 2: 45-deg Diamond Bridge Rectifiers + Zeners + Polcaps
# ---------------------------------------------------------------------------

def _draw_diode_segment(
    img: np.ndarray,
    ax: float,
    ay: float,
    kx: float,
    ky: float,
    ink: Tuple[int, int, int],
    paper: int,
    sw: int,
    objs: List[Dict[str, Any]],
    rng: random.Random,
    *,
    is_zener: bool = False,
) -> None:
    mx, my = 0.5 * (ax + kx), 0.5 * (ay + ky)
    dx, dy = kx - ax, ky - ay
    L = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    # Wire leads
    cv2.line(img, (int(round(ax)), int(round(ay))), (int(round(kx)), int(round(ky))), ink, sw)
    half_len = min(14.0, L * 0.22)
    half_w = half_len * rng.uniform(0.80, 1.05)
    # Triangle pointing from anode -> cathode
    p_tip = (mx + ux * half_len, my + uy * half_len)
    p_b1 = (mx - ux * half_len + nx * half_w, my - uy * half_len + ny * half_w)
    p_b2 = (mx - ux * half_len - nx * half_w, my - uy * half_len - ny * half_w)
    tri = np.array([p_tip, p_b1, p_b2], dtype=np.int32)
    if rng.random() < 0.55:
        cv2.fillPoly(img, [tri], ink)
    else:
        cv2.fillPoly(img, [tri], (paper, paper, paper))
        cv2.polylines(img, [tri], True, ink, max(2, sw))
    # Cathode bar
    c1 = (p_tip[0] + nx * half_w, p_tip[1] + ny * half_w)
    c2 = (p_tip[0] - nx * half_w, p_tip[1] - ny * half_w)
    cv2.line(img, (int(round(c1[0])), int(round(c1[1]))), (int(round(c2[0])), int(round(c2[1]))), ink, max(2, sw + 1))
    if is_zener:
        wing = half_w * 0.45
        w1 = (c1[0] + ux * wing, c1[1] + uy * wing)
        w2 = (c2[0] - ux * wing, c2[1] - uy * wing)
        cv2.line(img, (int(round(c1[0])), int(round(c1[1]))), (int(round(w1[0])), int(round(w1[1]))), ink, max(2, sw))
        cv2.line(img, (int(round(c2[0])), int(round(c2[1]))), (int(round(w2[0])), int(round(w2[1]))), ink, max(2, sw))

    # Tight bbox around diode symbol + short pin stubs
    pin_a = (mx - ux * (half_len + 8.0), my - uy * (half_len + 8.0))
    pin_k = (mx + ux * (half_len + 8.0), my + uy * (half_len + 8.0))
    xs = [pin_a[0], pin_k[0], p_b1[0], p_b2[0], c1[0], c2[0]]
    ys = [pin_a[1], pin_k[1], p_b1[1], p_b2[1], c1[1], c2[1]]
    objs.append({
        "cid": CLASS_TO_ID["zener" if is_zener else "diode"],
        "xyxy": (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4),
        "kpts": [(pin_a[0], pin_a[1], 2), (pin_k[0], pin_k[1], 2), (0, 0, 0), (0, 0, 0)],
    })


def _place_diamond_bridges(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    paper: int,
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    for _ in range(rng.randint(1, 2)):
        for _ in range(8):
            bcx, bcy = rng.uniform(190, w - 190), rng.uniform(190, h - 190)
            rad = rng.uniform(75.0, 125.0)
            if _rects_overlap(occupied, bcx - rad - 30, bcy - rad - 30, bcx + rad + 30, bcy + rad + 30, pad=16):
                continue
            top = (bcx, bcy - rad)
            bot = (bcx, bcy + rad)
            left = (bcx - rad, bcy)
            right = (bcx + rad, bcy)
            cv2.line(img, (int(left[0] - 55), int(left[1])), (int(left[0]), int(left[1])), ink, sw)
            cv2.line(img, (int(right[0]), int(right[1])), (int(right[0] + 55), int(right[1])), ink, sw)
            cv2.line(img, (int(top[0]), int(top[1] - 55)), (int(top[0]), int(top[1])), ink, sw)
            cv2.line(img, (int(bot[0]), int(bot[1])), (int(bot[0]), int(bot[1] + 55)), ink, sw)
            mode = rng.choice([0, 1, 2, 3])
            if mode == 0:  # + right, - left
                segs = [(left, top), (left, bot), (top, right), (bot, right)]
            elif mode == 1:  # + left, - right
                segs = [(right, top), (right, bot), (top, left), (bot, left)]
            elif mode == 2:  # + top, - bot
                segs = [(bot, left), (bot, right), (left, top), (right, top)]
            else:  # + bot, - top
                segs = [(top, left), (top, right), (left, bot), (right, bot)]
            for pa, pk in segs:
                _draw_diode_segment(img, pa[0], pa[1], pk[0], pk[1], ink, paper, sw, objs, rng, is_zener=False)
            for jx, jy in (top, bot, left, right):
                cv2.circle(img, (int(round(jx)), int(round(jy))), rng.randint(4, 6), ink, -1)
                objs.append({
                    "cid": JUNCTION_CLASS_ID,
                    "xyxy": (jx - 8, jy - 8, jx + 8, jy + 8),
                    "kpts": [(jx, jy, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
                })
            occupied.append((bcx - rad - 35, bcy - rad - 35, bcx + rad + 35, bcy + rad + 35))
            break


def _place_bridge_zeners_and_polcaps(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    paper: int,
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    for _ in range(rng.randint(3, 5)):
        for _ in range(8):
            zcx, zcy = rng.uniform(80, w - 80), rng.uniform(80, h - 80)
            if _rects_overlap(occupied, zcx - 45, zcy - 45, zcx + 45, zcy + 45, pad=14):
                continue
            ang = rng.choice([0, 90, 180, 270])
            pa = _rot_pt(zcx, zcy, -32, 0, ang)
            pk = _rot_pt(zcx, zcy, +32, 0, ang)
            _draw_diode_segment(img, pa[0], pa[1], pk[0], pk[1], ink, paper, sw, objs, rng, is_zener=True)
            occupied.append((zcx - 42, zcy - 42, zcx + 42, zcy + 42))
            break

    for _ in range(rng.randint(3, 5)):
        for _ in range(8):
            pcx, pcy = rng.uniform(80, w - 80), rng.uniform(80, h - 80)
            if _rects_overlap(occupied, pcx - 42, pcy - 42, pcx + 42, pcy + 42, pad=14):
                continue
            horiz = rng.random() < 0.5
            flip = rng.choice([-1, 1])
            if horiz:
                cv2.line(img, (int(pcx - 34), int(pcy)), (int(pcx - 5), int(pcy)), ink, sw)
                cv2.line(img, (int(pcx + 5), int(pcy)), (int(pcx + 34), int(pcy)), ink, sw)
                p_x, n_x = (pcx - 5, pcx + 5) if flip > 0 else (pcx + 5, pcx - 5)
                cv2.rectangle(img, (int(min(p_x, p_x - flip * 8)), int(pcy - 14)), (int(max(p_x, p_x - flip * 8)), int(pcy + 14)), ink, max(2, sw))
                cv2.rectangle(img, (int(min(n_x, n_x + flip * 6)), int(pcy - 14)), (int(max(n_x, n_x + flip * 6)), int(pcy + 14)), ink, -1)
                px_p, py_p = pcx - flip * 16, pcy + rng.choice([-16, 16])
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(2, sw))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(2, sw))
                objs.append({
                    "cid": 2,
                    "xyxy": (pcx - 20, pcy - 18, pcx + 20, pcy + 18),
                    "kpts": [(pcx - flip * 19, pcy, 2), (pcx + flip * 19, pcy, 2), (0, 0, 0), (0, 0, 0)],
                })
                objs.append({
                    "cid": CAP_PLUS_CLASS_ID,
                    "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                    "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
                })
            else:
                cv2.line(img, (int(pcx), int(pcy - 34)), (int(pcx), int(pcy - 5)), ink, sw)
                cv2.line(img, (int(pcx), int(pcy + 5)), (int(pcx), int(pcy + 34)), ink, sw)
                p_y, n_y = (pcy - 5, pcy + 5) if flip > 0 else (pcy + 5, pcy - 5)
                cv2.rectangle(img, (int(pcx - 14), int(min(p_y, p_y - flip * 8))), (int(pcx + 14), int(max(p_y, p_y - flip * 8))), ink, max(2, sw))
                cv2.rectangle(img, (int(pcx - 14), int(min(n_y, n_y + flip * 6))), (int(pcx + 14), int(max(n_y, n_y + flip * 6))), ink, -1)
                px_p, py_p = pcx + rng.choice([-16, 16]), pcy - flip * 16
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(2, sw))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(2, sw))
                objs.append({
                    "cid": 2,
                    "xyxy": (pcx - 18, pcy - 20, pcx + 18, pcy + 20),
                    "kpts": [(pcx, pcy - flip * 19, 2), (pcx, pcy + flip * 19, 2), (0, 0, 0), (0, 0, 0)],
                })
                objs.append({
                    "cid": CAP_PLUS_CLASS_ID,
                    "xyxy": (px_p - 8, py_p - 8, px_p + 8, py_p + 8),
                    "kpts": [(px_p, py_p, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
                })
            occupied.append((pcx - 40, pcy - 40, pcx + 40, pcy + 40))
            break


def _draw_specialist_bridge_polar_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled scenes with:
      - 45-deg diamond bridge rectifiers (4 diagonal diodes + exact anode/cathode kpts + 4 corner junctions!)
      - Zener diodes (with bent cathode wings, all 4 rotations)
      - Polcaps with crisp `+` marks (`22: cap_plus`) in all 4 polarity rotations
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024])
    h = rng.choice([768, 896, 1024])
    paper = rng.randint(243, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 28),) * 3
    sw = rng.choice([2, 2, 3, 3])
    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    _place_diamond_bridges(img, w, h, ink, paper, sw, objs, occupied, rng)
    _place_bridge_zeners_and_polcaps(img, w, h, ink, paper, sw, objs, occupied, rng)

    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]
