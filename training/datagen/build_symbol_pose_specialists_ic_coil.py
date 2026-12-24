#!/usr/bin/env python3
"""
Specialist 100%-labeled 26-class synthetic scene generators for large circled-badge
ICs / op-amps and long multi-tap power / IF transformer coils.
"""

from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CLASS_TO_ID,
    IC_PIN_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_KEYPOINTS,
)
from training.datagen.build_symbol_pose_labels import _objs_to_yolo_lines
from training.datagen.build_symbol_pose_specialists import (
    _draw_halftone_strip,
    _rects_overlap,
)


# ---------------------------------------------------------------------------
# Specialist 5: Large Circled-Badge DIP ICs & Triangular Op-Amps
# ---------------------------------------------------------------------------

def _draw_ic_red_callout(
    img: np.ndarray,
    tx: float,
    ty: float,
    dx_out: float,
    dy_out: float,
    paper: int,
    red_col: Tuple[int, int, int],
    sw: int,
    rng: random.Random,
) -> None:
    if rng.random() > 0.55:
        return
    h, w = img.shape[:2]
    vstr = rng.choice(["1.9V", "5.6V", "12V", "3V", "0.6V", "14.5V", "-14V", "0.03V"])
    bx = int(max(12, min(w - 92, tx + dx_out * rng.uniform(55, 95) - 36)))
    by = int(max(12, min(h - 46, ty + dy_out * rng.uniform(55, 95) - 18)))
    cv2.rectangle(img, (bx, by), (bx + 76, by + 34), (paper, paper, paper), -1)
    cv2.rectangle(img, (bx, by), (bx + 76, by + 34), red_col, max(1, sw - 1))
    cv2.putText(img, vstr, (bx + 6, by + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, red_col, max(1, sw - 1), cv2.LINE_AA)
    cv2.arrowedLine(img, (bx + 38, by + 17), (int(tx), int(ty)), red_col, max(1, sw - 1), tipLength=0.18)


def _draw_ic_circled_badge(
    img: np.ndarray,
    bcx: float,
    bcy: float,
    br: float,
    ex_dx: float,
    ex_dy: float,
    pin_num: int,
    paper: int,
    ink: Tuple[int, int, int],
    red_col: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    rng: random.Random,
) -> None:
    h, w = img.shape[:2]
    ex = max(2.0, min(float(w - 2), bcx + ex_dx * (br + 2.0)))
    ey = max(2.0, min(float(h - 2), bcy + ex_dy * (br + 2.0)))
    wlen = rng.uniform(48.0, 115.0)
    wx = max(8.0, min(float(w - 8), ex + ex_dx * wlen))
    wy = max(8.0, min(float(h - 8), ey + ex_dy * wlen))
    # Optional stipple signal bus along exiting wire
    if rng.random() < 0.25:
        _draw_halftone_strip(
            img,
            int(min(ex, wx) - 7),
            int(min(ey, wy) - 7),
            int(max(ex, wx) + 7),
            int(max(ey, wy) + 7),
            rng,
            tint="gray" if is_gray_view else "pink",
        )
    cv2.line(img, (int(round(bcx)), int(round(bcy))), (int(round(wx)), int(round(wy))), ink, sw)
    cv2.circle(img, (int(round(bcx)), int(round(bcy))), int(round(br)), (paper, paper, paper), -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(bcx)), int(round(bcy))), int(round(br)), ink, max(2, sw), cv2.LINE_AA)
    # In raw view draw pin digit inside badge; in gray/no_text view leave ~65% erased!
    if (not is_gray_view) or rng.random() < 0.35:
        pstr = str(pin_num)
        fscale = max(0.45, br / 38.0)
        (tw, th), _ = cv2.getTextSize(pstr, cv2.FONT_HERSHEY_SIMPLEX, fscale, max(1, sw - 1))
        cv2.putText(
            img,
            pstr,
            (int(round(bcx - tw * 0.5)), int(round(bcy + th * 0.5))),
            cv2.FONT_HERSHEY_SIMPLEX,
            fscale,
            ink,
            max(1, sw - 1),
            cv2.LINE_AA,
        )
    _draw_ic_red_callout(img, ex + ex_dx * 22.0, ey + ex_dy * 22.0, ex_dx, ex_dy, paper, red_col, sw, rng)
    rad_pad = max(br * 1.15, br + 6.0)
    objs.append({
        "cid": IC_PIN_CLASS_ID,
        "xyxy": (
            max(0.0, min(bcx - rad_pad, ex - 4.0)),
            max(0.0, min(bcy - rad_pad, ey - 4.0)),
            min(float(w), max(bcx + rad_pad, ex + 4.0)),
            min(float(h), max(bcy + rad_pad, ey + 4.0)),
        ),
        "kpts": [(bcx, bcy, 2), (ex, ey, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
    })


def _draw_circled_rect_ic(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    red_col: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    # Include wide full-span DIPs (60-82% of tile width, matching Toshiba Q103 1244px & Q201 1034px in 1360px tiles!)
    if rng.random() < 0.55:
        bw = rng.randint(int(0.62 * w), int(0.82 * w))
        bh = rng.randint(int(0.36 * h), int(0.52 * h))
    else:
        bw = rng.randint(440, min(780, w - 260))
        bh = rng.randint(250, min(460, h - 260))
    mx = max(75, (w - bw) // 2)
    my = max(90, (h - bh) // 2)
    x0 = rng.randint(max(60, mx - 60), max(65, w - bw - 60))
    y0 = rng.randint(max(70, my - 60), max(75, h - bh - 70))
    x1, y1 = x0 + bw, y0 + bh
    br = rng.uniform(max(18.0, 0.036 * bw), min(44.0, 0.062 * bw))
    # Pink or gray halftone interior fill (exact Toshiba HA11211 / uPC1161 aesthetic!)
    if rng.random() < 0.82:
        _draw_halftone_strip(img, x0 + 3, y0 + 3, x1 - 3, y1 - 3, rng, tint="gray" if is_gray_view else "pink")
    cv2.rectangle(img, (x0, y0), (x1, y1), ink, max(3, sw + 1))

    # Place circled badges along top, bottom, and optionally left & right sides (10-18 pins!)
    n_top = rng.randint(4, 7)
    n_bot = rng.randint(4, 7)
    pin_idx = 1
    for px in np.linspace(x0 + br * 1.6, x1 - br * 1.6, n_top):
        _draw_ic_circled_badge(img, float(px), float(y0), br, 0.0, -1.0, pin_idx, paper, ink, red_col, sw, is_gray_view, objs, rng)
        pin_idx += 1
    for px in np.linspace(x0 + br * 1.6, x1 - br * 1.6, n_bot):
        _draw_ic_circled_badge(img, float(px), float(y1), br, 0.0, 1.0, pin_idx, paper, ink, red_col, sw, is_gray_view, objs, rng)
        pin_idx += 1
    if rng.random() < 0.75:
        n_side = rng.randint(2, 3)
        for py in np.linspace(y0 + br * 2.9, y1 - br * 2.9, n_side):
            _draw_ic_circled_badge(img, float(x0), float(py), br, -1.0, 0.0, pin_idx, paper, ink, red_col, sw, is_gray_view, objs, rng)
            pin_idx += 1
            _draw_ic_circled_badge(img, float(x1), float(py), br, 1.0, 0.0, pin_idx, paper, ink, red_col, sw, is_gray_view, objs, rng)
            pin_idx += 1

    if (not is_gray_view) or rng.random() < 0.30:
        lbl = rng.choice(["Q103  HA11211", "Q201  uPC1161", "IC101  LA1201", "Q302  TA7136", "IC201  HA1137"])
        cv2.putText(img, lbl, (x0 + bw // 5, y0 + bh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.95, 1.35), ink, max(2, sw), cv2.LINE_AA)

    ix0, iy0 = max(0.0, x0 - br), max(0.0, y0 - br)
    ix1, iy1 = min(float(w), x1 + br), min(float(h), y1 + br)
    ibw = ix1 - ix0
    objs.append({
        "cid": CLASS_TO_ID["ic"],
        "xyxy": (ix0, iy0, ix1, iy1),
        "kpts": [
            (ix0 + 0.12 * ibw, iy0, 2),
            (ix1 - 0.12 * ibw, iy0, 2),
            (ix1 - 0.12 * ibw, iy1, 2),
            (ix0 + 0.12 * ibw, iy1, 2),
        ],
    })
    occupied.append((ix0 - 80, iy0 - 80, ix1 + 80, iy1 + 80))


def _draw_circled_tri_opamp(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    red_col: Tuple[int, int, int],
    sw: int,
    is_gray_view: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    # Giant Toshiba/Pioneer triangular op-amp with circled badges on base + sloped edges + apex!
    bw = rng.randint(380, min(620, w - 280))
    bh = rng.randint(280, min(430, h - 280))
    x0 = rng.randint(130, max(135, w - bw - 130))
    y0 = rng.randint(130, max(135, h - bh - 130))
    x1, y1 = x0 + bw, y0 + bh
    ymid = 0.5 * (y0 + y1)
    point_right = rng.random() < 0.72
    if point_right:
        va, vb, vapex = (float(x0), float(y0)), (float(x0), float(y1)), (float(x1), float(ymid))
        base_dir = (-1.0, 0.0)
    else:
        va, vb, vapex = (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(ymid))
        base_dir = (1.0, 0.0)
    br = rng.uniform(max(18.0, 0.048 * bw), min(46.0, 0.082 * bw))
    tri_pts = np.array([va, vb, vapex], dtype=np.int32)
    if rng.random() < 0.85:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [tri_pts], 255)
        tmp = img.copy()
        _draw_halftone_strip(tmp, x0, y0, x1, y1, rng, tint="gray" if is_gray_view else "pink")
        img[mask > 0] = tmp[mask > 0]
    cv2.polylines(img, [tri_pts], True, ink, max(3, sw + 1))

    # Base 2 inputs (exact in_pos, in_neg!)
    p_in1 = (va[0], y0 + 0.25 * bh)
    p_in2 = (va[0], y0 + 0.75 * bh)
    _draw_ic_circled_badge(img, p_in1[0], p_in1[1], br, base_dir[0], 0.0, 5, paper, ink, red_col, sw, is_gray_view, objs, rng)
    _draw_ic_circled_badge(img, p_in2[0], p_in2[1], br, base_dir[0], 0.0, 3, paper, ink, red_col, sw, is_gray_view, objs, rng)

    # Sloped top & bottom edges (2-3 circled badges each, sitting ON the hypotenuse!)
    n_slope = rng.choice([2, 3, 3])
    pin_nums_t = [8, 6, 7]
    pin_nums_b = [4, 2, 1]
    for k in range(n_slope):
        frac = (k + 0.5) / (n_slope + 0.35)
        tx = va[0] + frac * (vapex[0] - va[0])
        ty = va[1] + frac * (vapex[1] - va[1])
        _draw_ic_circled_badge(img, tx, ty, br, 0.0, -1.0, pin_nums_t[k % 3], paper, ink, red_col, sw, is_gray_view, objs, rng)
        bx_p = vb[0] + frac * (vapex[0] - vb[0])
        by_p = vb[1] + frac * (vapex[1] - vb[1])
        _draw_ic_circled_badge(img, bx_p, by_p, br, 0.0, 1.0, pin_nums_b[k % 3], paper, ink, red_col, sw, is_gray_view, objs, rng)

    # Optional apex output badge (e.g. STK-463 / 7-pin opamp)
    if rng.random() < 0.40:
        _draw_ic_circled_badge(img, vapex[0], vapex[1], br, -base_dir[0], 0.0, 9, paper, ink, red_col, sw, is_gray_view, objs, rng)

    if (not is_gray_view) or rng.random() < 0.30:
        lbl = rng.choice(["Q401", "Q301", "RC4558P-L", "Q501-1", "STK-463", "TA7136P"])
        cx_t = int(x0 + (0.22 if point_right else 0.38) * bw)
        cv2.putText(img, lbl, (cx_t, int(ymid + 10)), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.85, 1.20), ink, max(2, sw), cv2.LINE_AA)

    ox0 = max(0.0, x0 - (br if point_right else 4.0))
    ox1 = min(float(w), x1 + (4.0 if point_right else br))
    oy0 = max(0.0, y0 - 0.35 * br)
    oy1 = min(float(h), y1 + 0.35 * br)
    objs.append({
        "cid": CLASS_TO_ID["opamp"],
        "xyxy": (ox0, oy0, ox1, oy1),
        "kpts": [
            (p_in1[0] + base_dir[0] * br, p_in1[1], 2),
            (p_in2[0] + base_dir[0] * br, p_in2[1], 2),
            (vapex[0], vapex[1], 2),
            (0.0, 0.0, 0),
        ],
    })
    occupied.append((ox0 - 75, oy0 - 75, ox1 + 75, oy1 + 75))


def _draw_circled_ic_margin_inductors(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Add 2-3 realistic RF/IF inductors (`ind`, class 3) in margins around a circled IC/op-amp."""
    for _ in range(rng.randint(2, 3)):
        for _ in range(14):
            vert = rng.random() < 0.55
            n_loops = rng.choice([3, 4, 5])
            loop_d = rng.uniform(16.0, 26.0)
            span = n_loops * loop_d
            bw_i = (loop_d * 1.1) if vert else span
            bh_i = span if vert else (loop_d * 1.1)
            icx = rng.uniform(70, w - 70)
            icy = rng.uniform(70, h - 70)
            if _rects_overlap(occupied, icx - bw_i * 0.7 - 20, icy - bh_i * 0.7 - 20, icx + bw_i * 0.7 + 20, icy + bh_i * 0.7 + 20, pad=14):
                continue
            if vert:
                y_start = icy - 0.5 * span
                cv2.line(img, (int(icx), int(max(4, y_start - 28))), (int(icx), int(y_start)), ink, sw)
                cv2.line(img, (int(icx), int(y_start + span)), (int(icx), int(min(h - 4, y_start + span + 28))), ink, sw)
                side = rng.choice([-1, 1])
                for k in range(n_loops):
                    ly = y_start + (k + 0.5) * loop_d
                    if side > 0:
                        cv2.ellipse(img, (int(icx), int(ly)), (int(loop_d * 0.62), int(loop_d * 0.52)), 0, -90, 90, ink, sw)
                    else:
                        cv2.ellipse(img, (int(icx), int(ly)), (int(loop_d * 0.62), int(loop_d * 0.52)), 0, 90, 270, ink, sw)
                if rng.random() < 0.45:
                    cx_bar = int(icx - side * (loop_d * 0.35 + 4))
                    cv2.line(img, (cx_bar, int(y_start)), (cx_bar, int(y_start + span)), ink, max(2, sw))
                ix0, iy0 = icx - loop_d * 0.75, y_start - 6
                ix1, iy1 = icx + loop_d * 0.75, y_start + span + 6
                # Enforce canonical right-hand rule `b = (d_y, -d_x)`:
                #   side > 0 -> bulge RIGHT (+x) -> R0:   p0 top,    p1 bottom
                #   side < 0 -> bulge LEFT  (-x) -> R180: p0 bottom, p1 top
                if side > 0:
                    kpts_i = [(icx, y_start - 4, 2), (icx, y_start + span + 4, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
                else:
                    kpts_i = [(icx, y_start + span + 4, 2), (icx, y_start - 4, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
            else:
                x_start = icx - 0.5 * span
                cv2.line(img, (int(max(4, x_start - 28)), int(icy)), (int(x_start), int(icy)), ink, sw)
                cv2.line(img, (int(x_start + span), int(icy)), (int(min(w - 4, x_start + span + 28)), int(icy)), ink, sw)
                side = rng.choice([-1, 1])
                for k in range(n_loops):
                    lx = x_start + (k + 0.5) * loop_d
                    if side < 0:
                        cv2.ellipse(img, (int(lx), int(icy)), (int(loop_d * 0.52), int(loop_d * 0.62)), 0, 180, 360, ink, sw)
                    else:
                        cv2.ellipse(img, (int(lx), int(icy)), (int(loop_d * 0.52), int(loop_d * 0.62)), 0, 0, 180, ink, sw)
                if rng.random() < 0.45:
                    cy_bar = int(icy - side * (loop_d * 0.35 + 4))
                    cv2.line(img, (int(x_start), cy_bar), (int(x_start + span), cy_bar), ink, max(2, sw))
                ix0, iy0 = x_start - 6, icy - loop_d * 0.75
                ix1, iy1 = x_start + span + 6, icy + loop_d * 0.75
                # Enforce canonical right-hand rule `b = (d_y, -d_x)`:
                #   side < 0 -> bulge UP   (-y) -> R270: p0 left,  p1 right
                #   side > 0 -> bulge DOWN (+y) -> R90:  p0 right, p1 left
                if side < 0:
                    kpts_i = [(x_start - 4, icy, 2), (x_start + span + 4, icy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
                else:
                    kpts_i = [(x_start + span + 4, icy, 2), (x_start - 4, icy, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
            objs.append({"cid": CLASS_TO_ID["ind"], "xyxy": (ix0, iy0, ix1, iy1), "kpts": kpts_i})
            occupied.append((ix0 - 16, iy0 - 16, ix1 + 16, iy1 + 16))
            break


def _draw_specialist_circled_ic_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled 26-class vintage Toshiba/Pioneer/Yamaha scenes with:
      - 55% Pink-halftone OR gray-cleaned Rectangular DIP `ic`s (`Q103 HA11211`, `Q201 uPC1161`,
        `LA1201`, `TA7136`) with 10-18 circled-badge `ic_pin`s on 2-4 sides!
      - 45% Pink-halftone OR gray-cleaned Triangular `opamp`s (`RC4558P-L`, `STK-463`, `TH-9014P`)
        pointing Right/Left with 5-10 circled-badge `ic_pin`s on base + sloped diagonals + apex!
      - Exact circled-badge `ic_pin` geometry: `pin` at hollow circle center, `exit` at outer rim wire,
        `bbox` enclosing the full circular badge + exit wire (matches `ic_pin_extractor._detect_nn_pin_circular_badge`).
      - Red DC voltage callout boxes (`[1.9V]`, `[5.6V]`, `[12V]`) + arrows + surrounding labeled
        `ind` (RF/IF coils!), `cap`, `polcap`+`cap_plus`, `res`, `diode`, `gnd`, `junction`.
    """
    rng = random.Random(seed)
    w = rng.choice([1024, 1152, 1280])
    h = rng.choice([960, 1024, 1152])
    is_gray_view = rng.random() < 0.38
    paper = rng.randint(242, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 28)
    ink = (ink_v, ink_v, ink_v)
    red_col = (ink_v + 60, ink_v + 60, ink_v + 60) if is_gray_view else (45, 35, 215)
    sw = rng.choice([2, 3, 3, 4])

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    if rng.random() < 0.58:
        _draw_circled_rect_ic(img, w, h, paper, ink, red_col, sw, is_gray_view, objs, occupied, rng)
    else:
        _draw_circled_tri_opamp(img, w, h, paper, ink, red_col, sw, is_gray_view, objs, occupied, rng)

    _draw_circled_ic_margin_inductors(img, w, h, ink, sw, objs, occupied, rng)

    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.0), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


# ---------------------------------------------------------------------------
# Specialist 6: Long Multi-Tap Power & IF Transformer Coils
# ---------------------------------------------------------------------------

def _render_custom_long_winding(
    sd: Any,
    img: np.ndarray,
    W: int,
    H: int,
    cx: float,
    cy: float,
    rot_deg: int,
    L: float,
    n_loops: int,
    amp: float,
    n_taps: int,
    coil_style: str,
    lead_style: str,
    ink: Tuple[int, int, int],
    sw: int,
    is_thin_scan: bool,
    objs: List[Dict[str, Any]],
    rng: random.Random,
    *,
    end_clustered_4p: bool = False,
) -> Optional[Tuple[float, float, float, float]]:
    ld = sd.LocalDraw(img, cx, cy, rot_deg=rot_deg, ink=ink)
    if n_taps == 1:
        tsides = [-1.0 if rng.random() < 0.85 else 1.0]
    elif n_taps == 2:
        tsides = [-1.0, -1.0] if rng.random() < 0.90 else [-1.0, 1.0]
    else:
        tsides = []
    side_stub = rng.uniform(7.0, 13.0) if not is_thin_scan else rng.uniform(6.0, 10.0)

    # Support BOTH wide-spaced 4-pin taps AND end-clustered multi-voltage primary taps (e.g. t=0.62, 0.82)
    if n_taps == 2 and end_clustered_4p and n_loops >= 6:
        orig_choose = sd._choose_tap_cusps

        def _clustered_choose(nl: int, nt: int, r_: random.Random, *, prefer_center: bool = True):
            if nt == 2 and nl >= 6:
                if r_.random() < 0.5:
                    # Clustered toward p1 end (like 100V/110V/120V/220V primary taps)
                    k2 = r_.randint(max(3, int(round(0.74 * nl))), nl - 1)
                    k1 = max(2, k2 - r_.choice([1, 2]))
                else:
                    # Clustered toward p0 end
                    k1 = r_.randint(1, max(2, int(round(0.26 * nl))))
                    k2 = min(nl - 1, k1 + r_.choice([1, 2]))
                return [k1, k2] if k1 < k2 else [1, nl - 1]
            return orig_choose(nl, nt, r_, prefer_center=prefer_center)

        sd._choose_tap_cusps = _clustered_choose
        try:
            sym = sd._render_single_winding_on_ld(
                ld, x_spine=0.0, y_center=0.0, L=L, n_loops=n_loops, amp=amp,
                coil_style=coil_style, lead_style=lead_style, n_taps=n_taps,
                tap_sides=tsides, stroke=sw, rng=rng, stub=rng.uniform(5.0, 9.0), side_stub=side_stub,
            )
        finally:
            sd._choose_tap_cusps = orig_choose
    else:
        sym = sd._render_single_winding_on_ld(
            ld, x_spine=0.0, y_center=0.0, L=L, n_loops=n_loops, amp=amp,
            coil_style=coil_style, lead_style=lead_style, n_taps=n_taps,
            tap_sides=tsides, stroke=sw, rng=rng, stub=rng.uniform(5.0, 9.0), side_stub=side_stub,
        )

    # Extend clean external lead wires from every pin so taps look identical to real schematic connections!
    for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
        wlen = rng.uniform(50.0, 145.0)
        ex = max(8.0, min(float(W - 8), px + dx * wlen))
        ey = max(8.0, min(float(H - 8), py + dy * wlen))
        cv2.line(img, (int(round(px)), int(round(py))), (int(round(ex)), int(round(ey))), ink, sw, cv2.LINE_AA)
        if rng.random() < 0.45:
            lbl = rng.choice(["1", "2", "3", "4", "5", "6", "7", "8", "12V", "24V", "35V", "CT", "0V", "AC", "B+"])
            tx = int(max(8, min(W - 44, ex + (8 if dx >= 0 else -34))))
            ty = int(max(18, min(H - 8, ey + (14 if dy >= 0 else -6))))
            cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.45, 0.65), ink, max(1, sw - 1), cv2.LINE_AA)

    kpts: List[Tuple[float, float, int]] = []
    for k in range(NUM_KEYPOINTS):
        if k < len(sym.pins):
            kpts.append((float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE))
        else:
            kpts.append((0.0, 0.0, KPT_VIS_UNUSED))
    objs.append({"cid": CLASS_TO_ID["ind"], "xyxy": (sym.x1, sym.y1, sym.x2, sym.y2), "kpts": kpts})
    return (sym.x1, sym.y1, sym.x2, sym.y2)


def _place_long_transformer_assembly(
    sd: Any,
    img: np.ndarray,
    W: int,
    H: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_thin_scan: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Place one realistic multi-winding power/IF transformer assembly + core bars."""
    base_rot = rng.choice([0, 90, 180, 270])
    is_vert = base_rot in (0, 180)
    c_style = rng.choices(["semicircular", "cursive", "tight_scalloped", "elongated_if"], weights=[0.36, 0.28, 0.20, 0.16])[0]
    tight_3w_if = rng.random() < 0.45
    if tight_3w_if:
        amp = rng.uniform(10.5, 17.5)
        core_style = rng.choices(["ferrite_dashed", "tuning_slug", "iron_double", "air"], weights=[0.35, 0.25, 0.25, 0.15])[0]
        core_gap = rng.uniform(11.0, 22.0)
        L_pri = rng.uniform(115.0, 210.0)
        n_pri = max(5, min(11, int(round(L_pri / rng.uniform(15.0, 24.0)))))
        t_pri = rng.choices([0, 1, 2], weights=[0.20, 0.62, 0.18])[0]
        n_sec = 2
    else:
        amp = rng.uniform(15.0, 27.0) if not is_thin_scan else rng.uniform(12.0, 22.0)
        core_style = rng.choices(["iron_double", "ferrite_dashed", "tuning_slug", "air"], weights=[0.52, 0.22, 0.14, 0.12])[0]
        core_gap = rng.uniform(20.0, 36.0) if core_style != "air" else rng.uniform(14.0, 24.0)
        L_pri = rng.uniform(195.0, 440.0)
        n_pri = max(6, min(16, int(round(L_pri / rng.uniform(20.0, 32.0)))))
        t_pri = rng.choices([0, 1, 2], weights=[0.12, 0.40, 0.48])[0]
        n_sec = rng.choices([1, 2], weights=[0.55, 0.45])[0]
    half_gap = 0.5 * core_gap
    if n_pri < 4:
        t_pri = min(t_pri, 1)

    tx_cx = rng.uniform(0.32 * W, 0.68 * W) if is_vert else rng.uniform(0.46 * W, 0.54 * W)
    tx_cy = rng.uniform(0.46 * H, 0.54 * H) if is_vert else rng.uniform(0.32 * H, 0.68 * H)

    ld_asm = sd.LocalDraw(img, tx_cx, tx_cy, rot_deg=base_rot, ink=ink)
    px_l, py_l = ld_asm.pt(-(half_gap + amp), 0.0)
    b_pri = _render_custom_long_winding(
        sd, img, W, H, px_l, py_l, base_rot, L_pri, n_pri, amp, t_pri, c_style, "side_exit",
        ink, sw, is_thin_scan, objs, rng, end_clustered_4p=(rng.random() < 0.48),
    )
    asm_boxes = [b_pri] if b_pri else []

    sec_rot = (base_rot + 180) % 360
    if n_sec == 1:
        L_sec = L_pri * rng.uniform(0.68, 1.02)
        n_s = max(4, min(15, int(round(L_sec / rng.uniform(20.0, 32.0)))))
        t_sec = rng.choices([0, 1, 2], weights=[0.18, 0.46, 0.36])[0]
        if n_s < 4:
            t_sec = min(t_sec, 1)
        px_r, py_r = ld_asm.pt(+(half_gap + amp), rng.uniform(-0.12 * L_pri, 0.12 * L_pri))
        b_s = _render_custom_long_winding(
            sd, img, W, H, px_r, py_r, sec_rot, L_sec, n_s, amp, t_sec, c_style, "side_exit",
            ink, sw, is_thin_scan, objs, rng, end_clustered_4p=(rng.random() < 0.45),
        )
        if b_s:
            asm_boxes.append(b_s)
    else:
        gap_s = rng.uniform(16.0, 34.0) if tight_3w_if else rng.uniform(26.0, 44.0)
        if tight_3w_if and rng.random() < 0.65:
            L_s1 = max(90.0, L_pri * rng.uniform(0.60, 0.78))
            L_s2 = max(42.0, L_pri * rng.uniform(0.24, 0.38))
            n_s1 = max(4, min(9, int(round(L_s1 / rng.uniform(16.0, 24.0)))))
            n_s2 = max(3, min(5, int(round(L_s2 / rng.uniform(13.0, 18.0)))))
            t_s1 = rng.choices([0, 1], weights=[0.25, 0.75])[0]
            t_s2 = 0
        else:
            L_s1 = max(68.0, 0.5 * (L_pri - gap_s) * rng.uniform(0.82, 1.05))
            L_s2 = max(68.0, 0.5 * (L_pri - gap_s) * rng.uniform(0.82, 1.05))
            n_s1 = max(3, min(8, int(round(L_s1 / rng.uniform(18.0, 28.0)))))
            n_s2 = max(3, min(8, int(round(L_s2 / rng.uniform(18.0, 28.0)))))
            t_s1 = rng.choices([0, 1, 2], weights=[0.32, 0.54, 0.14])[0] if n_s1 >= 4 else rng.choices([0, 1], weights=[0.55, 0.45])[0]
            t_s2 = rng.choices([0, 1, 2], weights=[0.32, 0.54, 0.14])[0] if n_s2 >= 4 else rng.choices([0, 1], weights=[0.55, 0.45])[0]
        y_s1 = -0.5 * (L_s2 + gap_s)
        y_s2 = +0.5 * (L_s1 + gap_s)
        for ys, Ls, ns, ts in ((y_s1, L_s1, n_s1, t_s1), (y_s2, L_s2, n_s2, t_s2)):
            px_r, py_r = ld_asm.pt(+(half_gap + amp), ys)
            b_s = _render_custom_long_winding(
                sd, img, W, H, px_r, py_r, sec_rot, Ls, ns, amp, ts, c_style, "side_exit",
                ink, sw, is_thin_scan, objs, rng, end_clustered_4p=(rng.random() < 0.40),
            )
            if b_s:
                asm_boxes.append(b_s)

    core_lo, core_hi = -0.5 * L_pri - 4.0, +0.5 * L_pri + 4.0
    if core_style == "iron_double":
        sep = max(3.5, min(7.0, 0.22 * core_gap))
        ld_asm.line(-sep, core_lo, -sep, core_hi, thickness=max(2, sw))
        ld_asm.line(+sep, core_lo, +sep, core_hi, thickness=max(2, sw))
    elif core_style == "ferrite_dashed":
        pos = core_lo
        while pos < core_hi:
            e = min(core_hi, pos + 14.0)
            ld_asm.line(0.0, pos, 0.0, e, thickness=max(2, sw))
            pos = e + 9.0
    elif core_style == "tuning_slug":
        ld_asm.line(0.0, core_lo, 0.0, core_hi, thickness=max(2, sw))
        ld_asm.line(-6.0, core_lo + 14.0, +6.0, core_lo + 2.0, thickness=max(1, sw))

    if asm_boxes:
        ax0 = min(b[0] for b in asm_boxes) - 85.0
        ay0 = min(b[1] for b in asm_boxes) - 85.0
        ax1 = max(b[2] for b in asm_boxes) + 85.0
        ay1 = max(b[3] for b in asm_boxes) + 85.0
        occupied.append((ax0, ay0, ax1, ay1))


def _place_standalone_long_coils(
    sd: Any,
    img: np.ndarray,
    W: int,
    H: int,
    ink: Tuple[int, int, int],
    sw: int,
    is_thin_scan: bool,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Add 2-3 medium/long standalone coils (95-240px, emphasizing 3-pin with tap2=0 + 2-pin)."""
    rots_standalone = [0, 90, 180, 270]
    rng.shuffle(rots_standalone)
    placed_s = 0
    for rot_s in rots_standalone:
        if placed_s >= 3:
            break
        L_s = rng.uniform(95.0, 230.0)
        amp_s = rng.uniform(14.0, 23.0)
        n_ls = max(4, min(10, int(round(L_s / rng.uniform(20.0, 28.0)))))
        t_s = rng.choices([0, 1, 2], weights=[0.30, 0.56, 0.14])[0]
        is_vs = rot_s in (0, 180)
        fw = (amp_s + 26.0) if is_vs else (0.5 * L_s + 24.0)
        fh = (0.5 * L_s + 24.0) if is_vs else (amp_s + 26.0)
        for _ in range(18):
            scx = rng.uniform(fw + 50, W - fw - 50)
            scy = rng.uniform(fh + 50, H - fh - 50)
            if _rects_overlap(occupied, scx - fw, scy - fh, scx + fw, scy + fh, pad=36.0):
                continue
            b_st = _render_custom_long_winding(
                sd, img, W, H, scx, scy, rot_s, L_s, n_ls, amp_s, t_s,
                rng.choice(["semicircular", "cursive", "tight_scalloped", "elongated_if"]),
                rng.choice(["axial", "side_exit"]),
                ink, sw, is_thin_scan, objs, rng,
            )
            if b_st:
                occupied.append((b_st[0] - 42, b_st[1] - 42, b_st[2] + 42, b_st[3] + 42))
                placed_s += 1
            break


def _place_long_coil_contrast_passives(
    sd: Any,
    img: np.ndarray,
    W: int,
    H: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Add 2-4 contrast passives (res/cap/diode) in remaining empty space."""
    for _ in range(rng.randint(2, 4)):
        for _ in range(10):
            pcx, pcy = rng.uniform(90, W - 90), rng.uniform(90, H - 90)
            if _rects_overlap(occupied, pcx - 44, pcy - 44, pcx + 44, pcy + 44, pad=18.0):
                continue
            kind = rng.choice(["res", "cap", "diode"])
            ori = rng.choice(["H", "V"])
            if kind == "res":
                sym = sd.render_res(img, pcx, pcy, ori, "pioneer", sw, ink, rng)
            elif kind == "cap":
                sym = sd.render_cap(img, pcx, pcy, ori, "pioneer", sw, ink, rng)
            else:
                sym = sd.render_diode_or_zener(img, pcx, pcy, ori, False, "pioneer", sw, ink, rng)
            kpts_c = [
                (float(sym.pins[k][0]), float(sym.pins[k][1]), 2) if k < len(sym.pins) else (0.0, 0.0, 0)
                for k in range(NUM_KEYPOINTS)
            ]
            objs.append({"cid": CLASS_TO_ID[sym.comp_type], "xyxy": (sym.x1, sym.y1, sym.x2, sym.y2), "kpts": kpts_c})
            occupied.append((sym.x1 - 18, sym.y1 - 18, sym.x2 + 18, sym.y2 + 18))
            break


def _draw_specialist_long_tapped_coil_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic 1024x1024 vintage Pioneer/Yamaha/Toshiba long multi-tap power & IF
    transformer scenes matching real 140-440px winding lengths (`26-48px` width, 6-14 loops,
    all 4 canonical right-hand-rule rotations R0/R90/R180/R270):
      - Teaches crisp `tap1`/`tap2` visibility separation on tall/wide 3-pin (1 tap, tap2=0)
        and 4-pin (2 well-separated taps) power/IF transformer windings.
      - Includes realistic iron double-bar, ferrite dashed, and air cores, perpendicular
        spine-exit tap wires, nearby text/wire distractors, and labeled contrast passives.
      - Strictly ZERO class 4 (`transformer`) boxes and ZERO unlabeled `cap_plus` marks.
    """
    import training.datagen.synth.synth_circuits as sd

    rng = random.Random(seed)
    W = rng.choice([960, 1024, 1120])
    H = rng.choice([960, 1024, 1120])
    is_gray = rng.random() < 0.45
    paper = rng.randint(243, 255)
    if (not is_gray) and rng.random() < 0.35:
        img = np.full((H, W, 3), (paper - rng.randint(4, 10), paper - rng.randint(1, 4), paper), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 28)
    ink = (ink_v, ink_v, ink_v)
    # 45% crisp thin-stroke 1px manuals (matching Yamaha CR-600 / fine vintage prints), 35% 2px, 20% 3px
    sw = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20])[0]
    is_thin_scan = sw == 1

    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    _place_long_transformer_assembly(sd, img, W, H, ink, sw, is_thin_scan, objs, occupied, rng)
    _place_standalone_long_coils(sd, img, W, H, ink, sw, is_thin_scan, objs, occupied, rng)
    _place_long_coil_contrast_passives(sd, img, W, H, ink, sw, objs, occupied, rng)

    if (not is_thin_scan) and rng.random() < 0.40:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(
        0,
        rng.uniform(1.5, 4.5) if not is_thin_scan else rng.uniform(0.8, 2.5),
        img.shape,
    )
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if is_gray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img, _objs_to_yolo_lines(objs, W, H), [o["cid"] for o in objs]
