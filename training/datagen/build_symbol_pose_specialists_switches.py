#!/usr/bin/env python3
"""
Specialist 100%-labeled 27-class synthetic scene generator for switch and socket
terminal pins (`26: switch_pin` with `("pin", "exit")` keypoints).

Covers all major vintage receiver switch/socket formats across Pioneer, Toshiba, and Yamaha:
  1. Slide switches (1x3 SPDT, 2x3 DPDT, horizontal & vertical, thick shorting bar + unwired lugs)
  2. Toggle switches (SPST & DPDT, open & closed diagonal blade levers)
  3. Round rotary wafer switches (8/10/12 circled numbers, 2-5 wired lugs, 5-10 unwired spare lugs)
  4. DIN sockets (Pioneer compact 5-pin & Toshiba large 5-pin) and Yamaha headphone jacks (JK701/702)
  5. Rectangular voltage-selector / AC-outlet connector blocks (J901/J902)

Every drawn wire junction, crossing, and contextual passive/ground component is 100%
labeled so there is ZERO unlabeled-class poisoning, while unwired spare switch lugs are
explicitly left unlabeled (teaching strict wired-only `switch_pin` precision).
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
    SWITCH_PIN_CLASS_ID,
)
from training.datagen.build_symbol_pose_labels import _objs_to_yolo_lines
from training.datagen.build_symbol_pose_specialists import (
    _draw_dashed_rect,
    _draw_halftone_strip,
)


def _box_overlaps_any(
    box: Tuple[float, float, float, float],
    occupied: List[Tuple[float, float, float, float]],
    pad: float = 12.0,
) -> bool:
    x0, y0, x1, y1 = box
    for ox0, oy0, ox1, oy1 in occupied:
        if x0 < ox1 + pad and x1 > ox0 - pad and y0 < oy1 + pad and y1 > oy0 - pad:
            return True
    return False


def _add_switch_pin(
    objs: List[Dict[str, Any]],
    px: float,
    py: float,
    r: float,
    dx: float,
    dy: float,
    w: int,
    h: int,
) -> None:
    half = max(13.0, min(52.0, r + 5.0))
    exit_d = max(12.0, min(32.0, r + 10.0))
    ex = max(2.0, min(w - 2.0, px + dx * exit_d))
    ey = max(2.0, min(h - 2.0, py + dy * exit_d))
    objs.append({
        "cid": SWITCH_PIN_CLASS_ID,
        "xyxy": (
            max(0.0, px - half),
            max(0.0, py - half),
            min(float(w), px + half),
            min(float(h), py + half),
        ),
        "kpts": [
            (float(px), float(py), 2),
            (float(ex), float(ey), 2),
            (0.0, 0.0, 0),
            (0.0, 0.0, 0),
        ],
    })


def _draw_context_resistor(
    img: np.ndarray,
    cx: int,
    cy: int,
    horiz: bool,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    rng: random.Random,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Draw a clean 100%-labeled vintage zigzag resistor and return `(p0, p1)` endpoints."""
    half_len = rng.randint(24, 34)
    amp = rng.randint(7, 11)
    n_peaks = rng.choice([5, 6])
    pts: List[Tuple[int, int]] = []
    if horiz:
        x0, x1 = cx - half_len, cx + half_len
        pts.append((x0, cy))
        step = (x1 - x0) / float(n_peaks + 1)
        for i in range(n_peaks):
            px = int(round(x0 + (i + 1) * step))
            py = cy + (amp if i % 2 == 0 else -amp)
            pts.append((px, py))
        pts.append((x1, cy))
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, b, ink, sw)
        objs.append({
            "cid": CLASS_TO_ID["res"],
            "xyxy": (float(x0 - 3), float(cy - amp - 4), float(x1 + 3), float(cy + amp + 4)),
            "kpts": [(float(x0), float(cy), 2), (float(x1), float(cy), 2), (0, 0, 0), (0, 0, 0)],
        })
        return (x0, cy), (x1, cy)
    y0, y1 = cy - half_len, cy + half_len
    pts.append((cx, y0))
    step = (y1 - y0) / float(n_peaks + 1)
    for i in range(n_peaks):
        py = int(round(y0 + (i + 1) * step))
        px = cx + (amp if i % 2 == 0 else -amp)
        pts.append((px, py))
    pts.append((cx, y1))
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, ink, sw)
    objs.append({
        "cid": CLASS_TO_ID["res"],
        "xyxy": (float(cx - amp - 4), float(y0 - 3), float(cx + amp + 4), float(y1 + 3)),
        "kpts": [(float(cx), float(y0), 2), (float(cx), float(y1), 2), (0, 0, 0), (0, 0, 0)],
    })
    return (cx, y0), (cx, y1)


def _draw_context_gnd(
    img: np.ndarray,
    gx: int,
    gy: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
) -> None:
    stem = 18
    bar_w = 14
    cv2.line(img, (gx, gy), (gx, gy + stem), ink, sw)
    cv2.line(img, (gx - bar_w, gy + stem), (gx + bar_w, gy + stem), ink, sw)
    for k in range(-2, 3):
        tx = gx + k * 6
        cv2.line(img, (tx, gy + stem), (tx - 5, gy + stem + 10), ink, max(1, sw - 1))
    objs.append({
        "cid": CLASS_TO_ID["gnd"],
        "xyxy": (float(gx - bar_w - 3), float(gy - 2), float(gx + bar_w + 3), float(gy + stem + 12)),
        "kpts": [(float(gx), float(gy), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
    })


def _draw_slide_switches(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Draw Pioneer/Yamaha-style horizontal or vertical 1x3 / 2x3 slide switches with thick shorting bars."""
    n_sw = rng.randint(1, 2)
    for idx in range(n_sw):
        horiz = rng.random() < 0.55
        n_rows = rng.choice([1, 2])
        n_cols = rng.choice([3, 4])
        r = rng.randint(8, 14)
        pitch = rng.randint(int(r * 3.0), int(r * 4.8))
        row_gap = rng.randint(int(r * 5.0), int(r * 8.5))
        bar_thick = rng.randint(max(5, sw + 3), max(8, r))

        cx = rng.randint(190, w - 190) if n_sw == 1 else (230 + idx * 310 + rng.randint(-25, 25))
        cy = rng.randint(210, h - 210)
        span_a = (n_cols - 1) * pitch
        span_b = (n_rows - 1) * row_gap
        bw = (span_a + 140) if horiz else (span_b + 140)
        bh = (span_b + 140) if horiz else (span_a + 140)
        rect = (cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5)
        if _box_overlaps_any(rect, occupied, pad=12):
            continue
        occupied.append(rect)

        if rng.random() < 0.35:
            _draw_halftone_strip(img, 0, max(0, cy - 35), w, min(h, cy + 35), rng)

        bar_pos = rng.randint(0, n_cols - 2)
        for rg in range(n_rows):
            bar_side = 1 if (n_rows == 1 or rg == 0) else -1
            pts_row: List[Tuple[int, int]] = []
            for cg in range(n_cols):
                if horiz:
                    px = int(round(cx - 0.5 * span_a + cg * pitch))
                    py = int(round(cy - 0.5 * span_b + rg * row_gap))
                else:
                    px = int(round(cx - 0.5 * span_b + rg * row_gap))
                    py = int(round(cy - 0.5 * span_a + cg * pitch))
                pts_row.append((px, py))

            # Draw thick solid black shorting bar touching contacts [bar_pos, bar_pos+1]
            p_a, p_b = pts_row[bar_pos], pts_row[bar_pos + 1]
            if horiz:
                by = p_a[1] + bar_side * (r + bar_thick // 2)
                cv2.rectangle(img, (p_a[0] - r // 2, by - bar_thick // 2), (p_b[0] + r // 2, by + bar_thick // 2), ink, -1)
            else:
                bx = p_a[0] + bar_side * (r + bar_thick // 2)
                cv2.rectangle(img, (bx - bar_thick // 2, p_a[1] - r // 2), (bx + bar_thick // 2, p_b[1] + r // 2), ink, -1)

            # Decide which contacts are wired (leave 0..1 unwired per row so unwired suppression is trained!)
            unwired_idx = rng.randint(0, n_cols - 1) if rng.random() < 0.65 else -1
            for cg, (px, py) in enumerate(pts_row):
                if cg != unwired_idx:
                    # Pick exit direction STRICTLY away from the shorting bar!
                    if horiz:
                        if cg == 0 and rng.random() < 0.35:
                            dx, dy = -1, 0
                        elif cg == n_cols - 1 and rng.random() < 0.35:
                            dx, dy = 1, 0
                        else:
                            dx, dy = 0, -bar_side
                    else:
                        if cg == 0 and rng.random() < 0.35:
                            dx, dy = 0, -1
                        elif cg == n_cols - 1 and rng.random() < 0.35:
                            dx, dy = 0, 1
                        else:
                            dx, dy = -bar_side, 0

                    wlen = rng.randint(48, 125)
                    ex = max(18, min(w - 18, px + dx * wlen))
                    ey = max(18, min(h - 18, py + dy * wlen))
                    cv2.line(img, (px, py), (ex, ey), ink, sw)
                    # Optional L-bend continuing away from switch
                    if rng.random() < 0.50:
                        if dx != 0:
                            ey2 = max(18, min(h - 18, ey + rng.choice([-1, 1]) * rng.randint(35, 95)))
                            cv2.line(img, (ex, ey), (ex, ey2), ink, sw)
                        else:
                            ex2 = max(18, min(w - 18, ex + rng.choice([-1, 1]) * rng.randint(35, 95)))
                            cv2.line(img, (ex, ey), (ex2, ey), ink, sw)
                    _add_switch_pin(objs, float(px), float(py), float(r), float(dx), float(dy), w, h)

                # Draw crisp hollow contact circle over wire end
                cv2.circle(img, (px, py), r, (paper, paper, paper), -1, cv2.LINE_AA)
                cv2.circle(img, (px, py), r, ink, max(2, sw), cv2.LINE_AA)

        lbl = rng.choice(["S3", "S4a,b", "S5a,b", "S6b", "S402", "SW101-2", "SW101-3", "S2a"])
        lbl_y = (cy + r + bar_thick + 28) if (horiz and n_rows == 1) else (cy + 8)
        cv2.putText(img, lbl, (cx - 32, min(h - 16, lbl_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(1, sw), cv2.LINE_AA)


def _draw_toggle_switches(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Draw SPST / DPDT toggle switches (S1-b, S901, S902) with open or closed diagonal lever blades."""
    n_sw = rng.randint(2, 3)
    for idx in range(n_sw):
        horiz = rng.random() < 0.75
        dpdt = rng.random() < 0.40
        r = rng.randint(7, 13)
        span = rng.randint(46, 82)
        gang_gap = rng.randint(52, 78)
        cx = rng.randint(180, w - 180)
        cy = 160 + idx * 210 + rng.randint(-25, 25)
        if cy > h - 140:
            continue
        rect = (cx - 120, cy - 85, cx + 120, cy + (gang_gap + 65 if dpdt else 85))
        if _box_overlaps_any(rect, occupied, pad=10):
            continue
        occupied.append(rect)

        n_poles = 2 if dpdt else 1
        for p_i in range(n_poles):
            off = p_i * gang_gap
            if horiz:
                p1 = (cx - span // 2, cy + off)
                p2 = (cx + span // 2, cy + off)
                d1, d2 = (-1, 0), (1, 0)
            else:
                p1 = (cx + off, cy - span // 2)
                p2 = (cx + off, cy + span // 2)
                d1, d2 = (0, -1), (0, 1)

            wlen1, wlen2 = rng.randint(65, 145), rng.randint(65, 145)
            cv2.line(img, p1, (max(16, min(w - 16, p1[0] + d1[0] * wlen1)), max(16, min(h - 16, p1[1] + d1[1] * wlen1))), ink, sw)
            cv2.line(img, p2, (max(16, min(w - 16, p2[0] + d2[0] * wlen2)), max(16, min(h - 16, p2[1] + d2[1] * wlen2))), ink, sw)

            # Diagonal lever arm (open or closed)
            lift = rng.randint(12, 26)
            if horiz:
                tip = (p2[0] - rng.randint(0, 6), p2[1] - lift)
            else:
                tip = (p2[0] + lift, p2[1] - rng.randint(0, 6))
            cv2.line(img, p1, tip, ink, max(2, sw))

            for pt, dvec in ((p1, d1), (p2, d2)):
                cv2.circle(img, pt, r, (paper, paper, paper), -1, cv2.LINE_AA)
                cv2.circle(img, pt, r, ink, max(2, sw), cv2.LINE_AA)
                _add_switch_pin(objs, float(pt[0]), float(pt[1]), float(r), float(dvec[0]), float(dvec[1]), w, h)

        if dpdt:
            # Dashed mechanical ganging line across both toggle blades
            if horiz:
                for yy in range(cy - 18, cy + gang_gap + 10, 14):
                    cv2.line(img, (cx, yy), (cx, min(cy + gang_gap + 10, yy + 7)), ink, max(1, sw - 1))
            else:
                for xx in range(cx - 10, cx + gang_gap + 10, 14):
                    cv2.line(img, (xx, cy), (min(cx + gang_gap + 10, xx + 7), cy), ink, max(1, sw - 1))

        lbl = rng.choice(["S901", "S902", "S1-b", "POWER SW", "C.B.", "S701"])
        cv2.putText(img, lbl, (cx - 32, cy + (gang_gap + 42 if dpdt else 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.68, ink, max(1, sw), cv2.LINE_AA)


def _draw_rotary_wafer_switch(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Draw Pioneer-style 8/10/12-lug round rotary wafer switch: ONLY 2-5 wired lugs labeled `switch_pin`!"""
    cx = rng.randint(250, w - 250)
    cy = rng.randint(250, h - 250)
    R = rng.randint(115, 165)
    n_pos = rng.choice([8, 10, 12])
    br = rng.randint(14, 21)
    occupied.append((cx - R - 50, cy - R - 50, cx + R + 50, cy + R + 50))

    # Inner rotor ring + optional double ring / notch
    r_inner = int(R * rng.uniform(0.32, 0.45))
    cv2.circle(img, (cx, cy), r_inner, ink, max(2, sw + 1), cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(8, r_inner - rng.randint(8, 13)), ink, max(1, sw), cv2.LINE_AA)

    wired_indices = set(rng.sample(range(n_pos), k=rng.randint(2, min(5, n_pos - 3))))
    double_idx = rng.choice(list(wired_indices)) if rng.random() < 0.60 else -1
    erase_digits = rng.random() < 0.30  # simulates View B OCR digit erasure inside circles!

    for k in range(n_pos):
        ang = 2.0 * math.pi * k / float(n_pos)
        px = int(round(cx + R * math.cos(ang)))
        py = int(round(cy + R * math.sin(ang)))

        if k in wired_indices:
            # Cardinal outward exit matching real Pioneer rotary wiring
            if abs(math.cos(ang)) >= abs(math.sin(ang)):
                dx, dy = (1, 0) if math.cos(ang) >= 0 else (-1, 0)
            else:
                dx, dy = (0, 1) if math.sin(ang) >= 0 else (0, -1)
            wlen = rng.randint(65, 155)
            ex = max(14, min(w - 14, px + dx * wlen))
            ey = max(14, min(h - 14, py + dy * wlen))
            cv2.line(img, (px, py), (ex, ey), ink, sw)
            if rng.random() < 0.55:
                if dx != 0:
                    ey2 = max(14, min(h - 14, ey + rng.choice([-1, 1]) * rng.randint(40, 110)))
                    cv2.line(img, (ex, ey), (ex, ey2), ink, sw)
                else:
                    ex2 = max(14, min(w - 14, ex + rng.choice([-1, 1]) * rng.randint(40, 110)))
                    cv2.line(img, (ex, ey), (ex2, ey), ink, sw)
            _add_switch_pin(objs, float(px), float(py), float(br), float(dx), float(dy), w, h)

        # Draw contact circle (and optional double ring for common/wiper contact)
        cv2.circle(img, (px, py), br, (paper, paper, paper), -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), br, ink, max(2, sw), cv2.LINE_AA)
        if k == double_idx:
            cv2.circle(img, (px, py), br + 4, ink, max(1, sw), cv2.LINE_AA)
        if not erase_digits:
            txt = str(k + 1)
            tx = px - (9 if len(txt) > 1 else 5)
            cv2.putText(img, txt, (tx, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, max(1, sw - 1), cv2.LINE_AA)

        # Tiny radial tick/arrow toward inner rotor (authentic Pioneer wafer look!)
        if rng.random() < 0.45:
            ax1 = int(round(cx + (R - br - 3) * math.cos(ang)))
            ay1 = int(round(cy + (R - br - 3) * math.sin(ang)))
            ax2 = int(round(cx + (r_inner + 6) * math.cos(ang)))
            ay2 = int(round(cy + (r_inner + 6) * math.sin(ang)))
            cv2.line(img, (ax1, ay1), (ax2, ay2), ink, max(1, sw - 1))

    lbl = rng.choice(["S1 3/6-R", "S1-1/5R", "S1-4/5F", "S1-5/5R", "S8 1/2 R"])
    cv2.putText(img, lbl, (cx - 58, max(35, cy - R - 32)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, max(1, sw), cv2.LINE_AA)


def _draw_din_or_phone_jack(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Draw 5-pin DIN sockets (Pioneer compact or Toshiba large) and Yamaha 3-pin headphone jacks."""
    if rng.random() < 0.55:
        # 5-pin DIN socket
        cx = rng.randint(250, w - 250)
        cy = rng.randint(240, h - 240)
        large_style = rng.random() < 0.40
        R = rng.randint(105, 150) if large_style else rng.randint(48, 72)
        pr = rng.randint(20, 32) if large_style else rng.randint(9, 14)
        occupied.append((cx - R - 50, cy - R - 50, cx + R + 50, cy + R + 50))

        # Outer DIN shell circle
        cv2.circle(img, (cx, cy), R, (paper, paper, paper), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), R, ink, max(2, sw), cv2.LINE_AA)

        # 5 pin positions around arc
        pin_specs = [
            (0.92, -0.35, 1, 0, "1"),
            (0.92, 0.35, 1, 0, "4"),
            (0.0, 0.98, 0, 1, "2"),
            (-0.92, -0.35, -1, 0, "3"),
            (-0.92, 0.35, -1, 0, "5"),
        ]
        unwired_i = rng.randint(0, 4) if rng.random() < 0.35 else -1
        for idx, (ux, uy, dx, dy, num) in enumerate(pin_specs):
            rad_place = (R - pr - 4) if large_style else R
            px = int(round(cx + rad_place * ux))
            py = int(round(cy + rad_place * uy))
            if idx != unwired_i:
                wlen = rng.randint(65, 145)
                ex = max(16, min(w - 16, px + dx * wlen))
                ey = max(16, min(h - 16, py + dy * wlen))
                cv2.line(img, (px, py), (ex, ey), ink, sw)
                _add_switch_pin(objs, float(px), float(py), float(pr), float(dx), float(dy), w, h)
            cv2.circle(img, (px, py), pr, (paper, paper, paper), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), pr, ink, max(2, sw), cv2.LINE_AA)
            if not large_style and rng.random() < 0.70:
                tx = int(round(cx + (R - pr - 16) * ux)) - 5
                ty = int(round(cy + (R - pr - 16) * uy)) + 5
                cv2.putText(img, num, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
        cv2.putText(img, "DIN", (cx + R + 16, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, max(1, sw), cv2.LINE_AA)
    else:
        # Yamaha-style 3-pin headphone / phone jacks (JK701, JK702)
        n_jacks = rng.randint(1, 2)
        for ji in range(n_jacks):
            jx = rng.randint(390, w - 180)
            jy = 210 + ji * 240 + rng.randint(-20, 20)
            pitch = rng.randint(46, 62)
            r = rng.randint(9, 13)
            occupied.append((jx - 130, jy - 35, jx + 130, jy + 2 * pitch + 35))
            # Sleeve rectangle body on the right
            cv2.rectangle(img, (jx + 75, jy - 8), (jx + 106, jy + 2 * pitch + 8), ink, max(2, sw))
            for k, tag in enumerate(("L", "R", "")):
                py = jy + k * pitch
                # External wire coming from the LEFT
                wlen = rng.randint(85, 185)
                cv2.line(img, (max(16, jx - wlen), py), (jx, py), ink, sw)
                # Internal spring / sleeve lead going RIGHT
                if k < 2:
                    cv2.line(img, (jx, py), (jx + 44, py), ink, sw)
                    cv2.line(img, (jx + 44, py), (jx + 52, py + (12 if k == 0 else -12)), ink, sw)
                    cv2.line(img, (jx + 52, py + (12 if k == 0 else -12)), (jx + 60, py), ink, sw)
                else:
                    cv2.line(img, (jx, py), (jx + 75, py), ink, sw)
                cv2.circle(img, (jx, py), r, (paper, paper, paper), -1, cv2.LINE_AA)
                cv2.circle(img, (jx, py), r, ink, max(2, sw), cv2.LINE_AA)
                if tag:
                    cv2.putText(img, tag, (jx + 16, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
                _add_switch_pin(objs, float(jx), float(py), float(r), -1.0, 0.0, w, h)
            cv2.putText(img, f"JK70{ji + 1}", (jx + 55, jy - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.68, ink, max(1, sw), cv2.LINE_AA)


def _draw_rect_connector_block(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Draw rectangular voltage-selector / AC-outlet connector blocks (J901, J902) with labeled wire-entry pins."""
    cx = rng.randint(230, w - 230)
    cy = rng.randint(240, h - 240)
    bw = rng.randint(52, 78)
    bh = rng.randint(220, 340)
    x0, y0, x1, y1 = cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2
    occupied.append((x0 - 110, y0 - 40, x1 + 110, y1 + 40))

    cv2.rectangle(img, (x0, y0), (x1, y1), (paper, paper, paper), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), ink, max(2, sw + 1))

    n_left = rng.randint(4, 6)
    n_right = rng.randint(2, 3)
    for k in range(n_left):
        py = int(round(y0 + 28 + k * (bh - 56) / float(max(1, n_left - 1))))
        wlen = rng.randint(95, 165)
        cv2.line(img, (max(14, x0 - wlen), py), (x0, py), ink, sw)
        cv2.putText(img, str(k + 1), (x0 - 24, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
        _add_switch_pin(objs, float(x0), float(py), 10.0, -1.0, 0.0, w, h)

    for k in range(n_right):
        py = int(round(y0 + 38 + k * (bh - 76) / float(max(1, n_right - 1))))
        wlen = rng.randint(85, 155)
        cv2.line(img, (x1, py), (min(w - 14, x1 + wlen), py), ink, sw)
        cv2.putText(img, chr(ord("a") + k), (x1 + 10, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
        _add_switch_pin(objs, float(x1), float(py), 10.0, 1.0, 0.0, w, h)

    cv2.putText(img, rng.choice(["J901", "J001", "CN1", "SELECTOR"]), (x0 - 8, max(30, y0 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(1, sw), cv2.LINE_AA)


def _draw_specialist_switch_socket_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """Generate one 100%-labeled 27-class synthetic switch/socket specialist scene."""
    rng = random.Random(seed)
    w, h = 768, 768
    paper = rng.randint(242, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 32),) * 3
    sw = rng.choice([2, 3])
    objs: List[Dict[str, Any]] = []
    occupied: List[Tuple[float, float, float, float]] = []

    family = rng.choices(
        ["slide", "toggle", "rotary", "din_jack", "rect_conn"],
        weights=[0.28, 0.20, 0.22, 0.18, 0.12],
    )[0]

    if family == "slide":
        _draw_slide_switches(img, w, h, paper, ink, sw, objs, occupied, rng)
    elif family == "toggle":
        _draw_toggle_switches(img, w, h, paper, ink, sw, objs, occupied, rng)
    elif family == "rotary":
        _draw_rotary_wafer_switch(img, w, h, paper, ink, sw, objs, occupied, rng)
    elif family == "din_jack":
        _draw_din_or_phone_jack(img, w, h, paper, ink, sw, objs, occupied, rng)
    else:
        _draw_rect_connector_block(img, w, h, paper, ink, sw, objs, occupied, rng)

    # Add 1-2 clean 100%-labeled context resistors/grounds in free corners (realistic circuit density)
    for _ in range(rng.randint(1, 2)):
        rx = rng.randint(85, w - 85)
        ry = rng.randint(85, h - 105)
        box = (rx - 55, ry - 45, rx + 55, ry + 65)
        if _box_overlaps_any(box, occupied, pad=18):
            continue
        occupied.append(box)
        horiz = rng.random() < 0.5
        p0, p1 = _draw_context_resistor(img, rx, ry, horiz, ink, sw, objs, rng)
        if not horiz and p1[1] + 45 < h:
            _draw_context_gnd(img, p1[0], p1[1], ink, sw, objs)
            cv2.line(img, p0, (p0[0], max(12, p0[1] - 35)), ink, sw)
        else:
            cv2.line(img, p0, (max(12, p0[0] - 35), p0[1]), ink, sw)
            cv2.line(img, p1, (min(w - 12, p1[0] + 35), p1[1]), ink, sw)

    # Optional subtle dashed frame around part of the scene
    if rng.random() < 0.25:
        _draw_dashed_rect(img, 24, 24, w - 24, h - 24, ink, max(1, sw - 1))

    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]
