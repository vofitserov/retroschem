#!/usr/bin/env python3
"""
Specialist 100%-labeled 26-class synthetic scene generators for multi-brand external ports /
variable passives (`ext_port`, `varres`, `varcap`) and erased-badge / mechanical hard negatives.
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
    EXT_PORT_CLASS_ID,
    JUNCTION_CLASS_ID,
    SWITCH_PIN_CLASS_ID,
)
from training.datagen.build_symbol_pose_labels import _objs_to_yolo_lines
from training.datagen.build_symbol_pose_specialists import (
    _draw_dashed_rect,
    _rects_overlap,
    _rot_pt,
)


# ---------------------------------------------------------------------------
# Specialist 3: Multi-Brand External Ports + Varres / Varcap
# ---------------------------------------------------------------------------

def _draw_extport_edge_strip(
    img: np.ndarray,
    w: int,
    h: int,
    seed: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    # 65% border-free (matching Layer 1 `symbol_clean_gray` after dash-dot border erasure!) + 35% with border!
    edge_side = rng.choice(["L", "R", "T", "B"])
    style = rng.choices(["pioneer_strip", "toshiba_lug", "yamaha_edge", "square_pad"], weights=[0.35, 0.30, 0.22, 0.13])[0]
    draw_border = rng.random() < 0.35
    n_ports = rng.randint(4, 7)
    labels_pool = ["1", "2", "3", "4", "8", "14", "15", "19", "20", "25", "26", "35", "38", "300", "75", "G", "AL", "AR", "+B", "IN", "OUT"]

    if edge_side in ("L", "R"):
        bx = rng.randint(70, 220) if edge_side == "L" else w - rng.randint(70, 220)
        dir_in = 1 if edge_side == "L" else -1
        if draw_border:
            for yy in range(30, h - 30, 24):
                cv2.line(img, (bx, yy), (bx, min(h - 30, yy + 14)), ink, max(2, sw))
        ys = np.linspace(110, h - 110, n_ports)
        for idx, py in enumerate(ys):
            r = rng.randint(14, 26) if style == "toshiba_lug" else rng.randint(8, 15)
            wire_len = rng.randint(85, 190)
            wx1 = max(12, min(w - 12, int(bx + dir_in * wire_len)))
            cv2.line(img, (bx, int(py)), (wx1, int(py)), ink, sw)
            if style == "square_pad":
                cv2.rectangle(img, (bx - r, int(py) - r), (bx + r, int(py) + r), (paper, paper, paper), -1)
                cv2.rectangle(img, (bx - r, int(py) - r), (bx + r, int(py) + r), ink, max(2, sw))
            else:
                cv2.circle(img, (bx, int(py)), r, (paper, paper, paper), -1, cv2.LINE_AA)
                cv2.circle(img, (bx, int(py)), r, ink, max(2, sw), cv2.LINE_AA)
                if style == "toshiba_lug" and rng.random() < 0.65:
                    cv2.circle(img, (bx, int(py)), max(4, r // 2), ink, max(1, sw - 1), cv2.LINE_AA)
            if rng.random() < 0.65:
                lbl = labels_pool[(seed + idx) % len(labels_pool)]
                tx = bx - dir_in * (r + 34) if dir_in > 0 else bx + r + 10
                cv2.putText(img, lbl, (max(6, min(w - 50, int(tx))), int(py + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
            # Pin keypoint at hollow center `(bx, py)` matching `external_ports.py`!
            objs.append({
                "cid": EXT_PORT_CLASS_ID,
                "xyxy": (bx - r - 3, py - r - 3, bx + r + 3, py + r + 3),
                "kpts": [(float(bx), float(py), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((min(bx, wx1) - r - 10, py - r - 10, max(bx, wx1) + r + 10, py + r + 10))
    else:
        by = rng.randint(70, 200) if edge_side == "T" else h - rng.randint(70, 200)
        dir_in = 1 if edge_side == "T" else -1
        if draw_border:
            for xx in range(30, w - 30, 24):
                cv2.line(img, (xx, by), (min(w - 30, xx + 14), by), ink, max(2, sw))
        xs = np.linspace(110, w - 110, n_ports)
        for idx, px in enumerate(xs):
            r = rng.randint(14, 24) if style == "toshiba_lug" else rng.randint(8, 16)
            wire_len = rng.randint(80, 170)
            wy1 = max(12, min(h - 12, int(by + dir_in * wire_len)))
            cv2.line(img, (int(px), by), (int(px), wy1), ink, sw)
            cv2.circle(img, (int(px), by), r, (paper, paper, paper), -1, cv2.LINE_AA)
            cv2.circle(img, (int(px), by), r, ink, max(2, sw), cv2.LINE_AA)
            objs.append({
                "cid": EXT_PORT_CLASS_ID,
                "xyxy": (px - r - 3, by - r - 3, px + r + 3, by + r + 3),
                "kpts": [(float(px), float(by), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((px - r - 10, min(by, wy1) - r - 10, px + r + 10, max(by, wy1) + r + 10))


def _draw_varres_and_varcap_passives(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    occupied: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    for _ in range(rng.randint(2, 3)):
        for _ in range(10):
            vcx, vcy = rng.uniform(120, w - 120), rng.uniform(120, h - 120)
            if _rects_overlap(occupied, vcx - 55, vcy - 55, vcx + 55, vcy + 55, pad=16):
                continue
            vert = rng.random() < 0.65
            if vert:
                cv2.line(img, (int(vcx), int(vcy - 48)), (int(vcx), int(vcy - 28)), ink, sw)
                cv2.line(img, (int(vcx), int(vcy + 28)), (int(vcx), int(vcy + 48)), ink, sw)
                pts = [(vcx, vcy - 28)] + [(vcx + (10 if k % 2 == 0 else -10), vcy - 28 + (k + 0.5) * 56 / 6) for k in range(6)] + [(vcx, vcy + 28)]
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, sw)
                wside = rng.choice([-1, 1])
                cv2.arrowedLine(img, (int(vcx + wside * 38), int(vcy)), (int(vcx + wside * 11), int(vcy)), ink, sw, tipLength=0.35)
                objs.append({
                    "cid": CLASS_TO_ID["varres"],
                    "xyxy": (vcx - 36 if wside < 0 else vcx - 14, vcy - 34, vcx + 14 if wside < 0 else vcx + 36, vcy + 34),
                    "kpts": [(vcx, vcy - 32, 2), (vcx, vcy + 32, 2), (vcx + wside * 34, vcy, 2), (0, 0, 0)],
                })
            else:
                cv2.line(img, (int(vcx - 48), int(vcy)), (int(vcx - 28), int(vcy)), ink, sw)
                cv2.line(img, (int(vcx + 28), int(vcy)), (int(vcx + 48), int(vcy)), ink, sw)
                pts = [(vcx - 28, vcy)] + [(vcx - 28 + (k + 0.5) * 56 / 6, vcy + (10 if k % 2 == 0 else -10)) for k in range(6)] + [(vcx + 28, vcy)]
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, sw)
                wside = rng.choice([-1, 1])
                cv2.arrowedLine(img, (int(vcx), int(vcy + wside * 38)), (int(vcx), int(vcy + wside * 11)), ink, sw, tipLength=0.35)
                objs.append({
                    "cid": CLASS_TO_ID["varres"],
                    "xyxy": (vcx - 34, vcy - 36 if wside < 0 else vcy - 14, vcx + 34, vcy + 14 if wside < 0 else vcy + 36),
                    "kpts": [(vcx - 32, vcy, 2), (vcx + 32, vcy, 2), (vcx, vcy + wside * 34, 2), (0, 0, 0)],
                })
            occupied.append((vcx - 50, vcy - 50, vcx + 50, vcy + 50))
            break

    for _ in range(rng.randint(1, 2)):
        for _ in range(10):
            vcx, vcy = rng.uniform(100, w - 100), rng.uniform(100, h - 100)
            if _rects_overlap(occupied, vcx - 42, vcy - 42, vcx + 42, vcy + 42, pad=16):
                continue
            cv2.line(img, (int(vcx - 32), int(vcy)), (int(vcx - 5), int(vcy)), ink, sw)
            cv2.line(img, (int(vcx + 5), int(vcy)), (int(vcx + 32), int(vcy)), ink, sw)
            cv2.line(img, (int(vcx - 5), int(vcy - 16)), (int(vcx - 5), int(vcy + 16)), ink, sw + 1)
            cv2.line(img, (int(vcx + 5), int(vcy - 16)), (int(vcx + 5), int(vcy + 16)), ink, sw + 1)
            cv2.arrowedLine(img, (int(vcx - 20), int(vcy + 20)), (int(vcx + 22), int(vcy - 22)), ink, max(2, sw), tipLength=0.25)
            objs.append({
                "cid": CLASS_TO_ID["varcap"],
                "xyxy": (vcx - 24, vcy - 24, vcx + 24, vcy + 24),
                "kpts": [(vcx - 22, vcy, 2), (vcx + 22, vcy, 2), (0, 0, 0), (0, 0, 0)],
            })
            occupied.append((vcx - 40, vcy - 40, vcx + 40, vcy + 40))
            break


def _draw_specialist_extport_var_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate 100%-labeled scenes covering ALL vintage `ext_port` styles (Pioneer numbered hollow
    circle board posts, Toshiba large antenna/PSU terminal rings & double-ring lugs, Yamaha square
    & round edge strip posts) + `varres` (potentiometers/trimmers with wiper `W`) + `varcap`!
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

    _draw_extport_edge_strip(img, w, h, seed, paper, ink, sw, objs, occupied, rng)
    _draw_varres_and_varcap_passives(img, w, h, ink, sw, objs, occupied, rng)

    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]


# ---------------------------------------------------------------------------
# Specialist 4: Erased Badges & Mechanical / Non-Component Hard Negatives
# ---------------------------------------------------------------------------

def _draw_hn_ac_outlet(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    rng: random.Random,
) -> None:
    # AC convenience outlet (J901) OR 2-prong AC 120V 60Hz power plug (MUST NOT fire crystal FP!)
    if rng.random() < 0.45:
        cx = rng.randint(240, w - 240)
        cy = rng.randint(260, h - 220)
        pw, ph = rng.randint(150, 240), rng.randint(110, 175)
        x0, y0, x1, y1 = cx - pw // 2, cy - ph // 2, cx + pw // 2, cy + ph // 2
        chamfer = rng.randint(16, 28)
        poly = np.array(
            [
                [x0 + chamfer, y0], [x1 - chamfer, y0], [x1, y0 + chamfer],
                [x1, y1], [x0, y1], [x0, y0 + chamfer],
            ],
            dtype=np.int32,
        )
        wx_l, wx_r = cx - pw // 4, cx + pw // 4
        cv2.line(img, (wx_l, 20), (wx_l, y0), ink, sw + 1)
        cv2.line(img, (wx_r, 20), (wx_r, y0), ink, sw + 1)
        cv2.line(img, (wx_l, y1), (wx_l, min(h - 40, y1 + rng.randint(55, 90))), ink, sw + 1)
        cv2.line(img, (wx_r, y1), (wx_r, min(h - 40, y1 + rng.randint(55, 90))), ink, sw + 1)
        cv2.fillPoly(img, [poly], (paper, paper, paper))
        cv2.polylines(img, [poly], True, ink, max(3, sw + 1))
        cv2.putText(img, rng.choice(["AC 120V", "AC120V", "120V 60Hz", "60Hz"]), (x0 - 15, min(h - 20, y1 + 115)), cv2.FONT_HERSHEY_SIMPLEX, 0.95, ink, sw, cv2.LINE_AA)
    else:
        for _ in range(rng.randint(1, 2)):
            cx = rng.randint(220, w - 220)
            cy = rng.randint(180, h - 180)
            bw_o = rng.randint(190, 340)
            bh_o = rng.randint(110, 195)
            x0, y0, x1, y1 = cx - bw_o // 2, cy - bh_o // 2, cx + bw_o // 2, cy + bh_o // 2
            lx, rx = max(35, x0 - rng.randint(55, 110)), min(w - 35, x1 + rng.randint(55, 110))
            cv2.line(img, (lx, 20), (lx, h - 20), ink, sw)
            cv2.line(img, (rx, 20), (rx, h - 20), ink, sw)
            cv2.circle(img, (lx, cy), rng.randint(5, 8), ink, -1)
            cv2.circle(img, (rx, cy), rng.randint(5, 8), ink, -1)
            objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (lx - 9, cy - 9, lx + 9, cy + 9), "kpts": [(float(lx), float(cy), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (rx - 9, cy - 9, rx + 9, cy + 9), "kpts": [(float(rx), float(cy), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            cv2.rectangle(img, (x0, y0), (x1, y1), (paper, paper, paper), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), ink, max(3, sw + 1))
            slot_w = rng.randint(18, 32)
            slot_h = int(bh_o * rng.uniform(0.50, 0.66))
            sx_l = x0 + int(bw_o * rng.uniform(0.18, 0.28))
            sx_r = x1 - int(bw_o * rng.uniform(0.18, 0.28))
            cv2.rectangle(img, (sx_l - slot_w // 2, cy - slot_h // 2), (sx_l + slot_w // 2, cy + slot_h // 2), ink, max(2, sw))
            cv2.rectangle(img, (sx_r - slot_w // 2, cy - slot_h // 2), (sx_r + slot_w // 2, cy + slot_h // 2), ink, max(2, sw))
            cv2.line(img, (lx, cy), (sx_l - slot_w // 2, cy), ink, sw)
            cv2.line(img, (sx_r + slot_w // 2, cy), (rx, cy), ink, sw)
            # Label AC outlet wire-entry contacts as `switch_pin` (still negative for crystal/ic/res!)
            objs.append({
                "cid": SWITCH_PIN_CLASS_ID,
                "xyxy": (float(x0 - 13), float(cy - 13), float(x0 + 13), float(cy + 13)),
                "kpts": [(float(x0), float(cy), 2), (float(max(4, x0 - 16)), float(cy), 2), (0, 0, 0), (0, 0, 0)],
            })
            objs.append({
                "cid": SWITCH_PIN_CLASS_ID,
                "xyxy": (float(x1 - 13), float(cy - 13), float(x1 + 13), float(cy + 13)),
                "kpts": [(float(x1), float(cy), 2), (float(min(w - 4, x1 + 16)), float(cy), 2), (0, 0, 0), (0, 0, 0)],
            })
            cv2.putText(img, rng.choice(["J901", "J902", "AC OUTLET", "UNSWITCHED", "SWITCHED"]), (cx - 60, max(35, y0 - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, sw, cv2.LINE_AA)


def _draw_hn_pkg_3d(img: np.ndarray, ink: Tuple[int, int, int], sw: int, rng: random.Random) -> None:
    # Left-column 3D IC/transistor package mechanical drawings (MUST NOT fire opamp/ic/npn FPs!)
    for row in range(2):
        px0 = rng.randint(90, 210)
        py0 = 90 + row * 330
        pw, ph = rng.randint(260, 420), rng.randint(110, 175)
        dx3, dy3 = rng.randint(25, 45), rng.randint(18, 32)
        cv2.rectangle(img, (px0, py0 + dy3), (px0 + pw, py0 + dy3 + ph), ink, max(2, sw))
        top_pts = np.array([[px0, py0 + dy3], [px0 + dx3, py0], [px0 + pw + dx3, py0], [px0 + pw, py0 + dy3]], dtype=np.int32)
        side_pts = np.array([[px0 + pw, py0 + dy3], [px0 + pw + dx3, py0], [px0 + pw + dx3, py0 + ph], [px0 + pw, py0 + dy3 + ph]], dtype=np.int32)
        cv2.polylines(img, [top_pts], True, ink, max(2, sw))
        cv2.polylines(img, [side_pts], True, ink, max(2, sw))
        n_legs = rng.randint(6, 10)
        for lk in range(n_legs):
            lx = px0 + int((lk + 0.5) * pw / n_legs)
            cv2.rectangle(img, (lx - 4, py0 + dy3 + ph), (lx + 4, py0 + dy3 + ph + rng.randint(35, 65)), ink, max(1, sw - 1))
        cv2.putText(img, rng.choice(["RC4558P", "HA11211", "uPC1161C", "STK-463", "2SC535"]), (px0 + 30, py0 + dy3 + ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, sw, cv2.LINE_AA)


def _draw_hn_rect_switch_contacts(img: np.ndarray, ink: Tuple[int, int, int], sw: int, rng: random.Random) -> None:
    # Yamaha CR-620 style rectangular rotary/slide switch contact decks (MUST NOT fire crystal/ic FPs!)
    for row in range(rng.randint(2, 4)):
        ry = 110 + row * 165
        x_start = rng.randint(80, 150)
        n_cols = rng.randint(4, 7)
        step_x = rng.randint(72, 96)
        _draw_dashed_rect(img, x_start - 35, ry - 48, x_start + n_cols * step_x, ry + 48, ink, max(2, sw - 1))
        for k in range(n_cols):
            cx = x_start + k * step_x
            bw_c, bh_c = rng.randint(26, 46), rng.randint(18, 32)
            cv2.rectangle(img, (cx - bw_c // 2, ry - bh_c // 2), (cx + bw_c // 2, ry + bh_c // 2), ink, max(2, sw))
            cv2.line(img, (cx, ry - bh_c // 2 - 22), (cx, ry - bh_c // 2), ink, sw)
            cv2.line(img, (cx, ry + bh_c // 2), (cx, ry + bh_c // 2 + 22), ink, sw)
            if k % 2 == 0:
                cv2.circle(img, (cx, ry - bh_c // 2 - 22), 4, ink, sw)
        cv2.putText(img, rng.choice(["S1-1", "S2a", "S3-2", "SELECTOR", "REC OUT"]), (x_start - 25, ry - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)


def _draw_hn_erased_badges(
    img: np.ndarray,
    w: int,
    h: int,
    paper: int,
    ink: Tuple[int, int, int],
    sw: int,
    rng: random.Random,
) -> None:
    # Empty / partially erased circles sitting on horizontal/vertical wire grids (retires _is_empty_or_erased_bjt_fp!)
    for _ in range(rng.randint(6, 12)):
        cx = rng.randint(90, w - 90)
        cy = rng.randint(90, h - 90)
        r = rng.randint(16, 28)
        for ang in rng.sample([0, 90, 180, 270], k=rng.randint(1, 3)):
            ex, ey = _rot_pt(cx, cy, r + rng.randint(35, 95), 0, ang)
            cv2.line(img, (cx, cy), (int(max(5, min(w - 5, ex))), int(max(5, min(h - 5, ey)))), ink, sw)
        cv2.circle(img, (cx, cy), r, (paper, paper, paper), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, ink, max(2, sw), cv2.LINE_AA)
        if rng.random() < 0.65:
            for _ in range(rng.randint(1, 4)):
                sx = cx + rng.randint(-r // 2, r // 2)
                sy = cy + rng.randint(-r // 2, r // 2)
                cv2.circle(img, (sx, sy), rng.randint(1, 2), ink, -1)


def _draw_hn_rotary_or_lamps(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    sw: int,
    mode: str,
    rng: random.Random,
) -> None:
    if mode == "rotary_switch":
        cx, cy = rng.randint(260, w - 260), rng.randint(260, h - 260)
        R = rng.randint(105, 155)
        n_pos = rng.choice([8, 10, 12])
        br = rng.randint(13, 20)
        for k in range(n_pos):
            ang = 2.0 * math.pi * k / n_pos
            px, py = int(round(cx + R * math.cos(ang))), int(round(cy + R * math.sin(ang)))
            cv2.circle(img, (px, py), br, ink, sw)
            cv2.putText(img, str(k + 1), (px - 7, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, max(1, sw - 1), cv2.LINE_AA)
        cv2.circle(img, (cx, cy), R // 3, ink, sw + 1)
        cv2.putText(img, rng.choice(["S1 3/6-R", "S2 FUNCTION", "S4 MODE"]), (cx - 60, cy - R - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, ink, sw, cv2.LINE_AA)
    else:
        for k in range(rng.randint(3, 5)):
            lx, ly = 130 + k * 140, rng.randint(240, 520)
            r = rng.randint(22, 30)
            cv2.circle(img, (lx, ly), r, ink, sw)
            cv2.line(img, (lx - r, ly), (lx + r, ly), ink, sw)
            cv2.ellipse(img, (lx, ly), (r // 2, r // 2), 0, 180, 360, ink, sw)
            cv2.line(img, (lx, ly - r - 60), (lx, ly - r), ink, sw)
            cv2.line(img, (lx, ly + r), (lx, ly + r + 60), ink, sw)
            cv2.putText(img, f"PL{k + 1}", (lx - 18, ly - r - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)
        _draw_dashed_rect(img, 70, 160, w - 70, h - 160, ink, max(2, sw - 1))


def _draw_hn_dot_grid(
    img: np.ndarray,
    w: int,
    h: int,
    ink: Tuple[int, int, int],
    sw: int,
    objs: List[Dict[str, Any]],
    rng: random.Random,
) -> None:
    xs = [120 + i * 110 for i in range(5)]
    ys = [120 + i * 110 for i in range(5)]
    for x in xs:
        cv2.line(img, (x, 50), (x, h - 50), ink, sw)
    for y in ys:
        cv2.line(img, (50, y), (w - 50, y), ink, sw)
    for x in xs:
        for y in ys:
            if rng.random() < 0.50:
                cv2.circle(img, (x, y), rng.randint(4, 7), ink, -1)
                objs.append({"cid": JUNCTION_CLASS_ID, "xyxy": (x - 8, y - 8, x + 8, y + 8), "kpts": [(float(x), float(y), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})
            else:
                objs.append({"cid": CROSSING_CLASS_ID, "xyxy": (x - 9, y - 9, x + 9, y + 9), "kpts": [(float(x), float(y), 2), (0, 0, 0), (0, 0, 0), (0, 0, 0)]})


def _draw_erased_badge_and_hard_neg_scene(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic hard-negative tiles (ZERO false component labels!):
      - Erased circular pin badges (hollow circles with residual dust/erased-digit artifacts on wires -> MUST NOT fire npn/pnp/voltage!)
      - Rotary wafer switches (`S1 3/6-R`) with circular ring of numbered terminals
      - Enclosed pilot lamps (`PL1..PL4`) & dashed mechanical coupling frames
      - Wire crossing grids (ONLY labeled with exact `junction` / `crossing`)
    """
    rng = random.Random(seed)
    w, h = 768, 768
    paper = rng.randint(244, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 28),) * 3
    sw = rng.choice([2, 3])
    objs: List[Dict[str, Any]] = []

    mode = rng.choices(
        ["erased_badges", "rotary_switch", "rect_switch_contacts", "pilot_lamps", "ac_outlet", "pkg_3d", "dot_grid"],
        weights=[0.20, 0.12, 0.14, 0.10, 0.16, 0.20, 0.08],
    )[0]
    if mode == "ac_outlet":
        _draw_hn_ac_outlet(img, w, h, paper, ink, sw, objs, rng)
    elif mode == "pkg_3d":
        _draw_hn_pkg_3d(img, ink, sw, rng)
    elif mode == "rect_switch_contacts":
        _draw_hn_rect_switch_contacts(img, ink, sw, rng)
    elif mode == "erased_badges":
        _draw_hn_erased_badges(img, w, h, paper, ink, sw, rng)
    elif mode in ("rotary_switch", "pilot_lamps"):
        _draw_hn_rotary_or_lamps(img, w, h, ink, sw, mode, rng)
    else:
        _draw_hn_dot_grid(img, w, h, ink, sw, objs, rng)

    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, _objs_to_yolo_lines(objs, w, h), [o["cid"] for o in objs]
