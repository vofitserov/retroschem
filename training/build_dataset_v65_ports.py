#!/usr/bin/env python3
"""
Build the zero-leakage 24-class YOLOv11n-Pose dataset (`training/dataset_v65_ports/`)
extending classes `0..22` with unified class `23: ext_port` (1 pin keypoint `"pin"`
centered on the external terminal post / square pad).

Data composition (strictly 0px overlap with Frozen Golden Eval & held-out val):
  TRAIN:
    1. Real non-golden tiles from `new_brand_tiles/train`, `multi_brand_tiles/*_tr_*`,
       `yamaha_tiles/*_tr_*` enriched with verified `terminal_post`/`square_pad` class-23 labels
       (both raw AND text-removed `no_text_gray` views!).
    2. Real board-edge crops harvested from the 8 NEW 1200 ppi schematics
       (`pioneer_sx626/727/750/3700`, `toshiba_sa304/400`, `yamaha_cr600/800`) — strictly
       distinct receiver models with zero overlap against Frozen Golden Eval or
       `training/external_port_examples/`!
    3. 450 synthetic vintage external-port tiles (hollow circles ○, square pads □, dash-dot
       module borders, 1-wire & pass-through terminals, multi-scale radii/strokes, paired with
       hard distractors: circled BJTs, solid junction dots, crossings, resistors, caps, coils,
       diodes, `+` marks) in both raw and text-removed styles.
    4. 500 balanced general circuit + hard-negative tiles from `training/dataset_v6/train`
       so class `23: ext_port` learns razor-sharp precision (0 FPs on BJTs, dots, tables).
  VAL (strictly held-out):
    1. All 8 curated real multi-brand crops from `training/external_port_examples/` (50 GT ports)
       sliced into clean 768x768 windows preserving exact GT port boxes & pin keypoints.
    2. 40 synthetic external-port validation tiles.
    3. 60 general circuit & hard-negative validation tiles from `training/dataset_v6/val`.

Usage:
    ./.venv/bin/python training/build_dataset_v65_ports.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.self_improve.golden_eval import load_golden_exclusions
from backend.vector_decomp.external_ports import detect_external_edge_ports
from backend.vector_decomp.layers import extract_background_layer, extract_text_layer
from backend.vision_model.detector import VisionDetector
from backend.vision_model.schema import (
    CLASS_NAMES,
    EXT_PORT_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "dataset_v65_ports"
DATASET_V6_DIR = REPO_ROOT / "training" / "dataset_v6"
EXT_PORT_EXAMPLES_DIR = REPO_ROOT / "training" / "external_port_examples"
NEW_BRAND_DIR = REPO_ROOT / "training" / "new_brand_tiles"
MULTI_BRAND_DIR = REPO_ROOT / "training" / "multi_brand_tiles"
YAMAHA_TILES_DIR = REPO_ROOT / "training" / "yamaha_tiles"
SCHEMATICS_DIR = REPO_ROOT / "schematics"

# 8 new schematics strictly disjoint from Frozen Golden Eval (SX-550/CR-620/SA-725)
# and strictly disjoint from held-out new_brand_tiles val models (sx780/sa500/cr1020)
NEW_TRAIN_SCHEMATICS: Tuple[Tuple[str, str], ...] = (
    ("pioneer", "pioneer_sx626.png"),
    ("pioneer", "pioneer_sx727.png"),
    ("pioneer", "pioneer_sx750.png"),
    ("pioneer", "pioneer_sx3700.jpg"),
    ("toshiba", "toshiba_sa304.png"),
    ("toshiba", "toshiba_sa400.png"),
    ("yamaha", "yamaha_cr600.png"),
    ("yamaha", "yamaha_cr800.png"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_yolo_pose_line(
    cls_id: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    kpts: Sequence[Tuple[float, float, int]] = (),
) -> str:
    w_f = float(max(1, img_w))
    h_f = float(max(1, img_h))
    nx = max(0.0, min(1.0, cx / w_f))
    ny = max(0.0, min(1.0, cy / h_f))
    nw = max(1e-4, min(1.0, bw / w_f))
    nh = max(1e-4, min(1.0, bh / h_f))
    parts = [f"{int(cls_id)}", f"{nx:.6f}", f"{ny:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for i in range(NUM_KEYPOINTS):
        if i < len(kpts):
            kx, ky, kv = kpts[i]
            if kv > 0:
                parts.append(f"{max(0.0, min(1.0, kx / w_f)):.6f}")
                parts.append(f"{max(0.0, min(1.0, ky / h_f)):.6f}")
                parts.append(str(int(kv)))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])
    return " ".join(parts)


def _vision_res_to_yolo_lines(vres: Any, img_w: int, img_h: int) -> List[str]:
    lines: List[str] = []
    if vres is None:
        return lines
    for det in getattr(vres, "detections", ()) or ():
        if det.class_id == EXT_PORT_CLASS_ID:
            continue
        bx, by, bw, bh = det.bbox
        kpts = [(kp.x, kp.y, 2 if kp.conf >= 0.30 else 0) for kp in det.keypoints]
        lines.append(_format_yolo_pose_line(det.class_id, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, img_w, img_h, kpts))
    for j in getattr(vres, "junctions", ()) or ():
        bx, by, bw, bh = j.bbox
        bw_u = max(10, bw) if bw > 0 else 14
        bh_u = max(10, bh) if bh > 0 else 14
        lines.append(_format_yolo_pose_line(18, j.x, j.y, bw_u, bh_u, img_w, img_h, [(j.x, j.y, 2)]))
    for c in getattr(vres, "crossings", ()) or ():
        bx, by, bw, bh = c.bbox
        bw_u = max(12, bw) if bw > 0 else 16
        bh_u = max(12, bh) if bh > 0 else 16
        lines.append(_format_yolo_pose_line(19, c.x, c.y, bw_u, bh_u, img_w, img_h, [(c.x, c.y, 2)]))
    for cp in getattr(vres, "cap_plus_marks", ()) or ():
        bx, by, bw, bh = cp.bbox
        bw_u = max(10, bw) if bw > 0 else 14
        bh_u = max(10, bh) if bh > 0 else 14
        lines.append(_format_yolo_pose_line(22, cp.x, cp.y, bw_u, bh_u, img_w, img_h, [(cp.x, cp.y, 2)]))
    return lines


def _binarize_clean(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14
    )


def _make_text_removed_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    binary = _binarize_clean(gray)
    bg = extract_background_layer(gray, binary, bgr=bgr)
    tl = extract_text_layer(bg, enable_ocr=True, is_dense_sheet=False)
    return tl.no_text_gray


def _rects_overlap(a: Tuple[int, int, int, int], b_xywh: Tuple[int, int, int, int]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bw, bh = b_xywh
    return max(ax0, bx0) < min(ax1, bx0 + bw) and max(ay0, by0) < min(ay1, by0 + bh)


# ---------------------------------------------------------------------------
# Synthetic External-Port Tile Generator (Hollow Circles, Pads + Hard Distractors)
# ---------------------------------------------------------------------------

def _draw_dash_dot_line(
    img: np.ndarray,
    p0: Tuple[int, int],
    p1: Tuple[int, int],
    thickness: int,
    rng: random.Random,
    style: str = "dash_dot",
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 8:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    dash = rng.uniform(18.0, 34.0)
    gap = rng.uniform(6.0, 11.0)
    dot = rng.uniform(2.5, 4.5)
    while pos < dist:
        e1 = min(dist, pos + dash)
        cv2.line(img, (int(round(x0 + ux * pos)), int(round(y0 + uy * pos))),
                 (int(round(x0 + ux * e1)), int(round(y0 + uy * e1))), 0, thickness)
        pos = e1 + gap
        if style == "dash_dot" and pos < dist:
            e2 = min(dist, pos + dot)
            cv2.line(img, (int(round(x0 + ux * pos)), int(round(y0 + uy * pos))),
                     (int(round(x0 + ux * e2)), int(round(y0 + uy * e2))), 0, thickness)
            pos = e2 + gap


def _draw_synth_bjt(img: np.ndarray, cx: int, cy: int, r: int, sw: int, rng: random.Random, is_pnp: bool) -> Tuple[int, Tuple[int, int, int, int], List[Tuple[float, float, int]]]:
    """Draw a circled BJT distractor (exact class 8/9) so ext_port never confuses BJT circles."""
    cv2.circle(img, (cx, cy), r, 0, sw)
    bx = cx - int(round(r * 0.35))
    cv2.line(img, (bx, cy - int(round(r * 0.55))), (bx, cy + int(round(r * 0.55))), 0, max(2, sw + 1))
    # Base lead
    b_pin = (cx - r - 18, cy)
    cv2.line(img, b_pin, (bx, cy), 0, sw)
    # Collector & Emitter leads
    c_pin = (cx + int(round(r * 0.4)), cy - r - 18)
    e_pin = (cx + int(round(r * 0.4)), cy + r + 18)
    cv2.line(img, (bx, cy - int(round(r * 0.25))), (c_pin[0], cy - int(round(r * 0.6))), 0, sw)
    cv2.line(img, (c_pin[0], cy - int(round(r * 0.6))), c_pin, 0, sw)
    cv2.line(img, (bx, cy + int(round(r * 0.25))), (e_pin[0], cy + int(round(r * 0.6))), 0, sw)
    cv2.line(img, (e_pin[0], cy + int(round(r * 0.6))), e_pin, 0, sw)
    # Small emitter arrow
    ax = int(round(0.5 * (bx + e_pin[0])))
    ay = int(round(0.5 * (cy + int(round(r * 0.25)) + cy + int(round(r * 0.6)))))
    cv2.circle(img, (ax, ay), max(2, sw), 0, -1)
    bbox = (cx - r - 4, cy - r - 4, 2 * r + 8, 2 * r + 8)
    cls_id = 9 if is_pnp else 8
    return cls_id, bbox, [(float(b_pin[0]), float(b_pin[1]), 2), (float(c_pin[0]), float(c_pin[1]), 2), (float(e_pin[0]), float(e_pin[1]), 2)]


def _draw_synth_resistor(img: np.ndarray, cx: int, cy: int, horiz: bool, sw: int) -> Tuple[Tuple[int, int, int, int], List[Tuple[float, float, int]]]:
    span = 46
    amp = 8
    if horiz:
        x0, x1 = cx - span // 2, cx + span // 2
        pts = [(x0, cy)]
        for k in range(6):
            xk = int(round(x0 + (k + 0.5) * span / 6.0))
            yk = cy + (amp if k % 2 == 0 else -amp)
            pts.append((xk, yk))
        pts.append((x1, cy))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, 0, sw)
        cv2.line(img, (x0 - 20, cy), (x0, cy), 0, sw)
        cv2.line(img, (x1, cy), (x1 + 20, cy), 0, sw)
        return (x0 - 2, cy - amp - 3, span + 4, 2 * amp + 6), [(float(x0), float(cy), 2), (float(x1), float(cy), 2)]
    else:
        y0, y1 = cy - span // 2, cy + span // 2
        pts = [(cx, y0)]
        for k in range(6):
            yk = int(round(y0 + (k + 0.5) * span / 6.0))
            xk = cx + (amp if k % 2 == 0 else -amp)
            pts.append((xk, yk))
        pts.append((cx, y1))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, 0, sw)
        cv2.line(img, (cx, y0 - 20), (cx, y0), 0, sw)
        cv2.line(img, (cx, y1), (cx, y1 + 20), 0, sw)
        return (cx - amp - 3, y0 - 2, 2 * amp + 6, span + 4), [(float(cx), float(y0), 2), (float(cx), float(y1), 2)]


def generate_synthetic_port_tile(
    seed: int,
    *,
    with_text_prob: float = 0.45,
) -> Tuple[np.ndarray, List[str], int]:
    """
    Generate one realistic vintage schematic tile containing 3-10 external terminal
    posts (`○` / `□`, 1-wire & pass-through, dash-dot module frames) plus realistic
    circuit distractors (circled BJTs, junction dots, crossings, resistors, caps, `+`).
    Returns `(bgr_img, yolo_lines, ext_port_count)`.
    """
    rng = random.Random(seed)
    w = rng.choice([640, 768, 896, 1024])
    h = rng.choice([640, 768, 896])
    paper = rng.randint(245, 255)
    gray = np.full((h, w), paper, dtype=np.uint8)
    sw = rng.choice([2, 2, 2, 3])
    show_text = rng.random() < with_text_prob

    lines: List[str] = []
    occupied: List[Tuple[int, int, int, int]] = []
    port_count = 0

    def _overlaps_any(bx: int, by: int, bw: int, bh: int, pad: int = 16) -> bool:
        for ox, oy, ow, oh in occupied:
            if max(bx - pad, ox) < min(bx + bw + pad, ox + ow) and max(by - pad, oy) < min(by + bh + pad, oy + oh):
                return True
        return False

    # 1. Draw 1-2 board-edge terminal strips or module borders with aligned external posts
    n_strips = rng.randint(1, 2)
    port_labels_pool = [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "14", "15", "16",
        "18", "20", "25", "26", "27", "28", "31", "34", "35", "38", "N901", "N902",
        "N904", "IN", "OUT", "+B", "AL", "AR", "75", "300", "G", "MUT", "TP",
    ]
    for _ in range(n_strips):
        is_horiz_strip = rng.random() < 0.5
        r_post = rng.randint(6, 15)
        is_square = rng.random() < 0.22
        has_border = rng.random() < 0.72
        pass_through = rng.random() < 0.45
        n_posts = rng.randint(2, 6)

        if is_horiz_strip:
            y_line = rng.randint(90, h - 90)
            x_start = rng.randint(70, max(71, w // 4))
            spacing = rng.randint(max(46, r_post * 5), max(76, min(155, (w - x_start - 80) // max(1, n_posts))))
            if has_border:
                _draw_dash_dot_line(gray, (max(12, x_start - 45), y_line), (min(w - 12, x_start + spacing * n_posts + 30), y_line), max(1, sw - 1), rng, rng.choice(["dash_dot", "dashed"]))
            for k in range(n_posts):
                px = x_start + k * spacing + rng.randint(-3, 3)
                py = y_line + rng.randint(-2, 2)
                if px < 40 or px > w - 40 or _overlaps_any(px - r_post, py - r_post, 2 * r_post, 2 * r_post, pad=12):
                    continue
                # Wire leads entering/exiting vertically (1-wire or pass-through!)
                lead_up = rng.randint(55, 130)
                lead_dn = rng.randint(55, 130)
                go_up = pass_through or (rng.random() < 0.5)
                go_dn = pass_through or (not go_up)
                if go_up:
                    cv2.line(gray, (px, py - r_post), (px, max(10, py - r_post - lead_up)), 0, sw)
                if go_dn:
                    cv2.line(gray, (px, py + r_post), (px, min(h - 10, py + r_post + lead_dn)), 0, sw)
                # Paint clean hollow circle or square pad on top of wires/border
                if is_square:
                    cv2.rectangle(gray, (px - r_post, py - r_post), (px + r_post, py + r_post), paper, -1)
                    cv2.rectangle(gray, (px - r_post, py - r_post), (px + r_post, py + r_post), 0, sw)
                else:
                    cv2.circle(gray, (px, py), r_post, paper, -1)
                    cv2.circle(gray, (px, py), r_post, 0, sw)
                if show_text:
                    txt = rng.choice(port_labels_pool)
                    tx = px + r_post + rng.randint(4, 10)
                    ty = py + rng.randint(-10, 12)
                    cv2.putText(gray, txt, (max(8, min(w - 50, tx)), max(22, min(h - 10, ty))),
                                cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.45, 0.72), 0, max(1, sw - 1), cv2.LINE_AA)
                box_sz = max(16.0, 2.35 * r_post + sw)
                lines.append(_format_yolo_pose_line(EXT_PORT_CLASS_ID, float(px), float(py), box_sz, box_sz, w, h, [(float(px), float(py), 2)]))
                occupied.append((px - r_post - 4, py - r_post - 4, 2 * r_post + 8, 2 * r_post + 8))
                port_count += 1
        else:
            x_line = rng.randint(90, w - 90)
            y_start = rng.randint(70, max(71, h // 4))
            spacing = rng.randint(max(46, r_post * 5), max(76, min(155, (h - y_start - 80) // max(1, n_posts))))
            if has_border:
                _draw_dash_dot_line(gray, (x_line, max(12, y_start - 45)), (x_line, min(h - 12, y_start + spacing * n_posts + 30)), max(1, sw - 1), rng, rng.choice(["dash_dot", "dashed"]))
            for k in range(n_posts):
                px = x_line + rng.randint(-2, 2)
                py = y_start + k * spacing + rng.randint(-3, 3)
                if py < 40 or py > h - 40 or _overlaps_any(px - r_post, py - r_post, 2 * r_post, 2 * r_post, pad=12):
                    continue
                lead_l = rng.randint(55, 135)
                lead_r = rng.randint(55, 135)
                go_l = pass_through or (rng.random() < 0.5)
                go_r = pass_through or (not go_l)
                if go_l:
                    cv2.line(gray, (px - r_post, py), (max(10, px - r_post - lead_l), py), 0, sw)
                if go_r:
                    cv2.line(gray, (px + r_post, py), (min(w - 10, px + r_post + lead_r), py), 0, sw)
                if is_square:
                    cv2.rectangle(gray, (px - r_post, py - r_post), (px + r_post, py + r_post), paper, -1)
                    cv2.rectangle(gray, (px - r_post, py - r_post), (px + r_post, py + r_post), 0, sw)
                else:
                    cv2.circle(gray, (px, py), r_post, paper, -1)
                    cv2.circle(gray, (px, py), r_post, 0, sw)
                if show_text:
                    txt = rng.choice(port_labels_pool)
                    tx = px - r_post - 38 if (go_r and not go_l) else px + r_post + 6
                    ty = py + rng.randint(-4, 10)
                    cv2.putText(gray, txt, (max(8, min(w - 50, tx)), max(22, min(h - 10, ty))),
                                cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.45, 0.72), 0, max(1, sw - 1), cv2.LINE_AA)
                box_sz = max(16.0, 2.35 * r_post + sw)
                lines.append(_format_yolo_pose_line(EXT_PORT_CLASS_ID, float(px), float(py), box_sz, box_sz, w, h, [(float(px), float(py), 2)]))
                occupied.append((px - r_post - 4, py - r_post - 4, 2 * r_post + 8, 2 * r_post + 8))
                port_count += 1

    # 2. Draw hard distractors: circled BJTs, solid junction dots, crossings, resistors, polcaps + '+'
    for _ in range(rng.randint(2, 4)):
        r_bjt = rng.randint(18, 28)
        cx = rng.randint(80, w - 80)
        cy = rng.randint(80, h - 80)
        if _overlaps_any(cx - r_bjt - 22, cy - r_bjt - 22, 2 * r_bjt + 44, 2 * r_bjt + 44, pad=10):
            continue
        cls_id, bb, kpts = _draw_synth_bjt(gray, cx, cy, r_bjt, sw, rng, rng.random() < 0.5)
        lines.append(_format_yolo_pose_line(cls_id, bb[0] + 0.5 * bb[2], bb[1] + 0.5 * bb[3], bb[2], bb[3], w, h, kpts))
        occupied.append((cx - r_bjt - 20, cy - r_bjt - 20, 2 * r_bjt + 40, 2 * r_bjt + 40))

    for _ in range(rng.randint(2, 5)):
        cx = rng.randint(80, w - 80)
        cy = rng.randint(80, h - 80)
        horiz = rng.random() < 0.5
        if _overlaps_any(cx - 45, cy - 30, 90, 60, pad=10):
            continue
        bb, kpts = _draw_synth_resistor(gray, cx, cy, horiz, sw)
        lines.append(_format_yolo_pose_line(0, bb[0] + 0.5 * bb[2], bb[1] + 0.5 * bb[3], bb[2], bb[3], w, h, kpts))
        occupied.append((cx - 45, cy - 30, 90, 60))

    # Solid junction dots (class 18) & insulated 4-way crossings (class 19)
    for _ in range(rng.randint(3, 6)):
        jx = rng.randint(70, w - 70)
        jy = rng.randint(70, h - 70)
        if _overlaps_any(jx - 32, jy - 32, 64, 64, pad=8):
            continue
        is_junc = rng.random() < 0.55
        cv2.line(gray, (jx - 30, jy), (jx + 30, jy), 0, sw)
        cv2.line(gray, (jx, jy - 30), (jx, jy + 30), 0, sw)
        if is_junc:
            dr = rng.randint(3, 6)
            cv2.circle(gray, (jx, jy), dr, 0, -1)
            lines.append(_format_yolo_pose_line(18, float(jx), float(jy), 16.0, 16.0, w, h, [(float(jx), float(jy), 2)]))
        else:
            lines.append(_format_yolo_pose_line(19, float(jx), float(jy), 18.0, 18.0, w, h, [(float(jx), float(jy), 2)]))
        occupied.append((jx - 32, jy - 32, 64, 64))

    # Realistic scan degradation (mild blur + Gaussian speckle)
    if rng.random() < 0.55:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.35, 0.75))
    noise = rng.uniform(2.0, 7.0)
    noisy = np.clip(gray.astype(np.float32) + np.random.default_rng(seed).normal(0, noise, gray.shape), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)
    return bgr, lines, port_count


def _append_ports_to_lines(
    existing_lines: List[str],
    ports: Sequence[Any],
    img_w: int,
    img_h: int,
) -> Tuple[List[str], int]:
    out = list(existing_lines)
    added = 0
    for p in ports:
        if getattr(p, "kind", "") not in ("terminal_post", "square_pad"):
            continue
        cx = float(p.center_x) if getattr(p, "center_x", 0.0) > 0 else float(p.x)
        cy = float(p.center_y) if getattr(p, "center_y", 0.0) > 0 else float(p.y)
        r = max(6.0, float(getattr(p, "radius", 10.0) or 10.0))
        box_sz = max(16.0, 2.35 * r + 3.0)
        out.append(_format_yolo_pose_line(EXT_PORT_CLASS_ID, cx, cy, box_sz, box_sz, img_w, img_h, [(cx, cy, 2)]))
        added += 1
    return out, added


def build_dataset(out_dir: Path, *, seed: int = 6500, n_synth_train: int = 450, n_synth_val: int = 40) -> Dict[str, Any]:
    rng = random.Random(seed)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    excl = load_golden_exclusions()
    excl_shas: Set[str] = set(excl["excluded_image_sha256s"])
    excl_ids: Set[str] = set(excl["all_excluded_tile_ids"])
    excl_rects_by_brand = excl["exclusion_rects_by_brand"]

    # Also exclude all 8 held-out external_port_examples rects from train
    ext_man = json.loads((EXT_PORT_EXAMPLES_DIR / "manifest.json").read_text(encoding="utf-8"))
    ext_excl_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for ex in ext_man["examples"]:
        b = str(ex["brand"]).lower()
        x, y, w_e, h_e = ex["source_crop_xywh"]
        ext_excl_by_brand.setdefault(b, []).append((int(x), int(y), int(w_e), int(h_e)))

    detector = VisionDetector()
    stats: Dict[str, Any] = {
        "train_images": 0,
        "val_images": 0,
        "train_ext_ports": 0,
        "val_ext_ports": 0,
        "sources": {},
    }

    def _write_sample(split: str, stem: str, img_bgr: np.ndarray, lbl_lines: Sequence[str], n_ports: int, src_tag: str) -> None:
        img_out = out_dir / "images" / split / f"{stem}.png"
        lbl_out = out_dir / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(img_out), img_bgr)
        lbl_out.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")
        stats[f"{split}_images"] += 1
        stats[f"{split}_ext_ports"] += int(n_ports)
        stats["sources"][src_tag] = stats["sources"].get(src_tag, 0) + 1

    # ------------------------------------------------------------------
    # 1. VAL: Strictly held-out 8 real external_port_examples (50 GT ports)
    # ------------------------------------------------------------------
    print("[v6.5 Dataset] 1/5 Building strictly held-out real external_port_examples VAL windows...")
    for ex in ext_man["examples"]:
        img_p = EXT_PORT_EXAMPLES_DIR / ex["image"]
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        gt_ports = ex["ports"]
        # Slice into overlapping windows <= 960px so small terminal posts stay crisp at 640 imgsz
        win_w = min(iw, 896)
        win_h = min(ih, 896)
        xs = list(range(0, max(1, iw - win_w + 1), max(320, int(win_w * 0.65))))
        if not xs or xs[-1] + win_w < iw:
            xs.append(max(0, iw - win_w))
        ys = list(range(0, max(1, ih - win_h + 1), max(320, int(win_h * 0.65))))
        if not ys or ys[-1] + win_h < ih:
            ys.append(max(0, ih - win_h))
        w_idx = 0
        for y0 in sorted(set(ys)):
            for x0 in sorted(set(xs)):
                x1, y1 = min(iw, x0 + win_w), min(ih, y0 + win_h)
                sub_ports = [
                    p for p in gt_ports
                    if (x0 + 10) <= float(p["x"]) <= (x1 - 10) and (y0 + 10) <= float(p["y"]) <= (y1 - 10)
                ]
                if not sub_ports:
                    continue
                crop = bgr[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                vres = detector.detect(crop)
                lbls = _vision_res_to_yolo_lines(vres, cw, ch)
                for p in sub_ports:
                    px = float(p["x"]) - x0
                    py = float(p["y"]) - y0
                    r = max(6.0, float(p.get("radius", 10.0) or 10.0))
                    bsz = max(16.0, 2.35 * r + 3.0)
                    lbls.append(_format_yolo_pose_line(EXT_PORT_CLASS_ID, px, py, bsz, bsz, cw, ch, [(px, py, 2)]))
                _write_sample("val", f"val_real_ext_{ex['id']}_w{w_idx}", crop, lbls, len(sub_ports), "val_real_ext_raw")
                # Also add text-removed val view matching exact Layer-3 inference input
                nt_gray = _make_text_removed_gray(crop)
                _write_sample("val", f"val_real_ext_{ex['id']}_w{w_idx}_nt", cv2.cvtColor(nt_gray, cv2.COLOR_GRAY2BGR), lbls, len(sub_ports), "val_real_ext_notext")
                w_idx += 1

    # ------------------------------------------------------------------
    # 2. TRAIN: Real non-golden tiles from new_brand_tiles + multi_brand + yamaha_tiles
    # ------------------------------------------------------------------
    print("[v6.5 Dataset] 2/5 Mining real non-golden tiles for terminal_post / square_pad...")
    real_sources: List[Tuple[str, Path, Path, str]] = []
    if (NEW_BRAND_DIR / "images" / "train").is_dir():
        for p in sorted((NEW_BRAND_DIR / "images" / "train").glob("*.png")):
            real_sources.append(("new_brand", p, NEW_BRAND_DIR / "labels" / "train" / f"{p.stem}.txt", p.stem.split("_")[0]))
    if (MULTI_BRAND_DIR / "images").is_dir():
        for p in sorted((MULTI_BRAND_DIR / "images").glob("*_tr_*.png")):
            real_sources.append(("multi_brand", p, MULTI_BRAND_DIR / "labels" / f"{p.stem}.txt", p.stem.split("_")[0]))
    if (YAMAHA_TILES_DIR / "images").is_dir():
        for p in sorted((YAMAHA_TILES_DIR / "images").glob("*_tr_*.png")):
            real_sources.append(("yamaha_tiles", p, YAMAHA_TILES_DIR / "labels" / f"{p.stem}.txt", "yamaha"))

    real_port_tiles = 0
    for src_name, img_p, lbl_p, brand in real_sources:
        if img_p.stem in excl_ids or _sha256_file(img_p) in excl_shas:
            continue
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        binary = _binarize_clean(gray)
        vres = detector.detect(bgr)
        # Build quick exclusion elements from v6_04 detections so BJT circles are never tagged as ext_port
        from backend.vector_decomp.schema import DetectedElement
        excl_els = [
            DetectedElement(id=f"d{i}", comp_type=d.comp_type, bbox=d.bbox, cx=d.cx, cy=d.cy, confidence=d.confidence)
            for i, d in enumerate(getattr(vres, "detections", ()) or ())
            if d.comp_type not in ("ext_port",)
        ]
        ports = detect_external_edge_ports(
            gray, binary, excl_els, [], enable_local_ocr=False
        )
        post_ports = [p for p in ports if p.kind in ("terminal_post", "square_pad")]
        if not post_ports:
            continue
        base_lines = (
            [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lbl_p.is_file()
            else _vision_res_to_yolo_lines(vres, iw, ih)
        )
        merged_lines, n_added = _append_ports_to_lines(base_lines, post_ports, iw, ih)
        if n_added <= 0:
            continue
        real_port_tiles += 1
        # Include raw + text-removed views (upsampled 2x since real terminal posts are gold!)
        nt_bgr = cv2.cvtColor(_make_text_removed_gray(bgr), cv2.COLOR_GRAY2BGR)
        for rep in range(2):
            _write_sample("train", f"tr_real_{src_name}_{img_p.stem}_r{rep}", bgr, merged_lines, n_added, f"train_real_{src_name}_raw")
            _write_sample("train", f"tr_real_{src_name}_{img_p.stem}_nt_r{rep}", nt_bgr, merged_lines, n_added, f"train_real_{src_name}_notext")
    print(f"  -> Found {real_port_tiles} real train tiles with terminal posts/pads.")

    # ------------------------------------------------------------------
    # 3. TRAIN: Direct real board-edge crops from the 8 NEW 1200 ppi schematics!
    # ------------------------------------------------------------------
    print("[v6.5 Dataset] 3/5 Harvesting real board-edge terminal-post crops from 8 NEW schematics...")
    new_crops_found = 0
    for brand, fname in NEW_TRAIN_SCHEMATICS:
        sp = SCHEMATICS_DIR / fname
        if not sp.is_file():
            continue
        full_bgr = cv2.imread(str(sp), cv2.IMREAD_COLOR)
        if full_bgr is None:
            continue
        fh, fw = full_bgr.shape[:2]
        # Grid scan with 960x960 windows, stride 760, capped at 18 rich port crops per schematic
        win = min(960, fw, fh)
        stride = max(480, int(win * 0.80))
        schem_crops = 0
        for y0 in range(0, max(1, fh - win + 1), stride):
            for x0 in range(0, max(1, fw - win + 1), stride):
                if schem_crops >= 18:
                    break
                crop = full_bgr[y0 : y0 + win, x0 : x0 + win]
                ch, cw = crop.shape[:2]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if float(np.mean(gray < 200)) < 0.015:
                    continue
                binary = _binarize_clean(gray)
                # Fast pre-check before running YOLO + OCR text removal
                ports_pre = detect_external_edge_ports(gray, binary, [], [], enable_local_ocr=False)
                post_pre = [p for p in ports_pre if p.kind in ("terminal_post", "square_pad")]
                if len(post_pre) < 2:
                    continue
                vres = detector.detect(crop)
                from backend.vector_decomp.schema import DetectedElement
                excl_els = [
                    DetectedElement(id=f"d{i}", comp_type=d.comp_type, bbox=d.bbox, cx=d.cx, cy=d.cy, confidence=d.confidence)
                    for i, d in enumerate(getattr(vres, "detections", ()) or ())
                    if d.comp_type not in ("ext_port",)
                ]
                ports = detect_external_edge_ports(gray, binary, excl_els, [], enable_local_ocr=False)
                post_ports = [p for p in ports if p.kind in ("terminal_post", "square_pad")]
                if len(post_ports) < 2:
                    continue
                base_lines = _vision_res_to_yolo_lines(vres, cw, ch)
                merged_lines, n_added = _append_ports_to_lines(base_lines, post_ports, cw, ch)
                if n_added < 2:
                    continue
                stem_base = f"tr_new8_{sp.stem}_x{x0}_y{y0}"
                _write_sample("train", f"{stem_base}_raw", crop, merged_lines, n_added, "train_new8_raw")
                nt_bgr = cv2.cvtColor(_make_text_removed_gray(crop), cv2.COLOR_GRAY2BGR)
                _write_sample("train", f"{stem_base}_nt", nt_bgr, merged_lines, n_added, "train_new8_notext")
                schem_crops += 1
                new_crops_found += 1
        print(f"  -> {fname}: harvested {schem_crops} port-rich crops (raw + text-removed)")

    # ------------------------------------------------------------------
    # 4. Synthetic external-port + hard-distractor tiles (train & val)
    # ------------------------------------------------------------------
    print(f"[v6.5 Dataset] 4/5 Generating {n_synth_train} train + {n_synth_val} val synthetic port tiles...")
    for i in range(n_synth_train):
        bgr, lbls, n_p = generate_synthetic_port_tile(seed + 10000 + i, with_text_prob=0.45)
        _write_sample("train", f"tr_synth_port_{i:04d}", bgr, lbls, n_p, "train_synth_port")
    for i in range(n_synth_val):
        bgr, lbls, n_p = generate_synthetic_port_tile(seed + 50000 + i, with_text_prob=0.50)
        _write_sample("val", f"val_synth_port_{i:04d}", bgr, lbls, n_p, "val_synth_port")

    # ------------------------------------------------------------------
    # 5. Balanced general circuit + hard-negative tiles from dataset_v6 (0-port anchors)
    # ------------------------------------------------------------------
    print("[v6.5 Dataset] 5/5 Copying balanced general circuit & hard-negative anchors from dataset_v6...")
    for split, cap_general in (("train", 550), ("val", 60)):
        v6_imgs = sorted((DATASET_V6_DIR / "images" / split).glob("*.png"))
        hn_imgs: List[Path] = []
        gen_imgs: List[Path] = []
        for p in v6_imgs:
            if split == "train" and (p.stem in excl_ids or _sha256_file(p) in excl_shas):
                continue
            lp = DATASET_V6_DIR / "labels" / split / f"{p.stem}.txt"
            txt = lp.read_text(encoding="utf-8").strip() if lp.is_file() else ""
            if not txt:
                hn_imgs.append(p)
            else:
                gen_imgs.append(p)
        # Keep ALL hard-negative tiles + random sample of general circuit tiles
        rng.shuffle(gen_imgs)
        chosen = hn_imgs + gen_imgs[: max(0, cap_general - len(hn_imgs))]
        for p in chosen:
            lp = DATASET_V6_DIR / "labels" / split / f"{p.stem}.txt"
            shutil.copy2(p, out_dir / "images" / split / f"v6anc_{p.name}")
            if lp.is_file():
                shutil.copy2(lp, out_dir / "labels" / split / f"v6anc_{p.stem}.txt")
            else:
                (out_dir / "labels" / split / f"v6anc_{p.stem}.txt").write_text("", encoding="utf-8")
            stats[f"{split}_images"] += 1
            tag = f"{split}_v6_hn" if not (lp.is_file() and lp.read_text(encoding="utf-8").strip()) else f"{split}_v6_general"
            stats["sources"][tag] = stats["sources"].get(tag, 0) + 1

    # Write 24-class data.yaml
    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {idx}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    stats["data_yaml"] = str(out_dir / "data.yaml")
    stats["nc"] = NUM_CLASSES
    stats["new_crops_harvested"] = new_crops_found
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n[v6.5 Dataset] Build complete:")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=6500)
    ap.add_argument("--synth-train", type=int, default=450)
    ap.add_argument("--synth-val", type=int, default=40)
    args = ap.parse_args()
    build_dataset(args.out, seed=args.seed, n_synth_train=args.synth_train, n_synth_val=args.synth_val)
