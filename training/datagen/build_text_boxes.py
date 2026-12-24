#!/usr/bin/env python3
"""
Build the Leak-Free 5-Class `YOLOv11n-Text` Dataset (`training/scratch/text_boxes/`)
combining ALL leak-free `training/sources/tile_labels/` train tiles (900 audited tiles across
14 vintage schematics), leak-free `training/sources/ocr_labels/` train tiles, and
targeted synthetic vintage schematic tiles (prose banners/tables, dense subscripts,
small port/IC pin numbers, crystal frequencies like `10.7MM`, and circuit-only hard negatives).

Strict 5-Way Zero-Leakage Guarantee (tile ID + SHA-256 + 24px-margin crop-window bbox):
  ZERO pixel overlap (with 24px safety margin) against:
    (1) `training/benchmarks/golden/manifest.json`
    (2) `tests/tile_benchmark/tiles_sx550_hires/manifest.json`
    (3) `training/sources/ocr_labels/` `val` split (10 frozen tiles)
    (4) `training/sources/tile_labels/` `eval` split (20 held-out tiles)
    (5) `training/sources/tile_labels/` `val` split (80 val tiles — used ONLY for Ultralytics val!)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ocr.schematic_ocr_engine import (
    NUM_TEXT_CLASSES,
    TEXT_CLASS_NAMES,
    TEXT_H_CLASS_ID,
    TEXT_PROSE_CLASS_ID,
    TEXT_SUB_H_CLASS_ID,
    TEXT_SUB_V_CLASS_ID,
    TEXT_V_CLASS_ID,
    YoloTextDetector,
)
from training.datagen.build_ocr_crops import (
    _brand_to_base_sid,
    _xyxy_overlap,
    load_5way_exclusions,
    resolve_data_path,
)
from training.datagen.synth.text_det_synth import (
    TILE_SIZE,
    _apply_vintage_scan_noise,
    _blend_patch,
    _boxes_overlap_any,
    _draw_capacitor,
    _draw_resistor,
    _draw_schematic_background,
    _draw_transistor,
    _extract_scaled_window_640,
    _generate_grid_offsets,
    _generate_one_synth_tile,
    _render_text_patch,
    _rotate_crop_and_labels,
    _write_yolo_sample,
    map_gemini_box_to_class_id,
)
from training.pipeline.utils import iou_xyxy as _iou_xyxy, sha256_file as _sha256_file

# Schematics empirically verified to use Pioneer vintage lowered-subscript RefDes typography
_SUBSCRIPT_SCHEMATICS = frozenset({
    "pioneer_sx550",
    "pioneer_sx626",
    "pioneer_sx750",
    "pioneer_sx780",
})

_RE_COMPACT_SUB_REFDES = re.compile(r"^(?:VR|R|C|Q|D|L|T|X|Z)\d{1,3}[A-Za-z]?$")
_RE_ELECTRONICS_SHORT = re.compile(
    r"^(?:[×xX]\s*\d+|\d+/\d+|[A-Z]{1,2}\s*CH|\([A-Z0-9,]+\)[x×]?\d*|[A-Z0-9-]{1,4}|[+-]?[A-Z]\d?|\d+(?:\.\d+)?\s*(?:MM|MHZ|KHZ|HZ|μH|MH|μF|PF|NF|MA|MV|V|K|M|W|Ω))$",
    re.IGNORECASE,
)


def _pixel_looks_like_lowered_subscript(gray: np.ndarray, xyxy: Tuple[float, float, float, float], is_vert: bool) -> bool:
    """Fast geometric fallback checking if prefix sits higher than right-side digits."""
    H, W = gray.shape[:2]
    x0 = max(0, int(math.floor(xyxy[0])))
    y0 = max(0, int(math.floor(xyxy[1])))
    x1 = min(W, int(math.ceil(xyxy[2])))
    y1 = min(H, int(math.ceil(xyxy[3])))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    crop = gray[y0:y1, x0:x1]
    if is_vert:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    ch, cw = crop.shape[:2]
    if ch < 8 or cw < 8:
        return False
    bg = float(np.percentile(crop, 90))
    thr = min(200, max(100, int(round(bg - 35))))
    ink = crop < thr
    # Compare vertical ink centroid of left 38% (prefix) vs right 55% (digits)
    left_ys = np.nonzero(ink[:, : max(2, int(round(cw * 0.38)))])[0]
    right_ys = np.nonzero(ink[:, int(round(cw * 0.42)) :])[0]
    if left_ys.size < 4 or right_ys.size < 4:
        return False
    drop = (float(np.mean(right_ys)) - float(np.mean(left_ys))) / float(max(1, ch))
    return drop >= 0.10


def map_t1000_text_to_class_id(
    text_rec: Dict[str, Any],
    xyxy: Tuple[float, float, float, float],
    schematic_id: str,
    gray: np.ndarray,
    yolo_sub_boxes: Sequence[Tuple[float, float, float, float]],
) -> int:
    """Map a `tiles_1000_gt` text entry cleanly to our 5-class YOLO-Text schema."""
    cat = str(text_rec.get("category") or "other").strip().lower()
    ori = str(text_rec.get("orientation") or "H").strip()
    text = str(text_rec.get("text") or "").strip()
    is_vert = ori in ("V-up", "V-down", "V", "V_DOWN")

    # Classify clear multi-word / prose banners tagged as 'other' -> text_prose
    if cat == "other" and not is_vert:
        if len(text) >= 5 and not any(ch.isdigit() for ch in text) and not _RE_ELECTRONICS_SHORT.fullmatch(text):
            return TEXT_PROSE_CLASS_ID
        if " " in text and len(text) >= 8 and not _RE_ELECTRONICS_SHORT.fullmatch(text):
            return TEXT_PROSE_CLASS_ID

    # Detect lowered subscripts on Pioneer subscript schematics
    if cat == "refdes" and schematic_id in _SUBSCRIPT_SCHEMATICS and _RE_COMPACT_SUB_REFDES.fullmatch(text):
        is_sub = any(_iou_xyxy(xyxy, sb) >= 0.35 for sb in yolo_sub_boxes)
        if not is_sub:
            is_sub = _pixel_looks_like_lowered_subscript(gray, xyxy, is_vert)
        if is_sub:
            return TEXT_SUB_V_CLASS_ID if is_vert else TEXT_SUB_H_CLASS_ID

    return TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID


def _draw_crystal_symbols(canvas: np.ndarray, rng: random.Random, count: int = 3) -> None:
    """Draw 2-pin quartz crystals & 3-pin ceramic filters (`Z101` / `CF101` / `F2+F3`) as background
    hard negatives so YOLO-Text NEVER fires `'1'` on crystal electrodes or `'MH'` across dual crystals."""
    h, w = canvas.shape[:2]
    ink = rng.randint(10, 48)
    col = (ink, ink, ink)
    for _ in range(count):
        cx = rng.randint(85, w - 85)
        cy = rng.randint(85, h - 85)
        lw = rng.choice([2, 3, 4])
        kind = rng.choice(["3pin_ceramic", "3pin_ceramic", "2pin_quartz", "yamaha_box_cf", "dual_quartz"])
        if kind == "3pin_ceramic":
            # Toshiba Z101 style: horizontal rectangle body, two top T-electrodes (left & right), bottom T-electrode to GND
            bw = rng.randint(52, 118)
            bh = rng.randint(16, 30)
            cv2.rectangle(canvas, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), col, lw)
            # Top-left & top-right electrode bars + leads
            gap = max(6, bh // 3)
            ex_l = cx - bw // 4
            ex_r = cx + bw // 4
            plate_half = max(10, bw // 5)
            for ex in (ex_l, ex_r):
                py = cy - bh // 2 - gap
                cv2.line(canvas, (ex - plate_half, py), (ex + plate_half, py), col, lw)
                cv2.line(canvas, (ex, py), (ex, py - rng.randint(18, 36)), col, lw)
            # Bottom center electrode + GND lead
            by = cy + bh // 2 + gap
            cv2.line(canvas, (cx - bw // 3, by), (cx + bw // 3, by), col, lw)
            cv2.line(canvas, (cx, by), (cx, by + rng.randint(24, 44)), col, lw)
        elif kind == "2pin_quartz":
            # Standard —|[ ]|— 2-pin crystal (H or V)
            bw = rng.randint(14, 28)
            bh = rng.randint(36, 68)
            gap = max(6, bw // 3)
            if rng.random() < 0.65:
                cv2.rectangle(canvas, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), col, lw)
                cv2.line(canvas, (cx - bw // 2 - gap, cy - bh // 2 + 4), (cx - bw // 2 - gap, cy + bh // 2 - 4), col, lw)
                cv2.line(canvas, (cx + bw // 2 + gap, cy - bh // 2 + 4), (cx + bw // 2 + gap, cy + bh // 2 - 4), col, lw)
                cv2.line(canvas, (cx - bw // 2 - gap - 22, cy), (cx - bw // 2 - gap, cy), col, lw)
                cv2.line(canvas, (cx + bw // 2 + gap, cy), (cx + bw // 2 + gap + 22, cy), col, lw)
            else:
                cv2.rectangle(canvas, (cx - bh // 2, cy - bw // 2), (cx + bh // 2, cy + bw // 2), col, lw)
                cv2.line(canvas, (cx - bh // 2 + 4, cy - bw // 2 - gap), (cx + bh // 2 - 4, cy - bw // 2 - gap), col, lw)
                cv2.line(canvas, (cx - bh // 2 + 4, cy + bw // 2 + gap), (cx + bh // 2 - 4, cy + bw // 2 + gap), col, lw)
        elif kind == "yamaha_box_cf":
            # Yamaha hollow-square 3-pin filter CF101..CF104
            sz = rng.randint(44, 72)
            cv2.rectangle(canvas, (cx - sz // 2, cy - sz // 2), (cx + sz // 2, cy + sz // 2), col, lw)
            cv2.line(canvas, (cx - sz // 2 - 22, cy), (cx - sz // 2, cy), col, lw)
            cv2.line(canvas, (cx + sz // 2, cy), (cx + sz // 2 + 22, cy), col, lw)
            cv2.line(canvas, (cx, cy + sz // 2), (cx, cy + sz // 2 + 24), col, lw)
        else:
            # Side-by-side dual quartz crystals (Pioneer F2+F3 style that previously triggered giant 'MH' FP!)
            bw, bh = rng.randint(14, 24), rng.randint(42, 74)
            step = bw + rng.randint(28, 48)
            for dx in (-step // 2, step // 2):
                x0 = cx + dx
                cv2.rectangle(canvas, (x0 - bw // 2, cy - bh // 2), (x0 + bw // 2, cy + bh // 2), col, lw)
                cv2.line(canvas, (x0 - bw // 2 - 7, cy - bh // 2 + 4), (x0 - bw // 2 - 7, cy + bh // 2 - 4), col, lw)
                cv2.line(canvas, (x0 + bw // 2 + 7, cy - bh // 2 + 4), (x0 + bw // 2 + 7, cy + bh // 2 - 4), col, lw)


def _draw_pink_halftone_region(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
) -> None:
    """Paint authentic Toshiba SA-725 pink/red halftone dot shading into `[x0:x1, y0:y1]`."""
    h, w = canvas.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return
    step = rng.randint(8, 13)
    rad = rng.choice([2, 2, 3])
    # Toshiba halftone dots: crimson/magenta-red on off-white paper (BGR)
    dot_col = (
        rng.randint(55, 135),
        rng.randint(35, 115),
        rng.randint(180, 238),
    )
    row_idx = 0
    for yy in range(y0 + step // 2, y1, step):
        x_off = (step // 2) if (row_idx % 2 == 1) else 0
        for xx in range(x0 + x_off, x1, step):
            jx = xx + rng.randint(-1, 1)
            jy = yy + rng.randint(-1, 1)
            if x0 <= jx < x1 and y0 <= jy < y1:
                cv2.circle(canvas, (jx, jy), rad, dot_col, -1, cv2.LINE_AA)
        row_idx += 1


def _draw_component_hard_negatives(canvas: np.ndarray, rng: random.Random, count: int = 8) -> None:
    """Draw dense unlabeled vintage circuit symbols (caps, polcaps w/ curved plate & '+',
    JFET/BJT circle transistors, vertical wire stubs, resistors) so YOLO-Text NEVER fires
    low-confidence text boxes on symbols and never erases C107/Q1/C5/C125."""
    h, w = canvas.shape[:2]
    ink = rng.randint(8, 48)
    col = (ink, ink, ink)
    for _ in range(count):
        cx = rng.randint(56, w - 56)
        cy = rng.randint(56, h - 56)
        lw = rng.choice([2, 3, 4])
        kind = rng.choice([
            "cap_h", "cap_v", "polcap_curved", "polcap_box",
            "jfet_circle", "bjt_circle", "res", "wire_stub",
        ])
        if kind == "cap_h":
            _draw_capacitor(canvas, cx, cy, horiz=True, plate_len=rng.randint(26, 46), lw=lw, col=col, pol=False)
        elif kind == "cap_v":
            _draw_capacitor(canvas, cx, cy, horiz=False, plate_len=rng.randint(26, 46), lw=lw, col=col, pol=False)
        elif kind == "polcap_box":
            _draw_capacitor(canvas, cx, cy, horiz=(rng.random() < 0.5), plate_len=rng.randint(28, 44), lw=lw, col=col, pol=True)
        elif kind == "polcap_curved":
            # Pioneer/Yamaha style curved bottom plate + straight top plate + small '+'
            plen = rng.randint(28, 44)
            half = plen // 2
            gap = max(7, plen // 4)
            cv2.line(canvas, (cx, cy - gap // 2 - 26), (cx, cy - gap // 2), col, lw)
            cv2.line(canvas, (cx, cy + gap // 2 + 4), (cx, cy + gap // 2 + 30), col, lw)
            cv2.line(canvas, (cx - half, cy - gap // 2), (cx + half, cy - gap // 2), col, max(lw, 2))
            cv2.ellipse(canvas, (cx, cy + gap // 2 + half), (half, half), 0, 215, 325, col, max(lw, 2), cv2.LINE_AA)
            px, py = cx - half + 5, cy - gap // 2 - 10
            cv2.line(canvas, (px - 4, py), (px + 4, py), col, 2)
            cv2.line(canvas, (px, py - 4), (px, py + 4), col, 2)
        elif kind == "jfet_circle":
            # Pioneer SX-550 JFET Q1 style (large circle + vertical channel bar + arrow + G/D/S leads)
            r = rng.randint(28, 46)
            cv2.circle(canvas, (cx, cy), r, col, lw, cv2.LINE_AA)
            bx = cx - r // 4
            cv2.line(canvas, (bx, cy - r // 2), (bx, cy + r // 2), col, max(lw, 2))
            cv2.line(canvas, (cx - r - 18, cy), (bx, cy), col, lw)
            cv2.line(canvas, (bx, cy - r // 3), (cx + r // 2, cy - r // 3), col, lw)
            cv2.line(canvas, (cx + r // 2, cy - r // 3), (cx + r // 2, cy - r - 16), col, lw)
            cv2.line(canvas, (bx, cy + r // 3), (cx + r // 2, cy + r // 3), col, lw)
            cv2.line(canvas, (cx + r // 2, cy + r // 3), (cx + r // 2, cy + r + 16), col, lw)
            # Small gate arrow inside circle
            cv2.arrowedLine(canvas, (cx - r + 4, cy), (bx - 2, cy), col, lw, tipLength=0.38)
        elif kind == "bjt_circle":
            _draw_transistor(canvas, cx, cy, r=rng.randint(26, 44), lw=lw, col=col)
        elif kind == "res":
            _draw_resistor(canvas, cx, cy, horiz=(rng.random() < 0.5), length=rng.randint(44, 72), lw=lw, col=col)
        else:
            # Thin vertical/horizontal wire stub with junction dot (previously misread as 'D7'/'1')
            length = rng.randint(48, 120)
            if rng.random() < 0.65:
                cv2.line(canvas, (cx, cy - length // 2), (cx, cy + length // 2), col, rng.choice([2, 3]))
                if rng.random() < 0.5:
                    cv2.circle(canvas, (cx, cy), rng.randint(4, 7), col, -1)
            else:
                cv2.line(canvas, (cx - length // 2, cy), (cx + length // 2, cy), col, rng.choice([2, 3]))


_GIANT_IC_PNS = [
    "μPC1161", "uPC1161", "μPC577H", "μPC1156H", "μPC30C", "μPC1028H",
    "HA11211", "HA1137", "HA1156", "HA1196", "HA1197", "HA11223",
    "STK-463", "STK-0050", "STK-0039", "RC4558P-L", "RC4558P", "RC4558",
    "TA7136P", "TA7317P", "TA7060P", "TA7061AP", "AN217P", "BA312",
    "PA3001", "PA1001", "PA3004", "LA1240", "LA3350", "TC4011BP", "SN76660N",
]


def _generate_giant_pink_ic_tile(args: Tuple[int, int]) -> Tuple[str, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    """
    Generate high-DPI Toshiba/vintage pink-halftone & white IC interior tiles where bold IC
    part numbers (`μPC1161`, `HA11211`, `STK-463`, `RC4558P-L`, etc.) span 35-72% of the
    640px patch width (72..126px tall, 200..470px wide!) on top of dense pink halftone dots.
    """
    idx, seed = args
    rng = random.Random(seed)
    base_v = rng.randint(238, 255)
    canvas = np.full(
        (TILE_SIZE, TILE_SIZE, 3),
        (base_v - rng.randint(0, 5), base_v - rng.randint(0, 3), base_v),
        dtype=np.uint8,
    )
    ink = rng.randint(8, 38)
    col = (ink, ink, ink)

    use_pink = rng.random() < 0.72
    if use_pink:
        if rng.random() < 0.60:
            # Full-tile pink halftone IC interior (like Toshiba SA-725 Q201 uPC1161 / Q103 HA11211)
            _draw_pink_halftone_region(canvas, 0, 0, TILE_SIZE, TILE_SIZE, rng)
        else:
            # Large pink-shaded IC box with thick black outline + external wires
            bx0 = rng.randint(10, 90)
            by0 = rng.randint(20, 120)
            bx1 = rng.randint(TILE_SIZE - 90, TILE_SIZE - 10)
            by1 = rng.randint(TILE_SIZE - 120, TILE_SIZE - 20)
            _draw_pink_halftone_region(canvas, bx0, by0, bx1, by1, rng)
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), col, rng.choice([3, 4, 5]))
            # Pin stub lines along top/bottom of IC box
            for px in range(bx0 + 36, bx1 - 24, rng.randint(52, 84)):
                cv2.line(canvas, (px, max(0, by0 - 45)), (px, by0), col, rng.choice([2, 3]))
                cv2.line(canvas, (px, by1), (px, min(TILE_SIZE - 1, by1 + 45)), col, rng.choice([2, 3]))
    else:
        _draw_schematic_background(canvas, rng.choice(["toshiba", "pioneer", "yamaha"]), rng, heavy_symbols=False)

    labels: List[Tuple[int, int, int, int, int]] = []
    placed: List[Tuple[int, int, int, int]] = []

    # 1. Giant IC part number (72..126px font -> 200..470px wide!)
    pn = rng.choice(_GIANT_IC_PNS)
    fpx_pn = rng.randint(72, 124)
    rendered = _render_text_patch(pn, fpx_pn, bold=True, color_bgr=col, rotate_mode="H", rng=rng)
    if rendered is not None:
        pbgr, am = rendered
        ph, pw = am.shape[:2]
        if pw > TILE_SIZE - 24:
            scale = (TILE_SIZE - 28) / float(pw)
            nw, nh = max(24, int(round(pw * scale))), max(20, int(round(ph * scale)))
            pbgr = cv2.resize(pbgr, (nw, nh), interpolation=cv2.INTER_AREA)
            am = cv2.resize(am, (nw, nh), interpolation=cv2.INTER_AREA)
            ph, pw = nh, nw
        rx = rng.randint(12, max(12, TILE_SIZE - pw - 12))
        ry = rng.randint(40, max(40, TILE_SIZE - ph - 40))
        bb = _blend_patch(canvas, pbgr, am, rx, ry)
        if bb:
            labels.append((TEXT_H_CLASS_ID, *bb))
            placed.append(bb)

    # 2. Companion giant IC RefDes (`Q201`, `Q103`, `Q501`, `IC101`) beside or above PN
    ref = rng.choice(["Q103", "Q201", "Q301", "Q401", "Q501", "Q501-1", "Q501-2", "IC101", "IC201", "IC1"])
    fpx_ref = rng.randint(66, 114)
    r_ref = _render_text_patch(ref, fpx_ref, bold=True, color_bgr=col, rotate_mode="H", rng=rng)
    if r_ref is not None:
        pbgr, am = r_ref
        ph, pw = am.shape[:2]
        if pw < TILE_SIZE - 20 and ph < TILE_SIZE - 20:
            for _ in range(25):
                rx = rng.randint(10, TILE_SIZE - pw - 10)
                ry = rng.randint(12, TILE_SIZE - ph - 12)
                cand = (rx, ry, rx + pw, ry + ph)
                if not _boxes_overlap_any(cand, placed, margin=10):
                    bb = _blend_patch(canvas, pbgr, am, rx, ry)
                    if bb:
                        labels.append((TEXT_H_CLASS_ID, *bb))
                        placed.append(bb)
                    break

    # 3. Optional medium/small pin digits (`1..16`) or secondary labels
    for tok in [str(rng.randint(1, 16)) for _ in range(rng.randint(2, 5))] + [rng.choice(["R101", "C201", "10.7MM", "1K", "6.8K", "+B", "GND"])]:
        fpx = rng.randint(28, 56) if len(tok) <= 2 else rng.randint(44, 76)
        r_tok = _render_text_patch(tok, fpx, bold=(rng.random() < 0.6), color_bgr=col, rotate_mode="H", rng=rng)
        if r_tok is None:
            continue
        pbgr, am = r_tok
        ph, pw = am.shape[:2]
        if pw >= TILE_SIZE - 16 or ph >= TILE_SIZE - 16:
            continue
        for _ in range(18):
            rx = rng.randint(8, TILE_SIZE - pw - 8)
            ry = rng.randint(8, TILE_SIZE - ph - 8)
            cand = (rx, ry, rx + pw, ry + ph)
            if not _boxes_overlap_any(cand, placed, margin=8):
                bb = _blend_patch(canvas, pbgr, am, rx, ry)
                if bb:
                    labels.append((TEXT_H_CLASS_ID, *bb))
                    placed.append(bb)
                break

    canvas = _apply_vintage_scan_noise(canvas, rng)
    return (f"synth_pinkic_{idx:05d}", canvas, labels)


def _generate_large_scale_crystal_tile(args: Tuple[int, int]) -> Tuple[str, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    """
    Generate tight high-DPI zoomed `640x640` schematic tiles (like a `630x760px` user crop around
    Toshiba `Z101` / `10.7MM` / `R101`!) where text spans 20-52% of tile width (48..92px tall),
    sometimes sits right at the top image edge (`y=2..24px`) above a red halftone signal ribbon
    and 3-pin crystal filter symbols!
    """
    idx, seed = args
    rng = random.Random(seed)
    base_v = rng.randint(234, 255)
    canvas = np.full((TILE_SIZE, TILE_SIZE, 3), (base_v - rng.randint(0, 6), base_v - rng.randint(0, 3), base_v), dtype=np.uint8)
    _draw_schematic_background(canvas, "toshiba", rng, heavy_symbols=False)
    # 40% chance of a Toshiba red/pink halftone signal ribbon across the tile
    if rng.random() < 0.40:
        ry_band = rng.randint(120, 320)
        _draw_pink_halftone_region(canvas, 0, ry_band, TILE_SIZE, ry_band + rng.randint(22, 42), rng)
    _draw_crystal_symbols(canvas, rng, count=rng.randint(2, 4))

    ink = rng.randint(10, 42)
    col = (ink, ink, ink)
    labels: List[Tuple[int, int, int, int, int]] = []
    placed: List[Tuple[int, int, int, int]] = []

    tokens = [
        rng.choice(["10.7MM", "10.7MHZ", "10.7 MM", "455KHZ", "455K", "3.58MHZ", "CF-10M-12", "10.7M"]),
        rng.choice(["Z101", "Z102", "Z201", "CF101", "CF103", "CF104", "X101", "F1", "F2", "F3"]),
        rng.choice(["R101", "R102", "R103", "R104", "C103", "C106", "Q101", "L101", "R313", "IC01"]),
        rng.choice(["1K", "6.8K", "4.7K", "0.047", "22K", "3300P", "4700P", "100/6.3", "4.7/25", "560μ"]),
        rng.choice(["2SC1815", "HA11211", "TA7136P", "1S1555", "2SC734", "RC4558P", "μPC1161", "μPC577H"]),
        str(rng.randint(1, 20)),
        str(rng.randint(1, 16)),
    ]
    for ti_tok, tok in enumerate(tokens):
        fpx = rng.randint(48, 92) if len(tok) >= 2 else rng.randint(24, 52)
        rot = "V" if (len(tok) <= 6 and rng.random() < 0.20) else "H"
        cid = TEXT_V_CLASS_ID if rot == "V" else TEXT_H_CLASS_ID
        rendered = _render_text_patch(tok, fpx, bold=(rng.random() < 0.55), color_bgr=col, rotate_mode=rot, rng=rng)
        if rendered is None:
            continue
        pbgr, am = rendered
        ph, pw = am.shape[:2]
        if pw >= TILE_SIZE - 16 or ph >= TILE_SIZE - 16:
            continue
        for _ in range(20):
            rx = rng.randint(4, TILE_SIZE - pw - 4)
            # Frequently place R101/Z101 right near top border (matching user screenshot!)
            if ti_tok in (1, 2) and rng.random() < 0.45:
                ry = rng.randint(2, min(28, TILE_SIZE - ph - 4))
            else:
                ry = rng.randint(8, TILE_SIZE - ph - 8)
            cand = (rx, ry, rx + pw, ry + ph)
            if not _boxes_overlap_any(cand, placed, margin=4):
                bb = _blend_patch(canvas, pbgr, am, rx, ry)
                if bb:
                    labels.append((cid, *bb))
                    placed.append(bb)
                break
    canvas = _apply_vintage_scan_noise(canvas, rng)
    return (f"synth_bigxtal_{idx:05d}", canvas, labels)


def _generate_one_synth_tile_v3(args: Tuple[int, int, str]) -> Tuple[str, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    stem, img, labels = _generate_one_synth_tile(args)
    idx, seed, mode = args
    rng = random.Random(seed + 55555)
    # Inject dense unlabeled component hard negatives (caps, curved polcaps, JFET/BJT circles,
    # wire stubs, 2-pin & 3-pin crystals) into empty hard negatives so YOLO-Text NEVER erases symbols!
    if mode == "empty_circuit_hn":
        _draw_component_hard_negatives(img, rng, count=rng.randint(7, 13))
        _draw_crystal_symbols(img, rng, count=rng.randint(2, 4))
    elif mode != "prose_banner_table" and (seed % 3 == 0):
        _draw_crystal_symbols(img, rng, count=rng.randint(1, 2))
    return stem, img, labels


def _make_synth_specs(n: int, seed_base: int) -> List[Tuple[int, int, str]]:
    modes_weights = [
        ("empty_circuit_hn", 0.30),
        ("prose_banner_table", 0.24),
        ("dense_sub", 0.16),
        ("pioneer", 0.10),
        ("yamaha", 0.10),
        ("toshiba", 0.10),
    ]
    modes = [m for m, _ in modes_weights]
    weights = [w for _, w in modes_weights]
    lrng = random.Random(seed_base)
    return [(i, seed_base + i * 31 + 7, lrng.choices(modes, weights=weights, k=1)[0]) for i in range(n)]


def _generate_synth_text_splits(
    args: argparse.Namespace,
    img_train: Path,
    lbl_train: Path,
    img_val: Path,
    lbl_val: Path,
    train_cls_counts: Counter,
    val_cls_counts: Counter,
) -> Dict[str, int]:
    """Generate all synthetic train/val text detection tiles in parallel."""
    n_big_xtal = max(250, args.synth_train // 5)
    n_pink_ic = max(400, int(round(args.synth_train * 0.32)))
    n_pink_ic_val = 25
    print(
        f"[BuildTextDetV3] Generating {args.synth_train} base + {n_big_xtal} large-scale crystal + "
        f"{n_pink_ic} giant pink-halftone IC train + {args.synth_val + n_pink_ic_val} val synthetic tiles "
        f"({args.workers} workers)...",
        flush=True,
    )
    synth_tr_boxes = 0
    synth_va_boxes = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for stem, img_bgr, raw_boxes in ex.map(_generate_one_synth_tile_v3, _make_synth_specs(args.synth_train, args.seed * 1000)):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_tr_boxes += _write_yolo_sample(img_train, lbl_train, stem, img_bgr, fboxes, train_cls_counts)
        for stem, img_bgr, raw_boxes in ex.map(_generate_large_scale_crystal_tile, [(i, args.seed * 1000 + 77777 + i * 29) for i in range(n_big_xtal)]):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_tr_boxes += _write_yolo_sample(img_train, lbl_train, stem, img_bgr, fboxes, train_cls_counts)
        for stem, img_bgr, raw_boxes in ex.map(_generate_giant_pink_ic_tile, [(i, args.seed * 1000 + 133337 + i * 37) for i in range(n_pink_ic)]):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_tr_boxes += _write_yolo_sample(img_train, lbl_train, stem, img_bgr, fboxes, train_cls_counts)
        for stem, img_bgr, raw_boxes in ex.map(_generate_one_synth_tile_v3, _make_synth_specs(args.synth_val, args.seed * 1000 + 99999)):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_va_boxes += _write_yolo_sample(img_val, lbl_val, f"val_{stem}", img_bgr, fboxes, val_cls_counts)
        for stem, img_bgr, raw_boxes in ex.map(_generate_giant_pink_ic_tile, [(i, args.seed * 1000 + 299999 + i * 41) for i in range(n_pink_ic_val)]):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_va_boxes += _write_yolo_sample(img_val, lbl_val, f"val_{stem}", img_bgr, fboxes, val_cls_counts)

    synth_tr_imgs = args.synth_train + n_big_xtal + n_pink_ic
    synth_va_imgs = args.synth_val + n_pink_ic_val
    print(
        f"[BuildTextDetV3] Synthetic done: train={synth_tr_imgs} ({synth_tr_boxes} boxes), "
        f"val={synth_va_imgs} ({synth_va_boxes} boxes)",
        flush=True,
    )
    return {
        "synth_train_images": synth_tr_imgs,
        "synth_train_boxes": synth_tr_boxes,
        "synth_val_images": synth_va_imgs,
        "synth_val_boxes": synth_va_boxes,
    }


def _collect_t1000_gt_boxes(
    img_bgr: np.ndarray,
    gray: np.ndarray,
    raw_texts: Sequence[Dict[str, Any]],
    sid: str,
    sub_tagger: Optional[YoloTextDetector],
) -> Tuple[List[Tuple[int, float, float, float, float]], List[Tuple[int, float, float, float, float]]]:
    """Map `tiles_1000_gt` text annotations to 5-class YOLO boxes (plus hard anchor subset)."""
    ih, iw = img_bgr.shape[:2]
    yolo_sub_boxes: List[Tuple[float, float, float, float]] = []
    if sub_tagger is not None and sid in _SUBSCRIPT_SCHEMATICS:
        for d in sub_tagger.detect(img_bgr, conf_thresh=0.25, include_prose=False):
            if d.is_subscript:
                yolo_sub_boxes.append(tuple(float(v) for v in d.xyxy))

    gt_boxes: List[Tuple[int, float, float, float, float]] = []
    net_or_short_boxes: List[Tuple[int, float, float, float, float]] = []
    for x in raw_texts:
        bn = x.get("bbox_norm")
        if not bn or len(bn) != 4:
            continue
        bx0, by0, bx1, by1 = float(bn[0]) * iw, float(bn[1]) * ih, float(bn[2]) * iw, float(bn[3]) * ih
        x0, y0, x1, y1 = min(bx0, bx1), min(by0, by1), max(bx0, bx1), max(by0, by1)
        if (x1 - x0) < 4.0 or (y1 - y0) < 4.0:
            continue
        cid = map_t1000_text_to_class_id(x, (x0, y0, x1, y1), sid, gray, yolo_sub_boxes)
        box_t = (cid, x0, y0, x1, y1)
        gt_boxes.append(box_t)
        if x.get("category") in ("net-label", "part_number", "voltage") or cid in (TEXT_SUB_H_CLASS_ID, TEXT_SUB_V_CLASS_ID):
            net_or_short_boxes.append(box_t)
    return gt_boxes, net_or_short_boxes


def _window_overlaps_any(
    is_train: bool,
    nxy: Optional[Sequence[int]],
    sid_excls: Sequence[Tuple[int, int, int, int]],
    wx0: int,
    wy0: int,
    win_w: int,
    win_h: int,
) -> bool:
    if not is_train or not nxy or not sid_excls:
        return False
    abs_w = (int(nxy[0]) + wx0, int(nxy[1]) + wy0, int(nxy[0]) + wx0 + win_w, int(nxy[1]) + wy0 + win_h)
    return any(_xyxy_overlap(abs_w, er, margin=24) for er in sid_excls)


def _emit_t1000_tile_crops(
    ti: int,
    tid: str,
    sid: str,
    brand: str,
    is_train: bool,
    nxy: Optional[Sequence[int]],
    sid_excls: Sequence[Tuple[int, int, int, int]],
    img_bgr: np.ndarray,
    paper_val: int,
    gt_boxes: List[Tuple[int, float, float, float, float]],
    net_or_short_boxes: List[Tuple[int, float, float, float, float]],
    has_crystal: bool,
    target_img_dir: Path,
    target_lbl_dir: Path,
    target_cnt: Counter,
    t1000_stats: Counter,
    rng: random.Random,
) -> Tuple[int, int]:
    """Emit grid, coarse overview, and multi-scale anchor crops for one `tiles_1000_gt` tile."""
    ih, iw = img_bgr.shape[:2]
    crops = boxes = 0

    for ri, y0 in enumerate(_generate_grid_offsets(ih, TILE_SIZE, overlap=192)):
        for ci, x0 in enumerate(_generate_grid_offsets(iw, TILE_SIZE, overlap=192)):
            if _window_overlaps_any(is_train, nxy, sid_excls, x0, y0, TILE_SIZE, TILE_SIZE):
                t1000_stats["skipped_window_overlap"] += 1
                continue
            c_img, c_boxes = _extract_scaled_window_640(img_bgr, gt_boxes, x0, y0, TILE_SIZE, TILE_SIZE, paper_val=paper_val)
            if not c_boxes:
                continue
            stem = f"t1000_{tid}_g{ri}_{ci}"
            boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, stem, c_img, c_boxes, target_cnt)
            crops += 1
            if is_train and (sid in _SUBSCRIPT_SCHEMATICS or (ri + ci + ti) % 4 == 0):
                deg = 90 if (ri + ci) % 2 == 0 else 270
                r_img, r_boxes = _rotate_crop_and_labels(c_img, c_boxes, deg)
                boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, f"{stem}_r{deg}", r_img, r_boxes, target_cnt)
                crops += 1

    if max(iw, ih) >= 1000 and not _window_overlaps_any(is_train, nxy, sid_excls, 0, 0, iw, ih):
        if (not is_train) or (brand == "toshiba") or (ti % 3 == 0):
            ov_img, ov_boxes = _extract_scaled_window_640(img_bgr, gt_boxes, 0, 0, iw, ih, paper_val=paper_val)
            if ov_boxes:
                boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, f"t1000_{tid}_ov", ov_img, ov_boxes, target_cnt)
                crops += 1

    if is_train:
        n_ms = 3 if has_crystal else (2 if (brand == "toshiba" or sid in ("pioneer_sx750", "pioneer_sx727", "yamaha_cr800", "yamaha_cr600")) else 1)
        for k in range(n_ms):
            if brand == "toshiba":
                win_sz = rng.randint(480, min(max(iw, ih), 1200))
            elif brand == "yamaha":
                win_sz = rng.randint(420, min(max(iw, ih), 780))
            else:
                win_sz = rng.randint(460, min(max(iw, ih), 860))
            win_w, win_h = min(iw, win_sz), min(ih, win_sz)
            anc = rng.choice(net_or_short_boxes if (net_or_short_boxes and rng.random() < 0.70) else gt_boxes)
            acx, acy = 0.5 * (anc[1] + anc[3]), 0.5 * (anc[2] + anc[4])
            wx0 = max(0, min(max(0, iw - win_w), int(round(acx - rng.uniform(0.20, 0.80) * win_w))))
            wy0 = max(0, min(max(0, ih - win_h), int(round(acy - rng.uniform(0.20, 0.80) * win_h))))
            if _window_overlaps_any(is_train, nxy, sid_excls, wx0, wy0, win_w, win_h):
                t1000_stats["skipped_window_overlap"] += 1
                continue
            c_img, c_boxes = _extract_scaled_window_640(img_bgr, gt_boxes, wx0, wy0, win_w, win_h, paper_val=paper_val)
            if not c_boxes:
                continue
            if rng.random() < 0.30:
                c_img, c_boxes = _rotate_crop_and_labels(c_img, c_boxes, rng.choice([90, 270]))
            if rng.random() < 0.25:
                c_img = _apply_vintage_scan_noise(c_img, rng)
            boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, f"t1000_{tid}_ms{k}", c_img, c_boxes, target_cnt)
            crops += 1
    return crops, boxes


def _ingest_tiles_1000_text(
    img_train: Path,
    lbl_train: Path,
    img_val: Path,
    lbl_val: Path,
    excl_ids: Set[str],
    excl_xyxy_by_sid: Dict[str, List[Tuple[int, int, int, int]]],
    train_cls_counts: Counter,
    val_cls_counts: Counter,
    rng: random.Random,
    t0: float,
) -> Dict[str, Any]:
    """Ingest audited `tiles_1000_gt` train/val tiles into YOLO-Text crops."""
    sub_tagger = YoloTextDetector() if YoloTextDetector().is_available() else None
    t1000_man_p = resolve_data_path("training/sources/tile_labels/manifest.json")
    assert t1000_man_p is not None, "training/sources/tile_labels/manifest.json not found!"
    t1000_tiles = json.loads(t1000_man_p.read_text(encoding="utf-8"))["tiles"]

    tr_crops = tr_boxes = va_crops = va_boxes = 0
    t1000_stats: Counter = Counter()

    for ti, t in enumerate(t1000_tiles):
        sp = str(t.get("split") or "")
        if sp == "eval":
            t1000_stats["skipped_eval_split"] += 1
            continue
        is_train = (sp == "train")
        tid, sid, brand = str(t["tile_id"]), str(t["schematic_id"]), str(t["brand"]).lower()
        if is_train and tid in excl_ids:
            t1000_stats["skipped_train_excl_id"] += 1
            continue

        img_p, lbl_p = resolve_data_path(t["image_path"]), resolve_data_path(t["label_path"])
        if img_p is None or lbl_p is None:
            continue
        img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            continue
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        paper_val = int(np.clip(round(float(np.percentile(gray[::4, ::4], 90))), 225, 255))

        raw_lbl = json.loads(lbl_p.read_text(encoding="utf-8"))
        raw_texts = raw_lbl.get("texts", [])
        if not raw_texts:
            continue
        gt_boxes, net_or_short_boxes = _collect_t1000_gt_boxes(img_bgr, gray, raw_texts, sid, sub_tagger)
        if not gt_boxes:
            continue

        nc, nb = _emit_t1000_tile_crops(
            ti, tid, sid, brand, is_train, t.get("native_xyxy"),
            excl_xyxy_by_sid.get(sid, []) if is_train else [],
            img_bgr, paper_val, gt_boxes, net_or_short_boxes,
            any(c.get("type") == "crystal" for c in raw_lbl.get("components", [])),
            img_train if is_train else img_val,
            lbl_train if is_train else lbl_val,
            train_cls_counts if is_train else val_cls_counts,
            t1000_stats, rng,
        )
        if is_train:
            tr_crops += nc
            tr_boxes += nb
        else:
            va_crops += nc
            va_boxes += nb

        t1000_stats[f"tiles_{sp}"] += 1
        if (ti + 1) % 150 == 0 or (ti + 1) == len(t1000_tiles):
            print(f"  [t1000 {ti+1}/{len(t1000_tiles)}] tr_crops={tr_crops} va_crops={va_crops} ({time.perf_counter()-t0:.1f}s)", flush=True)

    return {
        "t1000_train_crops": tr_crops,
        "t1000_train_boxes": tr_boxes,
        "t1000_val_crops": va_crops,
        "t1000_val_boxes": va_boxes,
        "t1000_stats": dict(t1000_stats),
    }


def _load_multi_brand_rects() -> Dict[str, Tuple[str, Tuple[int, int, int, int]]]:
    mb_rects: Dict[str, Tuple[str, Tuple[int, int, int, int]]] = {}
    mb_p = resolve_data_path("training/multi_brand_tiles/manifest.json")
    if not mb_p:
        return mb_rects
    for mt in json.loads(mb_p.read_text(encoding="utf-8")).get("tiles", []):
        mtid = str(mt.get("tile_id") or "")
        if mtid and all(k in mt for k in ("x", "y", "w", "h")):
            mb_rects[mtid] = (
                _brand_to_base_sid(str(mt.get("brand") or "")),
                (int(mt["x"]), int(mt["y"]), int(mt["x"]) + int(mt["w"]), int(mt["y"]) + int(mt["h"])),
            )
    return mb_rects


def _emit_gemini_tile_crops(
    tid: str,
    sid: str,
    img_bgr: np.ndarray,
    pboxes: List[Tuple[int, float, float, float, float]],
    img_train: Path,
    lbl_train: Path,
    train_cls_counts: Counter,
    rng: random.Random,
) -> Tuple[int, int]:
    """Emit native grid, subscript/prose rotations, and Toshiba/Pioneer zoom crops for one Gemini tile."""
    ih, iw = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    paper_val = int(np.clip(round(float(np.percentile(gray[::4, ::4], 90))), 225, 255))
    crops = boxes = 0

    for ri, y0 in enumerate(_generate_grid_offsets(ih, TILE_SIZE, overlap=192)):
        for ci, x0 in enumerate(_generate_grid_offsets(iw, TILE_SIZE, overlap=192)):
            c_img, c_boxes = _extract_scaled_window_640(img_bgr, pboxes, x0, y0, TILE_SIZE, TILE_SIZE, paper_val=paper_val)
            if not c_boxes:
                continue
            stem = f"gem_{tid}_g{ri}_{ci}"
            boxes += _write_yolo_sample(img_train, lbl_train, stem, c_img, c_boxes, train_cls_counts)
            crops += 1
            if any(c in (TEXT_SUB_H_CLASS_ID, TEXT_SUB_V_CLASS_ID, TEXT_PROSE_CLASS_ID) for c, *_ in c_boxes):
                for deg in (90, 270):
                    r_img, r_boxes = _rotate_crop_and_labels(c_img, c_boxes, deg)
                    boxes += _write_yolo_sample(img_train, lbl_train, f"{stem}_r{deg}", r_img, r_boxes, train_cls_counts)
                    crops += 1

    if sid in ("toshiba_sa725", "pioneer_sx550"):
        for zk in range(3):
            win_sz = rng.randint(440, min(max(iw, ih), 760))
            win_w, win_h = min(iw, win_sz), min(ih, win_sz)
            anc = rng.choice(pboxes)
            acx, acy = 0.5 * (anc[1] + anc[3]), 0.5 * (anc[2] + anc[4])
            wx0 = max(0, min(max(0, iw - win_w), int(round(acx - rng.uniform(0.25, 0.75) * win_w))))
            wy0 = max(0, min(max(0, ih - win_h), int(round(acy - rng.uniform(0.25, 0.75) * win_h))))
            z_img, z_boxes = _extract_scaled_window_640(img_bgr, pboxes, wx0, wy0, win_w, win_h, paper_val=paper_val)
            if z_boxes:
                boxes += _write_yolo_sample(img_train, lbl_train, f"gem_{tid}_zm{zk}", z_img, z_boxes, train_cls_counts)
                crops += 1
    return crops, boxes


def _ingest_gemini_ocr_text(
    img_train: Path,
    lbl_train: Path,
    excl_ids: Set[str],
    excl_shas: Set[str],
    excl_xyxy_by_sid: Dict[str, List[Tuple[int, int, int, int]]],
    train_cls_counts: Counter,
    rng: random.Random,
) -> Dict[str, int]:
    """Ingest leak-free real `gemini_ocr_dataset` train tiles."""
    gem_dir = resolve_data_path("training/sources/ocr_labels")
    gem_tr_crops = gem_tr_boxes = gem_skipped = 0
    if not (gem_dir and (gem_dir / "manifest.json").exists()):
        return {"gemini_train_crops": 0, "gemini_train_boxes": 0, "gemini_skipped": 0}

    mb_rects = _load_multi_brand_rects()
    gm = json.loads((gem_dir / "manifest.json").read_text(encoding="utf-8"))
    for entry in gm.get("tiles", []):
        tid = str(entry.get("tile_id") or "")
        if str(entry.get("split") or "train").lower() == "val" or tid in excl_ids:
            gem_skipped += 1
            continue
        ann_p = resolve_data_path(str(entry.get("annotation_path") or f"training/sources/ocr_labels/tiles/{tid}.json"))
        if ann_p is None:
            continue
        raw = json.loads(ann_p.read_text(encoding="utf-8"))
        if str(raw.get("split") or "train").lower() == "val":
            gem_skipped += 1
            continue
        img_p = resolve_data_path(str(raw.get("image_path") or entry.get("image_path") or ""))
        if img_p is None or _sha256_file(img_p) in excl_shas:
            gem_skipped += 1
            continue

        sid = _brand_to_base_sid(str(raw.get("brand") or entry.get("brand") or "unknown"))
        p_xyxy: Optional[Tuple[int, int, int, int]] = None
        if tid in mb_rects:
            sid, p_xyxy = mb_rects[tid]
        elif isinstance(raw.get("parent_bbox"), (list, tuple)) and len(raw["parent_bbox"]) == 4:
            pb = raw["parent_bbox"]
            p_xyxy = (int(pb[0]), int(pb[1]), int(pb[0]) + int(pb[2]), int(pb[1]) + int(pb[3]))
        if p_xyxy is not None and sid in excl_xyxy_by_sid:
            if any(_xyxy_overlap(p_xyxy, er, margin=24) for er in excl_xyxy_by_sid[sid]):
                gem_skipped += 1
                continue

        img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        pboxes = [
            (map_gemini_box_to_class_id(b), float(b["bbox"][0]), float(b["bbox"][1]),
             float(b["bbox"][0]) + float(b["bbox"][2]), float(b["bbox"][1]) + float(b["bbox"][3]))
            for b in raw.get("boxes", [])
            if isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) == 4
            and float(b["bbox"][2]) >= 4 and float(b["bbox"][3]) >= 4
        ]
        if not pboxes:
            continue
        nc, nb = _emit_gemini_tile_crops(tid, sid, img_bgr, pboxes, img_train, lbl_train, train_cls_counts, rng)
        gem_tr_crops += nc
        gem_tr_boxes += nb

    print(f"[BuildTextDetV3] Leak-free gemini_ocr_dataset: crops={gem_tr_crops} ({gem_tr_boxes} boxes, skipped_leak_or_val={gem_skipped})", flush=True)
    return {"gemini_train_crops": gem_tr_crops, "gemini_train_boxes": gem_tr_boxes, "gemini_skipped": gem_skipped}


def build_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    rng = random.Random(args.seed)

    if out_dir.exists() and not args.keep_existing:
        shutil.rmtree(out_dir)
    img_train, img_val = out_dir / "images" / "train", out_dir / "images" / "val"
    lbl_train, lbl_val = out_dir / "labels" / "train", out_dir / "labels" / "val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    train_cls_counts: Counter = Counter()
    val_cls_counts: Counter = Counter()
    exclusions = load_5way_exclusions()
    excl_ids: Set[str] = exclusions["excl_ids"]
    excl_shas: Set[str] = exclusions["excl_shas"]
    excl_xyxy_by_sid: Dict[str, List[Tuple[int, int, int, int]]] = exclusions["excl_xyxy_by_sid"]
    print(
        f"[BuildTextDetV3] Loaded 5-way exclusions: {len(excl_ids)} tile IDs, "
        f"{len(excl_shas)} SHA-256s, {sum(len(v) for v in excl_xyxy_by_sid.values())} parent-sheet rects.",
        flush=True,
    )

    synth_res = _generate_synth_text_splits(args, img_train, lbl_train, img_val, lbl_val, train_cls_counts, val_cls_counts)
    t1000_res = _ingest_tiles_1000_text(
        img_train, lbl_train, img_val, lbl_val, excl_ids, excl_xyxy_by_sid, train_cls_counts, val_cls_counts, rng, t0
    )
    gem_res = _ingest_gemini_ocr_text(img_train, lbl_train, excl_ids, excl_shas, excl_xyxy_by_sid, train_cls_counts, rng)

    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {NUM_TEXT_CLASSES}",
        "names:",
        *[f"  {cid}: {cname}" for cid, cname in enumerate(TEXT_CLASS_NAMES)],
    ]
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "train_images_total": synth_res["synth_train_images"] + t1000_res["t1000_train_crops"] + gem_res["gemini_train_crops"],
        "val_images_total": synth_res["synth_val_images"] + t1000_res["t1000_val_crops"],
        **synth_res,
        **t1000_res,
        **gem_res,
        "train_class_counts": {TEXT_CLASS_NAMES[k]: int(train_cls_counts.get(k, 0)) for k in range(NUM_TEXT_CLASSES)},
        "val_class_counts": {TEXT_CLASS_NAMES[k]: int(val_cls_counts.get(k, 0)) for k in range(NUM_TEXT_CLASSES)},
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free YOLOv11n-Text v3 dataset.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "training" / "scratch" / "text_boxes")
    ap.add_argument("--synth-train", type=int, default=1400)
    ap.add_argument("--synth-val", type=int, default=80)
    ap.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4))))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--keep-existing", action="store_true")
    args = ap.parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()
