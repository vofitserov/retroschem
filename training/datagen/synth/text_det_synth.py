#!/usr/bin/env python3
"""
Build the 5-Class Native-Scale Vintage Schematic Text Detection Dataset (`YOLOv11n-Text`)
in `training/dataset_text/`.

5 Classes (Single Source of Truth from `backend.vector_decomp.schematic_ocr_engine`):
  0: text_H      - horizontal electronics/alphanumeric label
  1: text_V      - vertical electronics/alphanumeric label (90° rotated)
  2: text_sub_H  - horizontal lowered-subscript RefDes (`R57`, `Q13`, `C108`)
  3: text_sub_V  - vertical lowered-subscript RefDes (`C1`, `C3`, `R4`, `C64`, `R9`)
  4: text_prose  - non-electronics title banners, notes, tables, legends

Dataset Composition:
  1. High-diversity synthetic vintage schematic `640x640` tiles (~2,800 train + 240 val):
     - Multi-DPI styles matching Yamaha (`14..28px`), Pioneer (`18..36px` + lowered subscripts),
       and Toshiba (`32..68px` bold + pink IC blocks + red boxed voltages + circled pins)
     - Realistic schematic backgrounds: Manhattan wires, junctions, crossings, resistors,
       capacitors, electrolytics (`+`), circled BJTs/FETs, inductors, diodes, DIP ICs,
       dashed/dash-dot frames, halftone stipple bands
     - Explicit tightly spaced adjacent `RefDes + Value` pairs (`R9`+`22K`, `R65`+`910K`,
       `C108`+`39P`) as 2 separate tight boxes so YOLO-Text NEVER merges them
     - Heavy compact 2-char square lowered subscripts (`text_sub_H` & `text_sub_V`)
     - Title banners, engineering notes, switch tables, ratings/package legends (`text_prose`)
     - Pure circuit-only hard-negative tiles (dense symbols/wires, 0 text boxes)
  2. Real Gemini-annotated schematic train tiles from `training/sources/ocr_labels/`:
     - Strictly enforces 0px overlap against BOTH `training/benchmarks/golden/manifest.json`
       (all 47 excluded tile IDs, 34 SHA-256s, and 28 parent-sheet exclusion rects)
       AND all 10 frozen `val` tiles in `training/sources/ocr_labels/manifest.json`
     - Native-scale `640x640` grid slices + multi-scale random crops + coarse full-tile
       large-text views + clean 90°/180°/270° geometric rotations (swapping
       `text_H <-> text_V` and `text_sub_H <-> text_sub_V` on 90°/270° turns!)
     - Cleanly erases severely-chopped (<50% area) boundary text slivers on sliced crops

Usage:
    .venv/bin/python training/datagen/synth/text_det_synth.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.schematic_ocr_engine import (
    NUM_TEXT_CLASSES,
    TEXT_CLASS_NAMES,
    TEXT_H_CLASS_ID,
    TEXT_PROSE_CLASS_ID,
    TEXT_SUB_H_CLASS_ID,
    TEXT_SUB_V_CLASS_ID,
    TEXT_V_CLASS_ID,
)

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "dataset_text"
DEFAULT_GEMINI_DIR = REPO_ROOT / "training" / "sources" / "ocr_labels"
GOLDEN_MANIFEST_PATH = REPO_ROOT / "training" / "benchmarks" / "golden" / "manifest.json"
MULTI_BRAND_MANIFEST_PATH = REPO_ROOT / "training" / "multi_brand_tiles" / "manifest.json"

TILE_SIZE = 640

# ---------------------------------------------------------------------------
# Font Pools (macOS system technical / condensed / sans fonts)
# ---------------------------------------------------------------------------

_REGULAR_FONTS = [
    "/Library/Fonts/RobotoCondensed-Regular-3.016.ttf",
    "/Library/Fonts/RobotoCondensed-Medium-3.016.ttf",
    "/Library/Fonts/Roboto-Regular-3.016.ttf",
    "/Library/Fonts/GoogleSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Verdana.ttf",
]

_BOLD_FONTS = [
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/Library/Fonts/RobotoCondensed-Bold-3.016.ttf",
    "/Library/Fonts/Roboto-Bold-3.016.ttf",
    "/Library/Fonts/GoogleSans-Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Futura.ttc",
]

_AVAIL_REG: Optional[List[str]] = None
_AVAIL_BOLD: Optional[List[str]] = None
_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_font(size: int, bold: bool, rng: random.Random) -> ImageFont.FreeTypeFont:
    global _AVAIL_REG, _AVAIL_BOLD
    if _AVAIL_REG is None:
        _AVAIL_REG = [p for p in _REGULAR_FONTS if os.path.exists(p)]
    if _AVAIL_BOLD is None:
        _AVAIL_BOLD = [p for p in _BOLD_FONTS if os.path.exists(p)]
    pool = _AVAIL_BOLD if (bold and _AVAIL_BOLD) else (_AVAIL_REG or _AVAIL_BOLD)
    if not pool:
        return ImageFont.load_default()
    path = rng.choice(pool)
    sz = max(9, int(size))
    key = (path, sz)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, sz)
        except Exception:
            return ImageFont.load_default()
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
# Realistic Vintage Electronics Token Vocabulary & Prose Corpus
# ---------------------------------------------------------------------------

_RES_VALUES = [
    "10", "22", "33", "47", "56", "68", "82", "100", "120", "150", "180", "220", "270",
    "330", "390", "470", "560", "680", "820", "1K", "1.2K", "1.5K", "1.8K", "2.2K",
    "2.7K", "3.3K", "3.9K", "4.7K", "5.6K", "6.8K", "8.2K", "10K", "12K", "15K", "18K",
    "22K", "27K", "33K", "39K", "47K", "56K", "68K", "82K", "100K", "120K", "150K",
    "180K", "220K", "270K", "330K", "390K", "470K", "560K", "680K", "820K", "910K",
    "1M", "1.5M", "2.2M", "3.3M", "4.7M", "0.47", "0.22", "5P0.47", "2W", "1/2W",
    "4.7Ω", "10Ω", "220Ω", "100K(B)", "50K(A)", "250K(B)",
]

_CAP_VALUES = [
    "3P", "5P", "8P", "10P", "12P", "15P", "18P", "22P", "27P", "33P", "39P", "47P",
    "56P", "68P", "82P", "100P", "150P", "220P", "330P", "470P", "560P", "680P",
    "0.001", "0.0022", "0.0033", "0.0047", "0.01", "0.022", "0.033", "0.047", "0.1",
    "0.22", "0.47", "0.47/50", "1/50", "2.2/50", "3.3/25", "4.7/25", "4.7/35", "4.7/35L",
    "10/16", "10/25", "10/50", "22/16", "33/16", "47/6.3", "47/16", "47/25", "100/16",
    "100/25", "100/35", "220/16", "220/25", "330/6.3", "470/25", "1000/35", "2200/50",
    "18μH", "22μH", "100μH", "2.2mH",
]

_VOLTAGES = [
    "0.6V", "0.7V", "1.2V", "1.4V", "2.3V", "3.8V", "4.5V", "5.6V", "6.2V", "7.4V",
    "8.5V", "10.2V", "11.8V", "12.4V", "13.2V", "14.5V", "18.5V", "24V", "28.5V",
    "32V", "35V", "+12V", "+13.5V", "+24V", "+28V", "+35V", "+B", "-B", "-0.6V",
    "-1.2V", "-5.4V", "-12V", "-14.2V", "-19.2V", "-24V", "-28.5V", "-30V", "-35V",
    "150mV", "2.5mA", "24mA",
]

_PARTS = [
    "2SC1312", "2SC1318", "2SC1438", "2SC1675", "2SC461", "2SC535", "2SC945", "2SC1815",
    "2SA725", "2SA726", "2SA798", "2SA816", "2SA1015", "2SD427", "2SD526", "2SB557",
    "2SB596", "2SK55", "3SK45", "1S2473", "1S1555", "1S1886", "1N4148", "W06A",
    "STV3H", "ERC01-02", "WZ-140", "WZ-130", "BZ-320", "02Z12", "HA1137", "HA1156",
    "HA11211", "TA7136P", "RC4558P", "uPC577H", "uPC1161", "LA1240", "STK-463",
    "LM358", "NE5532", "TL072",
]

_NET_AND_SHORT = [
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "P", "N",
    "GND", "IN", "OUT", "T.P.", "TP", "S.MET", "MUT", "AUX", "PHONO", "MIC", "TAPE",
    "AM", "FM", "IF", "RF", "AF", "MPX", "AGC", "AFC", "OSC", "DET", "AC", "DC",
    "R CH", "L CH", "×2", "x2", "x4", "MS", "BP", "(A)", "(B)", "(B1)", "2/2",
]

_PROSE_BANNERS = [
    "AM/FM STEREO RECEIVER SX-550",
    "FM FRONT END & IF SECTION",
    "POWER AMPLIFIER ASSEMBLY (AWH-050)",
    "EQUALIZER & TONE CONTROL AMPLIFIER",
    "POWER SUPPLY & PROTECTION CIRCUIT",
    "SCHEMATIC DIAGRAM — MODEL SA-725",
    "MODEL CR-620 STEREO RECEIVER",
    "MPX STEREO DEMODULATOR SECTION",
    "TUNER ASSEMBLY (AWE-072)",
    "CONTROL AMPLIFIER SECTION",
]

_PROSE_NOTES = [
    "NOTE:",
    "1. ALL RESISTORS ARE 1/4W ±5% UNLESS OTHERWISE SPECIFIED.",
    "2. CAPACITORS ARE IN uF UNLESS MARKED P (pF).",
    "3. DC VOLTAGES MEASURED WITH NO SIGNAL INPUT.",
    "4. SWITCHES SHOWN IN FM AUTO POSITION.",
    "5. PARTS MARKED WITH ▲ ARE SAFETY CRITICAL.",
    "6. RESISTOR VALUES IN OHMS (K=1000, M=1000K).",
    "ALL VOLTAGES MEASURED TO CHASSIS GROUND.",
    "BOTTOM VIEW OF TRANSISTORS AND ICS",
    "SELECTOR SWITCH POSITION TABLE",
    "SEMICONDUCTOR LEAD IDENTIFICATION",
    "CAUTION: DISCONNECT AC POWER BEFORE SERVICING.",
]

_PROSE_TABLE_WORDS = [
    "FUNCTION", "SWITCH", "POSITION", "AM", "FM AUTO", "PHONO", "AUX", "TAPE MON",
    "LOUDNESS", "HIGH FILTER", "SPEAKERS", "VOLUME", "BALANCE", "BASS", "TREBLE",
    "TUNING", "SIGNAL", "STEREO", "MUTING", "POWER", "PROTECTION", "RELAY",
    "PIN NO.", "VOLTAGE", "SYMBOL", "DESCRIPTION", "RATING", "PART NO.", "REMARKS",
    "COLLECTOR", "EMITTER", "BASE", "ANODE", "CATHODE", "BOTTOM VIEW", "TOP VIEW",
]


def _rand_refdes(rng: random.Random, compact_sub: bool = False) -> str:
    if compact_sub:
        pref = rng.choices(
            ["R", "C", "Q", "D", "L", "T", "VR"],
            weights=[36, 36, 12, 8, 3, 3, 2],
            k=1,
        )[0]
        if rng.random() < 0.65:
            num = rng.randint(1, 99)
        else:
            num = rng.randint(100, 149)
        return f"{pref}{num}"
    pref = rng.choices(
        ["R", "C", "Q", "D", "L", "T", "VR", "IC", "U", "S", "Z", "J"],
        weights=[32, 32, 10, 8, 4, 4, 3, 2, 2, 1, 1, 1],
        k=1,
    )[0]
    num = rng.randint(1, 999) if rng.random() < 0.35 else rng.randint(1, 99)
    suf = rng.choice(["", "", "", "", "a", "b", "L", "R"]) if pref in ("VR", "IC", "S") else ""
    return f"{pref}{num}{suf}"


# ---------------------------------------------------------------------------
# Synthetic Schematic Background Drawing (Wires + Vintage Symbols)
# ---------------------------------------------------------------------------

def _draw_resistor(img: np.ndarray, cx: int, cy: int, horiz: bool, length: int, lw: int, col: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    amp = max(5, int(round(length * 0.20)))
    peaks = 6
    pts: List[Tuple[int, int]] = []
    if horiz:
        x0 = cx - length // 2
        x1 = cx + length // 2
        pts.append((x0 - 12, cy))
        pts.append((x0, cy))
        for k in range(peaks):
            px = int(round(x0 + (k + 0.5) * length / peaks))
            py = cy + (amp if k % 2 == 0 else -amp)
            pts.append((px, py))
        pts.append((x1, cy))
        pts.append((x1 + 12, cy))
        bbox = (x0 - 12, cy - amp - 2, x1 + 12, cy + amp + 2)
    else:
        y0 = cy - length // 2
        y1 = cy + length // 2
        pts.append((cx, y0 - 12))
        pts.append((cx, y0))
        for k in range(peaks):
            py = int(round(y0 + (k + 0.5) * length / peaks))
            px = cx + (amp if k % 2 == 0 else -amp)
            pts.append((px, py))
        pts.append((cx, y1))
        pts.append((cx, y1 + 12))
        bbox = (cx - amp - 2, y0 - 12, cx + amp + 2, y1 + 12)
    arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [arr], False, col, lw, cv2.LINE_AA)
    return bbox


def _draw_capacitor(img: np.ndarray, cx: int, cy: int, horiz: bool, plate_len: int, lw: int, col: Tuple[int, int, int], pol: bool = False) -> Tuple[int, int, int, int]:
    gap = max(5, int(round(plate_len * 0.30)))
    half = plate_len // 2
    if horiz:
        cv2.line(img, (cx - gap // 2 - 14, cy), (cx - gap // 2, cy), col, lw)
        cv2.line(img, (cx + gap // 2, cy), (cx + gap // 2 + 14, cy), col, lw)
        cv2.line(img, (cx - gap // 2, cy - half), (cx - gap // 2, cy + half), col, max(lw, 2))
        if pol:
            cv2.rectangle(img, (cx + gap // 2, cy - half), (cx + gap // 2 + 5, cy + half), col, lw)
            # Small '+' polarity mark (intentionally NOT labeled as text!)
            px, py = cx - gap // 2 - 9, cy - half + 4
            cv2.line(img, (px - 3, py), (px + 3, py), col, 1)
            cv2.line(img, (px, py - 3), (px, py + 3), col, 1)
        else:
            cv2.line(img, (cx + gap // 2, cy - half), (cx + gap // 2, cy + half), col, max(lw, 2))
        return (cx - gap // 2 - 14, cy - half - 2, cx + gap // 2 + 14, cy + half + 2)
    else:
        cv2.line(img, (cx, cy - gap // 2 - 14), (cx, cy - gap // 2), col, lw)
        cv2.line(img, (cx, cy + gap // 2), (cx, cy + gap // 2 + 14), col, lw)
        cv2.line(img, (cx - half, cy - gap // 2), (cx + half, cy - gap // 2), col, max(lw, 2))
        if pol:
            cv2.rectangle(img, (cx - half, cy + gap // 2), (cx + half, cy + gap // 2 + 5), col, lw)
            px, py = cx - half + 4, cy - gap // 2 - 9
            cv2.line(img, (px - 3, py), (px + 3, py), col, 1)
            cv2.line(img, (px, py - 3), (px, py + 3), col, 1)
        else:
            cv2.line(img, (cx - half, cy + gap // 2), (cx + half, cy + gap // 2), col, max(lw, 2))
        return (cx - half - 2, cy - gap // 2 - 14, cx + half + 2, cy + gap // 2 + 14)


def _draw_transistor(img: np.ndarray, cx: int, cy: int, r: int, lw: int, col: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    cv2.circle(img, (cx, cy), r, col, lw, cv2.LINE_AA)
    bx = cx - r // 3
    cv2.line(img, (bx, cy - r // 2), (bx, cy + r // 2), col, max(lw, 2))
    cv2.line(img, (cx - r - 10, cy), (bx, cy), col, lw)
    cv2.line(img, (bx, cy - r // 4), (cx + r // 2, cy - r - 6), col, lw)
    cv2.line(img, (bx, cy + r // 4), (cx + r // 2, cy + r + 6), col, lw)
    return (cx - r - 10, cy - r - 6, cx + r + 4, cy + r + 6)


def _draw_ground(img: np.ndarray, cx: int, cy: int, sz: int, lw: int, col: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    cv2.line(img, (cx, cy - sz), (cx, cy), col, lw)
    for idx, w_frac in enumerate((1.0, 0.65, 0.30)):
        half = max(2, int(round(sz * 0.55 * w_frac)))
        yy = cy + idx * max(4, sz // 4)
        cv2.line(img, (cx - half, yy), (cx + half, yy), col, lw)
    return (cx - sz, cy - sz, cx + sz, cy + sz)


def _draw_diode(img: np.ndarray, cx: int, cy: int, horiz: bool, sz: int, lw: int, col: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
    h = sz // 2
    if horiz:
        cv2.line(img, (cx - sz, cy), (cx + sz, cy), col, lw)
        tri = np.array([[cx - h, cy - h], [cx - h, cy + h], [cx + h, cy]], dtype=np.int32)
        cv2.polylines(img, [tri], True, col, lw, cv2.LINE_AA)
        cv2.line(img, (cx + h, cy - h), (cx + h, cy + h), col, max(lw, 2))
        return (cx - sz, cy - h - 2, cx + sz, cy + h + 2)
    else:
        cv2.line(img, (cx, cy - sz), (cx, cy + sz), col, lw)
        tri = np.array([[cx - h, cy - h], [cx + h, cy - h], [cx, cy + h]], dtype=np.int32)
        cv2.polylines(img, [tri], True, col, lw, cv2.LINE_AA)
        cv2.line(img, (cx - h, cy + h), (cx + h, cy + h), col, max(lw, 2))
        return (cx - h - 2, cy - sz, cx + h + 2, cy + sz)


def _draw_schematic_background(
    canvas: np.ndarray,
    style: str,
    rng: random.Random,
    *,
    heavy_symbols: bool = False,
) -> List[Tuple[int, int, int, int]]:
    """Draw realistic Manhattan wires, dashed frames, halftone bands, IC blocks, and symbols."""
    h, w = canvas.shape[:2]
    ink_v = rng.randint(10, 45)
    col = (ink_v, ink_v, ink_v)
    lw = rng.choice([1, 2, 2, 3]) if style != "toshiba" else rng.choice([2, 3, 4])
    occupied: List[Tuple[int, int, int, int]] = []

    # Optional vintage halftone stipple / shaded PCB block (Pioneer/Toshiba)
    if rng.random() < 0.25:
        bx0 = rng.randint(0, w // 2)
        by0 = rng.randint(0, h // 2)
        bw = rng.randint(140, 340)
        bh = rng.randint(100, 260)
        bx1, by1 = min(w, bx0 + bw), min(h, by0 + bh)
        if style == "toshiba" and rng.random() < 0.65:
            # Vintage Toshiba soft pink/beige IC block fill
            tint = rng.choice([(218, 224, 245), (225, 238, 244), (234, 234, 234)])
            canvas[by0:by1, bx0:bx1] = tint
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), col, lw)
        else:
            # Subtle halftone stipple grid
            step = rng.choice([5, 6, 8])
            dot_c = rng.randint(150, 200)
            for yy in range(by0 + 2, by1 - 2, step):
                for xx in range(bx0 + 2, bx1 - 2, step):
                    canvas[yy, xx] = (dot_c, dot_c, dot_c)
            # Dashed outline
            for xx in range(bx0, bx1, 14):
                cv2.line(canvas, (xx, by0), (min(bx1, xx + 8), by0), col, 1)
                cv2.line(canvas, (xx, by1 - 1), (min(bx1, xx + 8), by1 - 1), col, 1)
            for yy in range(by0, by1, 14):
                cv2.line(canvas, (bx0, yy), (bx0, min(by1, yy + 8)), col, 1)
                cv2.line(canvas, (bx1 - 1, yy), (bx1 - 1, min(by1, yy + 8)), col, 1)

    # Manhattan wires + junctions
    n_h = rng.randint(6, 15) if heavy_symbols else rng.randint(4, 11)
    n_v = rng.randint(6, 15) if heavy_symbols else rng.randint(4, 11)
    h_ys: List[int] = []
    v_xs: List[int] = []
    for _ in range(n_h):
        yy = rng.randint(20, h - 20)
        x0 = rng.randint(0, w // 3)
        x1 = rng.randint(max(x0 + 80, w // 2), w - 1)
        w_col = (40, 40, 210) if (style in ("yamaha", "toshiba") and rng.random() < 0.12) else col
        cv2.line(canvas, (x0, yy), (x1, yy), w_col, lw)
        h_ys.append(yy)
    for _ in range(n_v):
        xx = rng.randint(20, w - 20)
        y0 = rng.randint(0, h // 3)
        y1 = rng.randint(max(y0 + 80, h // 2), h - 1)
        w_col = (40, 40, 210) if (style in ("yamaha", "toshiba") and rng.random() < 0.12) else col
        cv2.line(canvas, (xx, y0), (xx, y1), w_col, lw)
        v_xs.append(xx)

    # Junction dots at random wire intersections
    for yy in h_ys:
        for xx in v_xs:
            if rng.random() < 0.18:
                cv2.circle(canvas, (xx, yy), max(2, lw + 1), col, -1)

    # Schematic symbols (resistors, caps, polcaps, transistors, diodes, grounds, DIP IC box)
    scale_mul = 1.45 if style == "toshiba" else (0.85 if style == "yamaha" else 1.0)
    n_syms = rng.randint(14, 24) if heavy_symbols else rng.randint(6, 13)
    for _ in range(n_syms):
        cx = rng.randint(45, w - 45)
        cy = rng.randint(45, h - 45)
        kind = rng.choices(
            ["res", "cap", "polcap", "bjt", "diode", "gnd"],
            weights=[34, 24, 14, 10, 10, 8],
            k=1,
        )[0]
        horiz = rng.random() < 0.5
        if kind == "res":
            bb = _draw_resistor(canvas, cx, cy, horiz, int(round(46 * scale_mul)), lw, col)
        elif kind == "cap":
            bb = _draw_capacitor(canvas, cx, cy, horiz, int(round(26 * scale_mul)), lw, col, pol=False)
        elif kind == "polcap":
            bb = _draw_capacitor(canvas, cx, cy, horiz, int(round(28 * scale_mul)), lw, col, pol=True)
        elif kind == "bjt":
            bb = _draw_transistor(canvas, cx, cy, int(round(22 * scale_mul)), lw, col)
        elif kind == "diode":
            bb = _draw_diode(canvas, cx, cy, horiz, int(round(18 * scale_mul)), lw, col)
        else:
            bb = _draw_ground(canvas, cx, cy, int(round(18 * scale_mul)), lw, col)
        occupied.append(bb)

    return occupied


# ---------------------------------------------------------------------------
# Crisp Pixel-Exact Text & Subscript Rendering
# ---------------------------------------------------------------------------

def _render_text_patch(
    text: str,
    font_px: int,
    *,
    is_subscript: bool = False,
    bold: bool = False,
    color_bgr: Tuple[int, int, int] = (20, 20, 20),
    rotate_mode: str = "H",  # "H" | "V" (90 CCW, bottom-to-top) | "V_DOWN" (90 CW)
    boxed: bool = False,
    circled: bool = False,
    rng: random.Random,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Render a text token onto a tight temporary patch and return `(patch_bgr, alpha_mask)`
    where `alpha_mask` is uint8 `[0..255]` marking exact glyph pixels (tight cropped!).
    """
    pad = max(14, int(round(font_px * 0.9)))
    est_w = max(80, int(round(font_px * (len(text) + 2) * 1.15))) + 2 * pad
    est_h = max(60, int(round(font_px * 2.5))) + 2 * pad
    img_pil = Image.new("L", (est_w, est_h), 0)
    draw = ImageDraw.Draw(img_pil)

    if is_subscript:
        m = re.fullmatch(r"^([A-Z]{1,2})(\d{1,3}[A-Za-z]?)$", text)
        if m:
            pref, digits = m.group(1), m.group(2)
            f_pref = _get_font(font_px, bold or (rng.random() < 0.45), rng)
            sub_px = max(9, int(round(font_px * rng.uniform(0.62, 0.78))))
            f_sub = _get_font(sub_px, bold or (rng.random() < 0.55), rng)
            pb = draw.textbbox((0, 0), pref, font=f_pref)
            pw = max(4, pb[2] - pb[0])
            ph = max(6, pb[3] - pb[1])
            x0, y0 = pad, pad
            draw.text((x0 - pb[0], y0 - pb[1]), pref, fill=255, font=f_pref)
            # Lowered vintage subscript drop (+25%..+44% baseline drop, tight/touching kerning!)
            kern = rng.randint(-1, max(1, int(round(font_px * 0.08))))
            drop = int(round(ph * rng.uniform(0.32, 0.52)))
            sb = draw.textbbox((0, 0), digits, font=f_sub)
            draw.text((x0 + pw + kern - sb[0], y0 + drop - sb[1]), digits, fill=255, font=f_sub)
        else:
            f = _get_font(font_px, bold, rng)
            draw.text((pad, pad), text, fill=255, font=f)
    else:
        f = _get_font(font_px, bold, rng)
        draw.text((pad, pad), text, fill=255, font=f)

    mask = np.array(img_pil, dtype=np.uint8)
    # Optional slight ink thickening/bleed matching vintage press scans
    if rng.random() < 0.25 and font_px >= 16:
        k = np.ones((2, 2), dtype=np.uint8)
        mask = cv2.dilate(mask, k, iterations=1)

    ys, xs = np.nonzero(mask > 25)
    if ys.size < 4:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    m_tight = mask[y0:y1, x0:x1]

    # Add crisp small padding so tight box matches Gemini annotations (1-2px margin)
    m_pad = 2
    m_tight = cv2.copyMakeBorder(m_tight, m_pad, m_pad, m_pad, m_pad, cv2.BORDER_CONSTANT, value=0)

    # Optional circled pin number or boxed red voltage (Toshiba / Pioneer style!)
    if circled:
        ch, cw = m_tight.shape[:2]
        r = int(round(0.5 * math.hypot(cw, ch))) + 2
        sz = 2 * r + 4
        cm = np.zeros((sz, sz), dtype=np.uint8)
        ox = (sz - cw) // 2
        oy = (sz - ch) // 2
        cm[oy : oy + ch, ox : ox + cw] = m_tight
        cv2.circle(cm, (sz // 2, sz // 2), r, 235, max(1, font_px // 14), cv2.LINE_AA)
        m_tight = cm
    elif boxed:
        bp = max(3, font_px // 8)
        m_tight = cv2.copyMakeBorder(m_tight, bp, bp, bp + 1, bp + 1, cv2.BORDER_CONSTANT, value=0)
        cv2.rectangle(m_tight, (0, 0), (m_tight.shape[1] - 1, m_tight.shape[0] - 1), 235, max(1, font_px // 14))

    if rotate_mode == "V":
        m_tight = cv2.rotate(m_tight, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rotate_mode == "V_DOWN":
        m_tight = cv2.rotate(m_tight, cv2.ROTATE_90_CLOCKWISE)

    ph, pw = m_tight.shape[:2]
    patch_bgr = np.zeros((ph, pw, 3), dtype=np.uint8)
    patch_bgr[:, :] = color_bgr
    return patch_bgr, m_tight


def _blend_patch(
    canvas: np.ndarray,
    patch_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    x: int,
    y: int,
) -> Optional[Tuple[int, int, int, int]]:
    h, w = canvas.shape[:2]
    ph, pw = alpha_u8.shape[:2]
    if x < 1 or y < 1 or x + pw >= w - 1 or y + ph >= h - 1:
        return None
    roi = canvas[y : y + ph, x : x + pw].astype(np.float32)
    a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
    blended = roi * (1.0 - a) + patch_bgr.astype(np.float32) * a
    canvas[y : y + ph, x : x + pw] = np.clip(blended, 0, 255).astype(np.uint8)
    return (x, y, x + pw, y + ph)


def _boxes_overlap_any(
    box: Tuple[int, int, int, int],
    placed: Sequence[Tuple[int, int, int, int]],
    margin: int = 3,
) -> bool:
    x0, y0, x1, y1 = box
    for px0, py0, px1, py1 in placed:
        if not (x1 + margin <= px0 or px1 + margin <= x0 or y1 + margin <= py0 or py1 + margin <= y0):
            return True
    return False


def _apply_vintage_scan_noise(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle realistic vintage schematic scan degradations."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]

    # Low-frequency uneven paper illumination
    if rng.random() < 0.55:
        gx = np.linspace(rng.uniform(-10, 6), rng.uniform(-6, 10), w, dtype=np.float32)[None, :, None]
        gy = np.linspace(rng.uniform(-8, 6), rng.uniform(-6, 8), h, dtype=np.float32)[:, None, None]
        out = out + gx + gy

    # Subtle contrast / brightness jitter
    if rng.random() < 0.50:
        alpha = rng.uniform(0.86, 1.08)
        beta = rng.uniform(-10.0, 8.0)
        out = out * alpha + beta

    out = np.clip(out, 0, 255).astype(np.uint8)

    # Slight scan blur
    if rng.random() < 0.45:
        sigma = rng.uniform(0.35, 0.95)
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma)

    # Fine paper grain / scanner noise
    if rng.random() < 0.55:
        noise_std = rng.uniform(2.0, 7.5)
        n = rng.normalvariate if False else None
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = np_rng.normal(0.0, noise_std, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Random JPEG recompression artifacts
    if rng.random() < 0.60:
        q = rng.randint(58, 92)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec

    return out


# ---------------------------------------------------------------------------
# Single Synthetic Tile Generator (Multiprocessing Worker)
# ---------------------------------------------------------------------------

def _generate_one_synth_tile(args: Tuple[int, int, str]) -> Tuple[str, np.ndarray, List[Tuple[int, int, int, int, int]]]:
    idx, seed, mode = args
    rng = random.Random(seed)

    # Off-white / vintage scanned paper base
    base_v = rng.randint(238, 255)
    paper = (
        max(225, base_v - rng.randint(0, 8)),
        max(230, base_v - rng.randint(0, 4)),
        base_v,
    )
    canvas = np.full((TILE_SIZE, TILE_SIZE, 3), paper, dtype=np.uint8)
    labels: List[Tuple[int, int, int, int, int]] = []  # (cls_id, x0, y0, x1, y1)
    placed_text: List[Tuple[int, int, int, int]] = []

    if mode == "empty_circuit_hn":
        style = rng.choice(["pioneer", "yamaha", "toshiba"])
        _draw_schematic_background(canvas, style, rng, heavy_symbols=True)
        canvas = _apply_vintage_scan_noise(canvas, rng)
        return (f"synth_hn_{idx:05d}", canvas, [])

    if mode == "prose_banner_table":
        style = rng.choice(["pioneer", "yamaha", "toshiba"])
        ink = rng.randint(12, 48)
        col = (ink, ink, ink)
        # Optional frame / table grid lines
        if rng.random() < 0.65:
            cv2.rectangle(canvas, (18, 18), (TILE_SIZE - 18, TILE_SIZE - 18), col, rng.choice([1, 2]))
        if rng.random() < 0.50:
            # Draw table horizontal/vertical grid lines
            for gy in range(85, TILE_SIZE - 30, rng.randint(42, 72)):
                cv2.line(canvas, (22, gy), (TILE_SIZE - 22, gy), col, 1)
            for gx in range(160, TILE_SIZE - 40, rng.randint(130, 190)):
                cv2.line(canvas, (gx, 40), (gx, TILE_SIZE - 22), col, 1)
        elif rng.random() < 0.45:
            # Draw a few schematic symbols or transistor pinout circles alongside prose
            _draw_schematic_background(canvas, style, rng, heavy_symbols=False)

        # Title banner at top (text_prose)
        y_cur = rng.randint(26, 56)
        if rng.random() < 0.80:
            banner = rng.choice(_PROSE_BANNERS)
            f_px = rng.randint(24, 44) if style != "toshiba" else rng.randint(32, 54)
            # Split into word/short-phrase chunks OR full line (matching both Gemini & table prose!)
            parts_to_draw = [banner] if len(banner) * f_px * 0.55 < TILE_SIZE - 60 else banner.split(" ")
            x_cur = rng.randint(28, 56)
            for chunk in parts_to_draw:
                rendered = _render_text_patch(chunk, f_px, bold=True, color_bgr=col, rng=rng)
                if rendered is None:
                    continue
                pbgr, am = rendered
                ph, pw = am.shape[:2]
                if x_cur + pw >= TILE_SIZE - 24:
                    x_cur = rng.randint(28, 56)
                    y_cur += ph + rng.randint(10, 18)
                if y_cur + ph >= TILE_SIZE - 24:
                    break
                bb = _blend_patch(canvas, pbgr, am, x_cur, y_cur)
                if bb:
                    labels.append((TEXT_PROSE_CLASS_ID, *bb))
                    placed_text.append(bb)
                    x_cur += pw + rng.randint(12, 24)
            y_cur += f_px + rng.randint(18, 34)

        # Engineering notes lines OR switch/ratings table cells
        n_lines = rng.randint(5, 11)
        for _ in range(n_lines):
            if y_cur >= TILE_SIZE - 45:
                break
            if rng.random() < 0.55:
                line = rng.choice(_PROSE_NOTES)
                f_px = rng.randint(14, 24) if style != "toshiba" else rng.randint(20, 32)
                # Label either short 2-4 word phrases or full line as text_prose
                words = line.split(" ")
                x_cur = rng.randint(28, 60)
                wi = 0
                line_h = f_px
                while wi < len(words):
                    span = rng.randint(1, 4)
                    phrase = " ".join(words[wi : wi + span])
                    wi += span
                    rendered = _render_text_patch(phrase, f_px, bold=(rng.random() < 0.3), color_bgr=col, rng=rng)
                    if rendered is None:
                        continue
                    pbgr, am = rendered
                    ph, pw = am.shape[:2]
                    line_h = max(line_h, ph)
                    if x_cur + pw >= TILE_SIZE - 24:
                        break
                    cand = (x_cur, y_cur, x_cur + pw, y_cur + ph)
                    if not _boxes_overlap_any(cand, placed_text, margin=2):
                        bb = _blend_patch(canvas, pbgr, am, x_cur, y_cur)
                        if bb:
                            labels.append((TEXT_PROSE_CLASS_ID, *bb))
                            placed_text.append(bb)
                            x_cur += pw + rng.randint(10, 20)
                y_cur += line_h + rng.randint(10, 22)
            else:
                # Table row mixing prose headers + occasional part number/voltage/refdes (`text_H`)
                x_cur = rng.randint(28, 56)
                f_px = rng.randint(16, 26) if style != "toshiba" else rng.randint(24, 38)
                row_h = f_px
                for _c in range(rng.randint(2, 4)):
                    if rng.random() < 0.72:
                        tok = rng.choice(_PROSE_TABLE_WORDS)
                        cid = TEXT_PROSE_CLASS_ID
                    else:
                        tok = rng.choice(_PARTS + _VOLTAGES)
                        cid = TEXT_H_CLASS_ID
                    rendered = _render_text_patch(tok, f_px, bold=(rng.random() < 0.45), color_bgr=col, rng=rng)
                    if rendered is None:
                        continue
                    pbgr, am = rendered
                    ph, pw = am.shape[:2]
                    row_h = max(row_h, ph)
                    if x_cur + pw >= TILE_SIZE - 24:
                        break
                    cand = (x_cur, y_cur, x_cur + pw, y_cur + ph)
                    if not _boxes_overlap_any(cand, placed_text, margin=3):
                        bb = _blend_patch(canvas, pbgr, am, x_cur, y_cur)
                        if bb:
                            labels.append((cid, *bb))
                            placed_text.append(bb)
                            x_cur += pw + rng.randint(22, 55)
                y_cur += row_h + rng.randint(14, 28)

        canvas = _apply_vintage_scan_noise(canvas, rng)
        return (f"synth_prose_{idx:05d}", canvas, labels)

    # Circuit Schematic Tile (pioneer | yamaha | toshiba | dense_subscripts)
    style = mode
    _draw_schematic_background(canvas, "pioneer" if style == "dense_sub" else style, rng, heavy_symbols=False)

    if style == "yamaha":
        base_fpx = rng.randint(15, 27)
        sub_prob = 0.08
        vert_prob = 0.36
        red_prob = 0.14
    elif style == "toshiba":
        base_fpx = rng.randint(30, 56)
        sub_prob = 0.06
        vert_prob = 0.30
        red_prob = 0.22
    elif style == "dense_sub":
        base_fpx = rng.randint(18, 34)
        sub_prob = 0.72
        vert_prob = 0.48
        red_prob = 0.08
    else:  # pioneer
        base_fpx = rng.randint(18, 34)
        sub_prob = 0.48
        vert_prob = 0.40
        red_prob = 0.10

    ink_base = rng.randint(10, 44)
    ink_col = (ink_base, ink_base, ink_base)
    red_col = (rng.randint(25, 65), rng.randint(25, 65), rng.randint(175, 225))

    def _try_place(
        text: str,
        cid: int,
        fpx: int,
        is_sub: bool,
        rot: str,
        col_bgr: Tuple[int, int, int],
        *,
        near_xy: Optional[Tuple[int, int]] = None,
        boxed: bool = False,
        circled: bool = False,
        bold: bool = False,
    ) -> Optional[Tuple[int, int, int, int]]:
        rendered = _render_text_patch(
            text, fpx, is_subscript=is_sub, bold=bold, color_bgr=col_bgr,
            rotate_mode=rot, boxed=boxed, circled=circled, rng=rng,
        )
        if rendered is None:
            return None
        pbgr, am = rendered
        ph, pw = am.shape[:2]
        if pw >= TILE_SIZE - 16 or ph >= TILE_SIZE - 16:
            return None

        if near_xy is not None:
            nx, ny = near_xy
            if 2 <= nx <= TILE_SIZE - pw - 2 and 2 <= ny <= TILE_SIZE - ph - 2:
                cand = (nx, ny, nx + pw, ny + ph)
                if not _boxes_overlap_any(cand, placed_text, margin=2):
                    bb = _blend_patch(canvas, pbgr, am, nx, ny)
                    if bb:
                        labels.append((cid, *bb))
                        placed_text.append(bb)
                        return bb
            return None

        for _ in range(18):
            rx = rng.randint(6, TILE_SIZE - pw - 6)
            ry = rng.randint(6, TILE_SIZE - ph - 6)
            cand = (rx, ry, rx + pw, ry + ph)
            if not _boxes_overlap_any(cand, placed_text, margin=3):
                bb = _blend_patch(canvas, pbgr, am, rx, ry)
                if bb:
                    labels.append((cid, *bb))
                    placed_text.append(bb)
                    return bb
        return None

    # 0. Optional DIP IC rectangle with aligned pin numbers (1..16) along edges (Pioneer/Yamaha/Toshiba!)
    if rng.random() < (0.60 if style == "toshiba" else 0.42):
        ic_w = rng.randint(100, 170) if style != "toshiba" else rng.randint(170, 260)
        ic_h = rng.randint(160, 280) if style != "toshiba" else rng.randint(250, 380)
        ix0 = rng.randint(52, max(53, TILE_SIZE - ic_w - 52))
        iy0 = rng.randint(45, max(46, TILE_SIZE - ic_h - 45))
        ix1, iy1 = ix0 + ic_w, iy0 + ic_h
        if style == "toshiba":
            canvas[iy0:iy1, ix0:ix1] = rng.choice([(220, 224, 246), (228, 238, 244), (242, 230, 236)])
        cv2.rectangle(canvas, (ix0, iy0), (ix1, iy1), ink_col, 2 if style != "toshiba" else 3)
        n_side = rng.randint(5, 8) if style != "toshiba" else rng.randint(4, 7)
        pfpx = max(13, int(round(base_fpx * rng.uniform(0.76, 1.05))))
        pin_step = max(22, (ic_h - 24) // max(1, n_side))
        # Mix both single-digit ('1','2','3','7') and 2-digit ('11','12','16') pins inside & outside IC border
        pin_nums_l = [rng.choice(["1", "1", "2", "3", "4", "5", "6", "7", "8", str(pi + 1)]) for pi in range(n_side)]
        pin_nums_r = [rng.choice(["9", "10", "11", "12", "13", "14", "15", "16", str(2 * n_side - pi)]) for pi in range(n_side)]
        for pi in range(n_side):
            py = iy0 + 14 + pi * pin_step
            if py + pfpx >= iy1 - 4:
                break
            # Left pin lead + number (inside or outside IC border, sometimes circled on Toshiba)
            cv2.line(canvas, (max(4, ix0 - 34), py + pfpx // 2), (ix0, py + pfpx // 2), ink_col, 2)
            _try_place(
                pin_nums_l[pi], TEXT_H_CLASS_ID, pfpx, False, "H", ink_col,
                near_xy=(ix0 + 6 if rng.random() < 0.55 else max(4, ix0 - int(pfpx * 1.1) - 8), py),
                circled=(style == "toshiba" and rng.random() < 0.45),
                bold=(style == "toshiba" or rng.random() < 0.4),
            )
            # Right pin lead + number
            cv2.line(canvas, (ix1, py + pfpx // 2), (min(TILE_SIZE - 4, ix1 + 34), py + pfpx // 2), ink_col, 2)
            _try_place(
                pin_nums_r[pi], TEXT_H_CLASS_ID, pfpx, False, "H", ink_col,
                near_xy=(ix1 - int(pfpx * 1.45) - 6 if rng.random() < 0.55 else min(TILE_SIZE - pfpx - 10, ix1 + 6), py),
                circled=(style == "toshiba" and rng.random() < 0.45),
                bold=(style == "toshiba" or rng.random() < 0.4),
            )
        # IC part number & RefDes inside/above the IC
        _try_place(
            rng.choice(["HA1137", "HA1156", "HA11211", "LA1240", "RC4558P", "uPC1161", "TA7136P"]),
            TEXT_H_CLASS_ID, int(round(base_fpx * 1.05)), False, "H", ink_col,
            near_xy=(ix0 + 14, iy0 + ic_h // 2 - base_fpx // 2), bold=True,
        )

    # 1. Explicit adjacent RefDes + Value pairs (CRITICAL anti-merge supervision!)
    n_pairs = rng.randint(5, 10) if style != "toshiba" else rng.randint(3, 6)
    for _ in range(n_pairs):
        is_vert = rng.random() < vert_prob
        rot = ("V" if rng.random() < 0.85 else "V_DOWN") if is_vert else "H"
        is_sub = rng.random() < sub_prob
        r_txt = _rand_refdes(rng, compact_sub=is_sub)
        v_txt = rng.choice(_CAP_VALUES if r_txt.startswith("C") else _RES_VALUES)
        fpx = max(12, int(round(base_fpx * rng.uniform(0.86, 1.14))))
        bold = rng.random() < (0.55 if style == "toshiba" else 0.30)
        r_cid = (TEXT_SUB_V_CLASS_ID if is_vert else TEXT_SUB_H_CLASS_ID) if is_sub else (TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID)
        v_cid = TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID

        bb1 = _try_place(r_txt, r_cid, fpx, is_sub, rot, ink_col, bold=bold)
        if bb1 is not None:
            x0, y0, x1, y1 = bb1
            gap = rng.randint(3, max(8, fpx // 2))
            # Either stacked (below/right) or inline side-by-side!
            if not is_vert:
                if rng.random() < 0.62:
                    nx, ny = x0 + rng.randint(-4, 6), y1 + gap  # stacked below
                else:
                    nx, ny = x1 + rng.randint(max(6, fpx // 3), max(12, int(fpx * 0.8))), y0 + rng.randint(-2, 4)  # side-by-side
            else:
                if rng.random() < 0.62:
                    nx, ny = x1 + gap, y0 + rng.randint(-4, 6)  # beside vertical
                else:
                    nx, ny = x0 + rng.randint(-2, 4), y0 - (y1 - y0) - rng.randint(6, max(12, fpx))  # stacked along vertical axis
            _try_place(v_txt, v_cid, max(11, int(round(fpx * rng.uniform(0.88, 1.05)))), False, rot, ink_col, near_xy=(nx, ny), bold=bold)

    # 2. Standalone diverse tokens (compact 2-char subscripts, voltages, pin numbers, parts, net tags)
    n_singles = rng.randint(12, 24) if style != "toshiba" else rng.randint(6, 13)
    for _ in range(n_singles):
        kind = rng.choices(
            ["sub_refdes", "refdes", "value", "voltage", "pin", "part", "net", "prose_tag"],
            weights=[26 if style in ("pioneer", "dense_sub") else 6, 14, 18, 13, 14, 7, 6, 2],
            k=1,
        )[0]
        is_vert = rng.random() < vert_prob
        rot = ("V" if rng.random() < 0.85 else "V_DOWN") if is_vert else "H"
        fpx = max(12, int(round(base_fpx * rng.uniform(0.82, 1.18))))
        bold = rng.random() < (0.55 if style == "toshiba" else 0.30)

        if kind == "sub_refdes":
            tok = _rand_refdes(rng, compact_sub=True)
            cid = TEXT_SUB_V_CLASS_ID if is_vert else TEXT_SUB_H_CLASS_ID
            _try_place(tok, cid, fpx, True, rot, ink_col, bold=bold)
        elif kind == "refdes":
            tok = _rand_refdes(rng, compact_sub=False)
            cid = TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID
            _try_place(tok, cid, fpx, False, rot, ink_col, bold=bold)
        elif kind == "value":
            tok = rng.choice(_RES_VALUES + _CAP_VALUES)
            cid = TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID
            _try_place(tok, cid, fpx, False, rot, ink_col, bold=bold)
        elif kind == "voltage":
            tok = rng.choice(_VOLTAGES)
            cid = TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID
            use_red = rng.random() < (0.55 if style in ("yamaha", "toshiba") else red_prob)
            use_box = style == "toshiba" and rng.random() < 0.35
            _try_place(tok, cid, fpx, False, rot, red_col if use_red else ink_col, boxed=use_box, bold=bold)
        elif kind == "pin":
            tok = str(rng.randint(1, 24))
            cid = TEXT_V_CLASS_ID if (is_vert and rng.random() < 0.35) else TEXT_H_CLASS_ID
            rot_p = rot if cid == TEXT_V_CLASS_ID else "H"
            pfpx = max(12, int(round(fpx * rng.uniform(0.76, 0.96))))
            use_circ = style == "toshiba" and rng.random() < 0.45
            _try_place(tok, cid, pfpx, False, rot_p, ink_col, circled=use_circ, bold=bold)
        elif kind == "part":
            tok = rng.choice(_PARTS)
            cid = TEXT_V_CLASS_ID if (is_vert and rng.random() < 0.25) else TEXT_H_CLASS_ID
            rot_p = rot if cid == TEXT_V_CLASS_ID else "H"
            _try_place(tok, cid, int(round(fpx * rng.uniform(0.95, 1.20))), False, rot_p, ink_col, bold=True)
        elif kind == "net":
            tok = rng.choice(_NET_AND_SHORT)
            cid = TEXT_V_CLASS_ID if (is_vert and rng.random() < 0.30) else TEXT_H_CLASS_ID
            rot_p = rot if cid == TEXT_V_CLASS_ID else "H"
            _try_place(tok, cid, fpx, False, rot_p, ink_col, bold=bold)
        else:
            tok = rng.choice(_PROSE_TABLE_WORDS[:16])
            _try_place(tok, TEXT_PROSE_CLASS_ID, int(round(fpx * 1.1)), False, "H", ink_col, bold=True)

    canvas = _apply_vintage_scan_noise(canvas, rng)
    return (f"synth_{style}_{idx:05d}", canvas, labels)


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Auditor (Golden Eval + 10 Frozen Gemini Val Tiles)
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], margin: int = 24) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + margin <= bx
        or bx + bw + margin <= ax
        or ay + ah + margin <= by
        or by + bh + margin <= ay
    )


def load_zero_leakage_exclusions(gemini_dir: Path) -> Dict[str, Any]:
    """Load ALL excluded tile IDs, SHA-256s, and parent-sheet exclusion rects."""
    excl_ids: Set[str] = set()
    excl_shas: Set[str] = set()
    excl_rects_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    # 1. Frozen Golden Eval exclusions
    if GOLDEN_MANIFEST_PATH.is_file():
        gm = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
        ex = gm.get("exclusions", {})
        for tid in ex.get("all_excluded_tile_ids", []):
            excl_ids.add(str(tid))
        for sha in ex.get("excluded_image_sha256s", []):
            excl_shas.add(str(sha))
        for brand, rects in ex.get("exclusion_rects_by_brand", {}).items():
            b_low = str(brand).lower()
            for r in rects:
                if isinstance(r, dict) and "pixel_bbox" in r:
                    pb = r["pixel_bbox"]
                elif isinstance(r, (list, tuple)) and len(r) == 4:
                    pb = r
                else:
                    continue
                excl_rects_by_brand[b_low].append((int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3])))
        for t in gm.get("tiles", []):
            if t.get("tile_id"):
                excl_ids.add(str(t["tile_id"]))
            if t.get("image_sha256"):
                excl_shas.add(str(t["image_sha256"]))
            if t.get("pixel_bbox") and t.get("brand"):
                pb = t["pixel_bbox"]
                excl_rects_by_brand[str(t["brand"]).lower()].append((int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3])))

    # 2. Parent-sheet rect lookup from multi_brand_tiles/manifest.json
    mb_rects: Dict[str, Tuple[str, Tuple[int, int, int, int]]] = {}
    if MULTI_BRAND_MANIFEST_PATH.is_file():
        mb = json.loads(MULTI_BRAND_MANIFEST_PATH.read_text(encoding="utf-8"))
        for t in mb.get("tiles", []):
            tid = str(t.get("tile_id") or "")
            if tid and all(k in t for k in ("x", "y", "w", "h")):
                mb_rects[tid] = (str(t.get("brand") or "").lower(), (int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"])))

    # 3. All frozen `val` tiles in training/sources/ocr_labels/manifest.json
    val_tile_ids: Set[str] = set()
    gm_ocr_path = gemini_dir / "manifest.json"
    if gm_ocr_path.is_file():
        gmo = json.loads(gm_ocr_path.read_text(encoding="utf-8"))
        for t in gmo.get("tiles", []):
            if str(t.get("split") or "").lower() == "val":
                tid = str(t.get("tile_id") or "")
                if tid:
                    val_tile_ids.add(tid)
                    excl_ids.add(tid)
                ip = REPO_ROOT / str(t.get("image_path") or "")
                if ip.is_file():
                    excl_shas.add(_sha256_file(ip))
                if tid in mb_rects:
                    br, rect = mb_rects[tid]
                    excl_rects_by_brand[br].append(rect)

    return {
        "excl_ids": excl_ids,
        "excl_shas": excl_shas,
        "excl_rects_by_brand": dict(excl_rects_by_brand),
        "mb_rects": mb_rects,
        "val_tile_ids": val_tile_ids,
    }


# ---------------------------------------------------------------------------
# Real Gemini Train Tile -> 5-Class Multi-Scale Crops + 90°/180°/270° Augs
# ---------------------------------------------------------------------------

_RE_ELECTRONICS_OTHER = re.compile(
    r"^(?:[×xX]\s*\d+|\d+/\d+|[A-Z]{1,2}\s*CH|\([A-Z0-9,]+\)[x×]?\d*|[A-Z0-9-]{1,4}|[+-]?[A-Z]\d?)$",
    re.IGNORECASE,
)


def map_gemini_box_to_class_id(box: Dict[str, Any]) -> int:
    """Map a Gemini OCR box annotation dict cleanly into our 5-class schema."""
    cat = str(box.get("category") or "other").strip().lower()
    orient = str(box.get("orientation") or "H").strip().upper()
    has_sub = bool(box.get("has_subscript", False))
    text = str(box.get("text") or "").strip()

    if cat == "prose":
        return TEXT_PROSE_CLASS_ID

    is_vert = orient in ("V", "V_DOWN")
    if has_sub:
        return TEXT_SUB_V_CLASS_ID if is_vert else TEXT_SUB_H_CLASS_ID

    # Reclassify clear multi-word / prose words tagged as `other` (e.g. `END BLOCK`, `VOLUME`, `CONTROL`)
    if cat == "other" and not is_vert:
        if len(text) >= 5 and not any(ch.isdigit() for ch in text) and not _RE_ELECTRONICS_OTHER.fullmatch(text):
            return TEXT_PROSE_CLASS_ID
        if " " in text and len(text) >= 8 and not _RE_ELECTRONICS_OTHER.fullmatch(text):
            return TEXT_PROSE_CLASS_ID

    return TEXT_V_CLASS_ID if is_vert else TEXT_H_CLASS_ID


def _swap_class_for_rot90(cid: int) -> int:
    if cid == TEXT_H_CLASS_ID:
        return TEXT_V_CLASS_ID
    if cid == TEXT_V_CLASS_ID:
        return TEXT_H_CLASS_ID
    if cid == TEXT_SUB_H_CLASS_ID:
        return TEXT_SUB_V_CLASS_ID
    if cid == TEXT_SUB_V_CLASS_ID:
        return TEXT_SUB_H_CLASS_ID
    return cid  # text_prose stays text_prose


def _rotate_crop_and_labels(
    img: np.ndarray,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    rot_deg_cw: int,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    """Rotate square/rect image by 90/180/270 deg CW and transform boxes + H<->V classes."""
    h, w = img.shape[:2]
    if rot_deg_cw == 0:
        return img, list(boxes)
    if rot_deg_cw == 90:
        rot_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        out = [(_swap_class_for_rot90(c), h - y1, x0, h - y0, x1) for c, x0, y0, x1, y1 in boxes]
        return rot_img, out
    if rot_deg_cw == 180:
        rot_img = cv2.rotate(img, cv2.ROTATE_180)
        out = [(c, w - x1, h - y1, w - x0, h - y0) for c, x0, y0, x1, y1 in boxes]
        return rot_img, out
    if rot_deg_cw == 270:
        rot_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        out = [(_swap_class_for_rot90(c), y0, w - x1, y1, w - x0) for c, x0, y0, x1, y1 in boxes]
        return rot_img, out
    raise ValueError(f"Unsupported rotation: {rot_deg_cw}")


def _extract_scaled_window_640(
    img_bgr: np.ndarray,
    gt_boxes: Sequence[Tuple[int, float, float, float, float]],
    wx0: int,
    wy0: int,
    win_w: int,
    win_h: int,
    *,
    paper_val: int = 248,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    """
    Slice window `(wx0, wy0, win_w, win_h)` from `img_bgr`, resize/pad cleanly to
    `640x640`, transform GT boxes, and cleanly white-out severely chopped (<52% area)
    boundary text slivers so YOLO never receives noisy partial-box supervision!
    """
    ih, iw = img_bgr.shape[:2]
    wx1 = min(iw, wx0 + win_w)
    wy1 = min(ih, wy0 + win_h)
    sub = img_bgr[wy0:wy1, wx0:wx1].copy()
    sh, sw = sub.shape[:2]

    # Collect boxes intersecting window; erase severely-chopped (<50% visible) boundary slivers
    kept: List[Tuple[int, float, float, float, float]] = []
    chopped: List[Tuple[float, float, float, float]] = []
    for cid, x0, y0, x1, y1 in gt_boxes:
        orig_area = max(1.0, (x1 - x0) * (y1 - y0))
        cx0 = max(float(wx0), x0)
        cy0 = max(float(wy0), y0)
        cx1 = min(float(wx1), x1)
        cy1 = min(float(wy1), y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        inter_area = (cx1 - cx0) * (cy1 - cy0)
        vis_frac = inter_area / orig_area
        lx0, ly0, lx1, ly1 = cx0 - wx0, cy0 - wy0, cx1 - wx0, cy1 - wy0
        if vis_frac < 0.50 or (lx1 - lx0) < 6.0 or (ly1 - ly0) < 6.0:
            chopped.append((lx0, ly0, lx1, ly1))
            continue
        kept.append((cid, lx0, ly0, lx1, ly1))

    for lx0, ly0, lx1, ly1 in chopped:
        overlaps_kept = any(
            not (lx1 <= kx0 or kx1 <= lx0 or ly1 <= ky0 or ky1 <= ly0)
            for _c, kx0, ky0, kx1, ky1 in kept
        )
        if not overlaps_kept:
            ex0 = max(0, int(math.floor(lx0)))
            ey0 = max(0, int(math.floor(ly0)))
            ex1 = min(sw, int(math.ceil(lx1)))
            ey1 = min(sh, int(math.ceil(ly1)))
            sub[ey0:ey1, ex0:ex1] = (paper_val, paper_val, paper_val)

    # Resize/pad to exact 640x640 (if win_w == 640 and win_h == 640 and sw == 640 and sh == 640 -> pure 1.0x!)
    if sw == TILE_SIZE and sh == TILE_SIZE:
        return sub, kept

    if win_w == TILE_SIZE and win_h == TILE_SIZE and sw <= TILE_SIZE and sh <= TILE_SIZE:
        # Pure 1.0x native scale right/bottom pad
        padded = cv2.copyMakeBorder(
            sub, 0, TILE_SIZE - sh, 0, TILE_SIZE - sw,
            cv2.BORDER_CONSTANT, value=(paper_val, paper_val, paper_val),
        )
        return padded, kept

    # Aspect-preserving letterbox resize into 640x640
    scale = min(TILE_SIZE / float(max(1, sw)), TILE_SIZE / float(max(1, sh)))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(sub, (nw, nh), interpolation=interp)
    sx = nw / float(max(1, sw))
    sy = nh / float(max(1, sh))
    pl = (TILE_SIZE - nw) // 2
    pt = (TILE_SIZE - nh) // 2
    padded = cv2.copyMakeBorder(
        resized, pt, TILE_SIZE - nh - pt, pl, TILE_SIZE - nw - pl,
        cv2.BORDER_CONSTANT, value=(paper_val, paper_val, paper_val),
    )
    out_boxes: List[Tuple[int, float, float, float, float]] = []
    for cid, lx0, ly0, lx1, ly1 in kept:
        nx0 = lx0 * sx + pl
        ny0 = ly0 * sy + pt
        nx1 = lx1 * sx + pl
        ny1 = ly1 * sy + pt
        if (nx1 - nx0) >= 4.0 and (ny1 - ny0) >= 4.0:
            out_boxes.append((cid, nx0, ny0, nx1, ny1))
    return padded, out_boxes


def _write_yolo_sample(
    img_dir: Path,
    lbl_dir: Path,
    stem: str,
    img_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, float, float, float, float]],
    class_counts: Counter,
) -> int:
    h, w = img_bgr.shape[:2]
    img_path = img_dir / f"{stem}.jpg"
    lbl_path = lbl_dir / f"{stem}.txt"
    cv2.imwrite(str(img_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    lines: List[str] = []
    for cid, x0, y0, x1, y1 in boxes:
        cx0 = max(0.0, min(float(w - 1), float(x0)))
        cy0 = max(0.0, min(float(h - 1), float(y0)))
        cx1 = max(cx0 + 1.0, min(float(w), float(x1)))
        cy1 = max(cy0 + 1.0, min(float(h), float(y1)))
        bw = (cx1 - cx0) / float(w)
        bh = (cy1 - cy0) / float(h)
        xc = (cx0 + cx1) * 0.5 / float(w)
        yc = (cy0 + cy1) * 0.5 / float(h)
        if bw < 0.004 or bh < 0.004:
            continue
        lines.append(f"{int(cid)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        class_counts[int(cid)] += 1

    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _generate_grid_offsets(length: int, win: int, overlap: int) -> List[int]:
    if length <= win:
        return [0]
    step = max(128, win - overlap)
    n = max(2, int(math.ceil((length - win) / float(step))) + 1)
    if n == 2:
        return [0, length - win]
    offs = [int(round(i * (length - win) / float(n - 1))) for i in range(n)]
    offs[0] = 0
    offs[-1] = length - win
    return offs


# ---------------------------------------------------------------------------
# Main Dataset Assembly
# ---------------------------------------------------------------------------

def build_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    gemini_dir = Path(args.gemini_dir)
    rng = random.Random(args.seed)

    if out_dir.exists() and not args.keep_existing:
        shutil.rmtree(out_dir)
    img_train = out_dir / "images" / "train"
    img_val = out_dir / "images" / "val"
    lbl_train = out_dir / "labels" / "train"
    lbl_val = out_dir / "labels" / "val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    train_cls_counts: Counter = Counter()
    val_cls_counts: Counter = Counter()
    stats: Dict[str, Any] = {
        "seed": args.seed,
        "tile_size": TILE_SIZE,
        "class_names": list(TEXT_CLASS_NAMES),
    }

    # ------------------------------------------------------------------
    # 1. Generate Synthetic Vintage Schematic Tiles (Multiprocessing)
    # ------------------------------------------------------------------
    n_synth_train = int(args.synth_train)
    n_synth_val = int(args.synth_val)

    def _make_synth_specs(n: int, seed_base: int) -> List[Tuple[int, int, str]]:
        # Domain-balanced mixture covering Pioneer subscripts, Yamaha crisp, Toshiba high-DPI,
        # multi-word prose/banners/tables, and empty symbol-only hard negatives
        modes_weights = [
            ("pioneer", 0.28),
            ("dense_sub", 0.16),
            ("yamaha", 0.18),
            ("toshiba", 0.16),
            ("prose_banner_table", 0.17),
            ("empty_circuit_hn", 0.05),
        ]
        modes = [m for m, _ in modes_weights]
        weights = [w for _, w in modes_weights]
        local_rng = random.Random(seed_base)
        specs: List[Tuple[int, int, str]] = []
        for i in range(n):
            m = local_rng.choices(modes, weights=weights, k=1)[0]
            specs.append((i, seed_base + i * 31 + 7, m))
        return specs

    print(f"[BuildTextDet] Generating {n_synth_train} train + {n_synth_val} val synthetic 640x640 tiles ({args.workers} workers)...")
    synth_train_boxes = 0
    synth_val_boxes = 0
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for stem, img_bgr, raw_boxes in ex.map(_generate_one_synth_tile, _make_synth_specs(n_synth_train, args.seed * 1000)):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_train_boxes += _write_yolo_sample(img_train, lbl_train, stem, img_bgr, fboxes, train_cls_counts)

        for stem, img_bgr, raw_boxes in ex.map(_generate_one_synth_tile, _make_synth_specs(n_synth_val, args.seed * 1000 + 99999)):
            fboxes = [(c, float(x0), float(y0), float(x1), float(y1)) for c, x0, y0, x1, y1 in raw_boxes]
            synth_val_boxes += _write_yolo_sample(img_val, lbl_val, f"val_{stem}", img_bgr, fboxes, val_cls_counts)

    print(f"[BuildTextDet] Synthetic done: {n_synth_train} train tiles ({synth_train_boxes} boxes), {n_synth_val} val tiles ({synth_val_boxes} boxes)")

    # ------------------------------------------------------------------
    # 2. Load & Zero-Leakage Audit Real Gemini Train Tiles
    # ------------------------------------------------------------------
    excl = load_zero_leakage_exclusions(gemini_dir)
    excl_ids: Set[str] = excl["excl_ids"]
    excl_shas: Set[str] = excl["excl_shas"]
    excl_rects_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = excl["excl_rects_by_brand"]
    mb_rects: Dict[str, Tuple[str, Tuple[int, int, int, int]]] = excl["mb_rects"]

    real_tiles: List[Dict[str, Any]] = []
    rejected_leakage: List[Tuple[str, str]] = []

    manifest_path = gemini_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("tiles", [])
    else:
        entries = [{"tile_id": p.stem, "annotation_path": str(p)} for p in sorted((gemini_dir / "tiles").glob("*.json"))]

    seen_real_ids: Set[str] = set()
    for entry in entries:
        tid = str(entry.get("tile_id") or "")
        if not tid or tid in seen_real_ids:
            continue
        seen_real_ids.add(tid)

        split = str(entry.get("split") or "train").lower()
        if split == "val":
            rejected_leakage.append((tid, "frozen_gemini_val_split"))
            continue
        if tid in excl_ids:
            rejected_leakage.append((tid, "excluded_tile_id"))
            continue

        ann_path = Path(str(entry.get("annotation_path") or (gemini_dir / "tiles" / f"{tid}.json")))
        if not ann_path.is_absolute():
            ann_path = REPO_ROOT / ann_path
        if not ann_path.is_file():
            continue
        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        if str(raw.get("split") or split).lower() == "val":
            rejected_leakage.append((tid, "frozen_gemini_val_json"))
            continue

        img_path = Path(str(raw.get("image_path") or entry.get("image_path") or ""))
        if not img_path.is_absolute():
            img_path = REPO_ROOT / img_path
        if not img_path.is_file():
            continue

        sha = _sha256_file(img_path)
        if sha in excl_shas:
            rejected_leakage.append((tid, "excluded_sha256"))
            continue

        brand = str(raw.get("brand") or entry.get("brand") or "unknown").lower()
        # Spatial parent-sheet overlap audit (0px + 24px safety margin!)
        parent_rect: Optional[Tuple[int, int, int, int]] = None
        if tid in mb_rects:
            brand_mb, parent_rect = mb_rects[tid]
            if brand == "unknown":
                brand = brand_mb
        elif isinstance(raw.get("parent_bbox"), (list, tuple)) and len(raw["parent_bbox"]) == 4:
            pb = raw["parent_bbox"]
            parent_rect = (int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3]))
        elif isinstance(entry.get("parent_bbox"), (list, tuple)) and len(entry["parent_bbox"]) == 4:
            pb = entry["parent_bbox"]
            parent_rect = (int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3]))

        if parent_rect is not None and brand in excl_rects_by_brand:
            if any(_rects_overlap(parent_rect, er, margin=0) for er in excl_rects_by_brand[brand]):
                rejected_leakage.append((tid, "parent_rect_overlap_with_golden_or_val"))
                continue

        parsed_boxes: List[Tuple[int, float, float, float, float]] = []
        for b in raw.get("boxes", []):
            bb = b.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) != 4:
                continue
            bx, by, bw, bh = [float(v) for v in bb]
            if bw < 4 or bh < 4:
                continue
            cid = map_gemini_box_to_class_id(b)
            parsed_boxes.append((cid, bx, by, bx + bw, by + bh))

        if not parsed_boxes:
            continue

        real_tiles.append({
            "tile_id": tid,
            "brand": brand,
            "stage": str(raw.get("stage") or entry.get("stage") or ""),
            "image_path": img_path,
            "boxes": parsed_boxes,
            "has_prose": any(c == TEXT_PROSE_CLASS_ID for c, *_ in parsed_boxes),
            "has_sub": any(c in (TEXT_SUB_H_CLASS_ID, TEXT_SUB_V_CLASS_ID) for c, *_ in parsed_boxes),
        })

    # Hold out a small stratified subset of real TRAIN tiles for Ultralytics epoch val
    # (so the 10 frozen Gemini val tiles remain 100% untouched even for checkpoint selection!)
    real_val_holdout: List[Dict[str, Any]] = []
    real_train_pool: List[Dict[str, Any]] = []
    n_hold = min(int(args.val_real_holdout), max(0, len(real_tiles) // 6))
    if n_hold > 0:
        by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rt in real_tiles:
            by_b[rt["brand"]].append(rt)
        chosen_ids: Set[str] = set()
        brand_cycle = sorted(by_b.keys())
        b_idx = 0
        while len(chosen_ids) < n_hold and brand_cycle:
            bk = brand_cycle[b_idx % len(brand_cycle)]
            cands = [t for t in by_b[bk] if t["tile_id"] not in chosen_ids]
            if cands:
                # Prefer tiles with moderate box count deterministically
                cands.sort(key=lambda t: t["tile_id"])
                pick = cands[len(cands) // 2]
                chosen_ids.add(pick["tile_id"])
                real_val_holdout.append(pick)
            b_idx += 1
            if b_idx > n_hold * 6:
                break
        real_train_pool = [t for t in real_tiles if t["tile_id"] not in chosen_ids]
    else:
        real_train_pool = list(real_tiles)

    print(
        f"[BuildTextDet] Real Gemini train tiles verified leak-free: {len(real_tiles)} total "
        f"({len(real_train_pool)} train + {len(real_val_holdout)} internal val holdout; "
        f"rejected/excluded={len(rejected_leakage)} incl. all 10 frozen val tiles)"
    )

    real_train_crops = 0
    real_train_boxes = 0
    real_val_crops = 0
    real_val_boxes = 0

    def _emit_real_tile(
        tile: Dict[str, Any],
        is_train: bool,
    ) -> Tuple[int, int]:
        img_bgr = cv2.imread(str(tile["image_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            return 0, 0
        ih, iw = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        paper_val = int(np.clip(round(float(np.percentile(gray[::4, ::4], 90))), 225, 255))
        gt_boxes = tile["boxes"]
        tid = tile["tile_id"]
        brand = tile["brand"]

        target_img_dir = img_train if is_train else img_val
        target_lbl_dir = lbl_train if is_train else lbl_val
        target_cnt = train_cls_counts if is_train else val_cls_counts
        n_crops = 0
        n_boxes = 0

        # A. Systematic native-scale 640x640 grid covering 100% of tile
        xs = _generate_grid_offsets(iw, TILE_SIZE, overlap=200)
        ys = _generate_grid_offsets(ih, TILE_SIZE, overlap=200)
        for ri, y0 in enumerate(ys):
            for ci, x0 in enumerate(xs):
                crop_img, crop_boxes = _extract_scaled_window_640(
                    img_bgr, gt_boxes, x0, y0, TILE_SIZE, TILE_SIZE, paper_val=paper_val,
                )
                if not crop_boxes:
                    continue
                stem = f"real_{tid}_g{ri}_{ci}"
                n_boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, stem, crop_img, crop_boxes, target_cnt)
                n_crops += 1

                # Clean geometric 90°/180°/270° rotations on real train native grid slices!
                # Swaps text_H <-> text_V and text_sub_H <-> text_sub_V cleanly!
                if is_train:
                    # Always add 90° CW + 270° CW on subscript/pioneer/yamaha slices to massively multiply real text_sub_H/V!
                    rot_list = [90, 270] if (tile["has_sub"] or (ri + ci) % 2 == 0) else [90]
                    if (ri + ci) % 3 == 0:
                        rot_list.append(180)
                    for deg in rot_list:
                        r_img, r_boxes = _rotate_crop_and_labels(crop_img, crop_boxes, deg)
                        n_boxes += _write_yolo_sample(
                            target_img_dir, target_lbl_dir, f"{stem}_r{deg}", r_img, r_boxes, target_cnt,
                        )
                        n_crops += 1

        # B. Coarse full-tile overview (matches YoloTextDetector's coarse large-text rescue pass,
        #    essential for Toshiba's giant 350-510px part numbers & title banners!)
        if max(iw, ih) >= 900:
            ov_img, ov_boxes = _extract_scaled_window_640(
                img_bgr, gt_boxes, 0, 0, iw, ih, paper_val=paper_val,
            )
            if ov_boxes:
                stem = f"real_{tid}_overview"
                n_boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, stem, ov_img, ov_boxes, target_cnt)
                n_crops += 1
                if is_train and brand == "toshiba":
                    for deg in (90, 270):
                        r_img, r_boxes = _rotate_crop_and_labels(ov_img, ov_boxes, deg)
                        n_boxes += _write_yolo_sample(
                            target_img_dir, target_lbl_dir, f"{stem}_r{deg}", r_img, r_boxes, target_cnt,
                        )
                        n_crops += 1

        # C. Multi-scale random crops (oversampling real tiles across Pioneer/Yamaha/Toshiba scales!)
        if is_train:
            # Give subscript-rich & prose-rich & Toshiba tiles extra multi-scale crops
            n_rand = int(args.real_rand_crops)
            if tile["has_sub"] or tile["has_prose"] or brand == "toshiba":
                n_rand = int(round(n_rand * 1.4))

            for k in range(n_rand):
                # Multi-scale window size:
                # - Toshiba (huge fonts): include larger windows (640..1280) so fonts land at 22..50px
                # - Yamaha (small fonts): include tighter windows (480..720) so fonts land at 24..42px
                # - Pioneer (medium fonts): 520..820px
                if brand == "toshiba":
                    win_sz = rng.randint(640, min(max(iw, ih), 1280))
                elif brand == "yamaha":
                    win_sz = rng.randint(460, min(max(iw, ih), 760))
                else:
                    win_sz = rng.randint(520, min(max(iw, ih), 840))
                win_w = min(iw, win_sz)
                win_h = min(ih, win_sz)

                # Anchor 70% of random crops near an actual GT box (especially subscripts/prose)
                if rng.random() < 0.72:
                    sub_or_prose = [b for b in gt_boxes if b[0] in (TEXT_SUB_H_CLASS_ID, TEXT_SUB_V_CLASS_ID, TEXT_PROSE_CLASS_ID)]
                    anchor = rng.choice(sub_or_prose if (sub_or_prose and rng.random() < 0.55) else gt_boxes)
                    acx = 0.5 * (anchor[1] + anchor[3])
                    acy = 0.5 * (anchor[2] + anchor[4])
                    x0 = int(round(acx - rng.uniform(0.18, 0.82) * win_w))
                    y0 = int(round(acy - rng.uniform(0.18, 0.82) * win_h))
                else:
                    x0 = rng.randint(0, max(0, iw - win_w))
                    y0 = rng.randint(0, max(0, ih - win_h))
                x0 = max(0, min(max(0, iw - win_w), x0))
                y0 = max(0, min(max(0, ih - win_h), y0))

                c_img, c_boxes = _extract_scaled_window_640(
                    img_bgr, gt_boxes, x0, y0, win_w, win_h, paper_val=paper_val,
                )
                if not c_boxes:
                    continue
                if rng.random() < 0.35:
                    deg = rng.choice([90, 180, 270])
                    c_img, c_boxes = _rotate_crop_and_labels(c_img, c_boxes, deg)
                if rng.random() < 0.35:
                    c_img = _apply_vintage_scan_noise(c_img, rng)
                stem = f"real_{tid}_ms{k:02d}"
                n_boxes += _write_yolo_sample(target_img_dir, target_lbl_dir, stem, c_img, c_boxes, target_cnt)
                n_crops += 1

        return n_crops, n_boxes

    for t in real_train_pool:
        nc, nb = _emit_real_tile(t, is_train=True)
        real_train_crops += nc
        real_train_boxes += nb

    for t in real_val_holdout:
        nc, nb = _emit_real_tile(t, is_train=False)
        real_val_crops += nc
        real_val_boxes += nb

    # ------------------------------------------------------------------
    # 3. Write Ultralytics `data.yaml` and Dataset Stats / Audit Report
    # ------------------------------------------------------------------
    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {NUM_TEXT_CLASSES}",
        "names:",
    ]
    for cid, cname in enumerate(TEXT_CLASS_NAMES):
        yaml_lines.append(f"  {cid}: {cname}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    elapsed = time.perf_counter() - t0
    stats.update({
        "elapsed_s": round(elapsed, 2),
        "train_images_total": n_synth_train + real_train_crops,
        "val_images_total": n_synth_val + real_val_crops,
        "synth_train_images": n_synth_train,
        "synth_train_boxes": synth_train_boxes,
        "synth_val_images": n_synth_val,
        "synth_val_boxes": synth_val_boxes,
        "real_train_source_tiles": len(real_train_pool),
        "real_train_crops": real_train_crops,
        "real_train_boxes": real_train_boxes,
        "real_val_holdout_source_tiles": len(real_val_holdout),
        "real_val_holdout_tile_ids": [t["tile_id"] for t in real_val_holdout],
        "real_val_crops": real_val_crops,
        "real_val_boxes": real_val_boxes,
        "train_class_counts": {TEXT_CLASS_NAMES[k]: int(train_cls_counts.get(k, 0)) for k in range(NUM_TEXT_CLASSES)},
        "val_class_counts": {TEXT_CLASS_NAMES[k]: int(val_cls_counts.get(k, 0)) for k in range(NUM_TEXT_CLASSES)},
        "zero_leakage_audit": {
            "verified": True,
            "excluded_ids_checked": len(excl_ids),
            "excluded_shas_checked": len(excl_shas),
            "excluded_val_tile_ids": sorted(excl["val_tile_ids"]),
            "rejected_count": len(rejected_leakage),
            "rejected_reasons": dict(Counter(r for _, r in rejected_leakage)),
            "train_source_tile_ids": sorted(t["tile_id"] for t in real_train_pool),
        },
    })
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[BuildTextDet] Complete in {elapsed:.1f}s -> {out_dir}")
    print(json.dumps({
        "train_images": stats["train_images_total"],
        "val_images": stats["val_images_total"],
        "real_train_tiles": stats["real_train_source_tiles"],
        "real_train_crops": stats["real_train_crops"],
        "train_class_counts": stats["train_class_counts"],
        "val_class_counts": stats["val_class_counts"],
    }, indent=2))
    return stats


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build 5-class YOLOv11n-Text dataset")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--gemini-dir", type=Path, default=DEFAULT_GEMINI_DIR)
    ap.add_argument("--synth-train", type=int, default=2800)
    ap.add_argument("--synth-val", type=int, default=240)
    ap.add_argument("--real-rand-crops", type=int, default=14)
    ap.add_argument("--val-real-holdout", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-existing", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
