"""Vintage scan aging, halftone/stipple rendering, text/stencil/callout helpers,
non-wire outline/PCB distractors, wire-field mask rasterization & transforms.
"""

from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CROSSING_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
)
from training.datagen.synth.synth_primitives import (
    COMP_BODY_EXCLUDED_TYPES,
    IND_CLASS_ID,
    Annotation,
    PlacedSymbol,
    WireSeg,
)


# ---------------------------------------------------------------------------
# Font discovery (cached per process)
# ---------------------------------------------------------------------------

_FONT_PATHS_REGULAR: List[str] = [
    "/Library/Fonts/RobotoCondensed-Regular-3.016.ttf",
    "/Library/Fonts/RobotoCondensed-Medium-3.016.ttf",
    "/Library/Fonts/Roboto-Regular-3.016.ttf",
    "/Library/Fonts/GoogleSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

_FONT_PATHS_BOLD: List[str] = [
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/Library/Fonts/RobotoCondensed-Bold-3.016.ttf",
    "/Library/Fonts/Roboto-Bold-3.016.ttf",
    "/Library/Fonts/GoogleSans-Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
]

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_AVAILABLE_REGULAR: Optional[List[str]] = None
_AVAILABLE_BOLD: Optional[List[str]] = None


def _get_font(size: int, bold: bool, rng: random.Random) -> Optional[ImageFont.FreeTypeFont]:
    global _AVAILABLE_REGULAR, _AVAILABLE_BOLD
    if _AVAILABLE_REGULAR is None:
        _AVAILABLE_REGULAR = [p for p in _FONT_PATHS_REGULAR if os.path.exists(p)]
    if _AVAILABLE_BOLD is None:
        _AVAILABLE_BOLD = [p for p in _FONT_PATHS_BOLD if os.path.exists(p)]
    pool = _AVAILABLE_BOLD if (bold and _AVAILABLE_BOLD) else _AVAILABLE_REGULAR
    if not pool:
        return None
    path = rng.choice(pool)
    key = (path, size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
        except Exception:
            return None
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
# Text rendering helper (supports PIL TTF + Hershey stencil + 90 deg rotation)
# ---------------------------------------------------------------------------

def draw_text_pil_or_cv(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    size: int = 16,
    bold: bool = False,
    vertical: bool = False,
    ink: Tuple[int, int, int] = (0, 0, 0),
    rng: Optional[random.Random] = None,
    center: bool = False,
) -> Tuple[int, int, int, int]:
    """Render crisp horizontal or 90°-CCW vertical schematic text onto BGR img.
    Returns drawn (x1, y1, x2, y2).
    """
    if rng is None:
        rng = random.Random(0)
    H, W = img.shape[:2]
    use_hershey = rng.random() < 0.22 and len(text) <= 10 and all(ord(c) < 128 for c in text)
    if use_hershey:
        font_face = cv2.FONT_HERSHEY_SIMPLEX if not bold else cv2.FONT_HERSHEY_DUPLEX
        fscale = max(0.38, size / 28.0)
        thick = 2 if (bold or size >= 18) else 1
        (tw, th), base = cv2.getTextSize(text, font_face, fscale, thick)
        pad = 4
        patch = np.full((th + base + 2 * pad, tw + 2 * pad), 255, dtype=np.uint8)
        cv2.putText(patch, text, (pad, pad + th), font_face, fscale, 0, thick, cv2.LINE_AA)
        mask = patch < 200
    else:
        font = _get_font(size, bold, rng)
        if font is None:
            font = ImageFont.load_default()
        dummy = Image.new("L", (4, 4), 255)
        dd = ImageDraw.Draw(dummy)
        bb = dd.textbbox((0, 0), text, font=font)
        tw = max(4, bb[2] - bb[0])
        th = max(4, bb[3] - bb[1])
        pad = 3
        pil_im = Image.new("L", (tw + 2 * pad, th + 2 * pad), 255)
        draw = ImageDraw.Draw(pil_im)
        draw.text((pad - bb[0], pad - bb[1]), text, fill=0, font=font)
        arr = np.array(pil_im)
        mask = arr < 190

    if vertical:
        # Rotate 90° CCW (reads bottom-to-top, standard Pioneer schematic convention!)
        mask = np.rot90(mask, k=1)

    mh, mw = mask.shape
    x0 = int(x - mw // 2) if center else int(x)
    y0 = int(y - mh // 2) if center else int(y)

    # Clip to canvas
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x0 + mw)
    dy1 = min(H, y0 + mh)
    if dx1 > dx0 and dy1 > dy0:
        sub_mask = mask[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        roi = img[dy0:dy1, dx0:dx1]
        roi[sub_mask] = ink
    return (dx0, dy0, dx1, dy1)


# ---------------------------------------------------------------------------
# Realistic vintage text generators
# ---------------------------------------------------------------------------

def random_component_label(comp_type: str, idx: int, style: str, rng: random.Random) -> Tuple[str, str]:
    """Return (refdes, value_or_part) realistic for vintage schematics."""
    num = idx + rng.randint(1, 130)
    if comp_type == "res":
        if rng.random() < 0.12:
            ref = f"VR{rng.randint(1,6)}{rng.choice(['a','b',''])}"
            val = rng.choice(["10K", "50K", "100K", "100K A2", "250K", "5K"])
        else:
            ref = f"R{num}"
            val = rng.choice([
                "22", "47", "100", "220", "300", "470", "510", "1K", "1.2K", "1.6K", "2.2K",
                "2.4K", "2.7K", "3.3K", "3.6K", "3.9K", "4.3K", "4.7K", "6.8K", "10K", "12K",
                "15K", "16K", "18K", "22K", "33K", "47K", "51K", "56K", "62K", "75K", "100K",
                "110K", "120K", "180K", "220K", "240K", "330K", "430K", "470K", "560K", "910K",
                "1M", "2.2M", "4.7M", "2k2", "3k3", "4k7", "10k", "47k", "100k", "150(5W)",
            ])
        return ref, val
    if comp_type == "cap":
        if rng.random() < 0.15:
            ref = f"{rng.choice(['VC','TC'])}{rng.randint(1,6)}"
            val = rng.choice(["", "15P", "20P", "30P"])
        else:
            ref = f"C{num}"
            val = rng.choice([
                "5P", "10P", "15P", "18P", "22P", "39P", "47P", "56P", "100P", "220P",
                "470P", "1000P", "1200P", "0.001", "0.0022", "0.0035", "0.0047", "0.01",
                "0.018", "0.022", "0.047", "0.068", "0.1", "0.47", "10n", "22n", "100n", "1u",
            ])
        return ref, val
    if comp_type == "polcap":
        ref = f"C{num}"
        if style == "pioneer" or rng.random() < 0.65:
            val = rng.choice([
                "0.1/35", "0.47/50", "1/25", "1/50", "2.2/25", "4.7/25", "6.8/16",
                "10/16", "10/25", "10/35", "22/25", "47/6", "47/16", "47/25",
                "100/16", "100/25", "100/35", "220/50", "470/50",
            ])
        else:
            val = rng.choice(["4.7u", "10u", "22u", "47u", "100u", "220u", "470u"])
        return ref, val
    if comp_type == "ind":
        return f"L{rng.randint(1,18)}", rng.choice(["1.2uH", "2.2uH", "4.7uH", "10uH", "18uH", "47uH", "100uH", "10mH"])
    if comp_type == "transformer":
        return f"T{rng.randint(1,9)}", rng.choice(["", "10.7MHz", "455KHz", "IFT", "OSC"])
    if comp_type == "antenna":
        return rng.choice(["ANT", "ANT1", "FM ANT", "AM ANT"]), ""
    if comp_type == "diode":
        return f"D{rng.randint(1,25)}", rng.choice(["1S2473", "1S1555", "1N4148", "1N4004", "1S2076", "OA90"])
    if comp_type == "zener":
        return rng.choice([f"ZD{rng.randint(1,18)}", f"D{rng.randint(10,25)}"]), rng.choice(["WZ-140", "WZ-061", "WZ-130", "1N4742", "5.6V", "12V", "14V"])
    if comp_type == "npn":
        ref = f"{rng.choice(['Q','Q','TR'])}{rng.randint(1,25)}"
        part = rng.choice(["2SC1312", "2SC945A", "2SC1815", "2SD313", "2SC1345", "BC109", "BC338", "2N3904", "2SC828"])
        return ref, part
    if comp_type == "pnp":
        ref = f"{rng.choice(['Q','Q','TR'])}{rng.randint(1,25)}"
        part = rng.choice(["2SA733", "2SA726", "2SA816", "2SA1015", "2SB507", "BC557", "2N3906"])
        return ref, part
    if comp_type == "njf":
        return f"Q{rng.randint(1,12)}", rng.choice(["2SK55", "2SK30AW", "2SK30A", "2SK19", "2N5457", "J201", "BF245"])
    if comp_type == "pjf":
        return f"Q{rng.randint(1,12)}", rng.choice(["2SJ74", "2SJ44", "2N5460", "J175", "2SJ103"])
    if comp_type == "nmos":
        return f"Q{rng.randint(1,12)}", rng.choice(["2N7000", "BS170", "IRF540", "3SK45", "2SK134"])
    if comp_type == "pmos":
        return f"Q{rng.randint(1,12)}", rng.choice(["BS250", "IRF9540", "2SJ49", "VP2106"])
    if comp_type == "opamp":
        return rng.choice([f"Q{rng.randint(8,14)}", f"U{rng.randint(1,4)}A", f"IC{rng.randint(1,4)}"]), rng.choice(["TA7136P", "NE5532", "LM741", "TL072", "uPC4558"])
    if comp_type == "ic":
        return f"IC{rng.randint(1,6)}", rng.choice(["HA1137", "HA1156W-P", "PA3001", "TA7317P", "uPC577H", "LM386", "NE555", "CA3089"])
    if comp_type == "voltage":
        return rng.choice(["V1", "B1", "BT1", ""]), rng.choice(["12V", "15V", "9V", "1v5", "24V", "+B"])
    if comp_type == "crystal":
        ref = rng.choice([
            f"Z{rng.choice([101, 102, 103, 1, 2])}",
            f"CF{rng.randint(1, 4)}",
            f"X{rng.randint(1, 4)}",
            f"Y{rng.randint(1, 3)}",
            f"XTAL{rng.randint(1, 2)}",
            f"T{rng.choice([103, 104, 105])}",
        ])
        val = rng.choice([
            "10.7MM", "10.7MHz", "10.7M", "455K", "455kHz",
            "3.58MHz", "3.58M", "19K", "4.5M", "4.5MHz",
        ])
        return ref, val
    return "", ""


def _draw_local_halftone_band(
    img: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rng: random.Random,
    *,
    red_tint: bool = False,
) -> None:
    """Draw an authentic vintage halftone stipple dot band (like `T103` & `Z101 10.7MM`)."""
    ih, iw = img.shape[:2]
    rx0, ry0 = max(0, int(round(min(x1, x2)))), max(0, int(round(min(y1, y2))))
    rx1, ry1 = min(iw - 1, int(round(max(x1, x2)))), min(ih - 1, int(round(max(y1, y2))))
    if rx1 - rx0 < 8 or ry1 - ry0 < 6:
        return
    step = rng.randint(5, 8)
    dot_r = rng.choice([1, 1, 2])
    dot_col = (75, 55, 205) if red_tint else (45, 45, 45)
    row_i = 0
    for yy in range(ry0 + 2, ry1 - 1, step):
        x_off = (step // 2) if (row_i % 2 == 1) else 0
        for xx in range(rx0 + 2 + x_off, rx1 - 1, step):
            cv2.circle(img, (xx, yy), dot_r, dot_col, -1, cv2.LINE_AA)
        row_i += 1


# ---------------------------------------------------------------------------
# Background & Hard-Negative Distractors
# ---------------------------------------------------------------------------

def draw_halftone_stipple_bands(
    img: np.ndarray,
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
    allow_border_lines: bool = False,
):
    """Draw authentic Pioneer-style regular 2x2 stipple dot shading bands behind circuit ink!"""
    H, W = img.shape[:2]
    n_bands = rng.choices([1, 2, 3], weights=[0.40, 0.45, 0.15])[0]
    dot_step = rng.choice([6, 7, 8])
    dot_val = rng.randint(10, 55)
    staggered = rng.random() < 0.78
    dot_2x2 = rng.random() < 0.75
    for _ in range(n_bands):
        vertical = rng.random() < 0.72
        band_w = rng.randint(52, 118)
        if vertical:
            x0 = rng.randint(12, max(13, W - band_w - 12))
            x1 = min(W, x0 + band_w)
            y0, y1 = 0, H
            if allow_border_lines and rng.random() < 0.25:
                cv2.line(img, (x0, 0), (x0, H), (25, 25, 25), 2)
                cv2.line(img, (x1 - 1, 0), (x1 - 1, H), (25, 25, 25), 2)
                if outline_mask is not None:
                    cv2.line(outline_mask, (x0, 0), (x0, H), 255, 2, cv2.LINE_8)
                    cv2.line(outline_mask, (x1 - 1, 0), (x1 - 1, H), 255, 2, cv2.LINE_8)
        else:
            y0 = rng.randint(12, max(13, H - band_w - 12))
            y1 = min(H, y0 + band_w)
            x0, x1 = 0, W

        yy = np.arange(y0 + 2, y1 - 3, dot_step)
        xx = np.arange(x0 + 2, x1 - 3, dot_step)
        if len(yy) == 0 or len(xx) == 0:
            continue

        def _stamp(ys_arr, xs_arr):
            if len(ys_arr) == 0 or len(xs_arr) == 0:
                return
            img[np.ix_(ys_arr, xs_arr)] = (dot_val, dot_val, dot_val)
            if dot_2x2:
                img[np.ix_(np.minimum(H - 1, ys_arr + 1), xs_arr)] = (dot_val, dot_val, dot_val)
                img[np.ix_(ys_arr, np.minimum(W - 1, xs_arr + 1))] = (dot_val + 20, dot_val + 20, dot_val + 20)

        if staggered:
            ys_even = yy[::2]
            ys_odd = yy[1::2]
            xs_odd = xx + dot_step // 2
            xs_odd = xs_odd[xs_odd < x1 - 2]
            _stamp(ys_even, xx)
            _stamp(ys_odd, xs_odd)
        else:
            _stamp(yy, xx)


_HYPHENATED_VINTAGE_LABELS: Tuple[str, ...] = (
    "CCT-IF-",
    "R43-A",
    "AF-AMP-1",
    "RF-MIX-",
    "IF-10.7M",
    "VR1-A",
    "VR2-B",
    "S2-B",
    "Q13-E",
    "L-CH-OUT",
    "R-CH-IN",
    "C104-B",
    "T103-1",
    "PWR-AMP-",
    "FM-DET-",
    "EQ-AMP-A",
)

_TERMINAL_POST_LABELS: Tuple[str, ...] = (
    "PIN_30", "PIN_1", "PIN_8", "E1", "IN1", "E2", "IN2", "OUT1",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "14", "15", "16",
    "20", "22", "25", "28", "30", "31", "34", "36", "IN", "OUT", "+B", "GND",
)


def _line_collides_parallel_wires(
    coord: float,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    wires: Sequence[WireSeg],
    half_thick: float,
    margin: float = 10.0,
) -> bool:
    """Return True if a vertical (`is_vertical=True`) or horizontal line at `coord` spanning
    `[span_lo, span_hi]` overlaps any parallel electrical wire within `half_thick + w.t/2 + margin`.
    """
    target_ch = 1 if is_vertical else 0
    for w in wires:
        if w.wire_channel != target_ch:
            continue
        if is_vertical:
            w_coord = 0.5 * (w.x1 + w.x2)
            w_lo, w_hi = min(w.y1, w.y2), max(w.y1, w.y2)
        else:
            w_coord = 0.5 * (w.y1 + w.y2)
            w_lo, w_hi = min(w.x1, w.x2), max(w.x1, w.x2)
        if w_hi < span_lo - 6.0 or w_lo > span_hi + 6.0:
            continue
        if abs(w_coord - coord) <= (half_thick + 0.5 * float(w.thickness) + margin):
            return True
    return False


def _line_collides_boxes(
    coord: float,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    boxes: Sequence[Tuple[float, float, float, float]],
    half_thick: float,
    margin: float = 4.0,
) -> bool:
    pad = half_thick + margin
    for bx1, by1, bx2, by2 in boxes:
        if is_vertical:
            if (by2 >= span_lo and by1 <= span_hi) and (bx1 - pad <= coord <= bx2 + pad):
                return True
        else:
            if (bx2 >= span_lo and bx1 <= span_hi) and (by1 - pad <= coord <= by2 + pad):
                return True
    return False


def _find_clear_coord(
    preferred: int,
    lo: int,
    hi: int,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    wires: Sequence[WireSeg],
    boxes: Sequence[Tuple[float, float, float, float]],
    thickness: float,
    *,
    margin: float = 10.0,
    check_boxes: bool = True,
) -> Optional[int]:
    """Find an integer coordinate in `[lo, hi]` closest to `preferred` that is strictly clear
    of parallel wires (and optionally `boxes`).
    """
    if lo > hi:
        return None
    half_t = 0.5 * float(max(1, int(round(thickness))))
    pref = max(lo, min(hi, int(preferred)))
    max_delta = max(pref - lo, hi - pref)
    for d in range(0, max_delta + 1, 2):
        cands = [pref] if d == 0 else [pref - d, pref + d]
        for c in cands:
            if c < lo or c > hi:
                continue
            if _line_collides_parallel_wires(float(c), is_vertical, span_lo, span_hi, wires, half_t, margin=margin):
                continue
            if check_boxes and _line_collides_boxes(float(c), is_vertical, span_lo, span_hi, boxes, half_t, margin=3.0):
                continue
            return int(c)
    return None


def draw_dashdot_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int,
    ink: Tuple[int, int, int],
    *,
    dash_len: float = 26.0,
    gap: float = 9.0,
    dot_len: float = 3.5,
    double_dot: bool = False,
    phase: float = 0.0,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw authentic Pioneer `- . - . -` or bold `━━ · ━━` PCB/board divider line onto `img`
    and pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    t_int = max(1, int(round(thickness)))
    dot_l = max(2.0, float(dot_len))
    period = dash_len + gap + (2.0 * (dot_l + gap) if double_dot else (dot_l + gap))
    ph = float(phase) % max(1e-3, period)
    pos = ph - period if ph > 0.0 else 0.0

    def _seg(a: float, b: float) -> None:
        sa = max(0.0, a)
        sb = min(dist, b)
        if sb <= sa:
            return
        p0 = (int(round(x1 + ux * sa)), int(round(y1 + uy * sa)))
        p1 = (int(round(x1 + ux * sb)), int(round(y1 + uy * sb)))
        cv2.line(img, p0, p1, ink, t_int, cv2.LINE_AA)
        if outline_mask is not None:
            cv2.line(outline_mask, p0, p1, 255, t_int, cv2.LINE_8)

    while pos < dist:
        e1 = pos + dash_len
        _seg(pos, e1)
        cur = e1 + gap
        if cur < dist:
            e2 = cur + dot_l
            _seg(cur, e2)
            cur = e2 + gap
        if double_dot and cur < dist:
            e3 = cur + dot_l
            _seg(cur, e3)
            cur = e3 + gap
        pos = cur


def draw_dashed_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: float,
    ink: Tuple[int, int, int],
    dash_len: float = 16.0,
    gap_len: float = 10.0,
    *,
    phase: float = 0.0,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw periodic `- - - - -` dashed subcircuit/shield/ganging line onto `img` and
    pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    t_int = max(1, int(round(thickness)))
    period = max(2.0, float(dash_len) + float(gap_len))
    ph = float(phase) % period
    pos = ph - period if ph > 0.0 else 0.0
    while pos < dist:
        sa = max(0.0, pos)
        sb = min(dist, pos + dash_len)
        if sb > sa:
            p0 = (int(round(x1 + ux * sa)), int(round(y1 + uy * sa)))
            p1 = (int(round(x1 + ux * sb)), int(round(y1 + uy * sb)))
            cv2.line(img, p0, p1, ink, t_int, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, p0, p1, 255, t_int, cv2.LINE_8)
        pos += period


def draw_dotted_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    ink: Tuple[int, int, int],
    step: float = 10.0,
    *,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw periodic `· · · · ·` dotted subcircuit/shield border line onto `img` and
    pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    r = max(1, int(radius))
    while pos <= dist:
        px = int(round(x1 + ux * pos))
        py = int(round(y1 + uy * pos))
        cv2.circle(img, (px, py), r, ink, -1, cv2.LINE_AA)
        if outline_mask is not None:
            cv2.circle(outline_mask, (px, py), r, 255, -1, cv2.LINE_8)
        pos += step


def draw_enclosure_box(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    kind: str,
    thickness: float,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    sides: Optional[Sequence[str]] = None,
    dash_len: Optional[float] = None,
    gap_len: Optional[float] = None,
    step: Optional[float] = None,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw a closed or open dotted, dashed, or dash-dot module/shield enclosure rectangle
    onto `img` and pixel-for-pixel onto `outline_mask` (when provided).
    """
    active_sides = tuple(sides) if sides is not None else ("top", "bottom", "left", "right")
    segs = {
        "top": (x0, y0, x1, y0),
        "bottom": (x0, y1, x1, y1),
        "left": (x0, y0, x0, y1),
        "right": (x1, y0, x1, y1),
    }
    t_int = max(1, int(round(thickness)))
    if kind == "dotted":
        st = float(step) if step is not None else rng.uniform(7.5, 14.5)
        r = max(1, min(3, t_int // 2 + 1))
        for sname in active_sides:
            if sname in segs:
                draw_dotted_line(img, *segs[sname], r, ink, step=st, outline_mask=outline_mask)
    elif kind == "dashed":
        dl = float(dash_len) if dash_len is not None else rng.uniform(8.0, 45.0)
        gl = float(gap_len) if gap_len is not None else rng.uniform(4.0, 22.0)
        for sname in active_sides:
            if sname in segs:
                draw_dashed_line(img, *segs[sname], t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
    else:
        dl = float(dash_len) if dash_len is not None else rng.uniform(16.0, 38.0)
        gl = float(gap_len) if gap_len is not None else rng.uniform(6.0, 15.0)
        dot_l = max(2.5, t_int * rng.uniform(0.7, 1.1))
        dbl = rng.random() < 0.20
        for sname in active_sides:
            if sname in segs:
                draw_dashdot_line(
                    img, *segs[sname], t_int, ink,
                    dash_len=dl, gap=gl, dot_len=dot_l, double_dot=dbl, outline_mask=outline_mask,
                )


def draw_heavy_divider_bar(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int,
    ink: Tuple[int, int, int],
    *,
    double_rule: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> None:
    """Draw a heavy `8..12 px` solid PCB/sheet divider bar (Yamaha CR-620 style), optionally
    paired with a thinner parallel double-rule accent, pixel-exact on `img` & `outline_mask`.
    """
    t = max(6, int(round(thickness)))
    cv2.line(img, (x1, y1), (x2, y2), ink, t, cv2.LINE_AA)
    if outline_mask is not None:
        cv2.line(outline_mask, (x1, y1), (x2, y2), 255, t, cv2.LINE_8)
    if double_rule:
        off = t // 2 + 5
        t2 = max(2, t // 4)
        if abs(y2 - y1) <= abs(x2 - x1):
            # Horizontal bar -> parallel thin rule offset vertically
            ry = y1 + off if y1 + off < img.shape[0] - 4 else y1 - off
            cv2.line(img, (x1, ry), (x2, ry), ink, t2, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, (x1, ry), (x2, ry), 255, t2, cv2.LINE_8)
        else:
            rx = x1 + off if x1 + off < img.shape[1] - 4 else x1 - off
            cv2.line(img, (rx, y1), (rx, y2), ink, t2, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, (rx, y1), (rx, y2), 255, t2, cv2.LINE_8)


def draw_callout_box(
    img: np.ndarray,
    cx: int,
    cy: int,
    text: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    border_ink: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
    font_size: int = 14,
    bold: bool = True,
    hollow: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """Draw a decorative title or DC voltage callout box (`[3V]`, `[0.7V]`, `[FM IF]`) whose
    solid rectangular border frame is rasterized onto `outline_mask`, while interior text glyphs
    stay `0` in `outline_mask`.
    """
    H, W = img.shape[:2]
    bcol = ink if border_ink is None else border_ink
    t_int = max(2, min(4, int(round(thickness))))
    bw = max(36, int(round(len(text) * (font_size * 0.68) + 14)))
    bh = max(20, int(round(font_size + 10)))
    x0 = max(4, min(W - bw - 4, int(cx - bw // 2)))
    y0 = max(4, min(H - bh - 4, int(cy - bh // 2)))
    x1 = x0 + bw
    y1 = y0 + bh
    if not hollow:
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), bcol, t_int, cv2.LINE_AA)
    if outline_mask is not None:
        cv2.rectangle(outline_mask, (x0, y0), (x1, y1), 255, t_int, cv2.LINE_8)
    draw_text_pil_or_cv(
        img, text, (x0 + x1) // 2, (y0 + y1) // 2,
        size=font_size, bold=bold, ink=bcol, rng=rng, center=True,
    )
    return (x0, y0, x1, y1)


def draw_mechanical_ganging_line(
    img: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    thickness: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    double: bool = False,
    jog: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int, int, int]]:
    """Draw a dashed mechanical ganging link between two variable resistors/capacitors/switches
    onto `img` and pixel-for-pixel onto `outline_mask`. Returns drawn segment list `(x1,y1,x2,y2)`.
    """
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    dl = rng.uniform(8.0, 18.0)
    gl = rng.uniform(5.0, 12.0)
    t_int = max(1, min(3, int(round(thickness))))
    segs: List[Tuple[int, int, int, int]] = []
    if jog and abs(x2 - x1) >= 16 and abs(y2 - y1) >= 16:
        if rng.random() < 0.5:
            segs.extend([(x1, y1, x2, y1), (x2, y1, x2, y2)])
        else:
            segs.extend([(x1, y1, x1, y2), (x1, y2, x2, y2)])
    else:
        segs.append((x1, y1, x2, y2))

    drawn: List[Tuple[int, int, int, int]] = []
    for sx1, sy1, sx2, sy2 in segs:
        draw_dashed_line(img, sx1, sy1, sx2, sy2, t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
        drawn.append((sx1, sy1, sx2, sy2))
        if double:
            dx, dy = sx2 - sx1, sy2 - sy1
            d = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / d * 4.0, dx / d * 4.0
            ox1, oy1 = int(round(sx1 + nx)), int(round(sy1 + ny))
            ox2, oy2 = int(round(sx2 + nx)), int(round(sy2 + ny))
            draw_dashed_line(img, ox1, oy1, ox2, oy2, t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
            drawn.append((ox1, oy1, ox2, oy2))
    return drawn


def _collect_and_ensure_perp_crossings(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    coord: int,
    is_vert: bool,
    ensure_perp_crossings: int,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> List[float]:
    """Find existing perpendicular wires crossing `coord` and synthesize additional ones if needed."""
    H, W = img.shape[:2]
    perp_ch = 0 if is_vert else 1
    crossing_coords: List[float] = []
    for w in wires:
        if w.wire_channel != perp_ch:
            continue
        if is_vert:
            if min(w.x1, w.x2) <= coord - 12.0 and max(w.x1, w.x2) >= coord + 12.0:
                cy_w = 0.5 * (w.y1 + w.y2)
                if 16.0 <= cy_w <= H - 16.0:
                    crossing_coords.append(cy_w)
        else:
            if min(w.y1, w.y2) <= coord - 12.0 and max(w.y1, w.y2) >= coord + 12.0:
                cx_w = 0.5 * (w.x1 + w.x2)
                if 16.0 <= cx_w <= W - 16.0:
                    crossing_coords.append(cx_w)

    need_more = max(0, int(ensure_perp_crossings) - len(crossing_coords))
    if need_more <= 0:
        return crossing_coords

    span_max = H if is_vert else W
    cand_spots = list(range(36, max(40, span_max - 36), 24))
    rng.shuffle(cand_spots)
    added_cross = 0
    for cp in cand_spots:
        if added_cross >= need_more:
            break
        if any(abs(cp - c0) < 26.0 for c0 in crossing_coords):
            continue
        if _line_collides_parallel_wires(float(cp), not is_vert, max(0.0, coord - 85.0), min(float(W if is_vert else H), coord + 85.0), wires, 0.5 * base_stroke, margin=12.0):
            continue
        half_l = rng.uniform(46.0, 96.0)
        s_lo = max(4.0, float(coord) - half_l)
        s_hi = min(float((W if is_vert else H) - 4), float(coord) + half_l)
        for bx1, by1, bx2, by2 in occupied_boxes:
            if is_vert:
                if by1 - 4.0 <= cp <= by2 + 4.0:
                    if bx2 < coord:
                        s_lo = max(s_lo, bx2 + 6.0)
                    elif bx1 > coord:
                        s_hi = min(s_hi, bx1 - 6.0)
                    else:
                        s_lo, s_hi = coord, coord
            else:
                if bx1 - 4.0 <= cp <= bx2 + 4.0:
                    if by2 < coord:
                        s_lo = max(s_lo, by2 + 6.0)
                    elif by1 > coord:
                        s_hi = min(s_hi, by1 - 6.0)
                    else:
                        s_lo, s_hi = coord, coord
        if (coord - s_lo) >= 16.0 and (s_hi - coord) >= 16.0:
            wt = max(1, base_stroke)
            if is_vert:
                seg = WireSeg(s_lo, float(cp), s_hi, float(cp), wt, ink)
                cv2.line(img, (int(round(s_lo)), int(cp)), (int(round(s_hi)), int(cp)), ink, wt, cv2.LINE_AA)
            else:
                seg = WireSeg(float(cp), s_lo, float(cp), s_hi, wt, ink)
                cv2.line(img, (int(cp), int(round(s_lo))), (int(cp), int(round(s_hi))), ink, wt, cv2.LINE_AA)
            wires.append(seg)
            crossing_coords.append(float(cp))
            added_cross += 1
    return crossing_coords


def _place_divider_terminal_posts(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    coord: int,
    is_vert: bool,
    crossing_coords: Sequence[float],
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
    exclusion_discs: Optional[List[Tuple[float, float, float]]] = None,
    hollow_post_discs: Optional[List[Tuple[float, float, float]]] = None,
) -> List[Tuple[int, int, int]]:
    """Place collinear hollow terminal posts + entering wires + labels along a board divider."""
    H, W = img.shape[:2]
    posts_meta: List[Tuple[int, int, int]] = []
    span_max = H if is_vert else W
    n_posts = rng.randint(2, 5)
    cand_ps = list(range(44, max(48, span_max - 44), 32))
    rng.shuffle(cand_ps)
    chosen_ps: List[int] = []
    for cp in cand_ps:
        if len(chosen_ps) >= n_posts:
            break
        if any(abs(cp - p0) < 42 for p0 in chosen_ps):
            continue
        if any(abs(cp - cc) < 26.0 for cc in crossing_coords):
            continue
        r_try = 12.0
        box_p = (coord - r_try - 4, cp - r_try - 4, coord + r_try + 4, cp + r_try + 4) if is_vert else (cp - r_try - 4, coord - r_try - 4, cp + r_try + 4, coord + r_try + 4)
        if any(not (box_p[2] < b[0] or box_p[0] > b[2] or box_p[3] < b[1] or box_p[1] > b[3]) for b in occupied_boxes):
            continue
        if _line_collides_parallel_wires(float(cp), not is_vert, max(0.0, coord - 60.0), min(float(W if is_vert else H), coord + 60.0), wires, 0.5 * base_stroke, margin=10.0):
            continue
        chosen_ps.append(cp)

    for cp in sorted(chosen_ps):
        r = rng.randint(7, 11)
        t_ring = max(2, min(4, base_stroke))
        px, py = (coord, cp) if is_vert else (cp, coord)
        limit = W if is_vert else H
        anchor = px if is_vert else py
        inward_sgn = 1 if coord < limit // 2 else -1
        sides_enter = [inward_sgn] + ([-inward_sgn] if rng.random() < 0.50 else [])
        for sgn in sides_enter:
            rim = float(anchor + sgn * r)
            raw_end = float(max(0, min(limit - 1, anchor + sgn * rng.randint(36, 92))))
            if sgn < 0 and anchor <= 95:
                raw_end = 0.0
            elif sgn > 0 and (limit - anchor) <= 95:
                raw_end = float(limit - 1)
            for bx1, by1, bx2, by2 in occupied_boxes:
                if is_vert:
                    if by1 - 4.0 <= py <= by2 + 4.0:
                        if sgn > 0 and bx1 > rim:
                            raw_end = min(raw_end, bx1 - 6.0)
                        elif sgn < 0 and bx2 < rim:
                            raw_end = max(raw_end, bx2 + 6.0)
                else:
                    if bx1 - 4.0 <= px <= bx2 + 4.0:
                        if sgn > 0 and by1 > rim:
                            raw_end = min(raw_end, by1 - 6.0)
                        elif sgn < 0 and by2 < rim:
                            raw_end = max(raw_end, by2 + 6.0)
            if (raw_end - rim) * sgn >= 14.0:
                wt = max(1, base_stroke)
                if is_vert:
                    wires.append(WireSeg(rim, float(py), raw_end, float(py), wt, ink))
                    cv2.line(img, (int(round(rim)), py), (int(round(raw_end)), py), ink, wt, cv2.LINE_AA)
                else:
                    wires.append(WireSeg(float(px), rim, float(px), raw_end, wt, ink))
                    cv2.line(img, (px, int(round(rim))), (px, int(round(raw_end))), ink, wt, cv2.LINE_AA)

        if outline_mask is not None:
            cv2.circle(outline_mask, (px, py), r + max(1, t_ring // 2), 0, -1, cv2.LINE_8)
        cv2.circle(img, (px, py), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), r, ink, t_ring, cv2.LINE_AA)
        posts_meta.append((px, py, r))
        occupied_boxes.append((float(px - r - 4), float(py - r - 4), float(px + r + 4), float(py + r + 4)))
        if exclusion_discs is not None:
            exclusion_discs.append((float(px), float(py), float(r + 6)))
        if hollow_post_discs is not None:
            hollow_post_discs.append((float(px), float(py), float(max(1, r - 1))))

        plbl = rng.choice(_TERMINAL_POST_LABELS)
        if is_vert:
            lx = px - r - 20 if px > 48 else px + r + 20
            draw_text_pil_or_cv(img, plbl, lx, py - 12, size=14, bold=False, ink=ink, rng=rng, center=True)
        else:
            ly = py - r - 14 if py > 40 else py + r + 14
            draw_text_pil_or_cv(img, plbl, px + r + 14, ly, size=14, bold=False, ink=ink, rng=rng, center=True)
    return posts_meta


def draw_dashdot_board_divider(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    orient: Optional[str] = None,
    preferred_coord: Optional[int] = None,
    coord_range: Optional[Tuple[int, int]] = None,
    thickness: Optional[int] = None,
    base_stroke: int = 2,
    with_terminal_posts: Optional[bool] = None,
    ensure_perp_crossings: int = 2,
    outline_mask: Optional[np.ndarray] = None,
    exclusion_discs: Optional[List[Tuple[float, float, float]]] = None,
    hollow_post_discs: Optional[List[Tuple[float, float, float]]] = None,
    strict_guard_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> Optional[Dict[str, object]]:
    """Draw a Pioneer/Yamaha-style H or V dash-dot board divider (`— · — · —` or bold `━━ · ━━`,
    stroke width 2–9 px), strictly clear of parallel electrical wires, with optional
    perpendicular crossing wires and collinear hollow terminal posts.
    """
    H, W = img.shape[:2]
    ori = orient if orient in ("H", "V") else rng.choice(["V", "H"])
    is_vert = (ori == "V")
    t_div = int(thickness) if thickness is not None else rng.choices(
        [2, 3, 4, 5, 6, 7, 8, 9],
        weights=[0.18, 0.22, 0.18, 0.14, 0.10, 0.08, 0.06, 0.04],
    )[0]
    disc_r = max(4, int(round(2.5 * float(base_stroke))))
    min_wire_gap = max(10.0, float(disc_r) + 4.0)

    if is_vert:
        lo_c, hi_c = coord_range if coord_range is not None else (24, W - 24)
        pref = preferred_coord if preferred_coord is not None else rng.choice(
            [rng.randint(26, min(68, max(27, W // 6))), W - rng.randint(26, min(68, max(27, W // 6))), rng.randint(W // 4, 3 * W // 4)]
        )
        span_lo, span_hi = 0.0, float(H - 1)
    else:
        lo_c, hi_c = coord_range if coord_range is not None else (24, H - 24)
        pref = preferred_coord if preferred_coord is not None else rng.choice(
            [rng.randint(26, min(62, max(27, H // 6))), H - rng.randint(26, min(62, max(27, H // 6))), rng.randint(H // 4, 3 * H // 4)]
        )
        span_lo, span_hi = 0.0, float(W - 1)

    guard_list = list(strict_guard_boxes) if strict_guard_boxes else []
    full_block = list(occupied_boxes) + guard_list
    coord = _find_clear_coord(
        pref, lo_c, hi_c, is_vert, span_lo, span_hi, wires, full_block, float(t_div),
        margin=min_wire_gap, check_boxes=True,
    )
    if coord is None:
        coord = _find_clear_coord(
            pref, lo_c, hi_c, is_vert, span_lo, span_hi, wires, guard_list, float(t_div),
            margin=min_wire_gap, check_boxes=bool(guard_list),
        )
    if coord is None:
        return None

    crossing_coords = _collect_and_ensure_perp_crossings(
        img, wires, occupied_boxes, coord, is_vert, ensure_perp_crossings, base_stroke, ink, rng,
    )

    dash_len = rng.uniform(18.0, 44.0)
    gap = rng.uniform(6.0, 16.0)
    dot_len = max(3.0, float(t_div) * rng.uniform(0.65, 1.15))
    double_dot = rng.random() < 0.22
    period = dash_len + gap + (2.0 * (dot_len + gap) if double_dot else (dot_len + gap))
    phase = (crossing_coords[0] - 0.5 * dash_len) % period if crossing_coords else rng.uniform(0.0, period)

    if is_vert:
        draw_dashdot_line(
            img, coord, 0, coord, H - 1, t_div, ink,
            dash_len=dash_len, gap=gap, dot_len=dot_len, double_dot=double_dot,
            phase=phase, outline_mask=outline_mask,
        )
    else:
        draw_dashdot_line(
            img, 0, coord, W - 1, coord, t_div, ink,
            dash_len=dash_len, gap=gap, dot_len=dot_len, double_dot=double_dot,
            phase=phase, outline_mask=outline_mask,
        )

    use_posts = (rng.random() < 0.68) if with_terminal_posts is None else bool(with_terminal_posts)
    posts_meta = (
        _place_divider_terminal_posts(
            img, wires, occupied_boxes, coord, is_vert, crossing_coords, base_stroke, ink, rng,
            outline_mask=outline_mask, exclusion_discs=exclusion_discs, hollow_post_discs=hollow_post_discs,
        )
        if use_posts
        else []
    )
    return {
        "orient": ori,
        "coord": coord,
        "thickness": t_div,
        "crossing_coords": crossing_coords,
        "terminal_posts": posts_meta,
    }


def draw_rf_shield_box_around_box(
    img: np.ndarray,
    box_xyxy: Tuple[float, float, float, float],
    wires: Sequence[WireSeg],
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    pad: float = 12.0,
    kind: str = "dashed",
    thickness: Optional[float] = None,
    open_box: bool = False,
    outline_mask: Optional[np.ndarray] = None,
    strict_guard_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Draw a dashed/dotted RF/IF shield box tightly around a coil or crystal (`T103`-style),
    snapping walls clear of parallel wires while letting perpendicular component leads cross cleanly!
    """
    H, W = img.shape[:2]
    t = float(thickness) if thickness is not None else rng.uniform(1.5, 4.0)
    raw_x0 = max(6, int(round(box_xyxy[0] - pad)))
    raw_y0 = max(6, int(round(box_xyxy[1] - pad)))
    raw_x1 = min(W - 6, int(round(box_xyxy[2] + pad)))
    raw_y1 = min(H - 6, int(round(box_xyxy[3] + pad)))
    if raw_x1 - raw_x0 < 24 or raw_y1 - raw_y0 < 24:
        return None
    gboxes = list(strict_guard_boxes) if strict_guard_boxes else []
    use_gb = bool(gboxes)
    x0 = _find_clear_coord(raw_x0, max(4, raw_x0 - 12), min(raw_x0 + 6, raw_x1 - 20), True, float(raw_y0), float(raw_y1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    x1 = _find_clear_coord(raw_x1, max(raw_x1 - 6, (x0 or raw_x0) + 20), min(W - 4, raw_x1 + 12), True, float(raw_y0), float(raw_y1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    y0 = _find_clear_coord(raw_y0, max(4, raw_y0 - 12), min(raw_y0 + 6, raw_y1 - 20), False, float(raw_x0), float(raw_x1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    y1 = _find_clear_coord(raw_y1, max(raw_y1 - 6, (y0 or raw_y0) + 20), min(H - 4, raw_y1 + 12), False, float(raw_x0), float(raw_x1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    if x0 is None or x1 is None or y0 is None or y1 is None:
        return None
    sides: Optional[Sequence[str]] = None
    if open_box:
        all_s = ["top", "bottom", "left", "right"]
        sides = tuple(rng.sample(all_s, k=rng.choice([2, 3])))
    draw_enclosure_box(
        img, x0, y0, x1, y1, kind, t, ink, rng,
        sides=sides, dash_len=rng.uniform(8.0, 26.0), gap_len=rng.uniform(4.0, 14.0),
        outline_mask=outline_mask,
    )
    return (x0, y0, x1, y1)


def place_ganged_pair_and_link(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Find two nearby variable passives/switches (or link two nearby same-type components)
    with a crisp dashed mechanical ganging line (rasterized onto `outline_mask`).
    """
    # Prefer linking existing pots / varcaps / nearby resistors or caps if two sit cleanly aligned
    cands = [s for s in symbols if s.comp_type in ("res", "cap") and s.label_hint in ("pot", "varcap")]
    if len(cands) < 2:
        cands = [s for s in symbols if s.comp_type in ("res", "cap")]
    best_pair = None
    best_dist = 1e9
    for i, a in enumerate(cands):
        acx, acy = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
        for b in cands[i + 1 :]:
            if b.comp_type != a.comp_type or b.orient != a.orient:
                continue
            bcx, bcy = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
            d = math.hypot(bcx - acx, bcy - acy)
            if 55.0 <= d <= 260.0 and d < best_dist:
                best_dist = d
                best_pair = (a, b)
    if best_pair is None:
        return None

    a, b = best_pair
    acx, acy = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
    bcx, bcy = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
    # Start & end just outside the two component boxes along the connecting axis (never inside comp_body_mask!)
    if abs(bcx - acx) >= abs(bcy - acy):
        left_s, right_s = (a, b) if acx <= bcx else (b, a)
        p1 = (left_s.x2 + 4.0, 0.5 * (left_s.y1 + left_s.y2))
        p2 = (right_s.x1 - 4.0, 0.5 * (right_s.y1 + right_s.y2))
        is_vert_link = False
    else:
        top_s, bot_s = (a, b) if acy <= bcy else (b, a)
        p1 = (0.5 * (top_s.x1 + top_s.x2), top_s.y2 + 4.0)
        p2 = (0.5 * (bot_s.x1 + bot_s.x2), bot_s.y1 - 4.0)
        is_vert_link = True

    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 24.0:
        return None
    # Guard against colliding collinearly with parallel wires
    if not is_vert_link and abs(p2[1] - p1[1]) < 8.0:
        if _line_collides_parallel_wires(0.5 * (p1[1] + p2[1]), False, min(p1[0], p2[0]), max(p1[0], p2[0]), wires, 2.0, margin=8.0):
            return None
    if is_vert_link and abs(p2[0] - p1[0]) < 8.0:
        if _line_collides_parallel_wires(0.5 * (p1[0] + p2[0]), True, min(p1[1], p2[1]), max(p1[1], p2[1]), wires, 2.0, margin=8.0):
            return None

    return draw_mechanical_ganging_line(
        img, p1, p2, max(1, min(3, base_stroke)), ink, rng,
        double=(rng.random() < 0.25), jog=(rng.random() < 0.35), outline_mask=outline_mask,
    )


def _box_is_free_of_guards(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    guard_boxes: Sequence[Tuple[float, float, float, float]],
    pad: float = 4.0,
) -> bool:
    for bx1, by1, bx2, by2 in occupied_boxes:
        if not (x2 + pad < bx1 or x1 - pad > bx2 or y2 + pad < by1 or y1 - pad > by2):
            return False
    for bx1, by1, bx2, by2 in guard_boxes:
        if not (x2 + pad < bx1 or x1 - pad > bx2 or y2 + pad < by1 or y1 - pad > by2):
            return False
    return True


def _draw_pcb_outlines_layer(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    guard_boxes: Sequence[Tuple[float, float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray],
    exclusion_discs: List[Tuple[float, float, float]],
    hollow_post_discs: Optional[List[Tuple[float, float, float]]],
    base_stroke: int,
    symbols: Optional[Sequence[PlacedSymbol]],
) -> None:
    """Draw non-wire outline elements (dividers, enclosures, heavy bars, callout boxes, ganging)."""
    H, W = img.shape[:2]
    drew_any_outline = False
    div_block_boxes = list(occupied_boxes) + list(guard_boxes)

    # 1) Dash-dot / bold dash-dot PCB board divider (`2..9 px`, H & V)
    if rng.random() < 0.72:
        n_divs = 2 if (style == "partial_board" and rng.random() < 0.45) else 1
        for d_i in range(n_divs):
            ori = rng.choice(["V", "H"]) if d_i == 0 else ("H" if rng.random() < 0.65 else "V")
            div_res = draw_dashdot_board_divider(
                img, wires, occupied_boxes, ink, rng,
                orient=ori, base_stroke=base_stroke, with_terminal_posts=(rng.random() < 0.70),
                ensure_perp_crossings=rng.randint(1, 3), outline_mask=outline_mask,
                exclusion_discs=exclusion_discs, hollow_post_discs=hollow_post_discs,
                strict_guard_boxes=guard_boxes,
            )
            if div_res is not None:
                drew_any_outline = True

    # 1b) Closed or open dashed / dotted / dash-dot module & shield enclosure frames
    encl_prob = 0.85 if (not drew_any_outline or style == "partial_board") else 0.58
    if rng.random() < encl_prob:
        n_boxes = rng.choices([1, 2], weights=[0.70, 0.30])[0]
        for _ in range(n_boxes):
            ew = rng.randint(140, min(360, max(160, W // 2)))
            eh = rng.randint(120, min(300, max(140, H // 2)))
            raw_x0 = rng.randint(30, max(31, W - ew - 30))
            raw_y0 = rng.randint(30, max(31, H - eh - 30))
            ekind = rng.choices(["dashed", "dotted", "dashdot"], weights=[0.50, 0.28, 0.22])[0]
            ethick = rng.uniform(1.5, 5.5) if ekind == "dashed" else float(rng.choice([2, 3, 4]))
            ex0 = _find_clear_coord(raw_x0, 14, max(15, W - 90), True, float(raw_y0), float(raw_y0 + eh), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
            ex1 = _find_clear_coord(raw_x0 + ew, (ex0 or raw_x0) + 60, W - 14, True, float(raw_y0), float(raw_y0 + eh), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
            ey0 = _find_clear_coord(raw_y0, 14, max(15, H - 90), False, float(ex0 or raw_x0), float(ex1 or (raw_x0 + ew)), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
            ey1 = _find_clear_coord(raw_y0 + eh, (ey0 or raw_y0) + 60, H - 14, False, float(ex0 or raw_x0), float(ex1 or (raw_x0 + ew)), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
            if ex0 is not None and ex1 is not None and ey0 is not None and ey1 is not None and (ex1 - ex0) >= 60 and (ey1 - ey0) >= 60:
                sides = tuple(rng.sample(["top", "bottom", "left", "right"], k=rng.choice([2, 3]))) if rng.random() < 0.35 else None
                draw_enclosure_box(img, ex0, ey0, ex1, ey1, ekind, ethick, ink, rng, sides=sides, outline_mask=outline_mask)
                drew_any_outline = True
                if rng.random() < 0.50:
                    elbl = rng.choice(["SHIELD", "RF BLOCK", "AF MUT", "IF CAN", "TUNER 1/6", "MAIN 1/4"])
                    draw_text_pil_or_cv(img, elbl, (ex0 + ex1) // 2, max(14, ey0 - 12), size=15, bold=True, ink=ink, rng=rng, center=True)

    # 1c) Heavy PCB / sheet divider bar (`8..12 px`, Yamaha CR-620 style!)
    if rng.random() < (0.38 if style == "yamaha" else 0.20):
        is_h_bar = rng.random() < 0.72
        hbar_t = rng.randint(8, 12)
        if is_h_bar:
            pref_y = rng.choice([rng.randint(16, 40), H - rng.randint(16, 40), rng.randint(H // 4, 3 * H // 4)])
            by = _find_clear_coord(pref_y, 12, H - 12, False, 0.0, float(W - 1), wires, div_block_boxes, float(hbar_t), margin=10.0, check_boxes=True)
            if by is not None:
                draw_heavy_divider_bar(img, 0, by, W - 1, by, hbar_t, ink, double_rule=(rng.random() < 0.35), outline_mask=outline_mask)
                drew_any_outline = True
                if rng.random() < 0.65:
                    stxt = rng.choice(["MAIN AMP", "POWER SUPPLY", "TUNER SECTION", "CONTROL AMP", "PRE-AMP"])
                    ty = by - hbar_t - 10 if by > 36 else by + hbar_t + 12
                    draw_text_pil_or_cv(img, stxt, W // 2, max(12, min(H - 12, ty)), size=15, bold=True, ink=ink, rng=rng, center=True)
        else:
            pref_x = rng.choice([rng.randint(16, 40), W - rng.randint(16, 40)])
            bx = _find_clear_coord(pref_x, 12, W - 12, True, 0.0, float(H - 1), wires, div_block_boxes, float(hbar_t), margin=10.0, check_boxes=True)
            if bx is not None:
                draw_heavy_divider_bar(img, bx, 0, bx, H - 1, hbar_t, ink, double_rule=(rng.random() < 0.35), outline_mask=outline_mask)
                drew_any_outline = True

    # 1d) Decorative title & DC voltage callout boxes
    callout_prob = 0.78 if style in ("partial_board", "yamaha") else 0.45
    if rng.random() < callout_prob:
        use_red = (style in ("partial_board", "yamaha")) or (rng.random() < 0.45)
        box_col = (45, 45, 220) if use_red else ink
        for _ in range(rng.randint(2, 4)):
            vx = rng.randint(60, max(61, W - 60))
            vy = rng.randint(45, max(46, H - 45))
            if _box_is_free_of_guards(vx - 34, vy - 18, vx + 34, vy + 18, occupied_boxes, guard_boxes, pad=3):
                if (
                    _line_collides_parallel_wires(float(vy - 12), False, float(vx - 30), float(vx + 30), wires, 2.0, margin=5.0)
                    or _line_collides_parallel_wires(float(vy + 12), False, float(vx - 30), float(vx + 30), wires, 2.0, margin=5.0)
                    or _line_collides_parallel_wires(float(vx - 26), True, float(vy - 14), float(vy + 14), wires, 2.0, margin=5.0)
                    or _line_collides_parallel_wires(float(vx + 26), True, float(vy - 14), float(vy + 14), wires, 2.0, margin=5.0)
                ):
                    continue
                vtxt = rng.choice(["3V", "0.7V", "30V", "29.5V", "0V", "-1.25V", "14.5V", "5.6V", "13V", "1.9V", "FM IF", "AUDIO"])
                cbox = draw_callout_box(
                    img, vx, vy, vtxt, ink, rng,
                    border_ink=box_col, thickness=rng.choice([2, 2, 3]), font_size=14, bold=True, outline_mask=outline_mask,
                )
                occupied_boxes.append((float(cbox[0]), float(cbox[1]), float(cbox[2]), float(cbox[3])))
                drew_any_outline = True

    # 1e) Mechanical ganging line linking two nearby variable resistors / capacitors
    if symbols and rng.random() < 0.45:
        gang_segs = place_ganged_pair_and_link(
            img, wires, list(symbols), occupied_boxes, style, base_stroke, ink, rng, outline_mask=outline_mask,
        )
        if gang_segs:
            drew_any_outline = True

    # Guarantee at least one crisp outline when `allow_outlines=True`!
    if not drew_any_outline:
        cx_fb = _find_clear_coord(W // 2, 30, W - 30, True, 0.0, float(H - 1), wires, guard_boxes, 3.0, margin=8.0, check_boxes=bool(guard_boxes))
        if cx_fb is not None:
            draw_dashdot_line(img, cx_fb, 0, cx_fb, H - 1, 3, ink, outline_mask=outline_mask)
        else:
            draw_enclosure_box(img, 36, 36, min(W - 36, 220), min(H - 36, 180), "dashed", 2, ink, rng, outline_mask=outline_mask)


def _draw_pcb_non_component_distractors(
    img: np.ndarray,
    occupied_boxes: List[Tuple[float, float, float, float]],
    guard_boxes: Sequence[Tuple[float, float, float, float]],
    exclusion_discs: List[Tuple[float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    allow_outlines: bool,
    base_stroke: int,
    outline_mask: Optional[np.ndarray],
) -> None:
    """Draw hard-negative non-component distractors (jacks, test points, flags, switches, filters, arrows)."""
    H, W = img.shape[:2]
    _free = lambda x1, y1, x2, y2, pad=4: _box_is_free_of_guards(x1, y1, x2, y2, occupied_boxes, guard_boxes, pad)

    # 2) Coaxial / RCA jack circles on left edge
    if rng.random() < 0.35:
        n_jacks = rng.randint(1, 3)
        jx = rng.randint(18, 38)
        for _ in range(n_jacks):
            jy = rng.randint(60, max(65, H - 60))
            if not _free(jx - 20, jy - 20, jx + 20, jy + 20, pad=4):
                continue
            r_out = rng.randint(14, 20)
            r_in = rng.randint(6, 9)
            cv2.ellipse(img, (jx, jy), (r_out, r_out), 0, 35, 325, ink, 3, cv2.LINE_AA)
            cv2.circle(img, (jx, jy), r_in, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (jx, jy), r_in, ink, -1 if rng.random() < 0.5 else 2, cv2.LINE_AA)
            occupied_boxes.append((jx - r_out, jy - r_out, jx + r_out, jy + r_out))
            exclusion_discs.append((float(jx), float(jy), float(r_out + 4)))

    # 3) Test-point circles (A), (B), (C)
    if rng.random() < 0.45:
        for tp_lbl in rng.sample(["A", "B", "C", "D", "TP1"], k=rng.randint(1, 2)):
            for _ in range(12):
                tx = rng.randint(45, W - 45)
                ty = rng.randint(45, H - 45)
                r = rng.randint(14, 21)
                if _free(tx - r - 4, ty - r - 4, tx + r + 4, ty + r + 4, pad=4):
                    cv2.circle(img, (tx, ty), r, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, (tx, ty), r, ink, 3, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, tp_lbl, tx, ty, size=int(r * 1.15), bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((tx - r, ty - r, tx + r, ty + r))
                    break

    # 4) ESP-style pentagon net flags
    if style == "classic_gif" and rng.random() < 0.65:
        for flag_txt in rng.sample(["IN", "OUT", "+15V", "-15V", "+12V", "GND"], k=rng.randint(2, 4)):
            for _ in range(10):
                fx = rng.choice([rng.randint(24, 75), rng.randint(W - 85, W - 28)])
                fy = rng.randint(35, H - 35)
                fw, fh = 48, 20
                if _free(fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2, pad=4):
                    pts = np.array([
                        [fx - fw // 2, fy - fh // 2], [fx + fw // 2 - 8, fy - fh // 2],
                        [fx + fw // 2, fy], [fx + fw // 2 - 8, fy + fh // 2], [fx - fw // 2, fy + fh // 2],
                    ], dtype=np.int32)
                    cv2.fillPoly(img, [pts], (220, 222, 208), cv2.LINE_AA)
                    cv2.polylines(img, [pts], True, ink, 2, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, flag_txt, fx - 2, fy, size=13, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2))
                    break

    # 4b) Hard-negative SPST / toggle / slide switches
    placed_switches: List[Tuple[int, int, int, int, bool]] = []
    if style in ("classic_gif", "pioneer", "partial_board") and rng.random() < (0.80 if style == "classic_gif" else 0.30):
        for _ in range(rng.randint(1, 3)):
            for _try in range(10):
                vert = rng.random() < 0.62
                sw_len = rng.randint(22, 44)
                sx = rng.randint(55, max(56, W - 65))
                sy = rng.randint(55, max(56, H - 65))
                hw = 16 if vert else (sw_len // 2 + 12)
                hh = (sw_len // 2 + 12) if vert else 16
                if _free(sx - hw, sy - hh, sx + hw, sy + hh, pad=6):
                    t_sw = rng.choice([2, 3])
                    r_dot = rng.randint(2, 4)
                    if vert:
                        p1, p2 = (sx, sy - sw_len // 2), (sx, sy + sw_len // 2)
                        cv2.line(img, (sx, sy - sw_len // 2 - 10), p1, ink, t_sw, cv2.LINE_AA)
                        cv2.line(img, p2, (sx, sy + sw_len // 2 + 10), ink, t_sw, cv2.LINE_AA)
                        lever_dx = rng.choice([-1, 1]) * rng.randint(8, 15)
                        cv2.line(img, p2, (sx + lever_dx, sy - sw_len // 2 + 2), ink, t_sw, cv2.LINE_AA)
                        if rng.random() < 0.45:
                            cv2.line(img, (sx - 4, sy - sw_len // 2 + 3), (sx + 4, sy - sw_len // 2 + 3), ink, max(1, t_sw - 1), cv2.LINE_AA)
                        lbl_x, lbl_y = sx + (20 if lever_dx < 0 else -22), sy
                    else:
                        p1, p2 = (sx - sw_len // 2, sy), (sx + sw_len // 2, sy)
                        cv2.line(img, (sx - sw_len // 2 - 10, sy), p1, ink, t_sw, cv2.LINE_AA)
                        cv2.line(img, p2, (sx + sw_len // 2 + 10, sy), ink, t_sw, cv2.LINE_AA)
                        lever_dy = rng.choice([-1, 1]) * rng.randint(8, 15)
                        cv2.line(img, p1, (sx + sw_len // 2 - 2, sy + lever_dy), ink, t_sw, cv2.LINE_AA)
                        lbl_x, lbl_y = sx, sy + (18 if lever_dy < 0 else -18)
                    for px, py in (p1, p2):
                        cv2.circle(img, (px, py), r_dot, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(img, (px, py), r_dot, ink, max(1, t_sw - 1), cv2.LINE_AA)
                        exclusion_discs.append((float(px), float(py), float(r_dot + 5)))
                    sw_lbl = rng.choice(["on/off", "S1", "SW1", "POWER", "S2", "SW", "S1-A", "S1-B"])
                    draw_text_pil_or_cv(img, sw_lbl, lbl_x, lbl_y, size=13, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((sx - hw, sy - hh, sx + hw, sy + hh))
                    placed_switches.append((sx, sy, hw, hh, vert))
                    break
        if allow_outlines and len(placed_switches) >= 2 and rng.random() < 0.60:
            s0, s1 = placed_switches[0], placed_switches[1]
            if 40.0 <= math.hypot(s1[0] - s0[0], s1[1] - s0[1]) <= 260.0:
                if abs(s1[0] - s0[0]) >= abs(s1[1] - s0[1]):
                    la, rb = (s0, s1) if s0[0] <= s1[0] else (s1, s0)
                    gp1, gp2 = (la[0] + la[2] + 2, la[1]), (rb[0] - rb[2] - 2, rb[1])
                else:
                    ta, bb = (s0, s1) if s0[1] <= s1[1] else (s1, s0)
                    gp1, gp2 = (ta[0], ta[1] + ta[3] + 2), (bb[0], bb[1] - bb[3] - 2)
                if math.hypot(gp2[0] - gp1[0], gp2[1] - gp1[1]) >= 22.0:
                    draw_mechanical_ganging_line(img, gp1, gp2, max(1, min(3, base_stroke)), ink, rng, jog=True, outline_mask=outline_mask)

    # 5) Hard-negative block filter boxes (F1, F2)
    if style in ("pioneer", "mixed_dense") and rng.random() < 0.32:
        for flbl in rng.sample(["F1", "F2", "FLT1"], k=rng.randint(1, 2)):
            for _ in range(10):
                fx = rng.randint(60, W - 60)
                fy = rng.randint(60, H - 60)
                fw, fh = rng.randint(26, 38), rng.randint(44, 66)
                if _free(fx - fw // 2 - 4, fy - fh // 2 - 4, fx + fw // 2 + 4, fy + fh // 2 + 4, pad=6):
                    cv2.rectangle(img, (fx - fw // 2, fy - fh // 2), (fx + fw // 2, fy + fh // 2), (255, 255, 255), -1)
                    cv2.rectangle(img, (fx - fw // 2, fy - fh // 2), (fx + fw // 2, fy + fh // 2), ink, 3, cv2.LINE_AA)
                    cv2.line(img, (fx - fw // 2 + 2, fy - fh // 2 + 2), (fx - 2, fy + fh // 2 - 2), ink, 2, cv2.LINE_AA)
                    cv2.line(img, (fx + fw // 2 - 2, fy - fh // 2 + 2), (fx - 2, fy + fh // 2 - 2), ink, 2, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, flbl, fx, fy - fh // 2 - 12, size=16, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2))
                    break

    # 6) Hard-negative standalone tuning/signal arrow tips & labels
    if style in ("pioneer", "mixed_dense") and rng.random() < 0.55:
        for _ in range(rng.randint(1, 3)):
            ax = rng.randint(60, W - 60)
            ay = rng.randint(50, H - 60)
            if _free(ax - 18, ay - 22, ax + 18, ay + 22, pad=4):
                if rng.random() < 0.50:
                    cv2.line(img, (ax, ay + 16), (ax, ay - 10), ink, 2, cv2.LINE_AA)
                    pts = np.array([[ax, ay - 14], [ax - 5, ay - 4], [ax + 5, ay - 4]], dtype=np.int32)
                    cv2.fillPoly(img, [pts], ink, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, rng.choice(["T1", "T2", "L2", "VR1"]), ax, ay - 22, size=15, bold=False, ink=ink, rng=rng, center=True)
                else:
                    lbl = rng.choice(["VC1", "VC2", "TC1", "TC2", "VR1", "21V", "-32V", "2SC945A", "2SA733"])
                    draw_text_pil_or_cv(img, lbl, ax, ay, size=rng.randint(16, 21), bold=(len(lbl) >= 5), ink=ink, rng=rng, center=True)
                occupied_boxes.append((ax - 16, ay - 16, ax + 16, ay + 16))


def draw_pcb_border_and_distractors(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
    allow_outlines: bool = True,
    hollow_post_discs: Optional[List[Tuple[float, float, float]]] = None,
    base_stroke: int = 2,
    symbols: Optional[Sequence[PlacedSymbol]] = None,
    protected_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> List[Tuple[float, float, float]]:
    """Draw realistic non-wire outlines (rasterized pixel-for-pixel onto `outline_mask` when
    `allow_outlines=True`) AND hard-negative non-component distractors (coaxial jacks, test points,
    pentagon net flags, SPST switches, ceramic filter blocks, voltage/tuning arrows).

    Returns list of `(x, y, radius)` exclusion discs where hollow terminal circles were drawn.
    """
    exclusion_discs: List[Tuple[float, float, float]] = []
    guard_boxes: List[Tuple[float, float, float, float]] = list(protected_boxes) if protected_boxes else []
    if symbols:
        for s in symbols:
            if s.comp_type == "gnd":
                guard_boxes.append((s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0))

    if allow_outlines:
        _draw_pcb_outlines_layer(
            img, wires, occupied_boxes, guard_boxes, style, ink, rng,
            outline_mask=outline_mask, exclusion_discs=exclusion_discs,
            hollow_post_discs=hollow_post_discs, base_stroke=base_stroke, symbols=symbols,
        )

    _draw_pcb_non_component_distractors(
        img, occupied_boxes, guard_boxes, exclusion_discs, style, ink, rng,
        allow_outlines=allow_outlines, base_stroke=base_stroke, outline_mask=outline_mask,
    )
    return exclusion_discs


# ---------------------------------------------------------------------------
# Stage 3 Exact 6-Channel Wire-Field Masks + `comp_body_mask` & Transforms
# ---------------------------------------------------------------------------

def pack_wire_masks(
    masks_6ch: np.ndarray,
    comp_body_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Package binary `{0, 255}` uint8 `(6, H, W)` wire-field masks
    (`wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline`) + `(H, W)`
    `comp_body_mask` into a unified dict with zero-copy named channel views and strict
    junction/crossing disjointness.
    """
    m6 = np.ascontiguousarray(np.where(masks_6ch > 127, 255, 0), dtype=np.uint8)
    if m6.ndim != 3 or m6.shape[0] != 6:
        raise ValueError(f"Expected masks_6ch shape (6, H, W), got {m6.shape}")
    cb = np.ascontiguousarray(np.where(comp_body_mask > 127, 255, 0), dtype=np.uint8)
    if cb.shape != m6.shape[1:]:
        raise ValueError(f"comp_body_mask shape {cb.shape} != masks shape {m6.shape[1:]}")
    # Guarantee strict disjointness between junction (ch 3) and crossing (ch 4)
    overlap = (m6[3] > 0) & (m6[4] > 0)
    if np.any(overlap):
        m6[3][overlap] = 0
        m6[4][overlap] = 0
    return {
        "masks": m6,
        "wire_H": m6[0],
        "wire_V": m6[1],
        "wire_diag": m6[2],
        "junction": m6[3],
        "crossing": m6[4],
        "non_wire_outline": m6[5],
        "comp_body_mask": cb,
    }


def build_comp_body_mask(
    H: int,
    W: int,
    symbols: Sequence[PlacedSymbol],
) -> np.ndarray:
    """Render `(H, W)` uint8 `{0, 255}` mask covering all placed component interiors
    (strictly excluding `junction`, `crossing`, `gnd`, `cap_plus`, `ic_pin`, `ext_port`).
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    for sym in symbols:
        if sym.comp_type in COMP_BODY_EXCLUDED_TYPES:
            continue
        if sym.body_poly is not None and len(sym.body_poly) >= 3:
            pts = np.round(np.array(sym.body_poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255, cv2.LINE_8)
            continue
        if sym.body_circle is not None:
            cx_c, cy_c, rad_c = sym.body_circle
            cv2.circle(mask, (int(round(cx_c)), int(round(cy_c))), max(2, int(round(rad_c))), 255, -1, cv2.LINE_8)
            continue

        bw = max(1.0, float(sym.x2 - sym.x1))
        bh = max(1.0, float(sym.y2 - sym.y1))
        if sym.comp_type == "antenna":
            # Leave bottom feed pin tip clear while masking antenna prongs/rod
            px1, py1, px2, py2 = sym.x1 + 2.0, sym.y1 + 2.0, sym.x2 - 2.0, sym.y2 - 5.0
        elif sym.orient == "H":
            inset_x = min(5.0, max(2.0, bw * 0.12))
            inset_y = min(2.0, max(1.0, bh * 0.08))
            px1, py1, px2, py2 = sym.x1 + inset_x, sym.y1 + inset_y, sym.x2 - inset_x, sym.y2 - inset_y
        else:
            inset_x = min(2.0, max(1.0, bw * 0.08))
            inset_y = min(5.0, max(2.0, bh * 0.12))
            px1, py1, px2, py2 = sym.x1 + inset_x, sym.y1 + inset_y, sym.x2 - inset_x, sym.y2 - inset_y

        ix1 = max(0, min(W - 1, int(round(px1))))
        iy1 = max(0, min(H - 1, int(round(py1))))
        ix2 = max(0, min(W - 1, int(round(px2))))
        iy2 = max(0, min(H - 1, int(round(py2))))
        if ix2 <= ix1:
            cx_i = max(0, min(W - 1, int(round(0.5 * (sym.x1 + sym.x2)))))
            ix1, ix2 = max(0, cx_i - 1), min(W - 1, cx_i + 1)
        if iy2 <= iy1:
            cy_i = max(0, min(H - 1, int(round(0.5 * (sym.y1 + sym.y2)))))
            iy1, iy2 = max(0, cy_i - 1), min(H - 1, cy_i + 1)
        cv2.rectangle(mask, (ix1, iy1), (ix2, iy2), 255, -1)
    return mask


def build_wire_field_masks(
    H: int,
    W: int,
    wires: Sequence[WireSeg],
    symbols: Sequence[PlacedSymbol],
    jc_anns: Sequence[Annotation],
    base_stroke: int,
    *,
    non_wire_outline: Optional[np.ndarray] = None,
    hollow_post_discs: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """Build exact 6-channel wire-field GT masks
    `(wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline)` plus `comp_body_mask`
    directly from clean vector electrical wires, topological intersections & non-wire outlines.
    """
    masks_6ch = np.zeros((6, H, W), dtype=np.uint8)

    # Channels 0, 1, 2: electrical wires only (never dotted boxes, borders, text, or distractors!)
    for w in wires:
        if w.length < 1.5:
            continue
        ch_idx = w.wire_channel
        p1 = (int(round(w.x1)), int(round(w.y1)))
        p2 = (int(round(w.x2)), int(round(w.y2)))
        cv2.line(masks_6ch[ch_idx], p1, p2, 255, max(1, int(round(w.thickness))), cv2.LINE_8)

    # Clear white hollow interiors of terminal posts so no wire mask floats inside blank white circles
    if hollow_post_discs:
        for hx, hy, hr in hollow_post_discs:
            ir = max(1, int(round(hr)))
            for ch_idx in range(3):
                cv2.circle(masks_6ch[ch_idx], (int(round(hx)), int(round(hy))), ir, 0, -1, cv2.LINE_8)

    # Channels 3 & 4: solid discs of radius `max(4, round(2.5 * base_stroke))`, strictly disjoint!
    disc_r = max(4, int(round(2.5 * float(base_stroke))))
    junc_pts: List[Tuple[float, float]] = []
    cross_pts: List[Tuple[float, float]] = []
    for a in jc_anns:
        if not a.keypoints or a.keypoints[0][2] != KPT_VIS_VISIBLE:
            continue
        kx, ky = float(a.keypoints[0][0]), float(a.keypoints[0][1])
        if a.class_id == JUNCTION_CLASS_ID:
            junc_pts.append((kx, ky))
        elif a.class_id == CROSSING_CLASS_ID:
            cross_pts.append((kx, ky))

    for jx, jy in junc_pts:
        d_opp = min((math.hypot(jx - cx, jy - cy) for cx, cy in cross_pts), default=1e9)
        r_eff = disc_r if d_opp > (2.0 * disc_r + 1.5) else max(2, min(disc_r, int(math.floor(0.5 * d_opp)) - 1))
        cv2.circle(masks_6ch[3], (int(round(jx)), int(round(jy))), r_eff, 255, -1, cv2.LINE_8)

    for cx, cy in cross_pts:
        d_opp = min((math.hypot(cx - jx, cy - jy) for jx, jy in junc_pts), default=1e9)
        r_eff = disc_r if d_opp > (2.0 * disc_r + 1.5) else max(2, min(disc_r, int(math.floor(0.5 * d_opp)) - 1))
        cv2.circle(masks_6ch[4], (int(round(cx)), int(round(cy))), r_eff, 255, -1, cv2.LINE_8)

    # Channel 5: pixel-exact non-wire outlines (dash-dot dividers, shield boxes, dotted outlines,
    # mechanical ganging lines, heavy PCB divider frames, decorative/voltage callout boxes)
    if non_wire_outline is not None:
        if non_wire_outline.shape != (H, W):
            raise ValueError(f"non_wire_outline shape {non_wire_outline.shape} != {(H, W)}")
        masks_6ch[5] = np.where(non_wire_outline > 127, 255, 0).astype(np.uint8)

    comp_body_mask = build_comp_body_mask(H, W, symbols)
    return pack_wire_masks(masks_6ch, comp_body_mask)


def warp_wire_masks_affine(
    wire_masks: Dict[str, np.ndarray],
    M: np.ndarray,
    dsize: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    """Apply an exact affine transform `M` to all 6 wire-field channels & `comp_body_mask` using
    nearest-neighbor sampling (automatically swapping `wire_H <-> wire_V` on 90°/270° rotations
    while preserving `wire_diag`, `junction`, `crossing`, and `non_wire_outline`).
    """
    src6 = wire_masks["masks"]
    out_w, out_h = int(dsize[0]), int(dsize[1])
    dst6 = np.zeros((6, out_h, out_w), dtype=np.uint8)
    for ch in range(6):
        dst6[ch] = cv2.warpAffine(
            src6[ch],
            M,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    # Swap wire_H <-> wire_V whenever the linear part is closer to ±90° than 0°/180°
    if abs(float(M[0, 1])) > abs(float(M[0, 0])):
        h_copy = dst6[0].copy()
        dst6[0] = dst6[1]
        dst6[1] = h_copy
    dst_cb = cv2.warpAffine(
        wire_masks["comp_body_mask"],
        M,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return pack_wire_masks(dst6, dst_cb)


def crop_wire_masks(
    wire_masks: Dict[str, np.ndarray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> Dict[str, np.ndarray]:
    """Crop all 6 wire-field channels & `comp_body_mask` to `[y0:y1, x0:x1]`."""
    dst6 = wire_masks["masks"][:, y0:y1, x0:x1].copy()
    dst_cb = wire_masks["comp_body_mask"][y0:y1, x0:x1].copy()
    return pack_wire_masks(dst6, dst_cb)


def resize_wire_masks(
    wire_masks: Dict[str, np.ndarray],
    dsize: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    """Resize all 6 wire-field channels & `comp_body_mask` to `(out_w, out_h)` via nearest-neighbor."""
    src6 = wire_masks["masks"]
    out_w, out_h = int(dsize[0]), int(dsize[1])
    dst6 = np.zeros((6, out_h, out_w), dtype=np.uint8)
    for ch in range(6):
        dst6[ch] = cv2.resize(src6[ch], (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    dst_cb = cv2.resize(wire_masks["comp_body_mask"], (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return pack_wire_masks(dst6, dst_cb)


def rotate_wire_masks_90(
    wire_masks: Dict[str, np.ndarray],
    k: int,
) -> Dict[str, np.ndarray]:
    """Rotate all 6 wire-field masks & `comp_body_mask` by `90 * k` degrees CCW (`np.rot90`),
    swapping `wire_H <-> wire_V` whenever `k % 2 == 1` (90° or 270°) while preserving
    `wire_diag`, `junction`, `crossing`, and `non_wire_outline`.
    """
    k_mod = int(k) % 4
    src6 = wire_masks["masks"]
    src_cb = wire_masks["comp_body_mask"]
    if k_mod == 0:
        return pack_wire_masks(src6.copy(), src_cb.copy())
    rot_planes = [np.ascontiguousarray(np.rot90(src6[c], k=k_mod)) for c in range(6)]
    if k_mod in (1, 3):
        rot_planes[0], rot_planes[1] = rot_planes[1], rot_planes[0]
    dst6 = np.stack(rot_planes, axis=0)
    dst_cb = np.ascontiguousarray(np.rot90(src_cb, k=k_mod))
    return pack_wire_masks(dst6, dst_cb)


def rotate_sample_90(
    img: np.ndarray,
    anns: List[Annotation],
    wire_masks: Optional[Dict[str, np.ndarray]],
    k: int,
) -> Tuple[np.ndarray, List[Annotation], Optional[Dict[str, np.ndarray]]]:
    """Exact 90° CCW (`k` times) rotation of `(img, anns, wire_masks)` keeping pixel alignment
    and swapping `wire_H <-> wire_V` on odd `k`."""
    k_mod = int(k) % 4
    if k_mod == 0:
        out_wm = rotate_wire_masks_90(wire_masks, 0) if wire_masks is not None else None
        return img.copy(), list(anns), out_wm
    H, W = img.shape[:2]
    out_img = np.ascontiguousarray(np.rot90(img, k=k_mod))

    def _rot_pt(x: float, y: float) -> Tuple[float, float]:
        if k_mod == 1:
            return (y, float(W - 1) - x)
        if k_mod == 2:
            return (float(W - 1) - x, float(H - 1) - y)
        return (float(H - 1) - y, x)

    out_anns: List[Annotation] = []
    for a in anns:
        c_pts = [_rot_pt(a.x1, a.y1), _rot_pt(a.x2, a.y1), _rot_pt(a.x2, a.y2), _rot_pt(a.x1, a.y2)]
        xs_c = [p[0] for p in c_pts]
        ys_c = [p[1] for p in c_pts]
        nkps: List[Tuple[float, float, int]] = []
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE:
                rx, ry = _rot_pt(kx, ky)
                nkps.append((rx, ry, kv))
            else:
                nkps.append((0.0, 0.0, KPT_VIS_UNUSED))
        out_anns.append(Annotation(a.class_id, min(xs_c), min(ys_c), max(xs_c), max(ys_c), nkps))
    out_wm = rotate_wire_masks_90(wire_masks, k_mod) if wire_masks is not None else None
    return out_img, out_anns, out_wm


def _apply_affine_skew_aug(
    img: np.ndarray,
    anns: List[Annotation],
    wire_masks: Optional[Dict[str, np.ndarray]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Annotation], Optional[Dict[str, np.ndarray]]]:
    """Apply slight ±2.0° affine skew/rotation to image, annotations, and optional wire masks."""
    H, W = img.shape[:2]
    angle = rng.uniform(-2.0, 2.0)
    M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), angle, 1.0)
    bg = int(np.median(img[0, :]))
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(bg, bg, bg))
    if wire_masks is not None:
        wire_masks = warp_wire_masks_affine(wire_masks, M, (W, H))

    new_anns: List[Annotation] = []
    for a in anns:
        corners = np.array([[a.x1, a.y1, 1.0], [a.x2, a.y1, 1.0], [a.x2, a.y2, 1.0], [a.x1, a.y2, 1.0]])
        tc = corners @ M.T
        nx1, ny1 = float(tc[:, 0].min()), float(tc[:, 1].min())
        nx2, ny2 = float(tc[:, 0].max()), float(tc[:, 1].max())
        if abs(angle) > 0.4:
            bw0, bh0 = a.x2 - a.x1, a.y2 - a.y1
            cx0, cy0 = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
            shrink = 1.0 - 0.012 * abs(angle)
            hw = max(bw0 * 0.5, 0.5 * (nx2 - nx1) * shrink)
            hh = max(bh0 * 0.5, 0.5 * (ny2 - ny1) * shrink)
            nx1, nx2 = cx0 - hw, cx0 + hw
            ny1, ny2 = cy0 - hh, cy0 + hh
        nkps = [
            (float(M[0, 0] * kx + M[0, 1] * ky + M[0, 2]), float(M[1, 0] * kx + M[1, 1] * ky + M[1, 2]), kv)
            if kv == KPT_VIS_VISIBLE
            else (0.0, 0.0, KPT_VIS_UNUSED)
            for (kx, ky, kv) in a.keypoints
        ]
        new_anns.append(Annotation(a.class_id, nx1, ny1, nx2, ny2, nkps))
    return img, new_anns, wire_masks


def _apply_safe_edge_crop_aug(
    img: np.ndarray,
    anns: List[Annotation],
    wire_masks: Optional[Dict[str, np.ndarray]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Annotation], Optional[Dict[str, np.ndarray]]]:
    """Random edge crop that never clips ICs, op-amps, ic_pins, or inductors."""
    H, W = img.shape[:2]
    dx0 = rng.randint(0, int(W * 0.08))
    dy0 = rng.randint(0, int(H * 0.08))
    dx1 = W - rng.randint(0, int(W * 0.08))
    dy1 = H - rng.randint(0, int(H * 0.08))
    ic_pad = 18
    for a in anns:
        if a.class_id in (14, 15, IC_PIN_CLASS_ID, IND_CLASS_ID):
            dx0 = min(dx0, max(0, int(math.floor(a.x1)) - ic_pad))
            dy0 = min(dy0, max(0, int(math.floor(a.y1)) - ic_pad))
            dx1 = max(dx1, min(W, int(math.ceil(a.x2)) + ic_pad))
            dy1 = max(dy1, min(H, int(math.ceil(a.y2)) + ic_pad))
    if (dx1 - dx0) < 480 or (dy1 - dy0) < 420:
        return img, anns, wire_masks
    img = img[dy0:dy1, dx0:dx1].copy()
    if wire_masks is not None:
        wire_masks = crop_wire_masks(wire_masks, dx0, dy0, dx1, dy1)
    shifted = [
        Annotation(
            a.class_id, a.x1 - dx0, a.y1 - dy0, a.x2 - dx0, a.y2 - dy0,
            [(kx - dx0, ky - dy0, kv) if kv == KPT_VIS_VISIBLE else (0.0, 0.0, KPT_VIS_UNUSED) for (kx, ky, kv) in a.keypoints],
        )
        for a in anns
    ]
    return img, shifted, wire_masks


def _apply_scan_texture_aug(img: np.ndarray, archetype: str, rng: random.Random) -> np.ndarray:
    """Apply blur/low-res overview downsampling, paper grain, dust specks, and JPEG compression."""
    H, W = img.shape[:2]
    lowres_overview = (
        archetype in ("pioneer", "classic_gif", "mixed_dense")
        and rng.random() < (0.24 if archetype == "pioneer" else 0.18)
    )
    if lowres_overview:
        ds = rng.uniform(0.48, 0.65)
        small = cv2.resize(img, (max(64, int(round(W * ds))), max(64, int(round(H * ds)))), interpolation=cv2.INTER_AREA)
        ok_lr, enc_lr = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(52, 74)])
        if ok_lr:
            dec_lr = cv2.imdecode(enc_lr, cv2.IMREAD_COLOR)
            if dec_lr is not None:
                small = dec_lr
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))

    if rng.random() < 0.28:
        noise_std = rng.uniform(3.0, 10.0)
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = rng_np.normal(0.0, noise_std, size=(H, W, 1)).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.30:
        n_specks = rng.randint(15, 70)
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        sxs = rng_np.integers(0, W, size=n_specks)
        sys_ = rng_np.integers(0, H, size=n_specks)
        img[sys_, sxs] = (20, 20, 20)

    if rng.random() < (0.62 if archetype == "yamaha" else 0.32):
        q = rng.randint(68, 88) if archetype == "yamaha" else rng.randint(68, 92)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img = dec
    return img


def _clamp_final_annotations(anns: Sequence[Annotation], W: int, H: int) -> List[Annotation]:
    """Clamp bboxes & keypoints cleanly to final `(W, H)` and drop truncated fragments."""
    final_anns: List[Annotation] = []
    for a in anns:
        orig_area = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
        cx1, cy1 = max(0.0, min(float(W), a.x1)), max(0.0, min(float(H), a.y1))
        cx2, cy2 = max(0.0, min(float(W), a.x2)), max(0.0, min(float(H), a.y2))
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw < 8.0 or ch < 8.0 or (cw * ch) / orig_area < 0.35:
            continue
        nkps: List[Tuple[float, float, int]] = []
        any_vis = False
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE and 0.0 <= kx <= float(W) and 0.0 <= ky <= float(H):
                nkps.append((kx, ky, KPT_VIS_VISIBLE))
                any_vis = True
            else:
                nkps.append((0.0, 0.0, KPT_VIS_UNUSED))
        if a.class_id in (JUNCTION_CLASS_ID, CROSSING_CLASS_ID, IC_PIN_CLASS_ID) and not any_vis:
            continue
        if a.class_id == IND_CLASS_ID:
            if nkps[0][2] != KPT_VIS_VISIBLE or nkps[1][2] != KPT_VIS_VISIBLE:
                continue
            if nkps[2][2] == KPT_VIS_UNUSED and nkps[3][2] == KPT_VIS_VISIBLE:
                nkps[2] = nkps[3]
                nkps[3] = (0.0, 0.0, KPT_VIS_UNUSED)
        final_anns.append(Annotation(a.class_id, cx1, cy1, cx2, cy2, nkps))
    return final_anns


def apply_scan_augmentations(
    img: np.ndarray,
    anns: List[Annotation],
    archetype: str,
    rng: random.Random,
    *,
    wire_masks: Optional[Dict[str, np.ndarray]] = None,
):
    """Apply realistic vintage scan artifacts & exact geometric transforms to image + labels
    (and optionally 6-channel wire masks + `comp_body_mask` kept pixel-aligned!).
    """
    H, W = img.shape[:2]

    # 1) Mild ink bleed (erosion of bright bg = thicker ink) OR slight thinning
    r_morph = rng.random()
    if r_morph < 0.16:
        img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    elif r_morph < 0.28:
        img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)

    # 2) Faint scan fold crease (~15%)
    if rng.random() < 0.15:
        if rng.random() < 0.5:
            cx = rng.randint(W // 5, 4 * W // 5)
            cv2.line(img, (cx, 0), (cx + rng.randint(-6, 6), H), (210, 210, 210), rng.choice([1, 2]), cv2.LINE_AA)
        else:
            cy = rng.randint(H // 5, 4 * H // 5)
            cv2.line(img, (0, cy), (W, cy + rng.randint(-6, 6)), (210, 210, 210), rng.choice([1, 2]), cv2.LINE_AA)

    # 3) Slight ±2.0° affine skew/rotation (~45%)
    if rng.random() < 0.45:
        img, anns, wire_masks = _apply_affine_skew_aug(img, anns, wire_masks, rng)

    # 4) Occasional safe edge crop (~22%)
    if rng.random() < 0.22:
        img, anns, wire_masks = _apply_safe_edge_crop_aug(img, anns, wire_masks, rng)
        H, W = img.shape[:2]

    # 5) Scan blur, low-res overview downsampling, paper grain, dust specks, JPEG artifacts
    img = _apply_scan_texture_aug(img, archetype, rng)

    # 6) Clamp bboxes & keypoints cleanly to final (W, H)
    final_anns = _clamp_final_annotations(anns, W, H)
    if wire_masks is not None:
        return img, final_anns, wire_masks
    return img, final_anns


# ---------------------------------------------------------------------------
# Dedicated Hard-Wire Specialist Tile Generator (Stage 3 Wire-Field Training)
# ---------------------------------------------------------------------------

_WIRE_SPEC_LABELS: Tuple[str, ...] = (
    "100p", "0.47/50", "5.4V", "R21", "C22", "470n", "10/16", "4.7K",
    "22K", "12.8V", "0.01", "L3", "Q4", "47p", "2.2u", "100K", "0.047",
    "3.3K", "-18.5V", "1K", "C19", "R14", "0.1/35", "2SC945", "6.8K",
    "CCT-IF-", "R43-A", "IF-10.7M", "VR1-A", "Q13-E", "AF-AMP-1",
)


def _apply_wire_fade_dropout(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_w: float,
    bg_bgr: Tuple[int, int, int],
    rng: random.Random,
) -> Tuple[int, int, int, int]:
    """Paint a realistic 5-20 px photocopy fade or whiteout dropout over a wire span
    without touching GT wire masks. Returns affected pixel bbox `(bx0, by0, bx1, by1)`.
    """
    H, W = img.shape[:2]
    pad = int(math.ceil(half_w)) + 2
    bx0 = max(0, int(math.floor(min(x0, x1))) - pad)
    by0 = max(0, int(math.floor(min(y0, y1))) - pad)
    bx1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
    by1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
    if bx1 <= bx0 or by1 <= by0:
        return (bx0, by0, bx1, by1)

    roi = img[by0:by1, bx0:bx1]
    patch_mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
    p0 = (int(round(x0 - bx0)), int(round(y0 - by0)))
    p1 = (int(round(x1 - bx0)), int(round(y1 - by0)))
    cv2.line(patch_mask, p0, p1, 255, max(3, int(round(half_w * 2.0))), cv2.LINE_8)

    # Soften mask slightly for organic scanner/toner fade edges
    alpha_map = cv2.GaussianBlur(patch_mask.astype(np.float32) / 255.0, (3, 3), 0.6)
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    is_hard_whiteout = rng.random() < 0.50
    if is_hard_whiteout:
        strength = rng.uniform(0.88, 1.00)
        mottle = rng_np.uniform(0.92, 1.00, size=alpha_map.shape).astype(np.float32)
    else:
        strength = rng.uniform(0.70, 0.88)
        mottle = rng_np.uniform(0.82, 1.00, size=alpha_map.shape).astype(np.float32)

    a = np.clip(alpha_map * strength * mottle, 0.0, 1.0)[..., None]
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = roi.astype(np.float32) * (1.0 - a) + bg_arr * a
    img[by0:by1, bx0:bx1] = np.clip(blended, 0, 255).astype(np.uint8)

    # Return tight bbox covering the faded wire span (avoiding unfaded wire padding along axis)
    tx0 = max(0, int(math.floor(min(x0, x1))))
    ty0 = max(0, int(math.floor(min(y0, y1))))
    tx1 = min(W, int(math.ceil(max(x0, x1))) + 1)
    ty1 = min(H, int(math.ceil(max(y0, y1))) + 1)
    hw_i = max(2, int(math.ceil(half_w)))
    if (tx1 - tx0) >= (ty1 - ty0):
        ty0 = max(0, ty0 - hw_i)
        ty1 = min(H, ty1 + hw_i)
    else:
        tx0 = max(0, tx0 - hw_i)
        tx1 = min(W, tx1 + hw_i)
    return (tx0, ty0, tx1, ty1)

