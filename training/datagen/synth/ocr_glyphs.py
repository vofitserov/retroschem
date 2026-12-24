"""
Vintage schematic glyph & font renderers for synthetic electronics OCR crops.

Provides:
  - Engine A: Parametric 1970s JIS/Leroy vector drafting renderer (`_render_vector_label`)
  - Engine B: macOS technical sans/condensed/italic PIL font renderer (`_render_pil_label`)
  - Pin/voltage enclosure framing (`_add_pin_enclosure`) & web-GIF case variants (`_web_gif_render_variant`)
"""
from __future__ import annotations

import math
import os
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _arc_pts(
    cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float, n: int = 14
) -> List[Tuple[float, float]]:
    pts = []
    for i in range(n + 1):
        a = math.radians(a0_deg + (a1_deg - a0_deg) * (i / float(n)))
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


def _vector_glyph_strokes(ch: str, rng: random.Random) -> Tuple[List[List[Tuple[float, float]]], float]:
    """
    Return `(list_of_polylines, advance_width)` in normalized glyph space `x in [0, adv], y in [0, 1]`
    modeled directly on 1970s Japanese & US schematic Leroy / JIS technical drafting templates
    (Pioneer SX-550, Toshiba SA-725, Yamaha CR-620).
    """
    if ch == "0":
        r = rng.uniform(0.28, 0.34)
        return [_arc_pts(0.35, 0.50, r, 0.48, 0, 360, 20)], 0.72
    if ch == "1":
        style = rng.random()
        if style < 0.45:
            return [[(0.24, 0.02), (0.24, 0.98)]], 0.46
        if style < 0.80:
            return [[(0.08, 0.19), (0.26, 0.02), (0.26, 0.98)]], 0.50
        return [[(0.08, 0.19), (0.26, 0.02), (0.26, 0.98)], [(0.08, 0.98), (0.44, 0.98)]], 0.54
    if ch == "2":
        top_arc = _arc_pts(0.34, 0.26, 0.30, 0.24, 200, 385, 12)
        return [top_arc + [(0.05, 0.97), (0.66, 0.97)]], 0.72
    if ch == "3":
        top = _arc_pts(0.32, 0.25, 0.28, 0.23, 205, 450, 12)
        bot = _arc_pts(0.33, 0.72, 0.30, 0.26, 270, 520, 14)
        return [top, bot], 0.72
    if ch == "4":
        if rng.random() < 0.65:
            return [[(0.49, 0.98), (0.49, 0.03), (0.04, 0.68), (0.68, 0.68)]], 0.74
        return [[(0.14, 0.04), (0.06, 0.65), (0.68, 0.65)], [(0.50, 0.12), (0.50, 0.98)]], 0.74
    if ch == "5":
        belly = _arc_pts(0.34, 0.68, 0.31, 0.29, 235, 515, 14)
        return [[(0.60, 0.03), (0.12, 0.03), (0.08, 0.44)] + belly], 0.72
    if ch == "6":
        stem = _arc_pts(0.38, 0.48, 0.32, 0.46, 285, 180, 12)
        loop = _arc_pts(0.35, 0.69, 0.29, 0.28, 180, 540, 16)
        return [stem, loop], 0.72
    if ch == "7":
        style = rng.random()
        if style < 0.42:
            hook_len = rng.uniform(0.18, 0.36)
            x_bot = rng.uniform(0.22, 0.42)
            return [[(0.06, hook_len), (0.06, 0.03), (0.66, 0.03), (x_bot, 0.98)]], 0.72
        if style < 0.74:
            hook_len = rng.uniform(0.16, 0.36)
            x_bot = rng.uniform(0.42, 0.62)
            return [[(0.06, hook_len), (0.06, 0.03), (0.64, 0.03), (x_bot, 0.98)]], 0.72
        if style < 0.88:
            return [[(0.06, 0.03), (0.66, 0.03), (rng.uniform(0.24, 0.48), 0.98)]], 0.72
        hook_len = rng.uniform(0.16, 0.30)
        return [[(0.06, hook_len), (0.06, 0.03), (0.66, 0.03), (0.42, 0.48), (rng.uniform(0.26, 0.44), 0.98)]], 0.72
    if ch == "8":
        top = _arc_pts(0.34, 0.26, 0.26, 0.23, 0, 360, 16)
        bot = _arc_pts(0.34, 0.73, 0.30, 0.25, 0, 360, 16)
        return [top, bot], 0.72
    if ch == "9":
        loop = _arc_pts(0.34, 0.30, 0.29, 0.27, 0, 360, 16)
        stem = _arc_pts(0.32, 0.52, 0.31, 0.45, 0, 130, 10)
        return [loop, stem], 0.72

    # Uppercase Letters (authentic technical sans proportions)
    if ch == "R":
        bowl = [(0.10, 0.03), (0.42, 0.03)] + _arc_pts(0.42, 0.27, 0.24, 0.24, -90, 90, 10) + [(0.10, 0.51)]
        leg = [(0.38, 0.51), (0.68, 0.98)] if rng.random() < 0.75 else [(0.42, 0.51), (0.58, 0.70), (0.64, 0.98)]
        return [[(0.10, 0.98), (0.10, 0.03)], bowl, leg], 0.76
    if ch == "C":
        return [_arc_pts(0.40, 0.50, 0.32, 0.47, 40, 320, 18)], 0.74
    if ch == "Q":
        return [_arc_pts(0.38, 0.49, 0.32, 0.46, 0, 360, 20), [(0.46, 0.72), (0.72, 0.99)]], 0.78
    if ch == "D":
        arc = _arc_pts(0.34, 0.50, 0.33, 0.47, -90, 90, 14)
        return [[(0.10, 0.97), (0.10, 0.03), (0.34, 0.03)] + arc + [(0.10, 0.97)]], 0.76
    if ch == "V":
        return [[(0.05, 0.03), (0.36, 0.97), (0.67, 0.03)]], 0.74
    if ch == "T":
        return [[(0.04, 0.03), (0.68, 0.03)], [(0.36, 0.03), (0.36, 0.98)]], 0.74
    if ch == "L":
        return [[(0.12, 0.03), (0.12, 0.97), (0.64, 0.97)]], 0.70
    if ch == "U":
        arc = _arc_pts(0.37, 0.68, 0.28, 0.29, 0, 180, 12)
        return [[(0.09, 0.03), (0.09, 0.68)] + list(reversed(arc)) + [(0.65, 0.03)]], 0.76
    if ch == "I":
        if rng.random() < 0.55:
            return [[(0.24, 0.03), (0.24, 0.97)]], 0.46
        return [[(0.08, 0.03), (0.40, 0.03)], [(0.24, 0.03), (0.24, 0.97)], [(0.08, 0.97), (0.40, 0.97)]], 0.50
    if ch == "Z":
        return [[(0.06, 0.03), (0.64, 0.03), (0.06, 0.97), (0.66, 0.97)]], 0.74
    if ch == "K":
        return [[(0.10, 0.03), (0.10, 0.98)], [(0.66, 0.03), (0.10, 0.56)], [(0.28, 0.40), (0.68, 0.98)]], 0.76
    if ch == "M":
        return [[(0.08, 0.98), (0.08, 0.03), (0.42, 0.72), (0.76, 0.03), (0.76, 0.98)]], 0.86
    if ch == "P":
        bowl = [(0.10, 0.03), (0.42, 0.03)] + _arc_pts(0.42, 0.28, 0.24, 0.25, -90, 90, 10) + [(0.10, 0.53)]
        return [[(0.10, 0.98), (0.10, 0.03)], bowl], 0.74
    if ch == "A":
        return [[(0.04, 0.98), (0.36, 0.03), (0.68, 0.98)], [(0.16, 0.66), (0.56, 0.66)]], 0.74
    if ch == "B":
        b1 = [(0.10, 0.03), (0.40, 0.03)] + _arc_pts(0.40, 0.25, 0.23, 0.22, -90, 90, 10) + [(0.10, 0.47)]
        b2 = [(0.10, 0.47), (0.43, 0.47)] + _arc_pts(0.43, 0.72, 0.25, 0.25, -90, 90, 10) + [(0.10, 0.97)]
        return [[(0.10, 0.97), (0.10, 0.03)], b1, b2], 0.76
    if ch == "E":
        return [[(0.62, 0.03), (0.10, 0.03), (0.10, 0.97), (0.64, 0.97)], [(0.10, 0.49), (0.54, 0.49)]], 0.72
    if ch == "F":
        return [[(0.62, 0.03), (0.10, 0.03), (0.10, 0.98)], [(0.10, 0.49), (0.52, 0.49)]], 0.70
    if ch == "G":
        arc = _arc_pts(0.40, 0.50, 0.32, 0.47, 35, 325, 18)
        return [arc, [(0.42, 0.54), (0.70, 0.54), (0.70, 0.94)]], 0.78
    if ch == "H":
        return [[(0.10, 0.03), (0.10, 0.98)], [(0.66, 0.03), (0.66, 0.98)], [(0.10, 0.49), (0.66, 0.49)]], 0.78
    if ch == "J":
        arc = _arc_pts(0.32, 0.74, 0.24, 0.23, 0, 175, 10)
        return [[(0.56, 0.03), (0.56, 0.74)] + arc], 0.68
    if ch == "N":
        return [[(0.10, 0.98), (0.10, 0.03), (0.66, 0.98), (0.66, 0.03)]], 0.78
    if ch == "O":
        return [_arc_pts(0.38, 0.50, 0.32, 0.47, 0, 360, 20)], 0.78
    if ch == "S":
        top = _arc_pts(0.36, 0.25, 0.28, 0.22, -25, -265, 12)
        bot = _arc_pts(0.36, 0.72, 0.30, 0.25, -90, 155, 12)
        return [top + bot], 0.74
    if ch == "W":
        return [[(0.05, 0.03), (0.24, 0.97), (0.45, 0.34), (0.66, 0.97), (0.85, 0.03)]], 0.92
    if ch == "X":
        return [[(0.06, 0.03), (0.66, 0.97)], [(0.66, 0.03), (0.06, 0.97)]], 0.74
    if ch == "Y":
        return [[(0.05, 0.03), (0.36, 0.50), (0.67, 0.03)], [(0.36, 0.50), (0.36, 0.98)]], 0.74

    # Electronics punctuation & symbols
    if ch == "/":
        return [[(0.52, 0.02), (0.08, 0.98)]], 0.60
    if ch == ".":
        r_dot = rng.uniform(0.048, 0.092)
        return [_arc_pts(0.16, 0.90, r_dot, r_dot, 0, 360, 8)], 0.34
    if ch == ",":
        return [[(0.18, 0.86), (0.14, 1.04)]], 0.32
    if ch == "-":
        return [[(0.08, 0.52), (0.54, 0.52)]], 0.62
    if ch == "+":
        return [[(0.06, 0.52), (0.60, 0.52)], [(0.33, 0.22), (0.33, 0.82)]], 0.68
    if ch == "(":
        return [_arc_pts(0.46, 0.50, 0.32, 0.52, 120, 240, 12)], 0.44
    if ch == ")":
        return [_arc_pts(0.02, 0.50, 0.32, 0.52, -60, 60, 12)], 0.44
    if ch == "μ":
        u_arc = _arc_pts(0.36, 0.64, 0.22, 0.22, 0, 180, 10)
        return [[(0.14, 0.28), (0.14, 1.05)], [(0.14, 0.64)] + list(reversed(u_arc)) + [(0.58, 0.28), (0.58, 0.88)]], 0.72
    if ch == "Ω":
        arc = _arc_pts(0.38, 0.44, 0.30, 0.36, 130, 410, 16)
        return [[(0.05, 0.95), (0.24, 0.95)] + arc + [(0.52, 0.95), (0.71, 0.95)]], 0.78
    if ch == " ":
        return [], 0.42
    return [], 0.40


def _discover_system_fonts() -> List[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Avenir Next Condensed.ttc",
        "/System/Library/Fonts/Supplemental/Futura.ttc",
        "/System/Library/Fonts/Supplemental/GillSans.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFCompact.ttf",
        "/System/Library/Fonts/Geneva.ttf",
    ]
    found: List[str] = []
    for p in candidates:
        if os.path.exists(p):
            try:
                ImageFont.truetype(p, 24)
                found.append(p)
            except Exception:
                continue
    return found


def _discover_italic_fonts() -> List[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Trebuchet MS Bold Italic.ttf",
    ]
    found: List[str] = []
    for p in candidates:
        if os.path.exists(p):
            try:
                ImageFont.truetype(p, 24)
                found.append(p)
            except Exception:
                continue
    return found


_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_pil_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        _FONT_CACHE[key] = f
    return f


def _split_subscript_parts(text: str) -> Optional[Tuple[str, str]]:
    """Split a RefDes like `R57`, `VR701`, `C107`, `U1A` into `(prefix, subscript_tail)`."""
    m = re.match(r"^([A-Z]{1,2})(\d{1,3}[A-DLR]?)$", text)
    if not m:
        return None
    return m.group(1), m.group(2)


def _render_vector_label(
    text: str,
    rng: random.Random,
    *,
    is_subscript: bool = False,
) -> np.ndarray:
    """Render crisp anti-aliased vintage technical drafting text via 3x supersampled polylines."""
    ss = 3
    base_h = rng.uniform(24.0, 36.0)
    aspect_x = rng.uniform(0.72, 1.15)
    slant = rng.uniform(-0.07, 0.08)
    stroke_px = max(2, int(round(rng.uniform(1.3, 3.0) * ss)))
    ink = rng.randint(5, 115) if rng.random() < 0.22 else rng.randint(5, 65)
    paper = rng.randint(202, 232) if rng.random() < 0.16 else rng.randint(232, 255)

    parts = _split_subscript_parts(text) if is_subscript else None
    if parts is not None:
        pref, sub = parts
        sub_scale = rng.uniform(0.45, 0.72)
        sub_h = base_h * sub_scale
        sub_bottom = base_h * rng.uniform(0.96, 1.28)
        sub_drop = max(base_h * 0.24, sub_bottom - sub_h)
        pref_sub_gap = rng.uniform(-0.07, 0.12) * base_h
        sub_kern = rng.uniform(-0.09, 0.08) * sub_h
        pref_kern = rng.uniform(0.02, 0.12) * base_h
        char_specs = []
        for i, ch in enumerate(pref):
            char_specs.append((ch, base_h, 0.0, pref_kern if i < len(pref) - 1 else pref_sub_gap))
        for i, ch in enumerate(sub):
            char_specs.append((ch, sub_h, sub_drop, sub_kern if i < len(sub) - 1 else 0.0))
    else:
        kern = rng.uniform(-0.02, 0.14) * base_h
        char_specs = [(ch, base_h, 0.0, kern if i < len(text) - 1 else 0.0) for i, ch in enumerate(text)]

    placed_strokes: List[Tuple[List[Tuple[float, float]], int]] = []
    cur_x = 0.0
    max_y = base_h
    min_y = 0.0

    for ch, ch_h, y_off, gap in char_specs:
        strokes, adv = _vector_glyph_strokes(ch, rng)
        ch_w_scale = ch_h * aspect_x
        ch_stroke = max(2, int(round(stroke_px * (0.86 if ch_h < base_h * 0.85 else 1.0))))
        y_jit = rng.uniform(-0.8, 0.8)
        for poly in strokes:
            pts = []
            for gx, gy in poly:
                px = cur_x + gx * ch_w_scale + (1.0 - gy) * ch_h * slant
                py = y_off + y_jit + gy * ch_h
                pts.append((px, py))
                max_y = max(max_y, py)
                min_y = min(min_y, py)
            placed_strokes.append((pts, ch_stroke))
        cur_x += adv * ch_w_scale + gap

    pad_l = rng.uniform(4.0, 12.0)
    pad_r = rng.uniform(4.0, 12.0)
    pad_t = rng.uniform(3.0, 9.0)
    pad_b = rng.uniform(3.0, 9.0)

    cw = max(16, int(math.ceil((cur_x + pad_l + pad_r) * ss)))
    ch_img = max(16, int(math.ceil((max_y - min_y + pad_t + pad_b) * ss)))
    canvas = np.full((ch_img, cw), paper, dtype=np.uint8)

    for pts, thick in placed_strokes:
        arr = np.array(
            [[int(round((px + pad_l) * ss)), int(round((py - min_y + pad_t) * ss))] for px, py in pts],
            dtype=np.int32,
        )
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], isClosed=False, color=ink, thickness=thick, lineType=cv2.LINE_AA)

    out_w = max(12, int(round(cw / ss)))
    out_h = max(12, int(round(ch_img / ss)))
    return cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)


def _render_pil_label(
    text: str,
    font_paths: Sequence[str],
    rng: random.Random,
    *,
    is_subscript: bool = False,
    render_text: Optional[str] = None,
    bitmap_gif_mode: bool = False,
) -> np.ndarray:
    """Render vintage or modern web-GIF label with macOS sans/italic/mono font + optional hooked 7."""
    draw_text = render_text if render_text is not None else text
    fpath = rng.choice(font_paths)
    base_sz = rng.randint(11, 16) if bitmap_gif_mode else rng.randint(24, 38)
    ink = rng.randint(0, 35) if bitmap_gif_mode else (rng.randint(5, 115) if rng.random() < 0.22 else rng.randint(5, 65))
    paper = rng.randint(242, 255) if bitmap_gif_mode else (rng.randint(202, 232) if rng.random() < 0.16 else rng.randint(232, 255))
    add_hook7 = (not bitmap_gif_mode) and (rng.random() < 0.45)

    parts = _split_subscript_parts(draw_text) if is_subscript else None
    if parts is not None:
        pref, sub = parts
        sub_scale = rng.uniform(0.46, 0.72)
        sub_sz = max(13, int(round(base_sz * sub_scale)))
        f_pref = _get_pil_font(fpath, base_sz)
        f_sub = _get_pil_font(fpath, sub_sz)
        sub_baseline_drop = int(round(rng.uniform(0.08, 0.30) * base_sz))
        pref_sub_gap = rng.randint(-2, 2)
        sub_kern = rng.randint(-2, 1)
        items = [(ch, f_pref, 0, rng.randint(-1, 2) if i < len(pref) - 1 else pref_sub_gap) for i, ch in enumerate(pref)]
        items += [(ch, f_sub, sub_baseline_drop, sub_kern if i < len(sub) - 1 else 0) for i, ch in enumerate(sub)]
    else:
        f_main = _get_pil_font(fpath, base_sz)
        kern = rng.randint(-1, 1) if bitmap_gif_mode else rng.randint(-1, 3)
        items = [(ch, f_main, 0, kern if i < len(draw_text) - 1 else 0) for i, ch in enumerate(draw_text)]

    canvas = Image.new("L", (480, 140), color=paper)
    draw = ImageDraw.Draw(canvas)
    cur_x = 20
    baseline_y = 72

    for ch, fnt, y_drop, gap in items:
        y_base = baseline_y + y_drop
        bb = draw.textbbox((cur_x, y_base), ch, font=fnt, anchor="ls")
        gw = max(3, bb[2] - bb[0])
        gh = max(3, bb[3] - bb[1])
        x_draw = cur_x + (cur_x - bb[0])
        draw.text((x_draw, y_base), ch, fill=ink, font=fnt, anchor="ls")

        if ch == "7" and add_hook7:
            bb_actual = draw.textbbox((x_draw, y_base), ch, font=fnt, anchor="ls")
            hook_x = bb_actual[0] + max(0, int(round(0.05 * gw)))
            hook_y0 = bb_actual[1]
            hook_y1 = hook_y0 + max(3, int(round(rng.uniform(0.20, 0.32) * gh)))
            thick = max(1, int(round(gh * 0.11)))
            draw.line([(hook_x, hook_y0), (hook_x, hook_y1)], fill=ink, width=thick)

        cur_x += gw + gap

    arr = np.array(canvas, dtype=np.uint8)
    ys, xs = np.nonzero(arr < paper - 18)
    if ys.size < 10:
        return _render_vector_label(text, rng, is_subscript=is_subscript)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_x = rng.randint(2, 5) if bitmap_gif_mode else rng.randint(4, 12)
    pad_y = rng.randint(1, 4) if bitmap_gif_mode else rng.randint(3, 9)
    y0 = max(0, y0 - pad_y)
    y1 = min(arr.shape[0], y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(arr.shape[1], x1 + pad_x)
    crop = arr[y0:y1, x0:x1]
    if bitmap_gif_mode and crop.shape[0] >= 6 and crop.shape[1] >= 6:
        if rng.random() < 0.65:
            thr_b = int(round(0.5 * (ink + paper)))
            crop = np.where(crop < thr_b, ink, paper).astype(np.uint8)
        if rng.random() < 0.75:
            up_f = rng.uniform(1.8, 2.3)
            crop = cv2.resize(
                crop,
                (max(8, int(round(crop.shape[1] * up_f))), max(10, int(round(crop.shape[0] * up_f)))),
                interpolation=cv2.INTER_CUBIC,
            )
    return crop


def _add_pin_enclosure(img: np.ndarray, rng: random.Random, *, box_only: bool = False) -> np.ndarray:
    """Optionally wrap a synthetic pin/terminal number or voltage callout in a circle or box."""
    paper = int(np.clip(np.percentile(img, 92), 205, 255))
    ink = rng.randint(15, 95)
    pad_x = rng.randint(5, 10)
    pad_y = rng.randint(4, 8)
    framed = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
    fh, fw = framed.shape[:2]
    thick = rng.randint(1, 2)

    shape = rng.random()
    if (not box_only) and shape < 0.55:
        cx, cy = fw // 2, fh // 2
        rx = max(6, fw // 2 - rng.randint(1, 3))
        ry = max(6, fh // 2 - rng.randint(1, 3))
        cv2.ellipse(framed, (cx, cy), (rx, ry), 0, 0, 360, ink, thick, cv2.LINE_AA)
    else:
        m = rng.randint(1, 3)
        cv2.rectangle(framed, (m, m), (fw - 1 - m, fh - 1 - m), ink, thick, cv2.LINE_AA)

    if rng.random() < 0.35:
        c = rng.randint(1, 3)
        framed = framed[c : max(c + 8, fh - c), c : max(c + 8, fw - c)]
    return framed


def _web_gif_render_variant(label: str, category: str, rng: random.Random) -> str:
    """Render modern web-GIF lowercase/mixed-case glyphs while keeping canonical uppercase CTC target."""
    if category == "synth_value":
        out_chars = []
        for ch in label:
            if ch in ("N", "K", "P", "U", "M") and rng.random() < 0.90:
                out_chars.append(ch.lower())
            else:
                out_chars.append(ch)
        return "".join(out_chars)
    if category == "synth_short_tag":
        if label == "GND":
            return rng.choice(["Gnd", "gnd", "GND"])
        if label in ("+VE", "-VE"):
            return label[0] + "ve"
        if label in ("IN", "OUT", "OUTPUT", "INPUT"):
            return label.capitalize()
    return label


__all__ = [
    "_FONT_CACHE",
    "_add_pin_enclosure",
    "_arc_pts",
    "_discover_italic_fonts",
    "_discover_system_fonts",
    "_get_pil_font",
    "_render_pil_label",
    "_render_vector_label",
    "_split_subscript_parts",
    "_vector_glyph_strokes",
    "_web_gif_render_variant",
]
