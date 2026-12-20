"""
Vertical Schematic Text OCR, Dual-Orientation Domain Scoring, Pixel Decimal-Dot
Recovery, and Component-Anchored Flanking-Strip Recognition.

Addresses the core failure modes of vertical labels in vintage analog schematics
(Pioneer, Yamaha, Toshiba, and US/EU service manuals):
1. Wire, symbol-body, and red/pink highlight erasure before 90° rotated OCR.
2. Border-clipped resistor zig-zag tooth / adjacent-line removal on vertical crops.
3. Domain-scored dual-orientation (0° vs 180°) recognition replacing blind `text_cls`
   flips (fixes e.g. Yamaha `WZ 061` misread upside down as `190ZM`).
4. Pixel-level decimal-dot recovery on 2-digit values (`47M` -> `4.7M`, `82K` -> `8.2K`)
   using explicit low-baseline dot CCs and widened inter-digit kerning gaps.
5. Lowered-subscript baseline normalization (`R₁`, `R₂`, `C₄`, `D₁`) and targeted
   component-anchored flanking-strip CRNN recognition bypassing DBNet's short-word
   blind spot for 2-character vertical labels.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .schema import AnnotatedTextToken, DetectedElement
import logging

_log = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]

# Standard E24 two-digit mantissas (`1.0 .. 9.1`) eligible for pixel decimal-dot recovery
_E24_DECIMAL_PAIRS: Set[str] = {
    "10", "11", "12", "13", "15", "16", "18", "20", "22", "24", "27", "30",
    "33", "36", "39", "43", "47", "51", "56", "62", "68", "75", "82", "91",
}

_TWO_TERMINAL_TYPES: Set[str] = {"res", "cap", "polcap", "ind", "diode", "zener"}

# Patterns eligible for pixel-verified decimal dot insertion between d1 and d2
_RE_TWO_DIGIT_SI = re.compile(r"^([1-9])([0-9])([KkMmUuPpNn])$")
_RE_SPACE_DECIMAL_SI = re.compile(r"^([1-9])\s+([0-9])([KkMmUuPpNn])$")
_RE_GLUED_REF_TWO_DIGIT_SI = re.compile(r"^([RrCcLl]\d{1,2})([1-9])([0-9])([KkMm])$")
_RE_ELEC_TWO_DIGIT = re.compile(r"^([1-9])([0-9])/(\d{1,3}V?)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Clean Image Preparation (Red-Highlight, Long-Wire & Symbol Body Erasure)
# ---------------------------------------------------------------------------

def strip_red_highlights_for_ocr(
    ocr_rgb: np.ndarray,
    bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Remove colored red/pink voltage highlighters and signal-path ribbons (Yamaha /
    Toshiba service manuals) while preserving crisp black circuit text & glyphs.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != ocr_rgb.shape[:2]:
        return ocr_rgb
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    is_red = ((r - g) >= 18) & (r >= 95)
    is_pink = ((r - b) >= 22) & (r >= 135) & (g >= 85)
    red_mask = is_red | is_pink
    if not np.any(red_mask):
        return ocr_rgb
    out = ocr_rgb.copy()
    # Keep genuinely dark black ink untouched even inside red highlight ribbons
    dark_black = (r < 115) & (g < 115) & (b < 115)
    out[red_mask & (~dark_black)] = (255, 255, 255)
    return out


def clean_image_for_vertical_ocr(
    ocr_rgb: np.ndarray,
    binary: Optional[np.ndarray] = None,
    *,
    bgr: Optional[np.ndarray] = None,
    component_bboxes: Optional[Sequence[BBox]] = None,
    min_wire_len: int = 48,
) -> np.ndarray:
    """
    Build a clean white-background BGR image for vertical (90° CW) OCR:
      1. Strips Yamaha/Toshiba red/pink highlight ribbons when `bgr` is supplied.
      2. Erases long continuous orthogonal wire segments (`>= min_wire_len`) so wires
         running beside vertical labels do not fuse into or clip text glyphs.
      3. Optionally masks detected component body interiors (inset 2px) so resistor
         zig-zag teeth never intrude into adjacent vertical labels.
    """
    out = strip_red_highlights_for_ocr(ocr_rgb, bgr)
    if out is ocr_rgb:
        out = ocr_rgb.copy()
    h, w = out.shape[:2]

    # Build clean black-ink binary for wire morphology
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    if binary is not None and binary.shape[:2] == (h, w) and bgr is None:
        ink = (binary > 0).astype(np.uint8) * 255
    else:
        ink = (gray < 175).astype(np.uint8) * 255

    wk = max(32, min(int(min_wire_len), max(32, min(h, w) // 4)))
    h_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
    v_wires = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk)))
    wire_mask = cv2.bitwise_or(h_wires, v_wires)

    # Erase only long wire pixels (preserving crossing non-wire glyph strokes cleanly)
    out[wire_mask > 0] = (255, 255, 255)

    # Mask known component interiors (inset slightly so nearby flanking text stays untouched)
    if component_bboxes:
        for bx, by, bw, bh in component_bboxes:
            if bw < 10 or bh < 10:
                continue
            ix0 = max(0, int(bx) + 2)
            iy0 = max(0, int(by) + 2)
            ix1 = min(w, int(bx + bw) - 2)
            iy1 = min(h, int(by + bh) - 2)
            if ix1 > ix0 and iy1 > iy0:
                out[iy0:iy1, ix0:ix1] = (255, 255, 255)

    return out


# ---------------------------------------------------------------------------
# 2. Single Vertical Crop Cleaning (Border-Tooth & Wire Sliver Erasure)
# ---------------------------------------------------------------------------

def clean_vertical_text_crop(
    crop_bgr: np.ndarray,
    *,
    return_tight_unpadded: bool = False,
) -> Any:
    """
    Clean an upright-rotated (90° CW) vertical text crop before CRNN recognition:
      - Removes border-clipped connected components touching top (`y == 0`) or
        bottom (`y + h == ch`) that stay within the outer 42% border (typically
        intruding resistor zig-zag teeth or adjacent parallel text lines).
      - Removes thin wire slivers touching left/right borders.
      - Tight-crops around remaining glyphs, adaptively upscales tiny crops to
        ~40px tall, and pads with crisp white borders so leading `'1'`s & dots
        are never clipped by CRNN's aspect-ratio resize.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return (crop_bgr, crop_bgr) if return_tight_unpadded else crop_bgr

    ch, cw = crop_bgr.shape[:2]
    if ch < 4 or cw < 4:
        return (crop_bgr, crop_bgr) if return_tight_unpadded else crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    bw = (gray < 175).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    cleaned = crop_bgr.copy() if crop_bgr.ndim == 3 else cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    top_cut = int(round(0.42 * ch))
    bot_cut = int(round(0.58 * ch))
    side_w_max = 3  # Only erase thin 1-3px vertical wire edges, never real digits touching the crop edge!

    # Keep track of foreground pixels removed so we never wipe the entire crop
    erased_mask = np.zeros((ch, cw), dtype=np.bool_)
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        w_c = int(st[cid, cv2.CC_STAT_WIDTH])
        h_c = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        touch_top = (y == 0)
        touch_bot = (y + h_c >= ch)
        touch_side = (x == 0) or (x + w_c >= cw)

        if touch_top and (y + h_c) <= top_cut:
            erased_mask |= (lbl == cid)
        elif touch_bot and y >= bot_cut:
            erased_mask |= (lbl == cid)
        elif touch_side and w_c <= side_w_max and h_c >= int(round(0.50 * ch)):
            erased_mask |= (lbl == cid)
        elif touch_side and area < 36 and h_c < int(round(0.40 * ch)):
            erased_mask |= (lbl == cid)

    rem_ink = int(np.count_nonzero((bw > 0) & (~erased_mask)))
    if rem_ink >= 10:
        cleaned[erased_mask] = (255, 255, 255)

    # Tighten around surviving ink
    g2 = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(g2 < 185)
    if ys.size >= 8:
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(ch, int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(cw, int(xs.max()) + 3)
        tight = cleaned[y0:y1, x0:x1]
    else:
        tight = cleaned

    th, tw = tight.shape[:2]
    rec_img = tight
    if th < 32 and th >= 6:
        sc = 40.0 / float(th)
        rec_img = cv2.resize(
            tight,
            (max(8, int(round(tw * sc))), 40),
            interpolation=cv2.INTER_CUBIC,
        )
    rec_img = cv2.copyMakeBorder(
        rec_img, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    if return_tight_unpadded:
        return rec_img, tight
    return rec_img


# ---------------------------------------------------------------------------
# 3. Subscript Baseline Alignment (`R₁`, `R₂`, `C₄`, `D₁` -> `R1`, `R2`, `C4`, `D1`)
# ---------------------------------------------------------------------------

def align_lowered_subscript_crop(tight_bgr: np.ndarray) -> Optional[np.ndarray]:
    """
    If a compact upright crop contains a tall leading RefDes letter (`R`, `C`, `L`,
    `D`, `Q`) followed by 1–2 noticeably smaller lowered subscript digits (`R₁`,
    `R₂`, `C₄`, `D₁`), lift and gently scale the subscript digits onto the letter's
    baseline so CRNN reads `R2` instead of `R.` or `R`.

    Returns a padded BGR crop if a lowered subscript pattern was detected, else None.
    """
    if tight_bgr is None or tight_bgr.size == 0:
        return None
    h, w = tight_bgr.shape[:2]
    if h < 12 or w < 12 or w > 4.2 * h:
        return None

    gray = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2GRAY) if tight_bgr.ndim == 3 else tight_bgr
    bw = (gray < 170).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    ccs: List[Tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 12 or hc < 6:
            continue
        ccs.append((x, y, wc, hc, area, cid))

    if not (2 <= len(ccs) <= 4):
        return None
    ccs.sort(key=lambda item: item[0])

    # Leading capital letter must be noticeably taller than the following subscript(s)
    # relative to the ink bounding height (invariant to outer white canvas padding!),
    # and the subscript(s) must sit lower (shifted downward toward the bottom baseline).
    ink_y0 = min(c[1] for c in ccs)
    ink_y1 = max(c[1] + c[3] for c in ccs)
    ink_h = max(1, ink_y1 - ink_y0)
    lx, ly, lw, lh, _, lcid = ccs[0]
    if lh < 0.50 * ink_h:
        return None
    l_ymid = ly + 0.5 * lh

    sub_ccs = ccs[1:]
    # Require every trailing glyph to look like a lowered subscript digit
    has_lowered_sub = False
    for sx, sy, sw, sh, _, _ in sub_ccs:
        s_ymid = sy + 0.5 * sh
        if sh <= 0.78 * lh and s_ymid >= l_ymid + 0.14 * lh:
            has_lowered_sub = True
        else:
            # Stop if this is already a full-height value token after the subscript
            break
    if not has_lowered_sub:
        return None

    # Render normalized canvas with tall letter + lifted, lightly scaled subscript(s)
    target_h = max(38, lh + 10)
    scale_base = float(target_h - 10) / float(max(1, lh))
    canvas_w = int(round(w * scale_base)) + 36
    canvas = np.full((target_h + 12, max(48, canvas_w), 3), 255, dtype=np.uint8)

    cursor_x = 12
    base_y = 8
    for idx_c, (cx0, cy0, cw_c, ch_c, _, cid) in enumerate(ccs):
        glyph_patch = tight_bgr[cy0 : cy0 + ch_c, cx0 : cx0 + cw_c].copy()
        glyph_mask = (lbl[cy0 : cy0 + ch_c, cx0 : cx0 + cw_c] != cid)
        glyph_patch[glyph_mask] = (255, 255, 255)

        if idx_c == 0:
            nh = max(8, int(round(ch_c * scale_base)))
            nw = max(4, int(round(cw_c * scale_base)))
            y_dst = base_y
        else:
            is_sub = ch_c <= 0.78 * lh and (cy0 + 0.5 * ch_c) >= l_ymid + 0.14 * lh
            if is_sub:
                nh = max(8, int(round((target_h - 10) * 0.86)))
                nw = max(4, int(round(cw_c * (nh / float(max(1, ch_c))))))
                y_dst = base_y + (target_h - 10 - nh)
            else:
                nh = max(8, int(round(ch_c * scale_base)))
                nw = max(4, int(round(cw_c * scale_base)))
                y_dst = base_y + max(0, (target_h - 10) - nh)

        resized = cv2.resize(glyph_patch, (nw, nh), interpolation=cv2.INTER_CUBIC)
        if cursor_x + nw + 12 > canvas.shape[1]:
            extra = (cursor_x + nw + 16) - canvas.shape[1]
            canvas = cv2.copyMakeBorder(canvas, 0, 0, 0, extra, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        y_end = min(canvas.shape[0], y_dst + nh)
        canvas[y_dst:y_end, cursor_x : cursor_x + nw] = resized[: y_end - y_dst, :]
        cursor_x += nw + max(3, int(round(0.14 * (target_h - 10))))

    return canvas[:, : min(canvas.shape[1], cursor_x + 12)]


# ---------------------------------------------------------------------------
# 4. Pixel-Level Decimal-Dot Recovery (`47M` -> `4.7M`, `82K` -> `8.2K`, `8 2K` -> `8.2K`)
# ---------------------------------------------------------------------------

def _has_pixel_decimal_between_pair(
    tight_bgr: np.ndarray,
    *,
    pair_from_right: int = 3,
    explicit_space_seen: bool = False,
) -> bool:
    """
    Inspect `tight_bgr` (upright horizontal reading orientation) for a genuine
    decimal point sitting between the two digits of a 2-digit mantissa located
    `pair_from_right` full-height glyphs from the right end (default `3` for
    `d1 d2 U`, e.g., `47M`, `82K`, `R247M`).

    Two complementary high-precision pixel criteria:
      A. Explicit isolated low-baseline dot CC (`area >= 4`, compact dot shape,
         bottom 40% of text height) lying between digit 1 and digit 2.
      B. Widened inter-digit kerning gap (`gap12 >= max(5px, 0.36 * text_h)` and
         `gap12 >= 1.85 * gap2u`) containing either a faint baseline gray dip
         (`min_gray < bg_gray - 22`) OR an explicit CRNN-detected space (`'8 2K'`).
    """
    if tight_bgr is None or tight_bgr.size == 0:
        return False
    h, w = tight_bgr.shape[:2]
    if h < 10 or w < 18:
        return False

    gray = cv2.cvtColor(tight_bgr, cv2.COLOR_BGR2GRAY) if tight_bgr.ndim == 3 else tight_bgr
    bg_gray = float(np.percentile(gray, 90))
    thr = min(185, max(120, int(round(bg_gray - 45))))
    bw = (gray < thr).astype(np.uint8)
    n_l, _, st, cent = cv2.connectedComponentsWithStats(bw, connectivity=8)

    # Separate full-height glyph CCs from small candidate dot CCs
    all_ccs: List[Tuple[int, int, int, int, int, float, float]] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 3 or wc > int(0.75 * w):
            continue
        all_ccs.append((x, y, wc, hc, area, float(cent[cid][0]), float(cent[cid][1])))

    if len(all_ccs) < 3:
        return False

    max_h = max(c[3] for c in all_ccs)
    if max_h < 9:
        return False

    # Full-height glyphs (height >= 0.50 * max_h)
    glyphs = [c for c in all_ccs if c[3] >= 0.50 * max_h]
    glyphs.sort(key=lambda c: c[0])
    if len(glyphs) < pair_from_right:
        return False

    # Target triple `(d1, d2, next_glyph)` counting from the right end
    d1 = glyphs[-pair_from_right]
    d2 = glyphs[-pair_from_right + 1]
    u_g = glyphs[-pair_from_right + 2]

    text_h = float(np.median([d1[3], d2[3], u_g[3]]))
    baseline_y = float(max(d1[1] + d1[3], d2[1] + d2[3]))

    d1_x0, d1_x1 = d1[0], d1[0] + d1[2]
    d2_x0, d2_x1 = d2[0], d2[0] + d2[2]
    u_x0 = u_g[0]

    # --- Criterion A: Explicit isolated low-baseline dot CC between d1 and d2 ---
    dot_x_lo = d1_x0 + 0.60 * d1[2]
    dot_x_hi = d2_x0 + 0.35 * d2[2]
    dot_y_lo = baseline_y - 0.40 * text_h
    dot_y_hi = baseline_y + max(3.0, 0.14 * text_h)

    for cx0, cy0, wc, hc, area, cx_m, cy_m in all_ccs:
        if hc >= 0.38 * text_h or wc >= 0.42 * text_h:
            continue
        if area < 4 or wc < 2 or hc < 2:
            continue
        if max(wc, hc) / float(max(1, min(wc, hc))) > 2.4:
            continue
        if dot_x_lo <= cx_m <= dot_x_hi and dot_y_lo <= cy_m <= dot_y_hi:
            # Must not be above the midline (rules out quotes/specks)
            if (cy0 + hc) >= baseline_y - 0.30 * text_h:
                return True

    # --- Criterion B: Widened inter-digit kerning gap + baseline gray dip / CRNN space ---
    gap12 = float(d2_x0 - d1_x1)
    gap2u = float(u_x0 - d2_x1)
    if gap12 >= max(5.0, 0.36 * text_h) and gap12 >= 1.85 * max(2.0, gap2u):
        if explicit_space_seen:
            return True
        gx0 = max(0, d1_x1 + 1)
        gx1 = min(w, d2_x0)
        gy0 = max(0, int(round(baseline_y - 0.38 * text_h)))
        gy1 = min(h, int(round(baseline_y + 2.0)))
        if gx1 > gx0 and gy1 > gy0:
            patch_min = float(gray[gy0:gy1, gx0:gx1].min())
            if patch_min < bg_gray - 22.0:
                return True

    return False


def recover_missing_decimal_dot(text: str, tight_bgr: np.ndarray) -> str:
    """
    Restore a dropped vintage decimal point (`47M` -> `4.7M`, `82K` -> `8.2K`,
    `8 2K` -> `8.2K`, `R247M` -> `R2 4.7M`, `47/35` -> `4.7/35`) ONLY when pixel
    evidence in `tight_bgr` confirms a real dot or widened decimal gap AND the
    resulting mantissa is a standard E24 value.
    """
    s = (text or "").strip()
    if not s or "." in s or tight_bgr is None or tight_bgr.size == 0:
        return s

    # 1. Explicit CRNN space between two single digits + SI unit (e.g. Yamaha '8 2K' -> '8.2K')
    m_sp = _RE_SPACE_DECIMAL_SI.fullmatch(s)
    if m_sp:
        d1, d2, unit = m_sp.group(1), m_sp.group(2), m_sp.group(3)
        if (d1 + d2) in _E24_DECIMAL_PAIRS and _has_pixel_decimal_between_pair(
            tight_bgr, pair_from_right=3, explicit_space_seen=True
        ):
            return f"{d1}.{d2}{unit}"

    # 2. Compact 2-digit SI value (e.g. Pioneer '47M' -> '4.7M', Yamaha '82K' -> '8.2K')
    m_si = _RE_TWO_DIGIT_SI.fullmatch(s)
    if m_si:
        d1, d2, unit = m_si.group(1), m_si.group(2), m_si.group(3)
        if (d1 + d2) in _E24_DECIMAL_PAIRS and _has_pixel_decimal_between_pair(
            tight_bgr, pair_from_right=3, explicit_space_seen=False
        ):
            return f"{d1}.{d2}{unit}"

    # 3. Glued RefDes + 2-digit SI value (e.g. 'R247M' -> 'R2 4.7M')
    m_glued = _RE_GLUED_REF_TWO_DIGIT_SI.fullmatch(s)
    if m_glued:
        ref_p, d1, d2, unit = m_glued.group(1), m_glued.group(2), m_glued.group(3), m_glued.group(4)
        if (d1 + d2) in _E24_DECIMAL_PAIRS and _has_pixel_decimal_between_pair(
            tight_bgr, pair_from_right=3, explicit_space_seen=False
        ):
            return f"{ref_p} {d1}.{d2}{unit}"

    # 4. Electrolytic rating with dropped decimal (e.g. '47/35' -> '4.7/35')
    m_el = _RE_ELEC_TWO_DIGIT.fullmatch(s)
    if m_el:
        d1, d2, volt = m_el.group(1), m_el.group(2), m_el.group(3)
        # Count glyphs from right: digits of `volt` + `/` + `d2` + `d1`
        n_right = len(volt) + 3
        if (d1 + d2) in _E24_DECIMAL_PAIRS and _has_pixel_decimal_between_pair(
            tight_bgr, pair_from_right=n_right, explicit_space_seen=False
        ):
            return f"{d1}.{d2}/{volt}"

    return s


# ---------------------------------------------------------------------------
# 5. Domain-Scored Dual-Orientation Vertical Recognition (0° vs 180°)
# ---------------------------------------------------------------------------

_VALID_SINGLE_TERMINAL_LETTERS: Set[str] = {
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "T", "P", "N", "X", "Y", "M", "H", "V",
}
_RE_VERTICAL_SHORT_NUM_OR_VOLT = re.compile(
    r"^(?:[+-]?\d{1,3}(?:\.\d+)?V|\d{1,2}|[+-][BV]|T\.?P\.?\d*)$",
    re.IGNORECASE,
)


def _electronics_domain_bonus(
    txt: str,
    classify_fn: Callable[[str], Dict[str, Any]],
) -> float:
    """Return a strong domain grammar bonus so valid circuit tokens beat upside-down gibberish."""
    raw = (txt or "").strip()
    if not raw:
        return -0.50

    # Score either the full token or the best sub-token in a multi-word vertical line
    # (e.g. 'R6 430K', 'WZ 061', 'R4 1M')
    candidates = [raw]
    # Also try collapsing spaces for spaced part numbers like 'WZ 061' -> 'WZ061'
    compact = re.sub(r"\s+", "", raw)
    if compact and compact != raw:
        candidates.append(compact)
    parts = [p for p in re.split(r"\s+", raw) if p]
    if len(parts) >= 2:
        candidates.extend(parts)

    best_bonus = 0.0
    for c in candidates:
        info = classify_fn(c)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        if role in ("part_number", "multi_refdes"):
            best_bonus = max(best_bonus, 0.48)
        elif role == "refdes":
            best_bonus = max(best_bonus, 0.38)
        elif role == "value":
            best_bonus = max(best_bonus, 0.36 if hint is not None else 0.18)
        elif role == "net":
            best_bonus = max(best_bonus, 0.22)
        else:
            cu = c.strip().upper()
            if _RE_SPACE_DECIMAL_SI.fullmatch(c.strip()):
                best_bonus = max(best_bonus, 0.36)
            elif _RE_VERTICAL_SHORT_NUM_OR_VOLT.fullmatch(cu):
                best_bonus = max(best_bonus, 0.14)
            elif cu in _VALID_SINGLE_TERMINAL_LETTERS:
                best_bonus = max(best_bonus, 0.10)
    return best_bonus


def _has_ascii_alnum_v(s: str) -> bool:
    return any(("0" <= c <= "9") or ("A" <= c <= "Z") or ("a" <= c <= "z") for c in s)


def _has_cjk_v(s: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF or 0x3000 <= ord(c) <= 0x30FF for c in s)


def _is_coil_gibberish_v(s: str) -> bool:
    c = re.sub(r"[^A-Za-z0-9]", "", (s or "").strip())
    return bool(c and len(c) >= 2 and set(c.upper()) <= {"0", "O"})


def recognize_vertical_crops_dual_orientation(
    eng: Any,
    raw_crops_bgr: Sequence[np.ndarray],
    classify_fn: Callable[[str], Dict[str, Any]],
    *,
    prefer_0deg_prior: float = 0.06,
    enable_subscript_retry: bool = True,
    return_orientations: bool = False,
    enable_eocr_rescue: bool = False,
    eocr_trigger_score: float = 0.68,
    eocr_min_score: float = 0.70,
    eocr_empty_min_score: float = 0.82,
    eocr_upgrade_margin: float = 0.04,
) -> List[Any]:
    """
    Recognize upright-rotated (`90° CW`) vertical text crops without blind `text_cls`
    180° flips:
      1. Clean every crop (strip border-clipped resistor teeth & wire slivers).
      2. For the native `SchematicOCREngine` (or `eng is None`), evaluate BOTH `0°`
         (bottom-to-top `"V"`) and `180°` (top-to-bottom `"V_DOWN"`) orientations in
         ONE single batched `electronics_ocr.recognize_general_ocr_crops` ONNX call,
         picking the orientation maximizing `conf + electronics_domain_bonus`.
      3. For custom/mocked test engines exposing `text_recognizer`, run the 0°/180°
         dual-orientation pass via `eng.text_recognizer` (preserving unit-test parity).
      4. Optionally retry lowered-subscript alignment (`R₁`, `R₂`, `C₄`) on short
         crops whose reading is a bare single letter (`R`, `C`, `D`, `Q`) or low-conf.
      5. Apply pixel-verified decimal-dot recovery (`47M` -> `4.7M`, `8 2K` -> `8.2K`).
    """
    n = len(raw_crops_bgr)
    if n == 0:
        return []

    use_native_eocr = (eng is None) or (getattr(eng, "engine_name", "") == "schematic_onnx_ocr")
    if not use_native_eocr and not hasattr(eng, "text_recognizer"):
        use_native_eocr = True

    rec_0_imgs: List[np.ndarray] = []
    tight_0_imgs: List[np.ndarray] = []
    for crop in raw_crops_bgr:
        rec_i, tight_i = clean_vertical_text_crop(crop, return_tight_unpadded=True)
        rec_0_imgs.append(rec_i)
        tight_0_imgs.append(tight_i)

    if use_native_eocr:
        try:
            from .electronics_ocr import (
                is_electronics_ocr_available,
                recognize_general_ocr_crops,
            )

            eocr_ok = is_electronics_ocr_available()
        except Exception:
            eocr_ok = False
        if not eocr_ok:
            if eng is None or not hasattr(eng, "text_recognizer"):
                return [("", 0.0, "V") if return_orientations else ("", 0.0) for _ in range(n)]
            use_native_eocr = False

    if use_native_eocr:
        # Single batched ONNX inference across BOTH 0° ("V") and 180° ("V_DOWN") views!
        tight_180_imgs = [cv2.rotate(img, cv2.ROTATE_180) for img in tight_0_imgs]
        all_res = recognize_general_ocr_crops(
            list(tight_0_imgs) + tight_180_imgs,
            strip_borders=True,
        )
        res_0 = all_res[:n]
        res_180 = all_res[n:]

        best_texts: List[str] = []
        best_scores: List[float] = []
        best_tights: List[np.ndarray] = []
        best_bonuses: List[float] = []
        best_dirs: List[str] = []

        for i in range(n):
            txt0 = str(res_0[i][0] or "")
            sc0 = float(res_0[i][1] or 0.0)
            b0 = _electronics_domain_bonus(txt0, classify_fn)

            txt180 = str(res_180[i][0] or "")
            sc180 = float(res_180[i][1] or 0.0)
            b180 = _electronics_domain_bonus(txt180, classify_fn)

            total_0 = sc0 + b0 + prefer_0deg_prior
            total_180 = sc180 + b180
            if (b0 <= 0.05 or sc0 < 0.78) and (total_180 > total_0 + 0.02):
                best_texts.append(txt180)
                best_scores.append(sc180)
                best_bonuses.append(b180)
                best_tights.append(tight_180_imgs[i])
                best_dirs.append("V_DOWN")
            else:
                best_texts.append(txt0)
                best_scores.append(sc0)
                best_bonuses.append(b0)
                best_tights.append(tight_0_imgs[i])
                best_dirs.append("V")

        # Contrast-preserved unstripped retry for empty/very-low-conf crops where border strip clipped thin ink
        retry_raw_idxs = [i for i in range(n) if (not best_texts[i].strip() or best_scores[i] < 0.45)]
        if retry_raw_idxs:
            retry_crops_0 = [rec_0_imgs[i] for i in retry_raw_idxs]
            retry_crops_180 = [cv2.rotate(rec_0_imgs[i], cv2.ROTATE_180) for i in retry_raw_idxs]
            m_r = len(retry_raw_idxs)
            r_all = recognize_general_ocr_crops(retry_crops_0 + retry_crops_180, strip_borders=False)
            for k, idx_i in enumerate(retry_raw_idxs):
                t0_r, s0_r = str(r_all[k][0] or ""), float(r_all[k][1] or 0.0)
                t1_r, s1_r = str(r_all[m_r + k][0] or ""), float(r_all[m_r + k][1] or 0.0)
                b0_r = _electronics_domain_bonus(t0_r, classify_fn)
                b1_r = _electronics_domain_bonus(t1_r, classify_fn)
                if (s1_r + b1_r) > (s0_r + b0_r + prefer_0deg_prior + 0.02):
                    cand_t, cand_s, cand_b, cand_d = t1_r, s1_r, b1_r, "V_DOWN"
                    cand_tight = tight_180_imgs[idx_i]
                else:
                    cand_t, cand_s, cand_b, cand_d = t0_r, s0_r, b0_r, "V"
                    cand_tight = tight_0_imgs[idx_i]
                if cand_t.strip() and (cand_s + cand_b) > (best_scores[idx_i] + best_bonuses[idx_i] + 0.05):
                    best_texts[idx_i] = cand_t
                    best_scores[idx_i] = cand_s
                    best_bonuses[idx_i] = cand_b
                    best_dirs[idx_i] = cand_d
                    best_tights[idx_i] = cand_tight

        # Optional lowered-subscript retry for short RefDes glyphs like 'R.', 'R', 'C.', 'Rs'
        if enable_subscript_retry:
            sub_idxs: List[int] = []
            sub_imgs: List[np.ndarray] = []
            for i in range(n):
                t_cur = best_texts[i].strip()
                if best_bonuses[i] < 0.35 and len(t_cur) <= 3:
                    aligned = align_lowered_subscript_crop(best_tights[i])
                    if aligned is not None:
                        sub_idxs.append(i)
                        sub_imgs.append(aligned)
            if sub_imgs:
                res_sub = recognize_general_ocr_crops(sub_imgs, strip_borders=False)
                for idx_i, (txt_s, sc_s) in zip(sub_idxs, res_sub):
                    txt_s = str(txt_s or "")
                    sc_s = float(sc_s or 0.0)
                    b_s = _electronics_domain_bonus(txt_s, classify_fn)
                    if b_s >= 0.35 and (sc_s + b_s) > (best_scores[idx_i] + best_bonuses[idx_i] + 0.05):
                        best_texts[idx_i] = txt_s
                        best_scores[idx_i] = sc_s
                        best_bonuses[idx_i] = b_s

        out: List[Any] = []
        for i in range(n):
            repaired_txt = recover_missing_decimal_dot(best_texts[i], best_tights[i])
            if return_orientations:
                out.append((repaired_txt, best_scores[i], best_dirs[i]))
            else:
                out.append((repaired_txt, best_scores[i]))
        return out

    res_0, _ = eng.text_recognizer(rec_0_imgs)
    best_texts: List[str] = [str(r[0] or "") for r in res_0]
    best_scores: List[float] = [float(r[1] or 0.0) for r in res_0]
    best_tights: List[np.ndarray] = list(tight_0_imgs)
    best_bonuses: List[float] = [_electronics_domain_bonus(t, classify_fn) for t in best_texts]
    best_dirs: List[str] = ["V"] * n  # "V" = bottom-to-top (90° CW to read), "V_DOWN" = top-to-bottom (90° CCW)

    # Identify crops that benefit from a 180° (90° CCW top-to-bottom) second opinion
    retry_180_idxs: List[int] = []
    retry_180_imgs: List[np.ndarray] = []
    for i in range(n):
        if best_bonuses[i] <= 0.05 or best_scores[i] < 0.72:
            retry_180_idxs.append(i)
            retry_180_imgs.append(cv2.rotate(rec_0_imgs[i], cv2.ROTATE_180))

    if retry_180_imgs:
        res_180, _ = eng.text_recognizer(retry_180_imgs)
        for idx_i, r180 in zip(retry_180_idxs, res_180):
            txt180 = str(r180[0] or "")
            sc180 = float(r180[1] or 0.0)
            b180 = _electronics_domain_bonus(txt180, classify_fn)
            total_0 = best_scores[idx_i] + best_bonuses[idx_i] + prefer_0deg_prior
            total_180 = sc180 + b180
            if total_180 > total_0 + 0.02:
                best_texts[idx_i] = txt180
                best_scores[idx_i] = sc180
                best_bonuses[idx_i] = b180
                best_tights[idx_i] = cv2.rotate(tight_0_imgs[idx_i], cv2.ROTATE_180)
                best_dirs[idx_i] = "V_DOWN"

    # Optional electronics_ocr dual-orientation rescue for empty / CJK / low-conf vertical crops
    if enable_eocr_rescue:
        try:
            from .electronics_ocr import (
                is_electronics_ocr_available,
                recognize_general_dual_orientation,
            )

            if is_electronics_ocr_available():
                eocr_idxs: List[int] = []
                eocr_crops: List[np.ndarray] = []
                for i in range(n):
                    t_cur = best_texts[i].strip()
                    sc_cur = best_scores[i]
                    needs_eocr = (
                        not t_cur
                        or not _has_ascii_alnum_v(t_cur)
                        or _has_cjk_v(t_cur)
                        or sc_cur < eocr_trigger_score
                        or (len(re.sub(r"[^A-Za-z0-9]", "", t_cur)) <= 1 and sc_cur < 0.85)
                    )
                    if needs_eocr:
                        eocr_idxs.append(i)
                        eocr_crops.append(tight_0_imgs[i])

                if eocr_crops:
                    eocr_res = recognize_general_dual_orientation(eocr_crops, strip_borders=True)
                    for idx_i, (e_txt, e_sc, e_dir) in zip(eocr_idxs, eocr_res):
                        e_clean = (e_txt or "").strip()
                        if not e_clean or not _has_ascii_alnum_v(e_clean) or _is_coil_gibberish_v(e_clean):
                            continue
                        e_alnum = re.sub(r"[^A-Za-z0-9]", "", e_clean)
                        if not e_alnum:
                            continue
                        crop_h, crop_w = tight_0_imgs[idx_i].shape[:2]
                        e_bonus = _electronics_domain_bonus(e_clean, classify_fn)
                        cur_t = best_texts[idx_i].strip()
                        cur_sc = best_scores[idx_i]
                        cur_b = best_bonuses[idx_i]
                        cur_has_ascii = bool(
                            cur_t and _has_ascii_alnum_v(cur_t) and not _has_cjk_v(cur_t) and cur_sc >= 0.25
                        )

                        accept = False
                        if not cur_has_ascii:
                            # Guard against rescuing giant symbol boxes, tiny noise specks, OR wide/nearly-square
                            # horizontal boxes (crop_w < 1.10 * crop_h in 90° CW space) sideways on empty/CJK crops!
                            if min(crop_h, crop_w) < 9 or max(crop_h, crop_w) < 12:
                                continue
                            if crop_w < int(round(1.10 * crop_h)):
                                continue
                            if e_dir == "V_DOWN" and (e_sc < 0.90 or crop_w < int(round(1.35 * crop_h))):
                                continue
                            if len(e_alnum) == 1 and (max(crop_h, crop_w) > 68 or min(crop_h, crop_w) > 58):
                                continue
                            if len(e_alnum) == 2 and min(crop_h, crop_w) > 68:
                                continue
                            # On completely empty/CJK boxes, only rescue genuine domain tokens or digits/voltages
                            # (avoid hallucinating 'L'/'T'/'C'/'TF'/'RP' on wire corners or schematic symbols!)
                            is_num_or_volt = bool(re.fullmatch(r"[+-]?\d{1,3}(?:\.\d+)?V?", e_clean.replace(" ", ""), re.IGNORECASE))
                            if e_bonus < 0.18 and not is_num_or_volt:
                                continue
                            min_req = (
                                max(0.70, eocr_empty_min_score - 0.08)
                                if e_bonus >= 0.35
                                else eocr_empty_min_score
                            )
                            if len(e_alnum) <= 1:
                                if not e_alnum.isdigit():
                                    continue
                                min_req = max(min_req, 0.86)
                            if e_sc >= min_req:
                                accept = True
                        else:
                            # Exact agreement boosts confidence cleanly (e.g. single digits/letters verified!)
                            if re.sub(r"\s+", "", e_clean.upper()) == re.sub(r"\s+", "", cur_t.upper()):
                                if e_sc > cur_sc:
                                    best_scores[idx_i] = float(e_sc)
                                    best_bonuses[idx_i] = max(cur_b, e_bonus)
                                continue
                            # Protect explicit space-decimal values ('8 2K' -> '8.2K') and garbled horizontal
                            # subscript RefDes ('RsT' -> 'R57') from being overwritten by sideways V_DOWN guesses!
                            if _RE_SPACE_DECIMAL_SI.fullmatch(cur_t):
                                continue
                            if e_dir == "V_DOWN" and (e_sc < 0.90 or crop_w < int(round(1.35 * crop_h))):
                                continue
                            # Defer garbled RefDes candidates (e.g. 'RsT'->'R57', 'Cu1o'->'C110', 'RnB'->'R118')
                            # to dedicated `rescue_subscript_refdes_tokens` when RapidOCR already read them!
                            if (
                                cur_sc >= 0.35
                                and cur_b < 0.22
                                and re.fullmatch(r"(?:VR|VC|TC|ZD|IC|[RCLQDTU])[A-Za-z0-9?!.,]{1,4}", cur_t)
                            ):
                                continue
                            # NEVER overwrite a clean, confident RapidOCR domain token (e.g. 'R15', '100K', '1.9V')
                            # OR clean numeric/pin token (e.g. '12', '13', '15', '26')!
                            cur_is_clean_num = bool(
                                re.fullmatch(r"[+-]?\d{1,3}(?:\.\d+)?V?", cur_t.replace(" ", ""), re.IGNORECASE)
                            )
                            if (cur_b >= 0.22 and cur_sc >= 0.45) or (cur_is_clean_num and cur_sc >= 0.45):
                                continue
                            if len(e_alnum) <= 1 and len(re.sub(r"[^A-Za-z0-9]", "", cur_t)) >= 2 and cur_sc >= 0.45:
                                continue
                            upgrades_to_domain = (cur_b < 0.14 and e_bonus >= 0.22)
                            if e_sc >= eocr_min_score and (
                                cur_sc < 0.35
                                or upgrades_to_domain
                                or (cur_sc < 0.48 and (e_sc + e_bonus) >= (cur_sc + cur_b + eocr_upgrade_margin + 0.12))
                            ):
                                accept = True

                        if accept:
                            best_texts[idx_i] = e_clean
                            best_scores[idx_i] = float(e_sc)
                            best_bonuses[idx_i] = e_bonus
                            best_dirs[idx_i] = e_dir
                            best_tights[idx_i] = (
                                cv2.rotate(tight_0_imgs[idx_i], cv2.ROTATE_180)
                                if e_dir == "V_DOWN"
                                else tight_0_imgs[idx_i]
                            )
        except Exception:
            _log.warning("vertical_ocr.recognize_vertical_crops_dual_orientation: optional step failed", exc_info=True)

    # Optional lowered-subscript retry for short RefDes glyphs like 'R.', 'R', 'C.', 'Rs'
    if enable_subscript_retry:
        sub_idxs: List[int] = []
        sub_imgs: List[np.ndarray] = []
        for i in range(n):
            t_cur = best_texts[i].strip()
            if best_bonuses[i] < 0.35 and len(t_cur) <= 3:
                aligned = align_lowered_subscript_crop(best_tights[i])
                if aligned is not None:
                    sub_idxs.append(i)
                    sub_imgs.append(aligned)
        if sub_imgs:
            res_sub, _ = eng.text_recognizer(sub_imgs)
            for idx_i, rsub in zip(sub_idxs, res_sub):
                txt_s = str(rsub[0] or "")
                sc_s = float(rsub[1] or 0.0)
                b_s = _electronics_domain_bonus(txt_s, classify_fn)
                if b_s >= 0.35 and (sc_s + b_s) > (best_scores[idx_i] + best_bonuses[idx_i] + 0.05):
                    best_texts[idx_i] = txt_s
                    best_scores[idx_i] = sc_s
                    best_bonuses[idx_i] = b_s

    # Pixel-level decimal-dot recovery on surviving upright crops
    out: List[Any] = []
    for i in range(n):
        repaired_txt = recover_missing_decimal_dot(best_texts[i], best_tights[i])
        if return_orientations:
            out.append((repaired_txt, best_scores[i], best_dirs[i]))
        else:
            out.append((repaired_txt, best_scores[i]))
    return out


# ---------------------------------------------------------------------------
# 6. Component-Anchored Flanking-Strip Vertical OCR Rescue
# ---------------------------------------------------------------------------

def _is_vertical_two_terminal(el: DetectedElement) -> bool:
    if el.comp_type not in _TWO_TERMINAL_TYPES:
        return False
    bx, by, bw, bh = el.bbox
    rot = str(el.rotation or "R0").upper()
    if el.comp_type in ("res", "ind"):
        return rot in ("R0", "R180") or bh >= 1.15 * max(1, bw)
    # Caps / polcaps / diodes / zeners can be nearly square bboxes; rely on rotation or ports
    if rot in ("R0", "R180"):
        return True
    tb_ports = sum(1 for p in (el.ports or ()) if p.get("side") in ("T", "B"))
    lr_ports = sum(1 for p in (el.ports or ()) if p.get("side") in ("L", "R"))
    return tb_ports > lr_ports


def _extract_vertical_text_columns(
    strip_bgr: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """
    Segment a flanking strip into clean vertical text-line column boxes `(x0, y0, x1, y1)`
    using ink connected components grouped by horizontal column overlap.
    """
    sh, sw = strip_bgr.shape[:2]
    if sh < 16 or sw < 10:
        return []
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY) if strip_bgr.ndim == 3 else strip_bgr
    bw = (gray < 170).astype(np.uint8)
    n_l, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    # Filter to text-glyph-sized connected components
    glyph_boxes: List[Tuple[int, int, int, int]] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 4 or max(wc, hc) < 3:
            continue
        if wc > int(0.88 * sw) and hc > int(0.88 * sh):
            continue
        if wc > 48 or hc > 48:
            continue
        # Reject tiny isolated '+' polarity marks right on the cap edge
        glyph_boxes.append((x, y, x + wc, y + hc))

    if len(glyph_boxes) < 2:
        return []

    # Group glyph boxes into vertical text columns by x-interval overlap (dilated +-4px)
    glyph_boxes.sort(key=lambda b: b[0])
    cols: List[List[Tuple[int, int, int, int]]] = []
    for gb in glyph_boxes:
        placed = False
        for col in cols:
            cx0 = min(b[0] for b in col)
            cx1 = max(b[2] for b in col)
            # Merge into same vertical text line column if x-ranges overlap/align within 5px
            # and resulting column width stays text-line-sized (<= 46px)
            if gb[0] <= cx1 + 4 and gb[2] >= cx0 - 4 and (max(cx1, gb[2]) - min(cx0, gb[0])) <= 46:
                col.append(gb)
                placed = True
                break
        if not placed:
            cols.append([gb])

    # Split each column vertically if there is a huge blank gap (> 38px) between unrelated labels
    out_boxes: List[Tuple[int, int, int, int]] = []
    for col in cols:
        col.sort(key=lambda b: b[1])
        runs: List[List[Tuple[int, int, int, int]]] = [[col[0]]]
        for gb in col[1:]:
            prev_y1 = max(b[3] for b in runs[-1])
            if gb[1] - prev_y1 > 34:
                runs.append([gb])
            else:
                runs[-1].append(gb)
        for run in runs:
            if len(run) < 2:
                continue
            rx0 = max(0, min(b[0] for b in run) - 3)
            ry0 = max(0, min(b[1] for b in run) - 3)
            rx1 = min(sw, max(b[2] for b in run) + 3)
            ry1 = min(sh, max(b[3] for b in run) + 3)
            rw_b = rx1 - rx0
            rh_b = ry1 - ry0
            if rh_b >= 22 and 10 <= rw_b <= 50 and rh_b >= 1.10 * rw_b:
                out_boxes.append((rx0, ry0, rx1, ry1))

    return out_boxes


def extract_component_anchored_vertical_tokens(
    ocr_rgb: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[DetectedElement],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    eng: Optional[Any] = None,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    extract_box_fn: Optional[Callable[[str, int, int, int, int, float], List[AnnotatedTextToken]]] = None,
) -> List[AnnotatedTextToken]:
    """
    Targeted local vertical OCR rescue anchored directly to detected vertical
    2-terminal components (`res`, `cap`, `polcap`, `ind`, `diode`, `zener`):
      - Runs ONLY on vertical components that lack a nearby compatible RefDes OR
        compatible Value/PartNumber in `existing_tokens`.
      - Masks component bodies & long orthogonal wires, extracts left/right
        flanking text columns, rotates `90° CW`, and runs ONE single batched
        `recognize_vertical_crops_dual_orientation` pass.
    """
    if not elements or ocr_rgb is None or ocr_rgb.size == 0:
        return []
    if eng is not None and not hasattr(eng, "text_recognizer") and getattr(eng, "engine_name", "") != "schematic_onnx_ocr":
        eng = None
    if eng is None:
        try:
            from .electronics_ocr import is_electronics_ocr_available

            if not is_electronics_ocr_available():
                return []
        except Exception:
            return []

    if classify_fn is None or extract_box_fn is None:
        from .ocr_annotator import _extract_tokens_from_raw_box, classify_text_token

        classify_fn = classify_fn or classify_text_token
        extract_box_fn = extract_box_fn or _extract_tokens_from_raw_box

    H, W = ocr_rgb.shape[:2]
    all_comp_bboxes = [el.bbox for el in elements if el.comp_type != "gnd"]

    # Determine which vertical components still need a nearby RefDes or Value/PN
    def _needs_vertical_rescue(el: DetectedElement) -> bool:
        if not _is_vertical_two_terminal(el):
            return False
        ex, ey, ew, eh = el.bbox
        rad = max(68.0, 1.35 * max(ew, eh))
        has_ref = False
        has_val_or_pn = False
        for tok in existing_tokens:
            if tok.score < 0.42:
                continue
            tx, ty, tw, th = tok.bbox
            dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
            dy = max(0.0, ey - (ty + th), ty - (ey + eh))
            if math.hypot(dx, dy) > rad:
                continue
            if tok.role == "refdes":
                has_ref = True
            elif tok.role in ("value", "part_number"):
                has_val_or_pn = True
            if has_ref and has_val_or_pn:
                return False
        return not (has_ref and has_val_or_pn)

    target_els = [el for el in elements if _needs_vertical_rescue(el)]
    if not target_els:
        return []

    clean_img = clean_image_for_vertical_ocr(
        ocr_rgb,
        binary,
        bgr=bgr,
        component_bboxes=all_comp_bboxes,
        min_wire_len=48,
    )

    # Collect candidate flanking-strip vertical text columns (deduped spatially)
    cand_boxes_global: List[Tuple[int, int, int, int]] = []
    cand_crops_90: List[np.ndarray] = []

    def _is_already_covered(bx0: int, by0: int, bx1: int, by1: int) -> bool:
        area_b = float(max(1, (bx1 - bx0) * (by1 - by0)))
        for tok in existing_tokens:
            if tok.role == "other" or tok.score < 0.68:
                continue
            tx, ty, tw, th = tok.bbox
            ix0, iy0 = max(bx0, tx), max(by0, ty)
            ix1, iy1 = min(bx1, tx + tw), min(by1, ty + th)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                if inter / min(area_b, float(max(1, tw * th))) >= 0.72:
                    return True
        for idx_p, (px0, py0, px1, py1) in enumerate(cand_boxes_global):
            ix0, iy0 = max(bx0, px0), max(by0, py0)
            ix1, iy1 = min(bx1, px1), min(by1, py1)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                area_p = float(max(1, (px1 - px0) * (py1 - py0)))
                iou = inter / max(1.0, area_b + area_p - inter)
                if iou >= 0.55 or (inter / area_b >= 0.75):
                    return True
                # If the new candidate strictly contains an earlier clipped stub, upgrade it!
                if inter / area_p >= 0.80 and area_b > area_p * 1.25:
                    crop_orig = clean_img[by0:by1, bx0:bx1]
                    cand_boxes_global[idx_p] = (bx0, by0, bx1, by1)
                    cand_crops_90[idx_p] = cv2.rotate(crop_orig, cv2.ROTATE_90_CLOCKWISE)
                    return True
        return False

    for el in target_els:
        ex, ey, ew, eh = el.bbox
        strip_w = max(54, min(96, int(round(1.55 * max(ew, eh)))))
        pad_y = max(32, min(72, int(round(0.65 * max(ew, eh)))))
        sy0 = max(0, ey - pad_y)
        sy1 = min(H, ey + eh + pad_y)

        # Clip left/right flanking strips so a strip never jumps across a neighboring component body
        left_lim = max(0, ex - strip_w)
        right_lim = min(W, ex + ew + strip_w)
        for ox, oy, ow, oh in all_comp_bboxes:
            if (ox, oy, ow, oh) == (ex, ey, ew, eh):
                continue
            # Neighbor overlaps our vertical band
            if (oy + oh) <= ey or oy >= (ey + eh):
                continue
            if (ox + ow) <= ex + 2 and (ox + ow) > left_lim:
                left_lim = ox + ow
            if ox >= (ex + ew - 2) and ox < right_lim:
                right_lim = ox

        # Left flanking strip and right flanking strip
        for side_x0, side_x1 in (
            (left_lim, max(0, ex + 2)),
            (min(W, ex + ew - 2), right_lim),
        ):
            if side_x1 - side_x0 < 14 or sy1 - sy0 < 24:
                continue
            strip = clean_img[sy0:sy1, side_x0:side_x1]
            col_boxes = _extract_vertical_text_columns(strip)
            for cx0, cy0, cx1, cy1 in col_boxes:
                gx0, gy0 = side_x0 + cx0, sy0 + cy0
                gx1, gy1 = side_x0 + cx1, sy0 + cy1
                # A flanking text column must NEVER swallow a detected component symbol body!
                swallows_comp = False
                for ox, oy, ow, oh in all_comp_bboxes:
                    if ow < 10 or oh < 10 or max(ow, oh) > 120:
                        continue
                    ix0_c, iy0_c = max(gx0, ox), max(gy0, oy)
                    ix1_c, iy1_c = min(gx1, ox + ow), min(gy1, oy + oh)
                    if ix1_c > ix0_c and iy1_c > iy0_c:
                        if float((ix1_c - ix0_c) * (iy1_c - iy0_c)) / float(max(1, ow * oh)) >= 0.55:
                            swallows_comp = True
                            break
                if swallows_comp or _is_already_covered(gx0, gy0, gx1, gy1):
                    continue
                crop_orig = clean_img[gy0:gy1, gx0:gx1]
                crop_90 = cv2.rotate(crop_orig, cv2.ROTATE_90_CLOCKWISE)
                cand_boxes_global.append((gx0, gy0, gx1, gy1))
                cand_crops_90.append(crop_90)

    if not cand_crops_90:
        return []

    from .ocr_recall_config import get_ocr_recall_config

    cfg = get_ocr_recall_config()
    rec_results = recognize_vertical_crops_dual_orientation(
        eng,
        cand_crops_90,
        classify_fn,
        prefer_0deg_prior=0.06,
        enable_subscript_retry=True,
        return_orientations=True,
        enable_eocr_rescue=bool(cfg.enable_electronics_ocr_rescue and cfg.eocr_rescue_vertical),
        eocr_trigger_score=cfg.eocr_rescue_trigger_score,
        eocr_min_score=cfg.eocr_rescue_min_score,
        eocr_empty_min_score=cfg.eocr_rescue_empty_min_score,
        eocr_upgrade_margin=cfg.eocr_rescue_upgrade_margin,
    )

    new_tokens: List[AnnotatedTextToken] = []
    for (gx0, gy0, gx1, gy1), (txt, sc, vdir) in zip(cand_boxes_global, rec_results):
        if sc < 0.36 or not txt.strip():
            continue
        sub_toks = extract_box_fn(txt, gx0, gy0, gx1, gy1, sc)
        bw_c, bh_c = max(1, gx1 - gx0), max(1, gy1 - gy0)
        for st in sub_toks:
            # Reject weak low-conf 2-char RefDes hallucinated on an ultra-tall wire strip (e.g. 'R8'@0.66 on 29x83)
            if st.role == "refdes" and len(st.text or "") <= 2 and sc < 0.72 and bh_c >= 2.4 * bw_c:
                continue
            st.direction = vdir
            st.angle_deg = 270.0 if vdir == "V_DOWN" else 90.0
            if st.role in ("refdes", "value", "part_number", "multi_refdes"):
                new_tokens.append(st)

    return new_tokens
