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
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.part_registry import E24_TWO_DIGIT
from ..ocr.primitives import (
    clean_vertical_text_crop,
    direction_to_angle,
    electronics_domain_bonus,
    erase_long_wires,
    extract_cc_text_boxes,
    is_vertical_element,
    recognize_dual_orientation_batch,
    strip_colored_highlights_for_ocr,
)
from .schema import AnnotatedTextToken, DetectedElement
import logging

_log = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]

# Standard E24 two-digit mantissas (`1.0 .. 9.1`) eligible for pixel decimal-dot recovery
_E24_DECIMAL_PAIRS: FrozenSet[str] = frozenset(str(v) for v in E24_TWO_DIGIT)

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
    """Remove colored highlight ribbons while preserving crisp black circuit text & glyphs."""
    return strip_colored_highlights_for_ocr(ocr_rgb, bgr)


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
      1. Strips colored highlight ribbons when `bgr` is supplied.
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
    _, wire_mask = erase_long_wires(ink, h_len=wk)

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
# 2. Subscript Baseline Alignment (`R₁`, `R₂`, `C₄`, `D₁` -> `R1`, `R2`, `C4`, `D1`)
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

def _electronics_domain_bonus(
    txt: str,
    classify_fn: Callable[[str], Dict[str, Any]],
) -> float:
    """Delegate domain-grammar scoring to ``backend.ocr.primitives.electronics_domain_bonus``."""
    return electronics_domain_bonus(txt, classify_fn=classify_fn)


def recognize_vertical_crops_dual_orientation(
    eng: Any,
    raw_crops_bgr: Sequence[np.ndarray],
    classify_fn: Callable[[str], Dict[str, Any]],
    *,
    prefer_0deg_prior: float = 0.06,
    enable_subscript_retry: bool = True,
    return_orientations: bool = False,
) -> List[Any]:
    """
    Recognize upright-rotated (`90° CW`) vertical text crops without blind `text_cls`
    180° flips:
      1. Clean every crop (strip border-clipped resistor teeth & wire slivers).
      2. Evaluate BOTH `0°` (bottom-to-top `"V"`) and `180°` (top-to-bottom `"V_DOWN"`)
         orientations via `recognize_dual_orientation_batch`.
      3. Optionally retry lowered-subscript alignment (`R₁`, `R₂`, `C₄`) on short
         crops whose reading is a bare single letter (`R`, `C`, `D`, `Q`) or low-conf.
      4. Apply pixel-verified decimal-dot recovery (`47M` -> `4.7M`, `8 2K` -> `8.2K`).
    """
    del eng
    n = len(raw_crops_bgr)
    if n == 0:
        return []

    try:
        from .electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_ocr_crops,
        )

        eocr_ok = is_electronics_ocr_available()
    except Exception:
        eocr_ok = False
    if not eocr_ok:
        return [("", 0.0, "V") if return_orientations else ("", 0.0) for _ in range(n)]

    rec_0_imgs: List[np.ndarray] = []
    tight_0_imgs: List[np.ndarray] = []
    for crop in raw_crops_bgr:
        rec_i, tight_i = clean_vertical_text_crop(crop, return_tight_unpadded=True)
        rec_0_imgs.append(rec_i)
        tight_0_imgs.append(tight_i)

    bonus_fn = lambda t: electronics_domain_bonus(t, classify_fn=classify_fn)

    # Single batched ONNX inference across BOTH 0° ("V") and 180° ("V_DOWN") views!
    pass1 = recognize_dual_orientation_batch(
        tight_0_imgs,
        recognize_general_ocr_crops,
        bonus_fn=bonus_fn,
        prefer_0deg_prior=prefer_0deg_prior,
        flip_margin=0.02,
        protect_strong_0deg=True,
        return_bonuses=True,
        strip_borders=True,
    )
    best_texts: List[str] = [p[0] for p in pass1]
    best_scores: List[float] = [p[1] for p in pass1]
    best_dirs: List[str] = [p[2] for p in pass1]
    best_bonuses: List[float] = [p[3] for p in pass1]
    best_tights: List[np.ndarray] = [
        cv2.rotate(tight_0_imgs[i], cv2.ROTATE_180) if best_dirs[i] == "V_DOWN" else tight_0_imgs[i]
        for i in range(n)
    ]

    # Contrast-preserved unstripped retry for empty/very-low-conf crops where border strip clipped thin ink
    retry_raw_idxs = [i for i in range(n) if (not best_texts[i].strip() or best_scores[i] < 0.45)]
    if retry_raw_idxs:
        retry_res = recognize_dual_orientation_batch(
            [rec_0_imgs[i] for i in retry_raw_idxs],
            recognize_general_ocr_crops,
            bonus_fn=bonus_fn,
            prefer_0deg_prior=prefer_0deg_prior,
            flip_margin=0.02,
            return_bonuses=True,
            strip_borders=False,
        )
        for idx_i, (cand_t, cand_s, cand_d, cand_b) in zip(retry_raw_idxs, retry_res):
            if cand_t.strip() and (cand_s + cand_b) > (best_scores[idx_i] + best_bonuses[idx_i] + 0.05):
                best_texts[idx_i] = cand_t
                best_scores[idx_i] = cand_s
                best_bonuses[idx_i] = cand_b
                best_dirs[idx_i] = cand_d
                best_tights[idx_i] = (
                    cv2.rotate(tight_0_imgs[idx_i], cv2.ROTATE_180) if cand_d == "V_DOWN" else tight_0_imgs[idx_i]
                )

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
                b_s = bonus_fn(txt_s)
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


# ---------------------------------------------------------------------------
# 6. Component-Anchored Flanking-Strip Vertical OCR Rescue
# ---------------------------------------------------------------------------

def _is_vertical_two_terminal(el: DetectedElement) -> bool:
    return el.comp_type in _TWO_TERMINAL_TYPES and is_vertical_element(el)


def _extract_vertical_text_columns(
    strip_bgr: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """Segment a flanking strip into clean vertical text-line column boxes `(x0, y0, x1, y1)`."""
    return extract_cc_text_boxes(
        strip_bgr,
        axis="V",
        ink_thresh=170,
        min_strip_h=16,
        min_strip_w=10,
        min_glyph_area=4,
        min_glyph_span=3,
        max_glyph_w=48,
        max_glyph_h=48,
        min_total_glyphs=2,
        lane_pad=4,
        max_lane_span=46,
        max_word_gap=34,
        min_run_glyphs=2,
        box_pad=3,
        min_run_len=22,
        max_run_len=None,
        min_run_cross=10,
        max_run_cross=50,
        min_len_to_cross_ratio=1.10,
    )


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

    rec_results = recognize_vertical_crops_dual_orientation(
        eng,
        cand_crops_90,
        classify_fn,
        prefer_0deg_prior=0.06,
        enable_subscript_retry=True,
        return_orientations=True,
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
            st.angle_deg = direction_to_angle(vdir)
            if st.role in ("refdes", "value", "part_number", "multi_refdes"):
                new_tokens.append(st)

    return new_tokens
