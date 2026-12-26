"""Unified low-level OCR image-cleaning, decimal-dot recovery, and batching primitives.

Stage: Stage 2 & Stage 3 (Shared OCR Primitives — RefDes Prefix Tables, Dual-Orientation
Batching, Pixel Decimal-Dot Verification, Highlight Stripping, Long-Wire Erasure, CC Text
Line Extraction & Crop Border Cleaning).
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from backend.recognition.core.types import Element
from ..common.color import chromatic_mask, dark_ink_mask
from ..common.part_registry import E24_TWO_DIGIT, REFDES_PREFIX_TO_TYPE
from .classify import electronics_domain_bonus as _electronics_domain_bonus
from .common import (
    REFDES_TWO_LETTER_PREFIXES,
    RE_CLEAN_REFDES,
    RE_VALID_REFDES,
    _RE_SPACE_DECIMAL_SI,
)

BBox = Tuple[int, int, int, int]

# ---------------------------------------------------------------------------
# 1. Canonical RefDes Prefix Sets & Regexes (Single-Sourced from part_registry)
# ---------------------------------------------------------------------------

# Canonical type -> <=2-letter prefixes (single-letter primary first) directly from REFDES_PREFIX_TO_TYPE
_PREFIXES_BY_CANON_TYPE: Dict[str, Tuple[str, ...]] = {}
for _pref, _ctype in sorted(REFDES_PREFIX_TO_TYPE.items(), key=lambda kv: len(kv[0])):
    if len(_pref) <= 2:
        _PREFIXES_BY_CANON_TYPE[_ctype] = _PREFIXES_BY_CANON_TYPE.get(_ctype, ()) + (_pref,)


def build_component_refdes_prefix_tables() -> Tuple[Dict[str, List[str]], Dict[str, Set[str]]]:
    """Derive per-component-type allowed first-letter and full RefDes prefix tables from `part_registry`.

    Stage: Stage 2 & Stage 3 (Subscript & Component-Anchored RefDes Constraint Tables).
    Inputs: None (reads `REFDES_PREFIX_TO_TYPE` and `_PREFIXES_BY_CANON_TYPE`).
    Outputs: `(allowed_first, valid_full)` mapping each `comp_type` to ordered first letters and valid full prefix sets.
    """
    # comp_type -> (ordered compatible canonical types, extra single-letter prefixes e.g. Japanese Q* for ICs)
    family_spec: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
        "res": (("res", "varres"), ()),
        "varres": (("varres", "res"), ()),
        "cap": (("cap", "varcap"), ()),
        "varcap": (("varcap", "cap"), ()),
        "polcap": (("cap",), ()),
        "ind": (("ind", "transformer"), ()),
        "transformer": (("transformer", "ind"), ()),
        "diode": (("diode", "zener"), ()),
        "zener": (("diode", "zener"), ()),
        "npn": (("npn",), ()),
        "pnp": (("npn",), ()),
        "njf": (("npn", "njf"), ()),
        "pjf": (("npn", "njf"), ()),
        "nmos": (("npn", "nmos"), ()),
        "pmos": (("npn", "nmos"), ()),
        "nmos_dg": (("npn", "nmos"), ()),
        "ic": (("ic", "opamp"), ("Q",)),
        "opamp": (("opamp", "ic"), ("Q",)),
        "opamp2": (("opamp", "ic"), ("Q",)),
    }
    allowed_first: Dict[str, List[str]] = {}
    valid_full: Dict[str, Set[str]] = {}
    for comp_type, (canon_types, extra_prefs) in family_spec.items():
        prefs: List[str] = [ep for ep in extra_prefs if ep in REFDES_PREFIX_TO_TYPE]
        for ct in canon_types:
            for p in _PREFIXES_BY_CANON_TYPE.get(ct, ()):
                if p not in prefs:
                    prefs.append(p)
        valid_full[comp_type] = set(prefs)
        allowed_first[comp_type] = list(dict.fromkeys(p[0] for p in prefs))
    return allowed_first, valid_full


def direction_to_angle(direction: str) -> float:
    """Convert an OCR reading-direction label (`'H'`, `'V'`, `'V_DOWN'`) to degrees.

    Stage: Stage 2 & Stage 3 (OCR Token Geometry Normalization).
    Inputs: `direction` (`str`, `'H'`, `'V'`, or `'V_DOWN'`).
    Outputs: `float` angle in degrees (`0.0`, `90.0`, or `270.0`).
    """
    return 270.0 if direction == "V_DOWN" else (90.0 if direction == "V" else 0.0)


def is_vertical_element(el: Element) -> bool:
    """Determine whether a schematic component `Element` is vertically oriented.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Element Orientation Classification).
    Inputs: `el` (`Element` with `comp_type`, `rotation`, `pins`, and `bbox` in `work_px`).
    Outputs: `True` when `el` is vertically oriented based on rotation, pin sides, or `bh/bw` ratio; else `False`.
    """
    _bx, _by, bw, bh = el.bbox
    rot = str(el.rotation or "R0").upper()
    if el.comp_type in ("res", "varres", "ind"):
        return rot in ("R0", "R180") or bh >= 1.15 * max(1, bw)
    if el.comp_type in ("cap", "polcap", "varcap", "diode", "zener"):
        if rot in ("R0", "R180"):
            return True
        tb = sum(1 for p in (el.pins or ()) if p.side in ("T", "B"))
        lr = sum(1 for p in (el.pins or ()) if p.side in ("L", "R"))
        return tb > lr
    return bh > 1.25 * max(1, bw)


def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a 2D, 1-channel, BGR, or BGRA image array to `uint8` grayscale.

    Stage: Stage 2 & Stage 3 (Shared OCR Image Normalization).
    Inputs: `img` (`np.ndarray`, shape `(H, W)` or `(H, W, 1|3|4)`).
    Outputs: 2D `uint8` grayscale `np.ndarray` of shape `(H, W)`.
    """
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.clip(gray, 0, 255).astype(np.uint8) if gray.dtype != np.uint8 else gray


# ---------------------------------------------------------------------------
# 2. Pixel-Level Decimal-Dot Recovery (Shared by raw_box, extract & vertical_ocr)
# ---------------------------------------------------------------------------

# Standard E24 two-digit mantissas (`1.0 .. 9.1`) eligible for pixel decimal-dot recovery
_E24_DECIMAL_PAIRS: FrozenSet[str] = frozenset(str(v) for v in E24_TWO_DIGIT)

# Patterns eligible for pixel-verified decimal dot insertion between d1 and d2
_RE_TWO_DIGIT_SI = re.compile(r"^([1-9])([0-9])([KkMmUuPpNn])$")
_RE_GLUED_REF_TWO_DIGIT_SI = re.compile(r"^([RrCcLl]\d{1,2})([1-9])([0-9])([KkMm])$")
_RE_ELEC_TWO_DIGIT = re.compile(r"^([1-9])([0-9])/(\d{1,3}V?)$", re.IGNORECASE)


def _has_pixel_decimal_between_pair(
    tight_bgr: np.ndarray,
    *,
    pair_from_right: int = 3,
    explicit_space_seen: bool = False,
) -> bool:
    """Verify pixel-level evidence of a decimal point between a target two-digit mantissa pair.

    Stage: Stage 2 & Stage 3 (Pixel-Level Decimal-Dot Verification).
    Inputs: `tight_bgr` (`np.ndarray`, tight crop in crop pixels), `pair_from_right` (`int`, glyph index from right), `explicit_space_seen` (`bool`).
    Outputs: `True` if a low-baseline dot CC or widened inter-digit kerning gap with gray dip/CRNN space is detected between `d1` and `d2`, else `False`.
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
    """Restore a dropped E24 decimal point when confirmed by crop pixel evidence.

    Stage: Stage 2 & Stage 3 (OCR Value Postprocessing — Decimal-Dot Recovery).
    Inputs: `text` (`str`, recognized token text), `tight_bgr` (`np.ndarray`, tight BGR/gray crop in crop pixels).
    Outputs: Corrected `str` (e.g. `47M` -> `4.7M`, `8 2K` -> `8.2K`, `R247M` -> `R2 4.7M`, `47/35` -> `4.7/35`) if E24 + pixel verified, else trimmed `text`.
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
# 3. Single Batched Dual-Orientation ("V" vs "V_DOWN") Runner
# ---------------------------------------------------------------------------

def recognize_dual_orientation_batch(
    crops_90cw: Sequence[np.ndarray],
    recognize_fn: Callable[..., Sequence[Tuple[str, float]]],
    *,
    bonus_fn: Optional[Callable[[str], float]] = None,
    prefer_0deg_prior: float = 0.03,
    flip_margin: float = 0.0,
    protect_strong_0deg: bool = False,
    strong_0deg_min_bonus: float = 0.05,
    strong_0deg_min_score: float = 0.78,
    return_bonuses: bool = False,
    **recognize_kwargs: Any,
) -> List[Any]:
    """Recognize vertical crops at both 0° (`'V'`) and 180° (`'V_DOWN'`) in one batched call.

    Stage: Stage 2 & Stage 3 (Batched Dual-Orientation Vertical OCR).
    Inputs: `crops_90cw` (`Sequence[np.ndarray]` upright 90° CW crops), `recognize_fn`, optional `bonus_fn`, orientation priors/margins, and `**recognize_kwargs`.
    Outputs: `List` of `(text, score, direction)` (or `(text, score, direction, bonus)` when `return_bonuses=True`) aligned 1-to-1 with `crops_90cw`.
    """
    n = len(crops_90cw)
    if n == 0:
        return []

    score_bonus = bonus_fn or (lambda t: _electronics_domain_bonus(t, compact=True))
    crops_180 = [
        crop if (crop is None or not isinstance(crop, np.ndarray) or crop.size == 0)
        else cv2.rotate(crop, cv2.ROTATE_180)
        for crop in crops_90cw
    ]
    decoded_all = recognize_fn(list(crops_90cw) + crops_180, **recognize_kwargs)
    if len(decoded_all) != 2 * n:
        empty_b = score_bonus("")
        return [("", 0.0, "V", empty_b) if return_bonuses else ("", 0.0, "V")] * n

    out: List[Any] = []
    for i in range(n):
        t0, c0 = str(decoded_all[i][0] or ""), float(decoded_all[i][1] or 0.0)
        t180, c180 = str(decoded_all[n + i][0] or ""), float(decoded_all[n + i][1] or 0.0)
        if not t0 and not t180:
            b_empty = score_bonus("")
            out.append(("", 0.0, "V", b_empty) if return_bonuses else ("", 0.0, "V"))
            continue

        b0, b180 = score_bonus(t0), score_bonus(t180)
        s0 = (c0 + b0 + prefer_0deg_prior) if t0 else -1.0
        s180 = (c180 + b180) if t180 else -1.0
        allow_flip = (not protect_strong_0deg) or (b0 <= strong_0deg_min_bonus or c0 < strong_0deg_min_score)
        if allow_flip and t180 and (s180 > s0 + flip_margin):
            out.append((t180, c180, "V_DOWN", b180) if return_bonuses else (t180, c180, "V_DOWN"))
        else:
            out.append((t0, c0, "V", b0) if return_bonuses else (t0, c0, "V"))
    return out


# ---------------------------------------------------------------------------
# 4. Single Colored-Highlight Stripping Helper (Delegates to backend.common.color)
# ---------------------------------------------------------------------------

def strip_colored_highlights_for_ocr(
    img: np.ndarray,
    bgr: Optional[np.ndarray] = None,
    *,
    preset: str = "highlight_loose",
    preserve_dark_ink: bool = True,
    copy_if_unchanged: bool = False,
) -> np.ndarray:
    """Whiten colored highlight/annotation ribbons on a grayscale or BGR image for OCR.

    Stage: Stage 2 & Stage 3 (Chromatic Highlight Stripping for OCR & Rescue).
    Inputs: `img` (`np.ndarray`, 2D gray or 3-ch BGR in `work_px`), `bgr` (`Optional[np.ndarray]` aligned BGR), `preset` (`str`), `preserve_dark_ink`/`copy_if_unchanged` (`bool`).
    Outputs: Image array with matched chromatic pixels set to white (`255` / `(255, 255, 255)`), or original/copied `img` if no highlight pixels match.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != img.shape[:2]:
        return img.copy() if copy_if_unchanged else img
    mask = chromatic_mask(bgr, preset)
    if preserve_dark_ink:
        mask = mask & (~dark_ink_mask(bgr))
    if not np.any(mask):
        return img.copy() if copy_if_unchanged else img
    out = img.copy()
    out[mask] = 255 if out.ndim == 2 else (255, 255, 255)
    return out


# ---------------------------------------------------------------------------
# 5. Wire-Erased CC Text Extraction & Crop Border-Stripping Utilities
# ---------------------------------------------------------------------------

def erase_long_wires(
    ink: np.ndarray,
    *,
    h_len: int,
    v_len: Optional[int] = None,
    require_fit: bool = False,
    return_hv: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Morphologically extract and erase long straight horizontal/vertical wires from an ink mask.

    Stage: Stage 2 & Stage 3 (Wire-Erased Text Proposal & Rescue Preprocessing).
    Inputs: `ink` (`np.ndarray`, 2D uint8 binary ink mask), `h_len` (`int`), optional `v_len` (`int`), `require_fit` (`bool`), `return_hv` (`bool`).
    Outputs: `(erased, wire_mask)` (or `(erased, wire_mask, h_wires, v_wires)` when `return_hv=True`) as uint8 masks matching `ink.shape`.
    """
    h, w = ink.shape[:2]
    eff_v = h_len if v_len is None else v_len
    h_wires = (
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)))
        if h_len >= 2 and (not require_fit or w >= h_len)
        else np.zeros_like(ink)
    )
    v_wires = (
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, eff_v)))
        if eff_v >= 2 and (not require_fit or h >= eff_v)
        else np.zeros_like(ink)
    )
    wire_mask = cv2.bitwise_or(h_wires, v_wires)
    erased = np.where(wire_mask > 0, np.uint8(0), ink)
    return (erased, wire_mask, h_wires, v_wires) if return_hv else (erased, wire_mask)


def extract_cc_text_boxes(
    strip: np.ndarray,
    *,
    axis: str = "H",
    ink_thresh: int = 175,
    min_strip_h: int = 12,
    min_strip_w: int = 14,
    min_glyph_area: int = 5,
    min_glyph_span: int = 4,
    max_glyph_w: int = 52,
    max_glyph_h: int = 48,
    min_total_glyphs: int = 1,
    lane_pad: int = 5,
    max_lane_span: int = 46,
    max_word_gap: int = 16,
    min_run_glyphs: int = 1,
    box_pad: int = 3,
    min_run_len: int = 16,
    max_run_len: Optional[int] = 185,
    min_run_cross: int = 12,
    max_run_cross: int = 50,
    min_len_to_cross_ratio: float = 0.78,
) -> List[BBox]:
    """Group glyph connected components in a strip into horizontal or vertical text-line boxes.

    Stage: Stage 3 (Component-Anchored Vertical & Subscript OCR Proposal Segmentation).
    Inputs: `strip` (`np.ndarray`, 2D/3D strip image in strip pixels), `axis` (`'H'` or `'V'`), and glyph/lane/run geometry thresholds.
    Outputs: `List[BBox]` of `(x0, y0, x1, y1)` candidate text-run bounding boxes in strip-local pixel coordinates.
    """
    sh, sw = strip.shape[:2]
    if sh < min_strip_h or sw < min_strip_w:
        return []
    bw = (to_gray_uint8(strip) < ink_thresh).astype(np.uint8)
    n_l, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    glyphs: List[BBox] = []
    for cid in range(1, n_l):
        x, y, wc, hc, area = (
            int(st[cid, k])
            for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT, cv2.CC_STAT_AREA)
        )
        if area < min_glyph_area or max(wc, hc) < min_glyph_span or wc > max_glyph_w or hc > max_glyph_h:
            continue
        if wc > int(0.88 * sw) and hc > int(0.88 * sh):
            continue
        glyphs.append((x, y, x + wc, y + hc))
    if len(glyphs) < min_total_glyphs:
        return []

    is_vert = axis == "V"
    c0, c1, r0, r1 = (0, 2, 1, 3) if is_vert else (1, 3, 0, 2)
    glyphs.sort(key=lambda b: (b[c0], b[r0]))

    lanes: List[List[BBox]] = []
    for gb in glyphs:
        for lane in lanes:
            lo, hi = min(b[c0] for b in lane), max(b[c1] for b in lane)
            if gb[c0] <= hi + lane_pad and gb[c1] >= lo - lane_pad and (max(hi, gb[c1]) - min(lo, gb[c0])) <= max_lane_span:
                lane.append(gb)
                break
        else:
            lanes.append([gb])

    out_boxes: List[BBox] = []
    for lane in lanes:
        lane.sort(key=lambda b: b[r0])
        runs: List[List[BBox]] = [[lane[0]]]
        for gb in lane[1:]:
            if gb[r0] - max(b[r1] for b in runs[-1]) > max_word_gap:
                runs.append([gb])
            else:
                runs[-1].append(gb)
        for run in runs:
            if len(run) < min_run_glyphs:
                continue
            rx0, ry0 = max(0, min(b[0] for b in run) - box_pad), max(0, min(b[1] for b in run) - box_pad)
            rx1, ry1 = min(sw, max(b[2] for b in run) + box_pad), min(sh, max(b[3] for b in run) + box_pad)
            run_len, run_cross = (ry1 - ry0, rx1 - rx0) if is_vert else (rx1 - rx0, ry1 - ry0)
            if (
                run_len >= min_run_len
                and (max_run_len is None or run_len <= max_run_len)
                and min_run_cross <= run_cross <= max_run_cross
                and run_len >= min_len_to_cross_ratio * run_cross
            ):
                out_boxes.append((rx0, ry0, rx1, ry1))
    return out_boxes


def _iter_cc_boxes(bw: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int, int, int]]]:
    """Extract 8-connected component labels and bounding-box statistics from a binary mask.

    Stage: Stage 2 & Stage 3 (Crop Border Cleaning — Connected-Component Analysis).
    Inputs: `bw` (`np.ndarray`, 2D uint8 binary mask where non-zero pixels are foreground).
    Outputs: `(labels, items)` where `labels` is the `(H, W)` int32 label map and `items` lists `(cid, x, y, w, h, area)` for foreground CCs.
    """
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    items = [
        (
            cid,
            int(st[cid, cv2.CC_STAT_LEFT]),
            int(st[cid, cv2.CC_STAT_TOP]),
            int(st[cid, cv2.CC_STAT_WIDTH]),
            int(st[cid, cv2.CC_STAT_HEIGHT]),
            int(st[cid, cv2.CC_STAT_AREA]),
        )
        for cid in range(1, n_l)
    ]
    return lbl, items


def strip_crop_borders_smooth(crop_gray: np.ndarray) -> np.ndarray:
    """Erase border-touching wire slivers and symbol teeth while preserving interior grayscale ink.

    Stage: Stage 2 & Stage 3 (CRNN Crop Border Cleaning).
    Inputs: `crop_gray` (`np.ndarray`, 2D/3D text crop in crop pixels).
    Outputs: Cleaned 2D `uint8` grayscale `np.ndarray` with border artifacts painted to local paper intensity (unchanged if <12 foreground pixels would remain).
    """
    if crop_gray is None or crop_gray.size == 0:
        return crop_gray
    gray = to_gray_uint8(crop_gray)
    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return gray.copy()

    bg = float(np.percentile(gray, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(210, max(130, int(round(bg - 35))))
    work = gray.copy()
    stripped_any_row = False
    for ry in list(range(0, min(4, h))) + list(range(max(0, h - 4), h)):
        if float(np.mean(work[ry, :] < thr)) >= 0.62:
            work[ry, :] = paper
            stripped_any_row = True
    if stripped_any_row and int(np.count_nonzero(work < thr)) < 12:
        work = gray.copy()

    bw = (work < thr).astype(np.uint8)
    lbl, ccs = _iter_cc_boxes(bw)
    interior_hs = [hc for _, x, _, wc, hc, area in ccs if area >= 12 and x > 1 and (x + wc) < (w - 1)]
    med_interior_h = float(np.median(interior_hs)) if interior_hs else float(h)

    erase = np.zeros((h, w), dtype=np.bool_)
    top_cut, bot_cut = int(round(0.36 * h)), int(round(0.64 * h))
    side_w_lim = 4 if stripped_any_row else 3
    for cid, x, y, wc, hc, area in ccs:
        touch_t, touch_b = y <= 1, (y + hc) >= (h - 1)
        touch_side = (x <= 1) or ((x + wc) >= (w - 1))
        if (
            ((touch_t or touch_b) and wc >= max(12, int(0.55 * w)) and hc <= max(4, int(0.24 * h)))
            or (touch_t and not touch_b and (y + hc) <= top_cut and hc <= max(8, int(0.36 * h)))
            or (touch_b and not touch_t and y >= bot_cut and hc <= max(14, int(0.36 * h)))
            or (touch_side and wc <= side_w_lim and hc >= int(0.55 * h))
            or (
                (x == 0 or (x + wc) == w) and y == 0 and (y + hc) == h
                and wc <= max(6, int(0.15 * h)) and hc >= int(round(1.22 * med_interior_h)) and w >= int(1.6 * h)
            )
            or (touch_side and area < 24 and hc < int(0.35 * h))
        ):
            erase |= lbl == cid

    out = work.copy()
    if int(np.count_nonzero((bw > 0) & (~erase))) >= 12:
        k3 = np.ones((3, 3), dtype=np.uint8)
        surv_dil = cv2.dilate(((bw > 0) & (~erase)).astype(np.uint8), k3) > 0
        er_dil = cv2.dilate(erase.astype(np.uint8), k3) > 0
        out[erase | (er_dil & (~surv_dil))] = paper
    return out


def clean_vertical_text_crop(crop_bgr: np.ndarray, *, return_tight_unpadded: bool = False) -> Any:
    """Clean border artifacts from a 90° CW vertical crop, tight-crop ink, upscale if tiny, and pad.

    Stage: Stage 3 (Component-Anchored Vertical OCR Crop Normalization).
    Inputs: `crop_bgr` (`np.ndarray`, 90° CW upright vertical text crop), `return_tight_unpadded` (`bool`).
    Outputs: White-padded BGR recognition crop `rec_img` (upscaled to 40 px height if `6 <= th < 32`), or `(rec_img, tight)` when `return_tight_unpadded=True`.
    """
    if crop_bgr is None or crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 4:
        return (crop_bgr, crop_bgr) if return_tight_unpadded else crop_bgr

    ch, cw = crop_bgr.shape[:2]
    bw = (to_gray_uint8(crop_bgr) < 175).astype(np.uint8)
    lbl, ccs = _iter_cc_boxes(bw)
    cleaned = crop_bgr.copy() if crop_bgr.ndim == 3 else cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    top_cut, bot_cut = int(round(0.42 * ch)), int(round(0.58 * ch))

    erased = np.zeros((ch, cw), dtype=np.bool_)
    for cid, x, y, wc, hc, area in ccs:
        touch_side = (x == 0) or (x + wc >= cw)
        if (
            (y == 0 and (y + hc) <= top_cut)
            or (y + hc >= ch and y >= bot_cut)
            or (touch_side and wc <= 3 and hc >= int(round(0.50 * ch)))
            or (touch_side and area < 36 and hc < int(round(0.40 * ch)))
        ):
            erased |= lbl == cid
    if int(np.count_nonzero((bw > 0) & (~erased))) >= 10:
        cleaned[erased] = (255, 255, 255)

    ys, xs = np.nonzero(cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) < 185)
    if ys.size >= 8:
        tight = cleaned[max(0, int(ys.min()) - 2) : min(ch, int(ys.max()) + 3), max(0, int(xs.min()) - 2) : min(cw, int(xs.max()) + 3)]
    else:
        tight = cleaned

    th, tw = tight.shape[:2]
    rec_img = (
        cv2.resize(tight, (max(8, int(round(tw * (40.0 / float(th))))), 40), interpolation=cv2.INTER_CUBIC)
        if 6 <= th < 32
        else tight
    )
    rec_img = cv2.copyMakeBorder(rec_img, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return (rec_img, tight) if return_tight_unpadded else rec_img


__all__ = [
    "BBox",
    "REFDES_TWO_LETTER_PREFIXES",
    "RE_VALID_REFDES",
    "RE_CLEAN_REFDES",
    "build_component_refdes_prefix_tables",
    "direction_to_angle",
    "is_vertical_element",
    "to_gray_uint8",
    "recognize_dual_orientation_batch",
    "strip_colored_highlights_for_ocr",
    "erase_long_wires",
    "extract_cc_text_boxes",
    "strip_crop_borders_smooth",
    "clean_vertical_text_crop",
]
