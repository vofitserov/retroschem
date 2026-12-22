"""Unified low-level OCR primitives shared across ``backend/ocr`` and ``backend/vector_decomp``.

Consolidates:
  - Canonical RefDes prefix sets & regexes derived from ``backend.common.part_registry``.
  - Single electronics domain-grammar bonus scorer (``electronics_domain_bonus``).
  - Single batched dual-orientation (``"V"`` vs ``"V_DOWN"``) vertical OCR runner
    (``recognize_dual_orientation_batch``).
  - Single colored-highlight stripping helper delegating to ``backend.common.color``
    (``strip_colored_highlights_for_ocr``).
  - Shared morphological long-wire erasure, wire-erased ROI masking, CC text-line
    extraction, and smooth/vertical crop border-stripping utilities.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from ..common.color import chromatic_mask, dark_ink_mask
from ..common.part_registry import REFDES_PREFIX_TO_TYPE, match_part_number
from .common import _RE_SHORT_NUM_OR_VOLT, _VALID_SINGLE_SCHEMATIC_LETTERS

BBox = Tuple[int, int, int, int]

# ---------------------------------------------------------------------------
# 1. Canonical RefDes Prefix Sets & Regexes (Single-Sourced from part_registry)
# ---------------------------------------------------------------------------

_NON_COMPONENT_TWO_LETTER_PREFS: FrozenSet[str] = frozenset({"CF", "SW", "TP"})
REFDES_TWO_LETTER_PREFIXES: FrozenSet[str] = frozenset(
    p for p in REFDES_PREFIX_TO_TYPE if len(p) == 2 and p not in _NON_COMPONENT_TWO_LETTER_PREFS
)

_VALID_SINGLE_REFDES_TYPES: FrozenSet[str] = frozenset(
    {"res", "cap", "npn", "ind", "diode", "transformer", "opamp", "njf"}
)
_TWO_LETTER_ALT: str = "|".join(p for p in REFDES_PREFIX_TO_TYPE if p in REFDES_TWO_LETTER_PREFIXES)
_VALID_SINGLE_PREFS: str = "".join(
    p for p, t in REFDES_PREFIX_TO_TYPE.items() if len(p) == 1 and t in _VALID_SINGLE_REFDES_TYPES
)
_CLEAN_EXTRA_PREFS: str = "".join(p for p in ("X", "Z", "S") if p in REFDES_PREFIX_TO_TYPE)

RE_VALID_REFDES: re.Pattern[str] = re.compile(
    rf"^({_TWO_LETTER_ALT}|[{_VALID_SINGLE_PREFS}])([1-9]\d{{0,2}})([A-DLR])?$"
)
RE_CLEAN_REFDES: re.Pattern[str] = re.compile(
    rf"^(?:{_TWO_LETTER_ALT}|[{_VALID_SINGLE_PREFS}{_CLEAN_EXTRA_PREFS}])[1-9]\d{{0,3}}[A-DLR]?$",
    re.IGNORECASE,
)

# Canonical type -> <=2-letter prefixes (single-letter primary first) directly from REFDES_PREFIX_TO_TYPE
_PREFIXES_BY_CANON_TYPE: Dict[str, Tuple[str, ...]] = {}
for _pref, _ctype in sorted(REFDES_PREFIX_TO_TYPE.items(), key=lambda kv: len(kv[0])):
    if len(_pref) <= 2:
        _PREFIXES_BY_CANON_TYPE[_ctype] = _PREFIXES_BY_CANON_TYPE.get(_ctype, ()) + (_pref,)


def build_component_refdes_prefix_tables() -> Tuple[Dict[str, List[str]], Dict[str, Set[str]]]:
    """Derive per-component-type ``(allowed_first_letters, valid_full_prefixes)`` from ``REFDES_PREFIX_TO_TYPE``."""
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
    """Convert OCR reading direction (``'H'`` / ``'V'`` / ``'V_DOWN'``) to degrees."""
    return 270.0 if direction == "V_DOWN" else (90.0 if direction == "V" else 0.0)


def is_vertical_element(el: Any) -> bool:
    """Return True when a ``DetectedElement`` is vertically oriented."""
    _bx, _by, bw, bh = el.bbox
    rot = str(el.rotation or "R0").upper()
    if el.comp_type in ("res", "varres", "ind"):
        return rot in ("R0", "R180") or bh >= 1.15 * max(1, bw)
    if el.comp_type in ("cap", "polcap", "varcap", "diode", "zener"):
        if rot in ("R0", "R180"):
            return True
        tb = sum(1 for p in (el.ports or ()) if p.get("side") in ("T", "B"))
        lr = sum(1 for p in (el.ports or ()) if p.get("side") in ("L", "R"))
        return tb > lr
    return bh > 1.25 * max(1, bw)


def to_gray_uint8(img: np.ndarray) -> np.ndarray:
    """Convert any 2D / 1-ch / BGR / BGRA numpy image to contiguous ``uint8`` grayscale."""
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
# 2. Single Electronics Domain-Grammar Bonus Scorer
# ---------------------------------------------------------------------------

_RE_SPACE_DECIMAL_SI = re.compile(r"^([1-9])\s+([0-9])([KkMmUuPpNn])$")
_RE_COMPACT_NUMBER = re.compile(r"^[+-]?\d{1,4}(?:\.\d{1,3})?$")
_RE_COMPACT_PWR_OR_VI = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:V|MV|MA|UA|μA|A|W|HZ|KHZ|MHZ)$", re.IGNORECASE)
_RE_COMPACT_3SK = re.compile(r"^3SK\d+[A-Z0-9-]*$", re.IGNORECASE)
_COMPACT_NET_TAGS: FrozenSet[str] = frozenset(
    {
        "GND", "IN", "OUT", "+B", "-B", "B+", "B-", "T.P.", "TP", "NC", "COM",
        "VCC", "VEE", "VDD", "VSS", "AC", "DC", "AM", "FM", "IF", "RF", "AF",
        "CH", "AUX", "MIC", "TAPE", "PHONO", "MONO", "STEREO", "REC", "PB",
        "ANT", "OSC", "DET", "AGC", "AFC", "MPX", "SW", "SP", "PWR",
    }
)
_COMPACT_SINGLE_LETTERS: FrozenSet[str] = frozenset("BECGDSLRAKP")
_COMPACT_BAD_LEAD: FrozenSet[str] = frozenset({"/", ",", ")", ":"})
_COMPACT_BAD_TRAIL: FrozenSet[str] = frozenset({"/", ",", "("})


def electronics_domain_bonus(
    text: str,
    *,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    compact: bool = False,
) -> float:
    """Score how strongly ``text`` matches valid electronics schematic grammar.

    - ``compact=False`` (default): full-range bonus in ``[-0.50, +0.48]`` using
      ``classify_fn`` (defaulting lazily to ``classify_text_token``) across raw,
      compacted, and whitespace-split sub-tokens.
    - ``compact=True``: lighter strict orientation/sub-view prior in ``[-0.25, +0.20]``
      using canonical ``part_registry.match_part_number`` & ``RE_CLEAN_REFDES``
      (no fuzzy repair, so clean reads strictly beat garbled ones).
    """
    raw = (text or "").strip()
    compact_raw = re.sub(r"\s+", "", raw) if raw else ""
    if not compact_raw:
        return -0.25 if compact else -0.50

    if classify_fn is None:
        from .classify import classify_text_token

        classify_fn = classify_text_token

    if compact:
        cu = compact_raw.upper()
        if cu[0] in _COMPACT_BAD_LEAD or cu[-1] in _COMPACT_BAD_TRAIL:
            return -0.06 if any(ch.isalnum() for ch in cu) else -0.15
        if match_part_number(cu) is not None or _RE_COMPACT_3SK.fullmatch(cu):
            return 0.20
        if RE_CLEAN_REFDES.fullmatch(cu):
            return 0.18
        if _RE_COMPACT_PWR_OR_VI.fullmatch(cu):
            return 0.18
        if cu in _COMPACT_NET_TAGS:
            return 0.15
        info = classify_fn(compact_raw)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        extra = info.get("extra") or {}
        if role == "value" and not extra.get("recovered_micro_unit"):
            return 0.16 if hint is not None else 0.08
        if _RE_COMPACT_NUMBER.fullmatch(cu):
            return 0.08
        if len(cu) == 1 and cu in _COMPACT_SINGLE_LETTERS:
            return 0.06
        return 0.02 if any(ch.isalnum() for ch in cu) else -0.15

    cands: List[str] = [raw]
    if compact_raw != raw:
        cands.append(compact_raw)
    parts = [p for p in re.split(r"\s+", raw) if p]
    if len(parts) >= 2:
        cands.extend(parts)

    best = 0.0
    for c in cands:
        info = classify_fn(c)
        role = info.get("role", "other")
        hint = info.get("comp_hint")
        if role in ("part_number", "multi_refdes"):
            best = max(best, 0.48)
        elif role == "refdes":
            best = max(best, 0.38)
        elif role == "value":
            best = max(best, 0.36 if hint is not None else 0.18)
        elif role == "net":
            best = max(best, 0.22)
        else:
            cu = c.strip().upper()
            if _RE_SPACE_DECIMAL_SI.fullmatch(c.strip()):
                best = max(best, 0.36)
            elif _RE_SHORT_NUM_OR_VOLT.fullmatch(cu):
                best = max(best, 0.14)
            elif cu in _VALID_SINGLE_SCHEMATIC_LETTERS:
                best = max(best, 0.10)
    return best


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
    """Recognize upright-rotated vertical crops in both ``0°`` (``'V'``) and ``180°`` (``'V_DOWN'``)
    orientations in ONE single batched recognizer call.
    """
    n = len(crops_90cw)
    if n == 0:
        return []

    score_bonus = bonus_fn or (lambda t: electronics_domain_bonus(t, compact=True))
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
    """Whiten colored highlight/annotation ribbons on 2D grayscale or 3-ch BGR images via ``backend.common.color``."""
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
    """Morphologically detect and erase long straight H/V schematic wires from a binary ink mask."""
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


def extract_wire_erased_roi_mask(roi_gray: np.ndarray, char_h: float) -> np.ndarray:
    """Build a ``{0, 1}`` uint8 text-ink mask for a local grayscale ROI with wires & border blobs removed."""
    rh, rw = roi_gray.shape[:2]
    if rh < 4 or rw < 4:
        return np.zeros((rh, rw), dtype=np.uint8)
    thr = min(215, max(120, int(round(float(np.percentile(roi_gray, 90)) - 32.0))))
    bw = (roi_gray < thr).astype(np.uint8)
    if int(bw.sum()) < 4:
        return bw

    wire_len = max(24, int(round(1.65 * max(10.0, char_h))))
    bw, _ = erase_long_wires(bw, h_len=wire_len, v_len=wire_len, require_fit=True)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lbl <= 1:
        return bw
    cleaned = bw.copy()
    max_blob_side = max(32, int(1.6 * char_h))
    max_blob_area = int(2.6 * max(16.0, char_h) ** 2)
    for cid in range(1, n_lbl):
        cx, cy, cw, ch = (int(stats[cid, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        touch_h = (cx <= 0) or (cx + cw >= rw)
        touch_v = (cy <= 0) or (cy + ch >= rh)
        if (
            (touch_h and cw >= max(16, int(0.75 * rw)) and ch <= max(4, int(0.20 * char_h)))
            or (touch_v and ch >= max(16, int(0.75 * rh)) and cw <= max(4, int(0.20 * char_h)))
            or ((touch_h or touch_v) and (cw > max_blob_side or ch > max_blob_side) and cw * ch > max_blob_area)
        ):
            cleaned[labels == cid] = 0
    return cleaned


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
    """Segment a clean strip into compact ``'H'`` or ``'V'`` text-line candidate boxes ``(x0, y0, x1, y1)``."""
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
    """Run 8-connected components and return ``(labels, [(cid, x, y, w, h, area), ...])``."""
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
    """Strip border-touching wire slivers and intruding symbol teeth while preserving
    original anti-aliased grayscale ink inside surviving glyphs.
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
    """Clean an upright-rotated (90° CW) vertical text crop (border teeth & wire slivers),
    tight-crop around surviving ink, upscale tiny crops to 40px, and pad with white.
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
    "electronics_domain_bonus",
    "recognize_dual_orientation_batch",
    "strip_colored_highlights_for_ocr",
    "erase_long_wires",
    "extract_wire_erased_roi_mask",
    "extract_cc_text_boxes",
    "strip_crop_borders_smooth",
    "clean_vertical_text_crop",
]
