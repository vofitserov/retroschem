"""
Integrated Circuit (IC) & Multi-Pin Op-Amp Perimeter Pin-Number Extractor.

For every detected `ic` (DIP-8/14/16/18/20, SIP, etc.) and multi-pin `opamp`/`opamp2`
(e.g. 7-pin TA7136P, 8-pin NE5532/TL072):
1. Snaps a rectangular DIP IC bounding box directly onto its exact drawn ink frame.
2. Detects every physical wire lead crossing all 4 perimeter edges (or all 3 exact
   triangle edges for op-amps) using strict raw perpendicular ink continuity that
   never merges with touching DC voltage callouts (`1.9V`, `5.6V`, `-17.5V`).
3. For rectangular DIP/SIP ICs, also discovers interior printed pin-digit blobs along
   the clean interior border bands so even unwired NC pins (e.g. HA1137 pin 15) and
   voltage-crowded leads are captured at their exact positions.
4. Recognizes isolated single/double-digit pin crops in one batched direct call to
   our dedicated `electronics_ocr` ONNX CRNN (`recognize_general_ocr_crops`) so
   isolated single digits (`1`–`9`) and 2-digit pins (`10`–`40`) read natively at
   ~98.5–100% accuracy without RapidOCR framing hacks.
5. Applies monotone DIP pin-sequence fitting (`1..8 / 16..9`, `16..9 / 1..8`,
   `14..8 / 1..7`, SIP `1..N`, etc.) to recover any occluded digit while preserving
   exact OCR readings and optional DC voltage callouts.
6. Maps each numbered pin `(px, py)` directly into `el.ports` and `el.annotations["ic_pins"]`
   so the wire graph tracer resolves the exact electrical net for every numbered pin.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from ..common.color import chromatic_mask
from ..common.scale import px as _spx
from .electronics_ocr import is_electronics_ocr_available, recognize_general_ocr_crops
from .ocr_annotator import _get_ocr_engine
from .schema import AnnotatedTextToken, DetectedElement
import logging

_log = logging.getLogger(__name__)

# (vertex_a, vertex_b, apex, apex_dir) of a fitted op-amp / triangular IC outline.
_TriInfo = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]

_DIGIT_REPAIR_TABLE = str.maketrans({
    "I": "1",
    "l": "1",
    "|": "1",
    "!": "1",
    "i": "1",
    "O": "0",
    "o": "0",
    "D": "0",
    "S": "5",
    "s": "5",
    "Z": "2",
    "z": "2",
    "B": "8",
    "G": "6",
    "b": "6",
    "g": "9",
    "q": "9",
    "T": "7",
    "J": "7",
    "?": "7",
})

_VOLTAGE_RE = re.compile(r"^[+-]?\d{1,2}(?:\.\d{1,2})?\s*V$", re.IGNORECASE)


def _parse_pin_int(raw: str, max_pin: int = 40) -> Optional[int]:
    """Parse a clean integer pin number from a short OCR token (rejecting voltages/RefDes)."""
    s = unicodedata.normalize("NFKC", (raw or "").strip())
    if not s or len(s) > 4:
        return None
    if any(ch in s.upper() for ch in ("V", "K", "M", "P", "U", "R", "C", "Q", "H", "A", ".", "/")):
        return None
    cleaned = re.sub(r"[^0-9A-Za-z|!?]", "", s)
    if not cleaned or len(cleaned) > 2:
        return None
    if cleaned.isdigit():
        val = int(cleaned)
        return val if 1 <= val <= max_pin else None
    repaired = cleaned.translate(_DIGIT_REPAIR_TABLE)
    if repaired.isdigit():
        val = int(repaired)
        return val if 1 <= val <= max_pin else None
    return None


def _parse_voltage_callout(raw: str) -> Optional[str]:
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", (raw or "").strip())).upper()
    if _VOLTAGE_RE.match(s):
        return s
    return None


def _prepare_isolated_pin_crop(
    gray_crop: np.ndarray,
    *,
    normalize_contrast: bool = False,
) -> Optional[np.ndarray]:
    """Tight-crop dark glyph ink from a small pin-number patch with clean paper margins."""
    if gray_crop is None or gray_crop.size == 0:
        return None
    if gray_crop.ndim == 3:
        gray_crop = cv2.cvtColor(gray_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray_crop.shape[:2]
    if h < 5 or w < 3:
        return None

    bg = float(np.percentile(gray_crop, 90))
    paper = int(np.clip(round(bg), 215, 255))
    thr = min(195, max(125, int(round(bg - 30))))
    ink_mask = gray_crop < thr
    if int(ink_mask.sum()) < 6:
        ink_mask = gray_crop < 185
        if int(ink_mask.sum()) < 6:
            return None

    ys, xs = np.where(ink_mask)
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
    tight = gray_crop[y0:y1, x0:x1]
    th, tw = tight.shape[:2]
    if th < 5 or tw < 2:
        return None

    if normalize_contrast:
        lo, hi = float(np.percentile(tight, 5)), float(np.percentile(tight, 95))
        if hi > lo + 15:
            tight = np.clip((tight.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
            paper = 255

    pad_y = max(3, int(round(0.15 * th)))
    pad_x = max(4, int(round(0.20 * th)))
    return cv2.copyMakeBorder(tight, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)


def _recognize_isolated_pin_crops(
    crops: Sequence[np.ndarray],
    max_pin: int = 40,
    *,
    strip_borders: bool = True,
) -> List[Optional[int]]:
    """
    Batch-recognize isolated grayscale pin-digit crops directly via `electronics_ocr`
    (`recognize_general_ocr_crops`), with zero RapidOCR dependencies.
    """
    results: List[Optional[int]] = [None] * len(crops)
    valid_indices: List[int] = []
    raw_valid: List[np.ndarray] = []

    for idx, crop in enumerate(crops):
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            continue
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        if g.shape[0] < 5 or g.shape[1] < 3:
            continue
        if int((g < 195).sum()) < 6:
            continue
        valid_indices.append(idx)
        raw_valid.append(g)

    if not raw_valid:
        return results

    if is_electronics_ocr_available():
        try:
            preds_strip = recognize_general_ocr_crops(raw_valid, strip_borders=strip_borders)
            retry_pos: List[int] = []
            retry_crops: List[np.ndarray] = []
            best_confs: Dict[int, float] = {}

            for pos, (idx, (txt, conf)) in enumerate(zip(valid_indices, preds_strip)):
                val = _parse_pin_int(txt, max_pin=max_pin)
                if val is not None and conf >= 0.40:
                    results[idx] = val
                    best_confs[idx] = float(conf)
                if val is None or conf < 0.65:
                    prep = _prepare_isolated_pin_crop(raw_valid[pos], normalize_contrast=True)
                    if prep is not None:
                        retry_pos.append(idx)
                        retry_crops.append(prep)

            if retry_crops:
                preds_raw = recognize_general_ocr_crops(retry_crops, strip_borders=False)
                for idx, (txt, conf) in zip(retry_pos, preds_raw):
                    val = _parse_pin_int(txt, max_pin=max_pin)
                    if val is not None and conf >= 0.45:
                        prev_c = best_confs.get(idx, -1.0)
                        if results[idx] is None or float(conf) > prev_c + 0.08:
                            results[idx] = val
                            best_confs[idx] = float(conf)
            return results
        except Exception:
            _log.warning("ic_pin_extractor._recognize_isolated_pin_crops: optional step failed", exc_info=True)

    # Fallback when electronics_ocr weights are absent (e.g. mocked engine in tests)
    for idx, g in zip(valid_indices, raw_valid):
        prep = _prepare_isolated_pin_crop(g, normalize_contrast=True)
        if prep is None:
            continue
        try:
            up = cv2.resize(
                prep,
                (max(16, prep.shape[1] * 2), max(24, prep.shape[0] * 2)),
                interpolation=cv2.INTER_CUBIC,
            )
            res, _ = _get_ocr_engine()(cv2.cvtColor(up, cv2.COLOR_GRAY2BGR))
            if res:
                txt = " ".join(str(item[1]) for item in res if len(item) >= 2)
                results[idx] = _parse_pin_int(txt, max_pin=max_pin)
        except Exception:
            continue
    return results


def measure_ic_frame_walls(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> Tuple[float, float, float, float]:
    """Return `(top_cov, bot_cov, left_cov, right_cov)` ink coverage along the 4 edges of `frame`."""
    ih, iw = binary.shape[:2]
    x0, y0, bw, bh = [int(v) for v in frame]
    if bw < 20 or bh < 20:
        return (0.0, 0.0, 0.0, 0.0)
    x1, y1 = min(iw - 1, x0 + bw), min(ih - 1, y0 + bh)
    ink = (binary > 0).astype(np.uint8)

    # Allow +-2px thickness jitter when measuring ink along each drawn wall
    hx0, hx1 = max(0, x0 + max(3, int(bw * 0.08))), min(iw, x1 - max(3, int(bw * 0.08)))
    vy0, vy1 = max(0, y0 + max(3, int(bh * 0.08))), min(ih, y1 - max(3, int(bh * 0.08)))
    if hx1 <= hx0 + 4 or vy1 <= vy0 + 4:
        return (0.0, 0.0, 0.0, 0.0)

    t_cov = float(ink[max(0, y0 - 2) : min(ih, y0 + 3), hx0:hx1].max(axis=0).mean())
    b_cov = float(ink[max(0, y1 - 2) : min(ih, y1 + 3), hx0:hx1].max(axis=0).mean())
    l_cov = float(ink[vy0:vy1, max(0, x0 - 2) : min(iw, x0 + 3)].max(axis=1).mean())
    r_cov = float(ink[vy0:vy1, max(0, x1 - 2) : min(iw, x1 + 3)].max(axis=1).mean())
    return (t_cov, b_cov, l_cov, r_cov)


def has_valid_ic_frame(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> bool:
    """
    Verify that a snapped `ic` box actually encloses a drawn rectangular IC package:
      - Complete interior DIP/SIP ICs must have all 4 walls drawn (`>= 0.52`).
      - An IC clipped by an image border (`x0 <= 4`, `y0 <= 4`, `x1 >= iw - 5`, `y1 >= ih - 5`)
        may have 3 drawn walls (with both opposing unclipped walls `>= 0.55`).
      - Rejects ultra-thin wire strips and open 2- or 3-sided wire loops!
    """
    ih, iw = binary.shape[:2]
    x0, y0, bw, bh = frame
    if min(bw, bh) < 34:
        return False
    if max(bw, bh) / float(max(1, min(bw, bh))) > 9.0:
        return False
    t_cov, b_cov, l_cov, r_cov = measure_ic_frame_walls(binary, frame)
    touches_edge = (x0 <= 5) or (y0 <= 5) or (x0 + bw >= iw - 6) or (y0 + bh >= ih - 6)
    solid_sides = sum(1 for c in (t_cov, b_cov, l_cov, r_cov) if c >= 0.52)
    opposing_ok = (t_cov >= 0.55 and b_cov >= 0.55) or (l_cov >= 0.55 and r_cov >= 0.55)
    if touches_edge:
        return solid_sides >= 3 and opposing_ok
    return solid_sides == 4 and opposing_ok


def snap_ic_bbox_to_frame(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """
    Snap a rectangular DIP/SIP IC bounding box directly onto its exact drawn black ink
    border lines, tracing the contiguous top/bottom (or left/right) ink walls outward
    up to 48% of width/height so even a partially clipped wide DIP-16 prediction snaps
    to the complete physical IC package!
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    if bw < _spx("ic_min_box_w") or bh < _spx("ic_min_box_h"):
        return bx, by, bw, bh

    # Wide outward search ONLY along the major axis (horizontal for wide DIP, vertical for tall DIP);
    # keep perpendicular wall search tight (<= 34px) so boxes never jump onto unrelated adjacent ICs!
    perp_cap = int(_spx("ic_perp_pad_cap"))
    pad_x = max(18, int(bw * 0.85)) if bw >= bh else min(perp_cap, max(16, int(bw * 0.22)))
    pad_y = min(perp_cap, max(16, int(bh * 0.22))) if bw >= bh else max(18, int(bh * 0.85))
    x0 = max(0, bx - pad_x)
    x1 = min(iw - 1, bx + bw + pad_x)
    y0 = max(0, by - pad_y)
    y1 = min(ih - 1, by + bh + pad_y)

    ink = (binary > 0).astype(np.uint8)

    # Top and bottom horizontal frame walls measured across the interior of the predicted bbox
    mid_x0 = max(0, bx + int(bw * 0.12))
    mid_x1 = min(iw, bx + int(bw * 0.88))
    if mid_x1 <= mid_x0 + 10:
        return bx, by, bw, bh

    # Use 3-row max pooling when locating walls so 1px scan skew never drops coverage
    row_cov = cv2.dilate(ink[y0 : y1 + 1, mid_x0:mid_x1], np.ones((3, 1), np.uint8)).mean(axis=1)
    top_band_end = min(len(row_cov), max(10, (by + int(bh * 0.44)) - y0))
    bot_band_start = max(0, (by + int(bh * 0.56)) - y0)

    snapped_y0 = by
    top_found = False
    if top_band_end > 0:
        top_slice = row_cov[:top_band_end]
        best_r = int(np.argmax(top_slice))
        if float(top_slice[best_r]) >= 0.55:
            # Refine to exact peak row of raw ink within +-2px
            r_abs = y0 + best_r
            raw_win = ink[max(0, r_abs - 2) : min(ih, r_abs + 3), mid_x0:mid_x1].mean(axis=1)
            snapped_y0 = max(0, r_abs - 2) + int(np.argmax(raw_win))
            top_found = True

    snapped_y1 = by + bh
    bot_found = False
    if bot_band_start < len(row_cov):
        bot_slice = row_cov[bot_band_start:]
        best_r = int(np.argmax(bot_slice))
        if float(bot_slice[best_r]) >= 0.55:
            r_abs = y0 + bot_band_start + best_r
            raw_win = ink[max(0, r_abs - 2) : min(ih, r_abs + 3), mid_x0:mid_x1].mean(axis=1)
            snapped_y1 = max(0, r_abs - 2) + int(np.argmax(raw_win))
            bot_found = True

    if snapped_y1 - snapped_y0 < max(24, int(bh * 0.38)):
        snapped_y0, snapped_y1 = by, by + bh
        top_found = bot_found = False

    # Refine left and right walls directly from the contiguous ink span of the top & bottom
    # horizontal frame walls (traced outward across [x0..x1]) so:
    #   (a) external parallel vertical bus wires NEVER pull x0/x1 outward, AND
    #   (b) partially wide predictions trace the unbroken frame walls all the way to the corners!
    wall_top = ink[max(0, snapped_y0 - 2) : min(ih, snapped_y0 + 3), x0 : x1 + 1].max(axis=0)
    wall_bot = ink[max(0, snapped_y1 - 2) : min(ih, snapped_y1 + 3), x0 : x1 + 1].max(axis=0)
    wall_both = ((wall_top > 0) & (wall_bot > 0)).astype(np.uint8)
    # Bridge tiny <= 5px stipple/scan gaps along the horizontal walls
    wall_closed = cv2.morphologyEx(wall_both.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8)).ravel()
    mid_rel = max(0, min(len(wall_closed) - 1, (bx + bw // 2) - x0))

    snapped_x0, snapped_x1 = bx, bx + bw
    if top_found and bot_found and wall_closed[mid_rel] > 0:
        lx = mid_rel
        while lx > 0 and wall_closed[lx - 1] > 0:
            lx -= 1
        rx = mid_rel
        while rx + 1 < len(wall_closed) and wall_closed[rx + 1] > 0:
            rx += 1
        cand_x0, cand_x1 = x0 + lx, x0 + rx
        # Verify vertical walls exist right near cand_x0 and cand_x1
        mid_y0 = max(0, snapped_y0 + max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        mid_y1 = min(ih, snapped_y1 - max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        if mid_y1 > mid_y0 + 8 and (cand_x1 - cand_x0) >= max(28, int(bw * 0.60)):
            l_win = ink[mid_y0:mid_y1, max(0, cand_x0 - 4) : min(iw, cand_x0 + 8)].mean(axis=0)
            r_win = ink[mid_y0:mid_y1, max(0, cand_x1 - 8) : min(iw, cand_x1 + 5)].mean(axis=0)
            if l_win.size and float(l_win.max()) >= 0.55:
                cand_x0 = max(0, cand_x0 - 4) + int(np.argmax(l_win))
            if r_win.size and float(r_win.max()) >= 0.55:
                cand_x1 = max(0, cand_x1 - 8) + int(np.argmax(r_win))
            # Trim adjacent non-IC wings (e.g. a resistor + label like R26/6.8k right beside
            # HA1137's real right wall): if a rock-solid inner vertical wall (>=0.88) exists
            # within 18% inward of cand_x1 (or cand_x0) and the outer wing beyond it has broken
            # top or bottom horizontal wall ink (<0.78), snap to the real inner closing wall!
            span_x = cand_x1 - cand_x0
            if span_x >= 80:
                max_trim = min(72, int(span_x * 0.18))
                col_full = ink[mid_y0:mid_y1, cand_x0 : cand_x1 + 1].mean(axis=0)
                top_3 = ink[max(0, snapped_y0 - 1) : min(ih, snapped_y0 + 2), cand_x0 : cand_x1 + 1].max(axis=0)
                bot_3 = ink[max(0, snapped_y1 - 1) : min(ih, snapped_y1 + 2), cand_x0 : cand_x1 + 1].max(axis=0)
                # Check right wing
                r_scan_lo = max(12, span_x - max_trim)
                r_scan_hi = span_x - 10
                if r_scan_hi > r_scan_lo:
                    inner_r = np.where(col_full[r_scan_lo : r_scan_hi + 1] >= 0.88)[0]
                    if inner_r.size > 0:
                        # Pick the rightmost solid vertical wall inside the scan zone
                        wx_rel = r_scan_lo + int(inner_r[-1])
                        wing_a = wx_rel + 4
                        wing_b = span_x - 3
                        if wing_b - wing_a >= 8:
                            top_wc = float(top_3[wing_a:wing_b].mean())
                            bot_wc = float(bot_3[wing_a:wing_b].mean())
                            if min(top_wc, bot_wc) < 0.78:
                                cand_x1 = cand_x0 + wx_rel
                # Check left wing
                span_x2 = cand_x1 - cand_x0
                l_scan_lo = 10
                l_scan_hi = min(span_x2 - 12, max_trim)
                if l_scan_hi > l_scan_lo:
                    inner_l = np.where(col_full[l_scan_lo : l_scan_hi + 1] >= 0.88)[0]
                    if inner_l.size > 0:
                        wx_rel = l_scan_lo + int(inner_l[0])
                        wing_a = 3
                        wing_b = wx_rel - 4
                        if wing_b - wing_a >= 8:
                            top_wc = float(top_3[wing_a:wing_b].mean())
                            bot_wc = float(bot_3[wing_a:wing_b].mean())
                            if min(top_wc, bot_wc) < 0.78:
                                cand_x0 = cand_x0 + wx_rel
            snapped_x0, snapped_x1 = cand_x0, cand_x1
    else:
        # Fallback to column-coverage scan strictly inside [mid_y0:mid_y1]
        mid_y0 = max(0, snapped_y0 + max(3, int((snapped_y1 - snapped_y0) * 0.12)))
        mid_y1 = min(ih, snapped_y1 - max(3, int((snapped_y1 - snapped_y0) * 0.12)))
        if mid_y1 > mid_y0 + 8:
            col_cov = ink[mid_y0:mid_y1, x0 : x1 + 1].mean(axis=0)
            left_band_end = min(len(col_cov), max(8, (bx + int(bw * 0.24)) - x0))
            right_band_start = max(0, (bx + int(bw * 0.76)) - x0)
            if left_band_end > 0:
                l_slice = col_cov[:left_band_end]
                best_c = int(np.argmax(l_slice))
                if float(l_slice[best_c]) >= 0.55:
                    snapped_x0 = x0 + best_c
            if right_band_start < len(col_cov):
                r_slice = col_cov[right_band_start:]
                best_c = int(np.argmax(r_slice))
                if float(r_slice[best_c]) >= 0.55:
                    snapped_x1 = x0 + right_band_start + best_c

    if snapped_x1 - snapped_x0 < max(28, int(bw * 0.60)):
        snapped_x0, snapped_x1 = bx, bx + bw

    # Guard against runaway expansion onto page-spanning bus wires (e.g. open wire-loop FPs)
    new_w = snapped_x1 - snapped_x0
    new_h = snapped_y1 - snapped_y0
    if new_w > max(bw * 2.15, bw + 380) or new_w > int(iw * 0.85):
        snapped_x0, snapped_x1 = bx, bx + bw
    if new_h > max(bh * 2.15, bh + 200) or new_h > int(ih * 0.75):
        snapped_y0, snapped_y1 = by, by + bh

    return snapped_x0, snapped_y0, snapped_x1 - snapped_x0, snapped_y1 - snapped_y0


_SnapCache = Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], bool]]


def _snap_ic_frame_cached(
    clean_bin: np.ndarray,
    bbox: Tuple[int, int, int, int],
    snap_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Return `(snapped_bbox, is_valid_frame)` with optional per-call memoization."""
    key = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    if snap_cache is not None and key in snap_cache:
        return snap_cache[key]
    snapped = snap_ic_bbox_to_frame(clean_bin, key)
    valid = has_valid_ic_frame(clean_bin, snapped)
    res = (snapped, valid)
    if snap_cache is not None:
        snap_cache[key] = res
    return res


def _detect_rect_perimeter_leads(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """
    Detect every continuous wire lead exiting the 4 sides (T, B, L, R) of a snapped
    DIP IC rectangle frame. Uses strict raw perpendicular column/row continuity so
    adjacent DC voltage text (`1.9V`, `5.6V`, `10.6V`) NEVER bridges or suppresses leads.
    """
    ih, iw = binary.shape[:2]
    x0, y0, bw, bh = frame
    x1, y1 = x0 + bw, y0 + bh
    ink = (binary > 0).astype(np.uint8)

    leads: List[Dict[str, Any]] = []
    probe_start = 4
    probe_end = 26  # Taller than 18-22px DC voltage text glyphs (`1.9V`, `12.8V`) so text stems fail!

    def _cluster_wire_peaks(
        ratios: np.ndarray,
        near_ok: np.ndarray,
        min_ratio: float = 0.78,
        min_gap: int = 8,
    ) -> List[float]:
        hit = np.where((ratios >= min_ratio) & near_ok)[0]
        if hit.size == 0:
            return []
        groups: List[List[int]] = [[int(hit[0])]]
        for idx in hit[1:]:
            if int(idx) - groups[-1][-1] <= min_gap:
                groups[-1].append(int(idx))
            else:
                groups.append([int(idx)])
        out: List[float] = []
        n_r = len(ratios)
        for g in groups:
            if (g[-1] - g[0] + 1) <= 14:
                c_cand = 0.5 * (g[0] + g[-1])
            else:
                g_arr = np.array(g, dtype=np.int32)
                peak = float(ratios[g_arr].max())
                best_cols = g_arr[ratios[g_arr] >= max(min_ratio, peak - 0.05)]
                if best_cols.size > 0 and (best_cols[-1] - best_cols[0] + 1) <= 14:
                    c_cand = 0.5 * (float(best_cols[0]) + float(best_cols[-1]))
                else:
                    continue
            # Reject detached text blobs (e.g. '1.5V' on Q5 HA1201) that only touch the wall
            # via a narrow 1-3px neck while sitting as a wide >=8px solid ink block behind a white gap!
            if (g[-1] - g[0]) <= 2:
                ci = max(0, min(n_r - 1, int(round(c_cand))))
                lo_b = ci
                while lo_b > 0 and ratios[lo_b - 1] >= 0.70:
                    lo_b -= 1
                hi_b = ci
                while hi_b + 1 < n_r and ratios[hi_b + 1] >= 0.70:
                    hi_b += 1
                if (hi_b - lo_b + 1) >= 8:
                    continue
            out.append(c_cand)
        return out

    # Top (T) and Bottom (B) vertical exiting wires
    inset_x = max(6, min(10, int(bw * 0.08)))
    x_lo = max(0, x0 + inset_x)
    x_hi = min(iw, x1 - inset_x)
    if x_hi > x_lo + 4:
        for side, ya, yb, border_y in [
            ("T", max(0, y0 - probe_end), max(0, y0 - probe_start), y0),
            ("B", min(ih, y1 + probe_start), min(ih, y1 + probe_end), y1),
        ]:
            if yb - ya < 6:
                continue
            strip = ink[ya:yb, x_lo:x_hi]
            # Strict raw continuity + 1px left/right shift tolerance (no wide horizontal dilation!)
            raw_ratio = strip.mean(axis=0)
            s_left = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            s_right = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            s_1px = np.maximum(strip, np.maximum(s_left, s_right))
            # Blend raw continuity (dominant) with 1px tilt-tolerant continuity
            col_ratio = 0.65 * raw_ratio + 0.35 * s_1px.mean(axis=0)

            # Require genuine ink strictly OUTSIDE the wall border (2..5px past centerline)
            # so detached adjacent text glyphs (e.g. '33K', '1.9V') separated by a white gap
            # from the IC wall never pass `near_ok` via the IC wall pixels themselves!
            near_a = max(0, border_y - 5) if side == "T" else min(ih, border_y + 2)
            near_b = max(0, border_y - 1) if side == "T" else min(ih, border_y + 6)
            if near_b > near_a:
                near_ok = ink[near_a:near_b, x_lo:x_hi].mean(axis=0) >= 0.75
            else:
                near_ok = np.ones(x_hi - x_lo, dtype=bool)
            for cx_rel in _cluster_wire_peaks(
                col_ratio,
                near_ok,
                min_ratio=0.78,
                min_gap=max(9, int(bw * 0.022)),
            ):
                gx = x_lo + cx_rel
                leads.append({
                    "side": side,
                    "x": round(float(gx), 1),
                    "y": round(float(border_y), 1),
                    "rel_pos": round(float((gx - x0) / max(1.0, float(bw))), 4),
                    "connected": True,
                })

    # Left (L) and Right (R) horizontal exiting wires
    inset_y = max(6, min(10, int(bh * 0.08)))
    y_lo = max(0, y0 + inset_y)
    y_hi = min(ih, y1 - inset_y)
    if y_hi > y_lo + 4:
        for side, xa, xb, border_x in [
            ("L", max(0, x0 - probe_end), max(0, x0 - probe_start), x0),
            ("R", min(iw, x1 + probe_start), min(iw, x1 + probe_end), x1),
        ]:
            if xb - xa < 6:
                continue
            strip = ink[y_lo:y_hi, xa:xb]
            raw_ratio = strip.mean(axis=1)
            s_up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            s_dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            s_1px = np.maximum(strip, np.maximum(s_up, s_dn))
            row_ratio = 0.65 * raw_ratio + 0.35 * s_1px.mean(axis=1)

            near_a = max(0, border_x - 5) if side == "L" else min(iw, border_x + 2)
            near_b = max(0, border_x - 1) if side == "L" else min(iw, border_x + 6)
            if near_b > near_a:
                near_ok = ink[y_lo:y_hi, near_a:near_b].mean(axis=1) >= 0.75
            else:
                near_ok = np.ones(y_hi - y_lo, dtype=bool)
            for cy_rel in _cluster_wire_peaks(
                row_ratio,
                near_ok,
                min_ratio=0.78,
                min_gap=max(9, int(bh * 0.022)),
            ):
                gy = y_lo + cy_rel
                leads.append({
                    "side": side,
                    "x": round(float(border_x), 1),
                    "y": round(float(gy), 1),
                    "rel_pos": round(float((gy - y0) / max(1.0, float(bh))), 4),
                    "connected": True,
                })

    return leads


def _discover_dip_interior_digit_pins(
    gray: np.ndarray,
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
    *,
    populated_sides: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Discover printed interior pin numbers along the inner perimeter bands
    of a rectangular IC box and assign each interior digit strictly to its
    nearest populated wall regardless of box aspect ratio, recognizing all
    crops in a single batched CRNN call.

    When `populated_sides` is omitted/empty, scans all 4 inner bands (T/B/L/R)
    and assigns every digit to its strictly closest wall. When `populated_sides`
    is supplied (e.g. from detected exterior/NN leads), restricts to those
    populated walls so corner pin digits on a 2-sided DIP are never dumped onto
    an unwired orthogonal end wall.
    """
    ih, iw = gray.shape[:2]
    x0, y0, bw, bh = frame
    x1, y1 = x0 + bw, y0 + bh

    active_walls = set(populated_sides) if populated_sides else {"T", "B", "L", "R"}
    band_entries: List[Tuple[str, float, float, np.ndarray]] = []  # (side, gx, gy, gray_crop)

    band_h = max(22, min(46, int(bh * 0.30)))
    band_w = max(22, min(46, int(bw * 0.30)))
    all_sides_spec = [
        ("T", x0 + 6, y0 + 5, x1 - 6, min(y1 - 6, y0 + band_h), float(y0)),
        ("B", x0 + 6, max(y0 + 6, y1 - band_h), x1 - 6, y1 - 5, float(y1)),
        ("L", x0 + 5, y0 + 6, min(x1 - 6, x0 + band_w), y1 - 6, float(x0)),
        ("R", max(x0 + 6, x1 - band_w), y0 + 6, x1 - 5, y1 - 6, float(x1)),
    ]
    sides_spec = [spec for spec in all_sides_spec if spec[0] in active_walls]

    for side, xa, ya, xb, yb, border_coord in sides_spec:
        xa_c, ya_c = max(0, xa), max(0, ya)
        xb_c, yb_c = min(iw, xb), min(ih, yb)
        if xb_c - xa_c < 14 or yb_c - ya_c < 12:
            continue
        sub_bin = (binary[ya_c:yb_c, xa_c:xb_c] > 0).astype(np.uint8) * 255
        if int(sub_bin.sum()) == 0:
            continue

        # Merge two-digit pairs (e.g. `1 5` -> `15`) horizontally while keeping adjacent pins separate
        is_tb = side in ("T", "B")
        merge_kx = 7 if is_tb else 5
        merged = cv2.dilate(sub_bin, np.ones((3, merge_kx), np.uint8))
        n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(merged, connectivity=8)

        band_max_h = (yb_c - ya_c) - 1
        for lid in range(1, n_lbl):
            cw = int(stats[lid, cv2.CC_STAT_WIDTH])
            ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
            area = int(stats[lid, cv2.CC_STAT_AREA])
            lx = int(stats[lid, cv2.CC_STAT_LEFT])
            ly = int(stats[lid, cv2.CC_STAT_TOP])
            # Filter out tiny specks, long internal part names, or frame-touching artifacts
            if ch < 9 or cw < 6 or area < 35:
                continue
            if cw > 56 or ch > max(38, band_max_h):
                continue
            cx = xa_c + float(cents[lid][0])
            cy = ya_c + float(cents[lid][1])
            # Assign every interior digit strictly to its nearest populated wall regardless of aspect ratio.
            d_walls = {
                s: (
                    abs(cy - y0) if s == "T"
                    else abs(y1 - cy) if s == "B"
                    else abs(cx - x0) if s == "L"
                    else abs(x1 - cx)
                )
                for s in active_walls
            }
            if min(d_walls, key=lambda k: d_walls[k]) != side:
                continue
            # Undo dilation padding to crop the crisp raw glyph
            gx0 = max(xa_c, xa_c + lx - 2)
            gy0 = max(ya_c, ya_c + ly - 2)
            gx1 = min(xb_c, xa_c + lx + cw + 2)
            gy1 = min(yb_c, ya_c + ly + ch + 2)
            crop = gray[gy0:gy1, gx0:gx1]
            if is_tb:
                band_entries.append((side, cx, border_coord, crop))
            else:
                band_entries.append((side, border_coord, cy, crop))

    if not band_entries:
        return []

    rec_pins = _recognize_isolated_pin_crops([e[3] for e in band_entries], max_pin=40)
    discovered: List[Dict[str, Any]] = []
    for (side, px, py, _), pval in zip(band_entries, rec_pins):
        if pval is None:
            continue
        rel = (px - x0) / max(1.0, float(bw)) if side in ("T", "B") else (py - y0) / max(1.0, float(bh))
        discovered.append({
            "side": side,
            "x": round(float(px), 1),
            "y": round(float(py), 1),
            "rel_pos": round(float(max(0.0, min(1.0, rel))), 4),
            "ocr_pin": int(pval),
            "pin": str(pval),
            "source": "ocr",
            "connected": False,
        })
    return discovered


def _measure_triangle_wall_coverage(
    binary: np.ndarray,
    v1: Tuple[float, float],
    v2: Tuple[float, float],
    v3: Tuple[float, float],
    tol: int = 2,
) -> Tuple[float, float, float]:
    """
    Sample foreground ink coverage along all 3 triangle edges `(v1-v2, v2-v3, v3-v1)`
    with `+-tol` px perpendicular tolerance so drawn triangle walls are cleanly distinguished
    from open wire loops or empty spaces.
    """
    ih, iw = binary.shape[:2]
    ink = (binary > 0).astype(np.uint8)
    covs: List[float] = []
    for a, b in ((v1, v2), (v2, v3), (v3, v1)):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 10.0:
            covs.append(0.0)
            continue
        n_steps = max(10, int(round(length * 0.85)))
        hits = 0
        valid = 0
        # Skip the extreme 8% corners to avoid slight corner rounding/gaps
        for k in range(max(1, int(n_steps * 0.08)), max(2, int(n_steps * 0.92))):
            t = k / float(n_steps)
            px = int(round(a[0] + t * dx))
            py = int(round(a[1] + t * dy))
            if px < 0 or px >= iw or py < 0 or py >= ih:
                continue
            valid += 1
            x0, x1 = max(0, px - tol), min(iw, px + tol + 1)
            y0, y1 = max(0, py - tol), min(ih, py + tol + 1)
            if np.any(ink[y0:y1, x0:x1]):
                hits += 1
        covs.append(hits / float(max(1, valid)))
    return (covs[0], covs[1], covs[2])


def _classify_triangle_vertices(
    pts: Sequence[Tuple[float, float]],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]:
    """
    Given 3 triangle vertices `pts`, identify the axis-aligned flat base pair `(v_base_a, v_base_b)`,
    the opposite `v_apex`, and `apex_dir in ('R', 'L', 'U', 'D')`.

    Ordering guarantee:
      - For `'R'` / `'L'` (vertical flat base): `v_base_a` is top (`y` smaller), `v_base_b` is bottom.
      - For `'U'` / `'D'` (horizontal flat base): `v_base_a` is left (`x` smaller), `v_base_b` is right.
    """
    best_pair: Optional[Tuple[int, int, int, str, float]] = None
    for i in range(3):
        for j in range(i + 1, 3):
            k = 3 - i - j
            pa, pb, pk = pts[i], pts[j], pts[k]
            dx = abs(pa[0] - pb[0])
            dy = abs(pa[1] - pb[1])
            edge_len = math.hypot(dx, dy)
            if edge_len < 6.0:
                continue
            mid_x = 0.5 * (pa[0] + pb[0])
            mid_y = 0.5 * (pa[1] + pb[1])
            # Prefer a base edge nearly vertical (L/R op-amp) or nearly horizontal (U/D op-amp)
            # AND apex pointing predominantly perpendicular to that base!
            if dy >= dx:
                # Vertical base candidate
                tilt = dx / max(1.0, dy)
                perp_dist = abs(pk[0] - mid_x)
                if perp_dist < 4.0:
                    continue
                apex_dir = "R" if pk[0] > mid_x else "L"
                score = tilt - 0.15 * min(1.5, perp_dist / max(1.0, dy))
            else:
                # Horizontal base candidate
                tilt = dy / max(1.0, dx)
                perp_dist = abs(pk[1] - mid_y)
                if perp_dist < 4.0:
                    continue
                apex_dir = "D" if pk[1] > mid_y else "U"
                score = tilt - 0.15 * min(1.5, perp_dist / max(1.0, dx))
            if best_pair is None or score < best_pair[4]:
                best_pair = (i, j, k, apex_dir, score)

    if best_pair is None:
        pts_sorted = sorted(pts, key=lambda p: p[0])
        base_pts = sorted(pts_sorted[:2], key=lambda p: p[1])
        return base_pts[0], base_pts[1], pts_sorted[2], "R"

    i, j, k, apex_dir, _ = best_pair
    if apex_dir in ("R", "L"):
        base_pts = sorted([pts[i], pts[j]], key=lambda p: p[1])
    else:
        base_pts = sorted([pts[i], pts[j]], key=lambda p: p[0])
    return base_pts[0], base_pts[1], pts[k], apex_dir


def _fit_opamp_triangle_geom(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    str,
    float,
    Tuple[float, float, float],
    bool,
]:
    """
    Fit an exact drawn triangle inside `bbox`, supporting ALL 4 apex directions (`R`, `L`, `U`, `D`).

    Returns `(v_base_a, v_base_b, v_apex, apex_dir, fill_ratio, wall_covs, fitted_ok)`.
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    pad = 10
    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
    rx1, ry1 = min(iw, bx + bw + pad), min(ih, by + bh + pad)
    roi = (binary[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    rh, rw = roi.shape[:2]

    # Estimate dominant flat base side for initial interior seed probing
    lx_i = max(0, bx - rx0)
    rx_i = min(rw - 1, bx + bw - rx0)
    ty_i = max(0, by - ry0)
    by_i = min(rh - 1, by + bh - ry0)
    left_ink = int(roi[:, max(0, lx_i - 5) : min(rw, lx_i + 14)].sum())
    right_ink = int(roi[:, max(0, rx_i - 14) : min(rw, rx_i + 5)].sum())
    top_ink = int(roi[max(0, ty_i - 5) : min(rh, ty_i + 14), :].sum())
    bot_ink = int(roi[max(0, by_i - 14) : min(rh, by_i + 5), :].sum())
    points_right = left_ink >= right_ink

    # Strategy 1 (cleanest & wire-immune): Extract hollow WHITE interior CC of the triangle!
    # Try raw ROI first; if a 1-2px low-DPI wall crack opens the interior, retry on 1px-sealed ROI.
    interior_lbl = 0
    best_inner_area = 0
    best_w_lbl: Optional[np.ndarray] = None
    best_pad_dilate = 5
    probe_centers = [
        (int(round((bx + (0.35 if points_right else 0.65) * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + (0.35 if top_ink >= bot_ink else 0.65) * bh) - ry0))),
    ]
    for try_roi, dil_k in ((roi, 5), (cv2.dilate(roi, np.ones((3, 3), np.uint8)), 7)):
        white_roi = (try_roi == 0).astype(np.uint8) * 255
        _, w_lbl, w_stats, _ = cv2.connectedComponentsWithStats(white_roi, connectivity=4)
        for pcx, pcy in probe_centers:
            for dy_s in (0, -8, 8, -16, 16, -24, 24):
                for dx_s in (0, -8, 8, -16, 16):
                    sy, sx = pcy + dy_s, pcx + dx_s
                    if 0 <= sy < rh and 0 <= sx < rw:
                        lbl = int(w_lbl[sy, sx])
                        if lbl > 0:
                            st_x = int(w_stats[lbl, cv2.CC_STAT_LEFT])
                            st_y = int(w_stats[lbl, cv2.CC_STAT_TOP])
                            st_w = int(w_stats[lbl, cv2.CC_STAT_WIDTH])
                            st_h = int(w_stats[lbl, cv2.CC_STAT_HEIGHT])
                            st_a = int(w_stats[lbl, cv2.CC_STAT_AREA])
                            if (
                                st_x > 1
                                and st_y > 1
                                and st_x + st_w < rw - 1
                                and st_y + st_h < rh - 1
                                and st_a >= 0.14 * bw * bh
                                and st_a > best_inner_area
                            ):
                                best_inner_area = st_a
                                interior_lbl = lbl
                                best_w_lbl = w_lbl
                                best_pad_dilate = dil_k
        if interior_lbl > 0:
            break

    best_tri: Optional[List[Tuple[float, float]]] = None
    fill_ratio = 0.0
    if interior_lbl > 0 and best_w_lbl is not None:
        inner_mask = (best_w_lbl == interior_lbl).astype(np.uint8) * 255
        # Dilate back out onto the drawn black triangle stroke center!
        inner_mask = cv2.dilate(inner_mask, np.ones((best_pad_dilate, best_pad_dilate), np.uint8))
        icnts, _ = cv2.findContours(inner_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if icnts:
            big = max(icnts, key=cv2.contourArea)
            hull = cv2.convexHull(big)
            hull_area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(hull, True))
            ret_area, tri_pts = cv2.minEnclosingTriangle(hull)
            if tri_pts is not None and ret_area > 0.15 * bw * bh:
                pts_2d = np.asarray(tri_pts, dtype=np.float32).reshape(-1, 2)
                if len(pts_2d) == 3:
                    best_tri = [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d]
                    fill_ratio = hull_area / max(1.0, float(ret_area))
            if best_tri is None:
                for eps in (0.04, 0.06, 0.09, 0.12):
                    approx = cv2.approxPolyDP(hull, eps * perim, True)
                    if len(approx) == 3:
                        pts_2d = np.asarray(approx, dtype=np.float32).reshape(-1, 2)
                        best_tri = [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d]
                        tri_a = abs(
                            0.5
                            * (
                                (pts_2d[1][0] - pts_2d[0][0]) * (pts_2d[2][1] - pts_2d[0][1])
                                - (pts_2d[2][0] - pts_2d[0][0]) * (pts_2d[1][1] - pts_2d[0][1])
                            )
                        )
                        fill_ratio = hull_area / max(1.0, float(tri_a))
                        break

    if best_tri is not None:
        va, vb, vapex, apex_dir = _classify_triangle_vertices(best_tri)
        margin_v = max(24.0, 0.25 * max(bw, bh))
        verts_in_bounds = all(
            (bx - margin_v) <= p[0] <= (bx + bw + margin_v)
            and (by - margin_v) <= p[1] <= (by + bh + margin_v)
            for p in (va, vb, vapex)
        )
        if verts_in_bounds and _is_isosceles_opamp_triangle(va, vb, vapex, apex_dir):
            wall_covs = _measure_triangle_wall_coverage(binary, va, vb, vapex)
            return va, vb, vapex, apex_dir, fill_ratio, wall_covs, True

    # Fallback: evaluate ALL 4 snapped-base triangle orientations (`R`, `L`, `U`, `D`)
    # by actual drawn wall coverage `_measure_triangle_wall_coverage` (never fooled by
    # tall aspect ratios or adjacent horizontal buses below a vertical-base op-amp!).
    ink = (binary > 0).astype(np.uint8)
    cy = by + 0.5 * bh
    cx = bx + 0.5 * bw

    def _snap_col(x_lo: int, x_hi: int, default_x: float) -> float:
        xa, xb = max(0, x_lo), min(iw, x_hi)
        ya, yb = max(0, by + 6), min(ih, by + bh - 6)
        if xb > xa and yb > ya:
            col_cov = ink[ya:yb, xa:xb].mean(axis=0)
            if col_cov.size and float(col_cov.max()) >= 0.45:
                return float(xa + int(np.argmax(col_cov)))
        return default_x

    def _snap_row(y_lo: int, y_hi: int, default_y: float) -> float:
        ya, yb = max(0, y_lo), min(ih, y_hi)
        xa, xb = max(0, bx + 6), min(iw, bx + bw - 6)
        if yb > ya and xb > xa:
            row_cov = ink[ya:yb, xa:xb].mean(axis=1)
            if row_cov.size and float(row_cov.max()) >= 0.45:
                return float(ya + int(np.argmax(row_cov)))
        return default_y

    bx_l = _snap_col(bx - 8, bx + max(10, int(bw * 0.22)), float(bx))
    bx_r = _snap_col(bx + bw - max(10, int(bw * 0.22)), bx + bw + 8, float(bx + bw))
    by_t = _snap_row(by - 8, by + max(10, int(bh * 0.22)), float(by))
    by_b = _snap_row(by + bh - max(10, int(bh * 0.22)), by + bh + 8, float(by + bh))

    fb_cands = [
        ((bx_l, float(by)), (bx_l, float(by + bh)), (float(bx + bw), cy), "R"),
        ((bx_r, float(by)), (bx_r, float(by + bh)), (float(bx), cy), "L"),
        ((float(bx), by_t), (float(bx + bw), by_t), (cx, float(by + bh)), "D"),
        ((float(bx), by_b), (float(bx + bw), by_b), (cx, float(by)), "U"),
    ]
    best_fb = None
    best_fb_score = -1e9
    for va_c, vb_c, vp_c, adir_c in fb_cands:
        covs = _measure_triangle_wall_coverage(binary, va_c, vb_c, vp_c)
        # Smooth, symmetric geometric shape prior: standard isosceles op-amp triangles
        # have base >= altitude (equilateral ratio = 2/sqrt(3) ≈ 1.155); smoothly prefer
        # orientations whose base lies along the longer bbox axis with no step cliffs.
        base_len_c = float(bh) if adir_c in ("R", "L") else float(bw)
        alt_len_c = float(bw) if adir_c in ("R", "L") else float(bh)
        base_ratio = base_len_c / max(1.0, alt_len_c)
        shape_prior = 0.12 * max(0.0, min(1.0, (base_ratio - 1.0) / 0.5))
        # Slight tie-break toward stronger flat-base edge ink
        edge_bonus = 0.0
        if adir_c == "R" and left_ink > right_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "L" and right_ink > left_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "D" and top_ink > bot_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "U" and bot_ink > top_ink * 1.15:
            edge_bonus = 0.06
        sc_c = float(min(covs)) + 0.65 * (sum(covs) / 3.0) + 0.25 * float(covs[0]) + shape_prior + edge_bonus
        if sc_c > best_fb_score:
            best_fb_score = sc_c
            best_fb = (va_c, vb_c, vp_c, adir_c, covs)

    assert best_fb is not None
    va, vb, vapex, apex_dir, wall_covs = best_fb
    return va, vb, vapex, apex_dir, 0.0, wall_covs, False


def _is_isosceles_opamp_triangle(
    va: Tuple[float, float],
    vb: Tuple[float, float],
    vapex: Tuple[float, float],
    apex_dir: str,
) -> bool:
    """
    Verify that `(va, vb, vapex)` has genuine axis-aligned isosceles op-amp proportions:
      - Base edge within ~14 deg of pure horizontal or vertical,
      - Both sloped walls symmetric in length (ratio >= 0.78),
      - Apex centered near the base midpoint (proj in [0.28, 0.72]),
      - Reasonable base-to-altitude aspect ratio in [0.50, 1.95].
    """
    base_dx = abs(vb[0] - va[0])
    base_dy = abs(vb[1] - va[1])
    base_len = math.hypot(base_dx, base_dy)
    if base_len < 20.0:
        return False
    if apex_dir in ("R", "L"):
        # Vertical base
        if base_dy < 16.0 or (base_dx / base_dy) > 0.26:
            return False
        base_mid_x = 0.5 * (va[0] + vb[0])
        altitude = abs(vapex[0] - base_mid_x)
        y_lo, y_hi = min(va[1], vb[1]), max(va[1], vb[1])
        apex_proj = (vapex[1] - y_lo) / max(1.0, y_hi - y_lo)
    else:
        # Horizontal base
        if base_dx < 16.0 or (base_dy / base_dx) > 0.26:
            return False
        base_mid_y = 0.5 * (va[1] + vb[1])
        altitude = abs(vapex[1] - base_mid_y)
        x_lo, x_hi = min(va[0], vb[0]), max(va[0], vb[0])
        apex_proj = (vapex[0] - x_lo) / max(1.0, x_hi - x_lo)

    if altitude < 18.0:
        return False
    ratio_ba = base_len / altitude
    if not (0.50 <= ratio_ba <= 1.95):
        return False
    if not (0.28 <= apex_proj <= 0.72):
        return False
    l1 = math.hypot(vapex[0] - va[0], vapex[1] - va[1])
    l2 = math.hypot(vapex[0] - vb[0], vapex[1] - vb[1])
    if min(l1, l2) / max(1.0, max(l1, l2)) < 0.78:
        return False
    return True


def _detect_opamp_input_polarities(
    binary: np.ndarray,
    v_base_a: Tuple[float, float],
    v_base_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
    leads: List[Dict[str, Any]],
) -> Optional[bool]:
    """
    Inspect the interior of the op-amp triangle immediately inward of the two flat-base
    input leads to detect `+` and `-` polarity glyphs.

    Tags matching base leads with `"input_polarity": "+" | "-"` and returns:
      - `False` for standard orientation (`-` on top/left input, `+` on bottom/right input),
      - `True` for flipped orientation (`+` on top/left input, `-` on bottom/right input),
      - `None` if polarity glyphs could not be unambiguously resolved.
    """
    base_side = {"R": "L", "L": "R", "U": "B", "D": "T"}[apex_dir]
    base_leads = [ld for ld in leads if ld.get("side") == base_side]
    if len(base_leads) != 2:
        return None
    if apex_dir in ("R", "L"):
        base_leads.sort(key=lambda d: float(d["y"]))
    else:
        base_leads.sort(key=lambda d: float(d["x"]))

    ih, iw = binary.shape[:2]
    ink = (binary > 0).astype(np.uint8)
    tri_span = max(
        20.0,
        abs(v_apex[0] - 0.5 * (v_base_a[0] + v_base_b[0]))
        if apex_dir in ("R", "L")
        else abs(v_apex[1] - 0.5 * (v_base_a[1] + v_base_b[1])),
    )
    depth_min = max(4, int(round(tri_span * 0.05)))
    depth_max = max(16, min(32, int(round(tri_span * 0.30))))
    half_lat = max(7, min(15, int(round(tri_span * 0.14))))

    scores: List[Tuple[str, float]] = []
    for ld in base_leads:
        lx, ly = int(round(float(ld["x"]))), int(round(float(ld["y"])))
        if apex_dir == "R":
            x0, x1 = min(iw, lx + depth_min), min(iw, lx + depth_max)
            y0, y1 = max(0, ly - half_lat), min(ih, ly + half_lat + 1)
        elif apex_dir == "L":
            x0, x1 = max(0, lx - depth_max), max(0, lx - depth_min)
            y0, y1 = max(0, ly - half_lat), min(ih, ly + half_lat + 1)
        elif apex_dir == "D":
            x0, x1 = max(0, lx - half_lat), min(iw, lx + half_lat + 1)
            y0, y1 = min(ih, ly + depth_min), min(ih, ly + depth_max)
        else:  # "U"
            x0, x1 = max(0, lx - half_lat), min(iw, lx + half_lat + 1)
            y0, y1 = max(0, ly - depth_max), max(0, ly - depth_min)

        if x1 - x0 < 5 or y1 - y0 < 5:
            scores.append(("?", 0.0))
            continue
        sub = ink[y0:y1, x0:x1] * 255
        n_l, _, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        best_kind = "?"
        best_conf = 0.0
        sh, sw = sub.shape[:2]
        for lid in range(1, n_l):
            bx_c = int(st[lid, cv2.CC_STAT_LEFT])
            by_c = int(st[lid, cv2.CC_STAT_TOP])
            bw_c = int(st[lid, cv2.CC_STAT_WIDTH])
            bh_c = int(st[lid, cv2.CC_STAT_HEIGHT])
            area_c = int(st[lid, cv2.CC_STAT_AREA])
            if area_c < 4 or max(bw_c, bh_c) < 4:
                continue
            # Skip wall-touching fragments that span almost the full ROI edge
            if bw_c >= sw - 1 or bh_c >= sh - 1:
                continue
            aspect = bw_c / float(max(1, bh_c))
            fill = area_c / float(max(1, bw_c * bh_c))
            if aspect >= 1.85 and bh_c <= max(5, int(round(bw_c * 0.55))) and fill >= 0.45:
                # Crisp horizontal '-' minus bar
                conf = min(1.0, aspect * 0.35)
                if conf > best_conf:
                    best_kind, best_conf = "-", conf
            elif 0.62 <= aspect <= 1.60 and bw_c >= 5 and bh_c >= 5 and 0.18 <= fill <= 0.72:
                # Crisp '+' cross: check ink across both center row and center column of CC
                sub_cc = sub[by_c : by_c + bh_c, bx_c : bx_c + bw_c]
                mid_r = bh_c // 2
                mid_c = bw_c // 2
                h_cov = float((sub_cc[max(0, mid_r - 1) : min(bh_c, mid_r + 2), :] > 0).any(axis=0).mean())
                v_cov = float((sub_cc[:, max(0, mid_c - 1) : min(bw_c, mid_c + 2)] > 0).any(axis=1).mean())
                if h_cov >= 0.75 and v_cov >= 0.75:
                    conf = 0.5 * (h_cov + v_cov)
                    if conf > best_conf:
                        best_kind, best_conf = "+", conf
        scores.append((best_kind, best_conf))

    k0, k1 = scores[0][0], scores[1][0]
    if k0 == "-" and k1 == "+":
        base_leads[0]["input_polarity"] = "-"
        base_leads[1]["input_polarity"] = "+"
        return False
    if k0 == "+" and k1 == "-":
        base_leads[0]["input_polarity"] = "+"
        base_leads[1]["input_polarity"] = "-"
        return True
    if k0 == "+" and k1 == "?":
        base_leads[0]["input_polarity"] = "+"
        base_leads[1]["input_polarity"] = "-"
        return True
    if k0 == "-" and k1 == "?":
        base_leads[0]["input_polarity"] = "-"
        base_leads[1]["input_polarity"] = "+"
        return False
    if k0 == "?" and k1 == "-":
        base_leads[0]["input_polarity"] = "+"
        base_leads[1]["input_polarity"] = "-"
        return True
    if k0 == "?" and k1 == "+":
        base_leads[0]["input_polarity"] = "-"
        base_leads[1]["input_polarity"] = "+"
        return False
    return None


def _cluster_lead_indices(hit: np.ndarray, min_gap: int = 8) -> List[float]:
    """Group sorted hit indices with gaps <= `min_gap`; return centers of groups <= 16px wide."""
    if hit.size == 0:
        return []
    groups: List[List[int]] = [[int(hit[0])]]
    for idx in hit[1:]:
        if int(idx) - groups[-1][-1] <= min_gap:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
    return [0.5 * (g[0] + g[-1]) for g in groups if (g[-1] - g[0] + 1) <= 16]


def _opamp_leads_horizontal(
    ink: np.ndarray,
    v_a: Tuple[float, float],
    v_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
) -> List[Dict[str, Any]]:
    """Leads of a left/right-pointing op-amp triangle: vertical base, apex, top/bottom slanted edges."""
    ih, iw = ink.shape[:2]
    leads: List[Dict[str, Any]] = []
    points_right = apex_dir == "R"
    v_top, v_bot = (v_a, v_b) if v_a[1] <= v_b[1] else (v_b, v_a)
    base_x = 0.5 * (v_top[0] + v_bot[0])
    y_top_base = min(v_top[1], v_bot[1])
    y_bot_base = max(v_top[1], v_bot[1])
    tri_h = max(1.0, y_bot_base - y_top_base)
    tri_w = max(1.0, abs(v_apex[0] - base_x))

    # 1. Vertical base edge -> horizontal entering wires (inverting/non-inverting inputs)
    probe_b = max(9, min(17, int(round(tri_w * 0.24))))
    y_lo = max(0, int(round(y_top_base)) + max(3, int(round(tri_h * 0.05))))
    y_hi = min(ih, int(round(y_bot_base)) - max(3, int(round(tri_h * 0.05))))
    if points_right:
        xa, xb = max(0, int(round(base_x)) - probe_b), max(0, int(round(base_x)) - 2)
        base_side = "L"
    else:
        xa, xb = min(iw, int(round(base_x)) + 2), min(iw, int(round(base_x)) + probe_b)
        base_side = "R"
    if y_hi > y_lo + 4 and xb - xa >= 5:
        strip = ink[y_lo:y_hi, xa:xb]
        row_r = strip.mean(axis=1)
        s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        row_blend = 0.65 * row_r + 0.35 * np.maximum(strip, np.maximum(s_u, s_d)).mean(axis=1)
        thr_b = 0.70 if min(tri_w, tri_h) < 68.0 else 0.78
        for cy_rel in _cluster_lead_indices(np.where(row_blend >= thr_b)[0], min_gap=max(6, min(10, int(tri_h * 0.14)))):
            gy = y_lo + cy_rel
            leads.append({
                "side": base_side,
                "x": round(float(base_x), 1),
                "y": round(float(gy), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gy - y_top_base) / tri_h))), 4),
                "connected": True,
            })

    # 2. Apex -> horizontal exiting wire (output pin)
    ax, ay = v_apex
    probe_a = max(10, min(19, int(round(tri_w * 0.26))))
    ay_lo, ay_hi = max(0, int(round(ay)) - 12), min(ih, int(round(ay)) + 13)
    if points_right:
        axa, axb = min(iw, int(round(ax)) + 2), min(iw, int(round(ax)) + probe_a)
        apex_side = "R"
    else:
        axa, axb = max(0, int(round(ax)) - probe_a), max(0, int(round(ax)) - 2)
        apex_side = "L"
    if ay_hi > ay_lo + 2 and axb - axa >= 5:
        strip = ink[ay_lo:ay_hi, axa:axb]
        row_r = strip.mean(axis=1)
        s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        row_ab = 0.65 * row_r + 0.35 * np.maximum(strip, np.maximum(s_u, s_d)).mean(axis=1)
        thr_a = 0.65 if min(tri_w, tri_h) < 68.0 else 0.72
        hit = np.where(row_ab >= thr_a)[0]
        if hit.size > 0:
            gy = ay_lo + float(np.mean(hit))
            leads.append({
                "side": apex_side,
                "x": round(float(ax), 1),
                "y": round(float(gy), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gy - y_top_base) / tri_h))), 4),
                "connected": True,
            })

    # 3. Top and Bottom slanted edges -> vertical entering wires
    x_min_s = int(round(min(base_x, ax) + max(8.0, tri_w * 0.08)))
    x_max_s = int(round(max(base_x, ax) - max(8.0, tri_w * 0.05)))
    if x_max_s > x_min_s + 4:
        for side, v_start, direction in (
            ("T", v_top, -1),
            ("B", v_bot, +1),
        ):
            xs_hits: List[int] = []
            xs_ring_hits: List[int] = []
            for x in range(max(0, x_min_s), min(iw, x_max_s + 1)):
                denom_x = ax - v_start[0]
                t = (x - v_start[0]) / denom_x if abs(denom_x) > 1e-6 else 0.0
                if t < 0.04 or t > 0.95:
                    continue
                y_edge = v_start[1] + t * (ay - v_start[1])
                if direction < 0:
                    ya = max(0, int(round(y_edge)) - 26)
                    yb = max(0, int(round(y_edge)) - 3)
                    gap_a, gap_b = max(0, int(round(y_edge)) - 8), max(0, int(round(y_edge)) - 2)
                    out_a, out_b = max(0, int(round(y_edge)) - 30), max(0, int(round(y_edge)) - 10)
                    rim_a, rim_b = max(0, int(round(y_edge)) - 14), min(ih, int(round(y_edge)) + 2)
                else:
                    ya = min(ih, int(round(y_edge)) + 3)
                    yb = min(ih, int(round(y_edge)) + 26)
                    gap_a, gap_b = min(ih, int(round(y_edge)) + 2), min(ih, int(round(y_edge)) + 8)
                    out_a, out_b = min(ih, int(round(y_edge)) + 10), min(ih, int(round(y_edge)) + 30)
                    rim_a, rim_b = max(0, int(round(y_edge)) - 2), min(ih, int(round(y_edge)) + 14)
                if yb - ya < 12 or gap_b - gap_a < 4:
                    continue
                col_raw = float(ink[ya:yb, x].mean())
                col_3 = float(ink[ya:yb, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                gap_touch = float(ink[gap_a:gap_b, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                if 0.65 * col_raw + 0.35 * col_3 >= 0.82 and gap_touch >= 0.85:
                    xs_hits.append(x)
                elif (
                    (out_b - out_a) >= 14
                    and (rim_b - rim_a) >= 6
                    and int(round(y_edge)) - 38 >= 0
                    and int(round(y_edge)) + 38 < ih
                ):
                    # Hollow-circle terminal sitting directly on the sloped wall leaves a bright
                    # hole at 3..8px while a LONG continuous wire (>=26px, taller than any digit)
                    # exits cleanly beyond the circle rim!
                    long_a, long_b = (
                        (int(round(y_edge)) - 38, int(round(y_edge)) - 10)
                        if direction < 0
                        else (int(round(y_edge)) + 10, int(round(y_edge)) + 38)
                    )
                    out_raw = float(ink[long_a:long_b, x].mean())
                    out_3 = float(ink[long_a:long_b, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                    rim_ink = float(ink[rim_a:rim_b, max(0, x - 2) : min(iw, x + 3)].max(axis=1).mean())
                    # Verify hollow ring flanks left/right of x near y_edge (a standalone digit has no symmetric circle flanks!)
                    ry_c = max(2, min(ih - 3, int(round(y_edge + direction * 4))))
                    flank_l = float(ink[ry_c - 2 : ry_c + 3, max(0, x - 13) : max(0, x - 4)].max()) if x >= 13 else 0.0
                    flank_r = float(ink[ry_c - 2 : ry_c + 3, min(iw, x + 5) : min(iw, x + 14)].max()) if x + 14 <= iw else 0.0
                    if 0.65 * out_raw + 0.35 * out_3 >= 0.90 and 0.15 <= rim_ink <= 0.80 and flank_l > 0 and flank_r > 0:
                        xs_ring_hits.append(x)

            # Cluster hollow-circle ring+wire leads separately from direct-touching strokes
            # (with tight min_gap=3) so an adjacent pin-number digit 4..8px away never merges
            # with a real wire and pushes cluster width over 16px.
            ring_cs = _cluster_lead_indices(np.array(xs_ring_hits, dtype=np.int32), min_gap=3)
            direct_cs = _cluster_lead_indices(np.array(xs_hits, dtype=np.int32), min_gap=3)
            merged_cs = list(ring_cs)
            for dc in direct_cs:
                if not any(abs(dc - rc) <= 18.0 for rc in ring_cs):
                    merged_cs.append(dc)
            merged_cs.sort()
            for cx in merged_cs:
                denom_x = ax - v_start[0]
                t = (cx - v_start[0]) / denom_x if abs(denom_x) > 1e-6 else 0.0
                y_edge = v_start[1] + t * (ay - v_start[1])
                leads.append({
                    "side": side,
                    "x": round(float(cx), 1),
                    "y": round(float(y_edge), 1),
                    "rel_pos": round(float(max(0.0, min(1.0, (cx - min(base_x, ax)) / tri_w))), 4),
                    "connected": True,
                })
    return leads


def _opamp_leads_vertical(
    ink: np.ndarray,
    v_a: Tuple[float, float],
    v_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
) -> List[Dict[str, Any]]:
    """Leads of an up/down-pointing op-amp triangle: horizontal base, apex, left/right slanted edges."""
    ih, iw = ink.shape[:2]
    leads: List[Dict[str, Any]] = []
    points_down = apex_dir == "D"
    v_left, v_right = (v_a, v_b) if v_a[0] <= v_b[0] else (v_b, v_a)
    base_y = 0.5 * (v_left[1] + v_right[1])
    x_left_base = min(v_left[0], v_right[0])
    x_right_base = max(v_left[0], v_right[0])
    tri_w = max(1.0, x_right_base - x_left_base)
    tri_h = max(1.0, abs(v_apex[1] - base_y))

    # 1. Horizontal base edge -> vertical entering wires
    x_lo = max(0, int(round(x_left_base)) + 5)
    x_hi = min(iw, int(round(x_right_base)) - 5)
    if points_down:
        ya, yb = max(0, int(round(base_y)) - 17), max(0, int(round(base_y)) - 3)
        base_side = "T"
    else:
        ya, yb = min(ih, int(round(base_y)) + 3), min(ih, int(round(base_y)) + 17)
        base_side = "B"
    if x_hi > x_lo + 4 and yb - ya >= 6:
        strip = ink[ya:yb, x_lo:x_hi]
        col_r = strip.mean(axis=0)
        s_l = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
        s_r = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
        col_blend = 0.65 * col_r + 0.35 * np.maximum(strip, np.maximum(s_l, s_r)).mean(axis=0)
        for cx_rel in _cluster_lead_indices(np.where(col_blend >= 0.78)[0], min_gap=10):
            gx = x_lo + cx_rel
            leads.append({
                "side": base_side,
                "x": round(float(gx), 1),
                "y": round(float(base_y), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gx - x_left_base) / tri_w))), 4),
                "connected": True,
            })

    # 2. Apex -> vertical exiting wire
    ax, ay = v_apex
    ax_lo, ax_hi = max(0, int(round(ax)) - 12), min(iw, int(round(ax)) + 13)
    if points_down:
        aya, ayb = min(ih, int(round(ay)) + 3), min(ih, int(round(ay)) + 19)
        apex_side = "B"
    else:
        aya, ayb = max(0, int(round(ay)) - 19), max(0, int(round(ay)) - 3)
        apex_side = "T"
    if ax_hi > ax_lo + 2 and ayb - aya >= 6:
        strip = ink[aya:ayb, ax_lo:ax_hi]
        col_r = strip.mean(axis=0)
        hit = np.where(col_r >= 0.72)[0]
        if hit.size > 0:
            gx = ax_lo + float(np.mean(hit))
            leads.append({
                "side": apex_side,
                "x": round(float(gx), 1),
                "y": round(float(ay), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gx - x_left_base) / tri_w))), 4),
                "connected": True,
            })

    # 3. Left and Right slanted edges -> horizontal entering wires
    y_min_s = int(round(min(base_y, ay) + max(8.0, tri_h * 0.08)))
    y_max_s = int(round(max(base_y, ay) - max(8.0, tri_h * 0.05)))
    if y_max_s > y_min_s + 4:
        for side, v_start, direction in (
            ("L", v_left, -1),
            ("R", v_right, +1),
        ):
            ys_hits: List[int] = []
            ys_ring_hits: List[int] = []
            for y in range(max(0, y_min_s), min(ih, y_max_s + 1)):
                denom_y = ay - v_start[1]
                t = (y - v_start[1]) / denom_y if abs(denom_y) > 1e-6 else 0.0
                if t < 0.04 or t > 0.95:
                    continue
                x_edge = v_start[0] + t * (ax - v_start[0])
                if direction < 0:
                    xa = max(0, int(round(x_edge)) - 26)
                    xb = max(0, int(round(x_edge)) - 3)
                    gap_a, gap_b = max(0, int(round(x_edge)) - 8), max(0, int(round(x_edge)) - 2)
                    out_a, out_b = max(0, int(round(x_edge)) - 30), max(0, int(round(x_edge)) - 10)
                    rim_a, rim_b = max(0, int(round(x_edge)) - 14), min(iw, int(round(x_edge)) + 2)
                else:
                    xa = min(iw, int(round(x_edge)) + 3)
                    xb = min(iw, int(round(x_edge)) + 26)
                    gap_a, gap_b = min(iw, int(round(x_edge)) + 2), min(iw, int(round(x_edge)) + 8)
                    out_a, out_b = min(iw, int(round(x_edge)) + 10), min(iw, int(round(x_edge)) + 30)
                    rim_a, rim_b = max(0, int(round(x_edge)) - 2), min(iw, int(round(x_edge)) + 14)
                if xb - xa < 12 or gap_b - gap_a < 4:
                    continue
                row_raw = float(ink[y, xa:xb].mean())
                row_3 = float(ink[max(0, y - 1) : min(ih, y + 2), xa:xb].max(axis=0).mean())
                gap_touch = float(ink[max(0, y - 1) : min(ih, y + 2), gap_a:gap_b].max(axis=0).mean())
                if 0.65 * row_raw + 0.35 * row_3 >= 0.82 and gap_touch >= 0.85:
                    ys_hits.append(y)
                elif (
                    (out_b - out_a) >= 14
                    and (rim_b - rim_a) >= 6
                    and int(round(x_edge)) - 38 >= 0
                    and int(round(x_edge)) + 38 < iw
                ):
                    long_a, long_b = (
                        (int(round(x_edge)) - 38, int(round(x_edge)) - 10)
                        if direction < 0
                        else (int(round(x_edge)) + 10, int(round(x_edge)) + 38)
                    )
                    out_raw = float(ink[y, long_a:long_b].mean())
                    out_3 = float(ink[max(0, y - 1) : min(ih, y + 2), long_a:long_b].max(axis=0).mean())
                    rim_ink = float(ink[max(0, y - 2) : min(ih, y + 3), rim_a:rim_b].max(axis=0).mean())
                    rx_c = max(2, min(iw - 3, int(round(x_edge + direction * 4))))
                    flank_t = float(ink[max(0, y - 13) : max(0, y - 4), rx_c - 2 : rx_c + 3].max()) if y >= 13 else 0.0
                    flank_b = float(ink[min(ih, y + 5) : min(ih, y + 14), rx_c - 2 : rx_c + 3].max()) if y + 14 <= ih else 0.0
                    if 0.65 * out_raw + 0.35 * out_3 >= 0.90 and 0.15 <= rim_ink <= 0.80 and flank_t > 0 and flank_b > 0:
                        ys_ring_hits.append(y)

            ring_cs = _cluster_lead_indices(np.array(ys_ring_hits, dtype=np.int32), min_gap=3)
            direct_cs = _cluster_lead_indices(np.array(ys_hits, dtype=np.int32), min_gap=3)
            merged_cs = list(ring_cs)
            for dc in direct_cs:
                if not any(abs(dc - rc) <= 18.0 for rc in ring_cs):
                    merged_cs.append(dc)
            merged_cs.sort()
            for cy in merged_cs:
                denom_y = ay - v_start[1]
                t = (cy - v_start[1]) / denom_y if abs(denom_y) > 1e-6 else 0.0
                x_edge = v_start[0] + t * (ax - v_start[0])
                leads.append({
                    "side": side,
                    "x": round(float(x_edge), 1),
                    "y": round(float(cy), 1),
                    "rel_pos": round(float(max(0.0, min(1.0, (cy - min(base_y, ay)) / tri_h))), 4),
                    "connected": True,
                })
    return leads


def _detect_opamp_perimeter_leads(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
    *,
    forced_apex_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]]:
    """
    Detect ALL physical wires entering a triangular op-amp IC along its 3 exact
    geometric edges (flat base, two slanted edges, and apex) across ALL 4 orientations
    (`R`, `L`, `U`, `D`) without morphological ring merging — cleanly capturing 3-pin,
    5-pin, 7-pin TA7136P, 8-pin RC4558P-L, 9/15-pin Yamaha IG02980/IG02950, and STK-463!
    """
    bx, by, bw, bh = [int(v) for v in bbox]
    v_a, v_b, v_apex, apex_dir, fill_r, _, fitted_ok = _fit_opamp_triangle_geom(binary, bbox)
    if (
        forced_apex_dir in ("R", "L", "U", "D")
        and ((not fitted_ok) or fill_r < 0.40)
        and apex_dir != forced_apex_dir
    ):
        v_a, v_b, v_apex, apex_dir = _canonical_opamp_triangle_for_bbox(bbox, apex_dir=forced_apex_dir)
    if bw < 24 or bh < 24:
        return [], (v_a, v_b, v_apex, apex_dir)

    ink = (binary > 0).astype(np.uint8)
    if apex_dir in ("R", "L"):
        leads = _opamp_leads_horizontal(ink, v_a, v_b, v_apex, apex_dir)
    else:
        leads = _opamp_leads_vertical(ink, v_a, v_b, v_apex, apex_dir)

    # Deduplicate any overlapping corner hits within 12px
    dedup: List[Dict[str, Any]] = []
    for ld in sorted(leads, key=lambda d: (d["side"], d["x"], d["y"])):
        if any(math.hypot(ld["x"] - d["x"], ld["y"] - d["y"]) < 12.0 for d in dedup):
            continue
        dedup.append(ld)
    return dedup, (v_a, v_b, v_apex, apex_dir)


def _discover_opamp_exterior_digit_cands(
    gray: np.ndarray,
    binary: np.ndarray,
    tri_info: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Any],
    leads: Sequence[Dict[str, Any]],
    *,
    max_pin: int = 14,
) -> List[Tuple[int, float, float]]:
    """
    Erase long horizontal/vertical wires AND the op-amp triangle body inside a local
    ROI around the op-amp so isolated exterior pin-number glyphs (`1`..`7`) pop out
    cleanly as standalone connected components, then batch-recognize them with CRNN.
    """
    if not leads:
        return []
    ih, iw = gray.shape[:2]
    v_top, v_bot, v_apex, _ = tri_info
    xs_t = [v_top[0], v_bot[0], v_apex[0]]
    ys_t = [v_top[1], v_bot[1], v_apex[1]]
    pad = 44
    rx0, ry0 = max(0, int(min(xs_t)) - pad), max(0, int(min(ys_t)) - pad)
    rx1, ry1 = min(iw, int(max(xs_t)) + pad), min(ih, int(max(ys_t)) + pad)
    if rx1 - rx0 < 20 or ry1 - ry0 < 20:
        return []

    sub_bin = (binary[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    # Erase long orthogonal wires (>= 34px) AND the dilated triangle interior
    # (34px keeps tall 20-30px '1' pin digits completely intact!)
    h_wires = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, np.ones((1, 34), np.uint8))
    v_wires = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, np.ones((34, 1), np.uint8))
    wires = cv2.dilate(cv2.bitwise_or(h_wires, v_wires), np.ones((3, 3), np.uint8))

    tri_mask = np.zeros_like(sub_bin)
    pts = np.array(
        [[int(round(p[0] - rx0)), int(round(p[1] - ry0))] for p in (v_top, v_bot, v_apex)],
        dtype=np.int32,
    )
    cv2.fillPoly(tri_mask, [pts], 255)
    tri_mask = cv2.dilate(tri_mask, np.ones((7, 7), np.uint8))

    glyph_mask = cv2.bitwise_and(sub_bin, cv2.bitwise_not(cv2.bitwise_or(wires, tri_mask)))
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(glyph_mask, connectivity=8)

    # Collect standalone small digit glyphs sitting near at least one detected lead
    blob_list: List[Tuple[float, float, int, int, int, int]] = []
    for lid in range(1, n_lbl):
        cw = int(stats[lid, cv2.CC_STAT_WIDTH])
        ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        # Reject tiny 2px edge slivers while keeping tall skinny '1' digits (ch >= 14, area >= 20)
        if ch < 12 or ch > 32 or cw < 3 or cw > 24 or area < 22:
            continue
        gx = rx0 + float(cents[lid][0])
        gy = ry0 + float(cents[lid][1])
        min_d = min(math.hypot(gx - ld["x"], gy - ld["y"]) for ld in leads)
        if min_d > 42.0:
            continue
        lx = rx0 + int(stats[lid, cv2.CC_STAT_LEFT])
        ly = ry0 + int(stats[lid, cv2.CC_STAT_TOP])
        blob_list.append((gx, gy, lx, ly, cw, ch))

    if not blob_list:
        return []

    # Reject glyphs that are clearly part of a longer horizontal/vertical word (e.g. `-17.5V`, `47K`, `100K`)
    # by checking if 2+ other glyphs sit closely collinear with it in the full non-wire mask
    all_cands_raw = []
    g_min_h, g_max_h = _spx("ic_glyph_min_h"), _spx("ic_glyph_max_h")
    g_min_w, g_max_w = _spx("ic_glyph_min_w"), _spx("ic_glyph_max_w")
    g_min_area = _spx("ic_glyph_min_area")
    for lid in range(1, n_lbl):
        cw = int(stats[lid, cv2.CC_STAT_WIDTH])
        ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if ch < g_min_h or ch > g_max_h or cw < g_min_w or cw > g_max_w or area < g_min_area:
            continue
        all_cands_raw.append((rx0 + float(cents[lid][0]), ry0 + float(cents[lid][1]), cw, ch))

    kept_single: List[Tuple[float, float, int, int, int, int]] = []
    for gx, gy, lx, ly, cw, ch in blob_list:
        h_nbrs = sum(
            1
            for ox, oy, _, _ in all_cands_raw
            if (ox != gx or oy != gy) and abs(oy - gy) <= 8.0 and abs(ox - gx) <= 22.0
        )
        v_nbrs = sum(
            1
            for ox, oy, _, _ in all_cands_raw
            if (ox != gx or oy != gy) and abs(ox - gx) <= 8.0 and abs(oy - gy) <= 22.0
        )
        # Single-digit pin has 0 close word neighbors; 2-digit pin has at most 1 horizontal neighbor
        if h_nbrs >= 2 or v_nbrs >= 2:
            continue
        kept_single.append((gx, gy, lx, ly, cw, ch))

    if not kept_single:
        return []

    # Group horizontally adjacent 2-digit pin pairs (e.g. '1'+'3' -> '13', '1'+'4' -> '14')
    # so 10..14 exterior numbers are recognized as one 2-digit crop instead of split digits!
    kept_single.sort(key=lambda b: (b[2], b[3]))
    used_b: Set[int] = set()
    filtered_blobs: List[Tuple[float, float, np.ndarray]] = []
    for bi, (gx1, gy1, lx1, ly1, cw1, ch1) in enumerate(kept_single):
        if bi in used_b:
            continue
        pair_j: Optional[int] = None
        best_gap = 1e9
        for bj in range(bi + 1, len(kept_single)):
            if bj in used_b:
                continue
            gx2, gy2, lx2, ly2, cw2, ch2 = kept_single[bj]
            max_ch = float(max(ch1, ch2))
            if abs(gy1 - gy2) > max(6.0, 0.35 * max_ch):
                continue
            if min(ch1, ch2) < 0.55 * max_ch:
                continue
            gap_x = lx2 - (lx1 + cw1)
            if -2 <= gap_x <= max(8.0, 0.65 * max_ch):
                comb_w = (lx2 + cw2) - lx1
                if comb_w <= max(36.0, 2.2 * max_ch) and gap_x < best_gap:
                    best_gap = gap_x
                    pair_j = bj
        if pair_j is not None:
            used_b.add(bi)
            used_b.add(pair_j)
            gx2, gy2, lx2, ly2, cw2, ch2 = kept_single[pair_j]
            ux0, uy0 = min(lx1, lx2), min(ly1, ly2)
            ux1, uy1 = max(lx1 + cw1, lx2 + cw2), max(ly1 + ch1, ly2 + ch2)
            crop = gray[max(0, uy0 - 3) : min(ih, uy1 + 3), max(0, ux0 - 3) : min(iw, ux1 + 3)]
            # Pad with white border and disable strip_borders so thin leading '1' in '10'..'16' is never clipped!
            if crop.size > 0:
                bg_v = int(np.percentile(crop, 88))
                crop = cv2.copyMakeBorder(crop, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=bg_v)
            filtered_blobs.append((0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1), crop, True))
        else:
            used_b.add(bi)
            crop = gray[max(0, ly1 - 3) : min(ih, ly1 + ch1 + 3), max(0, lx1 - 3) : min(iw, lx1 + cw1 + 3)]
            filtered_blobs.append((gx1, gy1, crop, False))

    if not filtered_blobs:
        return []

    single_idxs = [i for i, b in enumerate(filtered_blobs) if not b[3]]
    pair_idxs = [i for i, b in enumerate(filtered_blobs) if b[3]]
    rec_pins: List[Optional[int]] = [None] * len(filtered_blobs)
    if single_idxs:
        s_res = _recognize_isolated_pin_crops([filtered_blobs[i][2] for i in single_idxs], max_pin=max_pin)
        for i, pv in zip(single_idxs, s_res):
            rec_pins[i] = pv
    if pair_idxs:
        p_res = _recognize_isolated_pin_crops(
            [filtered_blobs[i][2] for i in pair_idxs], max_pin=max_pin, strip_borders=False
        )
        for i, pv in zip(pair_idxs, p_res):
            rec_pins[i] = pv
    out: List[Tuple[int, float, float]] = []
    for (gx, gy, _, _), pval in zip(filtered_blobs, rec_pins):
        if pval is not None:
            out.append((int(pval), gx, gy))
    return out


def _ocr_strip_pin_tokens(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_pin: int = 40,
) -> List[Tuple[int, float, float]]:
    """
    Run upscaled native OCR (`_get_ocr_engine()`) on an interior/exterior pin strip
    (e.g. entire top row `1 2 3 4 5 6 7 8` inside a DIP IC box) and return
    `[(pin_int, gx, gy), ...]`.
    """
    ih, iw = gray.shape[:2]
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(iw, x1), min(ih, y1)
    if xb - xa < 14 or yb - ya < 10:
        return []
    crop = gray[ya:yb, xa:xb]
    if float((crop < 175).mean()) < 0.01:
        return []

    scale = 2.0
    up = cv2.resize(
        crop,
        (int(round((xb - xa) * scale)), int(round((yb - ya) * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    pad = 14
    padded = cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    try:
        engine = _get_ocr_engine()
        res, _ = engine(bgr)
    except Exception:
        return []
    if not res:
        return []

    found: List[Tuple[int, float, float]] = []
    for item in res:
        if len(item) < 3:
            continue
        quad, txt, _sc = item[0], str(item[1]).strip(), float(item[2])
        xs = [float(pt[0]) for pt in quad]
        ys = [float(pt[1]) for pt in quad]
        qx0, qx1 = (min(xs) - pad) / scale + xa, (max(xs) - pad) / scale + xa
        qy0, qy1 = (min(ys) - pad) / scale + ya, (max(ys) - pad) / scale + ya
        qcy = 0.5 * (qy0 + qy1)

        parts = txt.split()
        if len(parts) == 1:
            v = _parse_pin_int(parts[0], max_pin=max_pin)
            if v is not None:
                found.append((v, 0.5 * (qx0 + qx1), qcy))
        else:
            valid_parts = [(idx, _parse_pin_int(p, max_pin=max_pin)) for idx, p in enumerate(parts)]
            valid_parts = [(idx, v) for idx, v in valid_parts if v is not None]
            if valid_parts:
                span = max(1.0, qx1 - qx0)
                n_toks = len(parts)
                for idx, v in valid_parts:
                    cx_est = qx0 + span * ((idx + 0.5) / n_toks)
                    found.append((v, cx_est, qcy))
    return found


def _fuse_rect_leads_and_interior_digits(
    ext_leads: List[Dict[str, Any]],
    int_digits: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """
    Fuse exterior continuous wire leads with interior printed pin-digit anchors on a
    rectangular DIP/SIP IC:
      - When a side has a clean row of >= 3 interior printed pin digits (e.g. Pioneer
        HA1137/HA1138/HA1156W-P), those interior digit columns define the authoritative
        pin grid, and exterior leads bind to them (`connected=True`) while stray
        adjacent voltage-label letter stems (`1`, `4`, `V`) falling off-grid are rejected!
      - When a side has < 3 interior digits (e.g. US/EU ICs with exterior pin numbers),
        all exterior leads are preserved and enriched with any matching interior digits.
    """
    x0, y0, bw, bh = frame
    cleaned: List[Dict[str, Any]] = []

    # Precompute dense interior-digit pitch per side so a sparse opposing row (e.g. 4 of 8
    # bottom digits recognized -> 2x inflated pitch) can reference its dense opposite row's
    # interior pitch without ever being corrupted by noisy exterior voltage-text stems!
    opp_map = {"T": "B", "B": "T", "L": "R", "R": "L"}
    int_pitch_by_side: Dict[str, Tuple[int, float]] = {}
    for s_p in ("T", "B", "L", "R"):
        k_p = "x" if s_p in ("T", "B") else "y"
        cs_p = sorted(d[k_p] for d in int_digits if d["side"] == s_p)
        ded_p: List[float] = []
        for c_v in cs_p:
            if not ded_p or abs(c_v - ded_p[-1]) >= 18.0:
                ded_p.append(c_v)
        ds_p = [ded_p[i + 1] - ded_p[i] for i in range(len(ded_p) - 1) if ded_p[i + 1] - ded_p[i] > 14]
        if len(ded_p) >= 3 and ds_p:
            int_pitch_by_side[s_p] = (len(ded_p), float(np.median(ds_p)))

    for side in ("T", "B", "L", "R"):
        key = "x" if side in ("T", "B") else "y"
        e_side = sorted([dict(ld) for ld in ext_leads if ld["side"] == side], key=lambda d: d[key])
        i_side = sorted([dict(d) for d in int_digits if d["side"] == side], key=lambda d: d[key])

        if not i_side:
            cleaned.extend(e_side)
            continue

        # Deduplicate interior digits closer than 18px (e.g. split two-digit number)
        i_dedup: List[Dict[str, Any]] = []
        for dig in i_side:
            if i_dedup and abs(dig[key] - i_dedup[-1][key]) < 18.0:
                continue
            i_dedup.append(dig)
        i_side = i_dedup

        coords = [d[key] for d in (i_side if len(i_side) >= 3 else (e_side or i_side))]
        diffs = [coords[k + 1] - coords[k] for k in range(len(coords) - 1) if coords[k + 1] - coords[k] > 14]
        pitch = float(np.median(diffs)) if diffs else max(28.0, (bw if side in ("T", "B") else bh) / 9.0)
        # If this side's interior digits are sparse (pitch > 1.55x opposite dense interior pitch),
        # clamp to the opposite row's true DIP pitch so real wired leads aren't dropped!
        opp_info = int_pitch_by_side.get(opp_map[side])
        if len(i_side) >= 3 and opp_info is not None and opp_info[0] >= 4 and pitch > 1.55 * opp_info[1]:
            pitch = opp_info[1]
        match_tol = max(18.0, min(38.0, pitch * 0.36))

        if len(i_side) >= 3:
            # Interior digit row is authoritative (handles NC pins AND rejects touching voltage text!)
            used_ext = set()
            side_out: List[Dict[str, Any]] = []
            for dig in i_side:
                best_idx = -1
                best_d = match_tol
                for ei, ld in enumerate(e_side):
                    if ei in used_ext:
                        continue
                    d = abs(ld[key] - dig[key])
                    if d < best_d:
                        best_d = d
                        best_idx = ei
                if best_idx >= 0:
                    used_ext.add(best_idx)
                    merged = dict(e_side[best_idx])
                    merged["ocr_pin"] = dig["ocr_pin"]
                    merged["pin"] = dig["pin"]
                    merged["source"] = "ocr"
                    merged["connected"] = True
                    side_out.append(merged)
                else:
                    side_out.append(dict(dig))

            # Only rescue an unmatched exterior lead if it sits on a genuine missing pitch slot
            # (far from ALL interior digits, >= 0.62 * pitch away, e.g. 1 damaged interior digit)
            for ei, ld in enumerate(e_side):
                if ei in used_ext:
                    continue
                min_gap = min(abs(ld[key] - d[key]) for d in side_out)
                if min_gap >= max(24.0, 0.62 * pitch):
                    side_out.append(ld)
            side_out.sort(key=lambda d: d[key])
            # Final collision guard: merge any remaining pair closer than 0.42 * pitch (e.g. Q4/Q9 subscript stray)
            merge_gap = max(20.0, min(38.0, 0.42 * pitch))
            final_side: List[Dict[str, Any]] = []
            for item in side_out:
                if final_side and abs(item[key] - final_side[-1][key]) < merge_gap:
                    # Prefer connected wire lead over unconnected stray glyph
                    if (not final_side[-1].get("connected")) and item.get("connected"):
                        if item.get("ocr_pin") is None and final_side[-1].get("ocr_pin") is not None:
                            item["ocr_pin"] = final_side[-1]["ocr_pin"]
                            item["pin"] = final_side[-1]["pin"]
                            item["source"] = final_side[-1].get("source", "ocr")
                        final_side[-1] = item
                    continue
                final_side.append(item)
            cleaned.extend(final_side)
        else:
            # US/EU style (few or no interior digits): start from exterior leads + merge interior
            side_out = list(e_side)
            for dig in i_side:
                best_ld = None
                best_d = match_tol
                for ld in side_out:
                    d = abs(ld[key] - dig[key])
                    if d < best_d:
                        best_d = d
                        best_ld = ld
                if best_ld is not None:
                    if best_ld.get("ocr_pin") is None:
                        best_ld["ocr_pin"] = dig["ocr_pin"]
                        best_ld["pin"] = dig["pin"]
                        best_ld["source"] = "ocr"
                else:
                    side_out.append(dict(dig))
            side_out.sort(key=lambda d: d[key])
            cleaned.extend(side_out)

    return cleaned


def _fit_dip_pin_sequence(
    leads: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> None:
    """
    Complete and validate pin numbers along opposing parallel DIP IC sides
    (or single-row SIP) using maximum-agreement arithmetic progression fitting
    over OCR-read digits.

    Gated purely on populated-side geometry: requires 0 orthogonal populated sides
    (so 3-sided and 4-sided ICs of ANY aspect ratio are never forced into a 2-sided
    DIP progression), and 2-sided DIP pairing requires >=2 pins on both opposing sides.
    """
    _ = frame
    t_leads = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    b_leads = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    l_leads = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: d["y"])
    r_leads = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: d["y"])

    tb_pop = int(bool(t_leads)) + int(bool(b_leads))
    lr_pop = int(bool(l_leads)) + int(bool(r_leads))

    if tb_pop > 0 and lr_pop > 0:
        return
    if tb_pop > 0:
        horiz = True
        side_a, side_b = t_leads, b_leads
    elif lr_pop > 0:
        horiz = False
        side_a, side_b = l_leads, r_leads
    else:
        return

    na, nb = len(side_a), len(side_b)
    if na == 0 and nb == 0:
        return

    def _best_seq(side_leads: List[Dict[str, Any]], candidates: List[List[int]]) -> Tuple[int, Optional[List[int]]]:
        best_hits = -1
        best_seq = None
        for seq in candidates:
            if len(seq) != len(side_leads):
                continue
            hits = sum(1 for ld, p in zip(side_leads, seq) if ld.get("ocr_pin") == p)
            if hits > best_hits:
                best_hits = hits
                best_seq = seq
        return best_hits, best_seq

    # Case 1: Standard dual-row DIP (both opposing sides have leads)
    # Guard against missing NC pin slots (pitch gap >= 1.65x median pitch) so we NEVER
    # shift an OCR-confirmed pin (e.g. pin 16 on HA1137) into a missing slot's number!
    def _has_pitch_gap(side_leads: List[Dict[str, Any]], key: str) -> Tuple[bool, float]:
        if len(side_leads) < 3:
            return False, 0.0
        diffs = [float(side_leads[i + 1][key]) - float(side_leads[i][key]) for i in range(len(side_leads) - 1)]
        pos_diffs = [d for d in diffs if d > 10.0]
        if len(pos_diffs) < 2:
            return False, 0.0
        med_p = float(np.median(pos_diffs))
        return (max(pos_diffs) >= 1.65 * med_p), med_p

    axis_k = "x" if horiz else "y"
    # Drop spurious low-confidence sub-pitch NN inserts sitting halfway between two
    # high-confidence DIP pins spaced by ~1 regular pitch (prevents +1 pin shift on DIPs).
    drop_ids: Set[int] = set()
    for s_list in (side_a, side_b):
        if len(s_list) < 4:
            continue
        hi_coords = [float(ld[axis_k]) for ld in s_list if float(ld.get("nn_conf") or 0.0) >= 0.55]
        if len(hi_coords) < 3:
            continue
        hi_diffs = [hi_coords[i + 1] - hi_coords[i] for i in range(len(hi_coords) - 1) if hi_coords[i + 1] - hi_coords[i] > 10.0]
        if len(hi_diffs) < 2:
            continue
        reg_pitch = float(np.median(hi_diffs))
        for i in range(1, len(s_list) - 1):
            ld = s_list[i]
            nnc = ld.get("nn_conf")
            if nnc is None or ld.get("ocr_pin") is not None:
                continue
            prev_ld, next_ld = s_list[i - 1], s_list[i + 1]
            prev_nnc = float(prev_ld.get("nn_conf") or 0.0)
            next_nnc = float(next_ld.get("nn_conf") or 0.0)
            if prev_nnc >= 0.55 and next_nnc >= 0.55:
                span = float(next_ld[axis_k]) - float(prev_ld[axis_k])
                if span <= 1.35 * reg_pitch:
                    prev_ocr, next_ocr = prev_ld.get("ocr_pin"), next_ld.get("ocr_pin")
                    consec_ocr = (
                        prev_ocr is not None
                        and next_ocr is not None
                        and abs(int(next_ocr) - int(prev_ocr)) == 1
                    )
                    if float(nnc) < 0.40 or (consec_ocr and float(nnc) < min(prev_nnc, next_nnc)):
                        drop_ids.add(id(ld))
    if drop_ids:
        leads[:] = [ld for ld in leads if id(ld) not in drop_ids]
        side_a = [ld for ld in side_a if id(ld) not in drop_ids]
        side_b = [ld for ld in side_b if id(ld) not in drop_ids]
        na, nb = len(side_a), len(side_b)

    gap_a, pitch_a = _has_pitch_gap(side_a, axis_k)
    gap_b, pitch_b = _has_pitch_gap(side_b, axis_k)
    if na >= 2 and nb >= 2 and not (gap_a or gap_b):
        total = na + nb
        pair_candidates = [
            (list(range(1, na + 1)), list(range(total, na, -1))),
            (list(range(total, nb, -1)), list(range(1, nb + 1))),
            (list(range(na, 0, -1)), list(range(na + 1, total + 1))),
            (list(range(nb + 1, total + 1)), list(range(nb, 0, -1))),
            (list(range(1, na + 1)), list(range(na + 1, total + 1))),
            (list(range(nb + 1, total + 1)), list(range(1, nb + 1))),
        ]
        best_pair_hits = -1
        best_pair = None
        for seq_a, seq_b in pair_candidates:
            hits = (
                sum(1 for ld, p in zip(side_a, seq_a) if ld.get("ocr_pin") == p)
                + sum(1 for ld, p in zip(side_b, seq_b) if ld.get("ocr_pin") == p)
            )
            if hits > best_pair_hits:
                best_pair_hits = hits
                best_pair = (seq_a, seq_b)

        min_req = 2 if total >= 10 else 1
        if best_pair is not None and best_pair_hits >= min_req:
            seq_a, seq_b = best_pair
            for ld, p in zip(side_a, seq_a):
                ld["pin"] = str(p)
                ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"
            for ld, p in zip(side_b, seq_b):
                ld["pin"] = str(p)
                ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"
            return

    # Case 2: Single-row SIP, asymmetric DIP, or row with missing NC pitch slot(s)
    # Use pitch-normalized integer slots so a 2x gap skips the missing pin cleanly!
    shared_pitches = [p for p in (pitch_a, pitch_b) if p > 12.0]
    fallback_pitch = float(np.median(shared_pitches)) if shared_pitches else 0.0
    for side_leads in (side_a, side_b):
        n = len(side_leads)
        if n < 2:
            continue
        obs = [(i, ld["ocr_pin"]) for i, ld in enumerate(side_leads) if ld.get("ocr_pin") is not None]
        if len(obs) < 2:
            continue
        has_gap, row_p = _has_pitch_gap(side_leads, axis_k)
        eff_p = row_p if row_p > 12.0 else fallback_pitch
        if has_gap and eff_p > 12.0:
            x0_s = float(side_leads[0][axis_k])
            slots = [int(round((float(ld[axis_k]) - x0_s) / eff_p)) for ld in side_leads]
            cands = []
            for idx, val in obs:
                for step in (1, -1):
                    start = val - step * slots[idx]
                    seq = [start + step * sl for sl in slots]
                    if all(1 <= p <= 40 for p in seq) and len(set(seq)) == len(seq):
                        cands.append(seq)
        else:
            cands = []
            for idx, val in obs:
                for step in (1, -1):
                    start = val - step * idx
                    seq = [start + step * k for k in range(n)]
                    if all(1 <= p <= 40 for p in seq):
                        cands.append(seq)
        hits, seq = _best_seq(side_leads, cands)
        if seq is not None and hits >= 2:
            for ld, p in zip(side_leads, seq):
                # Never overwrite a side's OCR-confirmed pin on a gapped row unless sequence matches majority
                if has_gap and ld.get("ocr_pin") is not None and ld.get("ocr_pin") != p and hits < max(3, len(obs) - 1):
                    continue
                ld["pin"] = str(p)
                ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"


def _strip_chromatic_red_pink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray],
) -> np.ndarray:
    """
    Remove distinctly chromatic red/pink pixels (Toshiba pink IC halftone shading,
    red boxed DC voltage callouts/arrows, Yamaha red voltage numbers/rails) from
    `binary` while keeping 100% of neutral black/dark-gray schematic ink untouched.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != binary.shape[:2]:
        return binary
    # (R-G >= 24) & (R-B >= 20) & (R >= 105)
    is_red_pink = chromatic_mask(bgr, "ic_red_pink")
    if not np.any(is_red_pink):
        return binary
    out = binary.copy()
    out[is_red_pink] = 0
    return out


def _probe_circled_badge_exit_wire(
    ink_u8: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    preferred_sides: Sequence[str],
) -> Tuple[str, bool, float, float]:
    """
    Probe outward past a circled IC pin badge rim (`radius + 4 .. radius + 32 px`)
    along cardinal directions on a clean black-ink mask (`ink_u8` in `{0, 1}`) to
    find the genuine exiting electrical wire (ignoring red voltage arrows already
    stripped from `ink_u8`).

    Returns `(exit_side, connected, port_x, port_y)`.
    """
    ih, iw = ink_u8.shape[:2]
    r_start = max(4, int(round(radius + 3.0)))
    r_end = max(r_start + 14, int(round(radius + 30.0)))
    lat = max(5, min(11, int(round(radius * 0.24))))
    icx, icy = int(round(cx)), int(round(cy))

    scores: Dict[str, Tuple[float, float, float]] = {}  # side -> (score, wire_x, wire_y)
    for side in ("L", "R", "T", "B"):
        if side == "L":
            xa, xb = max(0, icx - r_end), max(0, icx - r_start)
            ya, yb = max(0, icy - lat), min(ih, icy + lat + 1)
            if xb - xa < 8 or yb <= ya:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=1)
            up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(up, dn)).mean(axis=1)
            # Also require ink touching near the rim (first 6px outside circle)
            near = strip[:, max(0, strip.shape[1] - 6) :].max(axis=1) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            sc = float(blend[best_i])
            scores[side] = (sc, float(max(0, icx - int(round(radius + 4.5)))), float(ya + best_i))
        elif side == "R":
            xa, xb = min(iw, icx + r_start), min(iw, icx + r_end)
            ya, yb = max(0, icy - lat), min(ih, icy + lat + 1)
            if xb - xa < 8 or yb <= ya:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=1)
            up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(up, dn)).mean(axis=1)
            near = strip[:, : min(6, strip.shape[1])].max(axis=1) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            sc = float(blend[best_i])
            scores[side] = (sc, float(min(iw - 1, icx + int(round(radius + 4.5)))), float(ya + best_i))
        elif side == "T":
            ya, yb = max(0, icy - r_end), max(0, icy - r_start)
            xa, xb = max(0, icx - lat), min(iw, icx + lat + 1)
            if yb - ya < 8 or xb <= xa:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=0)
            lf = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            rt = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(lf, rt)).mean(axis=0)
            near = strip[max(0, strip.shape[0] - 6) :, :].max(axis=0) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            sc = float(blend[best_i])
            scores[side] = (sc, float(xa + best_i), float(max(0, icy - int(round(radius + 4.5)))))
        else:  # "B"
            ya, yb = min(ih, icy + r_start), min(ih, icy + r_end)
            xa, xb = max(0, icx - lat), min(iw, icx + lat + 1)
            if yb - ya < 8 or xb <= xa:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=0)
            lf = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            rt = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(lf, rt)).mean(axis=0)
            near = strip[: min(6, strip.shape[0]), :].max(axis=0) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            sc = float(blend[best_i])
            scores[side] = (sc, float(xa + best_i), float(min(ih - 1, icy + int(round(radius + 4.5)))))

    # Prefer the geometrically outward directions first!
    for pref in preferred_sides:
        if pref in scores and scores[pref][0] >= 0.72:
            _, px, py = scores[pref]
            return pref, True, px, py

    # Fallback: check any allowed outward direction with strong continuity
    best_side = preferred_sides[0] if preferred_sides else "T"
    best_hit: Optional[Tuple[float, str, float, float]] = None
    for sd in preferred_sides:
        if sd in scores and scores[sd][0] >= 0.58:
            if best_hit is None or scores[sd][0] > best_hit[0]:
                best_hit = (scores[sd][0], sd, scores[sd][1], scores[sd][2])
    if best_hit is not None:
        return best_hit[1], True, best_hit[2], best_hit[3]

    # Unconnected (NC) badge: place nominal port just outside preferred side
    off = radius + 7.0
    px_nc = cx + (-off if best_side == "L" else (off if best_side == "R" else 0.0))
    py_nc = cy + (-off if best_side == "T" else (off if best_side == "B" else 0.0))
    return (
        best_side,
        False,
        float(max(0.0, min(float(iw - 1), px_nc))),
        float(max(0.0, min(float(ih - 1), py_nc))),
    )


def _find_white_circle_badges(
    roi_gray: np.ndarray,
    roi_bin: np.ndarray,
    ox: int,
    oy: int,
    max_digit_dim: int,
    max_digit_area: int,
    min_d: int,
    max_d: int,
) -> List[Tuple[float, float, float, np.ndarray]]:
    """
    Find white circular interiors (circled pin badges) in an ROI. Small digit glyphs are
    stripped first so each closed circle becomes one white component; each candidate must be
    round, `min_d..max_d` px wide, and contain dark digit ink inside its inner 85% disk.

    Returns `(x, y, outer_radius, masked_interior_crop)` in image coordinates.
    """
    rh, rw = roi_bin.shape[:2]
    n_b, b_lbl, b_st, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)
    struct_ink = roi_bin.copy()
    if n_b > 1:
        drop_lut = np.zeros(n_b, dtype=np.bool_)
        drop_lut[1:] = (
            (b_st[1:, cv2.CC_STAT_WIDTH] <= max_digit_dim)
            & (b_st[1:, cv2.CC_STAT_HEIGHT] <= max_digit_dim)
            & (b_st[1:, cv2.CC_STAT_AREA] <= max_digit_area)
        )
        if np.any(drop_lut):
            struct_ink[drop_lut[b_lbl]] = 0

    ring_bin = cv2.morphologyEx(struct_ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    white = (ring_bin == 0).astype(np.uint8) * 255
    n_w, w_lbl, w_st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    circles: List[Tuple[float, float, float, np.ndarray]] = []
    for lid in range(1, n_w):
        sx = int(w_st[lid, cv2.CC_STAT_LEFT])
        sy = int(w_st[lid, cv2.CC_STAT_TOP])
        sw = int(w_st[lid, cv2.CC_STAT_WIDTH])
        sh = int(w_st[lid, cv2.CC_STAT_HEIGHT])
        if sx <= 1 or sy <= 1 or sx + sw >= rw - 1 or sy + sh >= rh - 1:
            continue
        if sw < min_d or sh < min_d or sw > max_d or sh > max_d:
            continue
        if max(sw, sh) / float(max(1, min(sw, sh))) > 1.32:
            continue
        sub = (w_lbl[sy : sy + sh, sx : sx + sw] == lid).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        hull_a = float(cv2.contourArea(hull))
        perim = float(cv2.arcLength(hull, True))
        if perim < 1e-3 or (4.0 * math.pi * hull_a / (perim * perim)) < 0.78:
            continue
        (fcx, fcy), fr = cv2.minEnclosingCircle(hull)
        if hull_a / max(1.0, math.pi * fr * fr) < 0.76:
            continue
        cx_l, cy_l = sx + float(fcx), sy + float(fcy)

        # Inner 85% disk keeps the leading '1' of two-digit badges without touching the rim.
        r_in = max(6, int(round(fr * 0.85)))
        x0_c = max(0, int(round(cx_l - r_in)))
        y0_c = max(0, int(round(cy_l - r_in)))
        x1_c = min(rw, int(round(cx_l + r_in)) + 1)
        y1_c = min(rh, int(round(cy_l + r_in)) + 1)
        patch = roi_gray[y0_c:y1_c, x0_c:x1_c].copy()
        yy, xx = np.ogrid[y0_c:y1_c, x0_c:x1_c]
        disk_mask = ((xx - cx_l) ** 2 + (yy - cy_l) ** 2) <= (r_in ** 2)
        patch[~disk_mask] = 255
        if int(((patch < 155) & disk_mask).sum()) < 18:
            continue
        circles.append((ox + cx_l, oy + cy_l, float(fr + 3.0), patch))
    return circles


def _classify_lr_triangle_badge(
    gx: float,
    gy: float,
    base_x: float,
    ax: float,
    ay: float,
    r_med: float,
    tri_w: float,
    base_side: str,
    apex_side: str,
) -> Tuple[Tuple[str, ...], str]:
    """`(preferred exit sides, geometric side)` of a badge on a left/right-pointing triangle."""
    d_base = abs(gx - base_x)
    d_apex = math.hypot(gx - ax, gy - ay)
    if d_base <= max(r_med * 1.15, tri_w * 0.12):
        return (base_side,), base_side
    if d_apex <= r_med * 1.35 and abs(gy - ay) <= r_med * 0.65:
        return (apex_side, "T" if gy <= ay else "B"), apex_side
    if gy <= ay:
        # Top sloped edge (near-apex badges may exit through the apex side)
        return (("T", apex_side) if d_apex <= r_med * 2.4 else ("T",)), "T"
    return (("B", apex_side) if d_apex <= r_med * 2.4 else ("B",)), "B"


def _extract_nn_pin_keypoints(det: Any) -> Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], float]:
    """Return `(pin_x, pin_y, exit_x, exit_y, bbox, conf)` from a VisionDetection (`ic_pin`)."""
    if isinstance(det, dict):
        bbox_raw = det.get("bbox", (0, 0, 1, 1))
        bx, by, bw, bh = int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3])
        cx = float(det.get("cx", bx + 0.5 * bw))
        cy = float(det.get("cy", by + 0.5 * bh))
        conf = float(det.get("confidence", det.get("conf", 0.5)))
        kpts = det.get("keypoints") or ()
    else:
        bx, by, bw, bh = [int(v) for v in det.bbox]
        cx, cy = float(det.cx), float(det.cy)
        conf = float(getattr(det, "confidence", 0.5))
        kpts = getattr(det, "keypoints", None) or ()

    pin_kp = None
    exit_kp = None
    for kp in kpts:
        kname = kp.get("name") if isinstance(kp, dict) else getattr(kp, "name", "")
        kx = float(kp.get("x") if isinstance(kp, dict) else getattr(kp, "x", 0.0))
        ky = float(kp.get("y") if isinstance(kp, dict) else getattr(kp, "y", 0.0))
        kc = float(kp.get("conf", 1.0) if isinstance(kp, dict) else getattr(kp, "conf", 1.0))
        if kname == "pin" and kc >= 0.20:
            pin_kp = (kx, ky)
        elif kname == "exit" and kc >= 0.20:
            exit_kp = (kx, ky)

    px, py = pin_kp if pin_kp is not None else (cx, cy)
    ex, ey = (exit_kp[0], exit_kp[1]) if (exit_kp is not None and math.hypot(exit_kp[0] - px, exit_kp[1] - py) >= 2.0) else (None, None)
    return px, py, ex, ey, (bx, by, bw, bh), conf


def _point_to_bbox_edge_dist(px: float, py: float, bbox: Tuple[int, int, int, int]) -> float:
    """Return distance from `(px, py)` to the nearest point on the perimeter of `bbox`."""
    bx, by, bw, bh = bbox
    x0, y0, x1, y1 = float(bx), float(by), float(bx + bw), float(by + bh)
    if x0 <= px <= x1 and y0 <= py <= y1:
        return min(px - x0, x1 - px, py - y0, y1 - py)
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Return Euclidean distance from `(px, py)` to line segment `(ax, ay)-(bx, by)`."""
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    cx, cy = ax + t * vx, ay + t * vy
    return math.hypot(px - cx, py - cy)


def _point_to_triangle_edge_dist(
    px: float,
    py: float,
    va: Tuple[float, float],
    vb: Tuple[float, float],
    vapex: Tuple[float, float],
) -> float:
    """Return distance from `(px, py)` to the nearest of the 3 edges of triangle `(va, vb, vapex)`."""
    return min(
        _point_to_segment_dist(px, py, va[0], va[1], vb[0], vb[1]),
        _point_to_segment_dist(px, py, va[0], va[1], vapex[0], vapex[1]),
        _point_to_segment_dist(px, py, vb[0], vb[1], vapex[0], vapex[1]),
    )


def _canonical_opamp_triangle_for_bbox(
    bbox: Tuple[int, int, int, int],
    apex_dir: Optional[str] = None,
    rotation: Optional[str] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]:
    """Build canonical triangle `(va, vb, vapex, apex_dir)` from bbox and orientation."""
    bx, by, bw, bh = bbox
    x0f, y0f, x1f, y1f = float(bx), float(by), float(bx + bw), float(by + bh)
    ap_d = (apex_dir or "").upper()
    if ap_d not in ("R", "L", "D", "U"):
        ap_d = {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get((rotation or "R0").upper(), "R")
    if ap_d == "R":
        return ((x0f, y0f), (x0f, y1f), (x1f, 0.5 * (y0f + y1f)), "R")
    if ap_d == "L":
        return ((x1f, y0f), (x1f, y1f), (x0f, 0.5 * (y0f + y1f)), "L")
    if ap_d == "D":
        return ((x0f, y0f), (x1f, y0f), (0.5 * (x0f + x1f), y1f), "D")
    return ((x0f, y1f), (x1f, y1f), (0.5 * (x0f + x1f), y0f), "U")


def _associate_vision_ic_pins(
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    vision_ic_pins: Optional[Sequence[Any]],
    all_ic_elements: Optional[Sequence[DetectedElement]] = None,
    *,
    clean_bin: Optional[np.ndarray] = None,
    _snap_cache: Optional[_SnapCache] = None,
) -> List[Any]:
    """
    Spatially associate NN `ic_pin` (class 24) detections to a single `ic`/`opamp`
    element's snapped rectangular frame OR fitted op-amp triangle edges (all 3 edges,
    including slanted hypotenuse pins inside the rectangular bbox!), with iterative
    collinear wing expansion for wide/tall DIPs, Voronoi ownership across multiple ICs,
    and deduplication of overlapping pin detections (< 8px).
    """
    if not vision_ic_pins:
        return []
    work_frame = tuple(int(v) for v in frame)
    ctype = element.comp_type

    # 1. Snap rectangular DIP frame FIRST when ink walls confirm a valid IC box
    valid_rect_frame = False
    if ctype == "ic" and clean_bin is not None:
        cand_snap, cand_valid = _snap_ic_frame_cached(clean_bin, work_frame, _snap_cache)
        if cand_valid:
            work_frame = cand_snap
            valid_rect_frame = True

    # 2. Fit op-amp triangle geometry FIRST so slanted-edge pins inside the rectangular bbox
    #    (which can be >100px from the rectangle border!) measure ~0..20px to the triangle wall.
    tri_verts: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None
    is_tri_el = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
    if is_tri_el:
        if clean_bin is not None:
            fitted = _fit_opamp_triangle_geom(clean_bin, work_frame)
            if fitted is not None and len(fitted) >= 5 and float(fitted[4]) >= 0.40:
                tri_verts = (fitted[0], fitted[1], fitted[2])
        if tri_verts is None:
            va_c, vb_c, vap_c, _ = _canonical_opamp_triangle_for_bbox(
                work_frame,
                apex_dir=(element.annotations or {}).get("apex_dir"),
                rotation=element.rotation,
            )
            tri_verts = (va_c, vb_c, vap_c)

    fx, fy, fw, fh = work_frame
    max_dim = float(max(fw, fh))
    min_dim = float(min(fw, fh))
    # When a 4-walled rectangular DIP frame is already ink-validated (e.g. Pioneer HA1137,
    # Yamaha LA3311/IC201), keep perimeter matching tight so stray exterior wires/badges
    # 150px outside the package are NEVER pulled into the IC!
    # For un-snapped / circled-badge / triangular ICs (e.g. Toshiba Q103/Q201/Q401/Q301),
    # scale smoothly with IC size so badges on wings/hypotenuses associate cleanly.
    if valid_rect_frame:
        pad = max(24.0, min(42.0, 0.14 * min_dim + 12.0))
        max_perim_dist = max(24.0, min(38.0, 0.18 * min_dim + 10.0))
    else:
        pad = max(32.0, min(220.0, 0.24 * max_dim))
        max_perim_dist = max(36.0, min(155.0, max(0.30 * min_dim + 18.0, 0.16 * max_dim)))

    other_bboxes = [
        o.bbox
        for o in (all_ic_elements or ())
        if o is not element and o.comp_type in ("ic", "opamp", "opamp2")
    ]

    def _dist_to_self(px: float, py: float, cur_frame: Tuple[int, int, int, int]) -> float:
        d_rect = _point_to_bbox_edge_dist(px, py, cur_frame)
        if tri_verts is not None:
            d_tri = _point_to_triangle_edge_dist(px, py, tri_verts[0], tri_verts[1], tri_verts[2])
            return min(d_rect, d_tri)
        return d_rect

    def _owned_by_other(px: float, py: float, d_self: float) -> bool:
        if not other_bboxes:
            return False
        d_other = min(_point_to_bbox_edge_dist(px, py, ob) for ob in other_bboxes)
        return (d_other + 2.0) < d_self

    cands: List[Tuple[float, float, float, Any]] = []
    chosen_ids: Set[int] = set()
    for det in vision_ic_pins:
        px, py, _, _, _, conf = _extract_nn_pin_keypoints(det)
        if not (fx - pad <= px <= fx + fw + pad and fy - pad <= py <= fy + fh + pad):
            continue
        d_self = _dist_to_self(px, py, work_frame)
        if d_self > max_perim_dist:
            continue
        if _owned_by_other(px, py, d_self):
            continue
        cands.append((conf, px, py, det))
        chosen_ids.add(id(det))

    # 3. Iterative collinear wing expansion ONLY for un-snapped rectangular DIPs (where
    #    circled badges broke the ink frame walls, e.g. Toshiba Q103/Q201): absorb aligned
    #    perimeter NN pins continuing the same top/bottom rows or left/right columns!
    if ctype == "ic" and (not valid_rect_frame) and len(cands) >= 2:
        for _ in range(2):
            cur_xs = [p[1] for p in cands]
            cur_ys = [p[2] for p in cands]
            ex0 = min(float(fx), min(cur_xs))
            ex1 = max(float(fx + fw), max(cur_xs))
            ey0 = min(float(fy), min(cur_ys))
            ey1 = max(float(fy + fh), max(cur_ys))
            exp_frame = (int(round(ex0)), int(round(ey0)), max(1, int(round(ex1 - ex0))), max(1, int(round(ey1 - ey0))))
            # Estimate pin pitch along dominant axis for collinear continuation
            s_xs = sorted(cur_xs)
            s_ys = sorted(cur_ys)
            dx_diffs = [s_xs[i + 1] - s_xs[i] for i in range(len(s_xs) - 1) if s_xs[i + 1] - s_xs[i] >= 12.0]
            dy_diffs = [s_ys[i + 1] - s_ys[i] for i in range(len(s_ys) - 1) if s_ys[i + 1] - s_ys[i] >= 12.0]
            pitch_x = float(np.median(dx_diffs)) if dx_diffs else max(28.0, fw * 0.14)
            pitch_y = float(np.median(dy_diffs)) if dy_diffs else max(28.0, fh * 0.14)
            wing_x = min(220.0, max(48.0, 1.55 * pitch_x))
            wing_y = min(220.0, max(48.0, 1.55 * pitch_y))
            added_any = False
            for det in vision_ic_pins:
                if id(det) in chosen_ids:
                    continue
                px, py, _, _, _, conf = _extract_nn_pin_keypoints(det)
                if not (ex0 - wing_x <= px <= ex1 + wing_x and ey0 - wing_y <= py <= ey1 + wing_y):
                    continue
                # Must align cleanly with top/bottom rail OR left/right rail of expanded frame
                on_tb_wing = (
                    (abs(py - ey0) <= max(24.0, 0.12 * fh) or abs(py - ey1) <= max(24.0, 0.12 * fh))
                    and (ex0 - wing_x <= px <= ex1 + wing_x)
                )
                on_lr_wing = (
                    (abs(px - ex0) <= max(24.0, 0.12 * fw) or abs(px - ex1) <= max(24.0, 0.12 * fw))
                    and (ey0 - wing_y <= py <= ey1 + wing_y)
                )
                # Also absorb L/R side column badges sitting just outside ex0/ex1 vertically within [ey0..ey1],
                # requiring >=2 collinear column peers whenever extending past ex0-24 / ex1+24 so a lone
                # stray exterior pin FP (e.g. 200px left of Q201) is NEVER absorbed!
                on_side_col = False
                if ey0 + 10.0 <= py <= ey1 - 10.0 and (
                    (ex0 - wing_x <= px <= ex0 + 24.0) or (ex1 - 24.0 <= px <= ex1 + wing_x)
                ):
                    if ex0 - 24.0 <= px <= ex1 + 24.0:
                        on_side_col = True
                    else:
                        col_peers = sum(
                            1
                            for od in vision_ic_pins
                            for opx, opy, _, _, _, _ in (_extract_nn_pin_keypoints(od),)
                            if abs(opx - px) <= 32.0 and (ey0 - 24.0 <= opy <= ey1 + 24.0)
                        )
                        on_side_col = col_peers >= 2
                if not (on_tb_wing or on_lr_wing or on_side_col):
                    continue
                d_self = _point_to_bbox_edge_dist(px, py, exp_frame)
                if _owned_by_other(px, py, d_self):
                    continue
                cands.append((conf, px, py, det))
                chosen_ids.add(id(det))
                added_any = True
            if not added_any:
                break

    cands.sort(key=lambda it: it[0], reverse=True)
    kept: List[Any] = []
    kept_pts: List[Tuple[float, float]] = []
    dedupe_r = _spx("ic_pin_dedupe_r")
    dedupe_r2 = dedupe_r * dedupe_r
    for conf, px, py, det in cands:
        if any((px - ax) ** 2 + (py - ay) ** 2 < dedupe_r2 for ax, ay in kept_pts):
            continue
        kept_pts.append((px, py))
        kept.append(det)
    return kept


def _detect_nn_pin_circular_badge(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    px: float,
    py: float,
    ibbox: Tuple[int, int, int, int],
    *,
    forced_radius: Optional[float] = None,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """
    Inspect an NN `ic_pin` bbox to detect whether it encloses a Toshiba-style circled
    pin badge (`①..⑱`). Requires strong full-ring coverage across ALL 4 quadrants AND
    an un-filled bright interior moat so plain DIP wall+wire+digit leads (e.g. LA3311,
    HA1137, TA7136P) NEVER false-positive as circled badges!
    Returns `(is_badge, badge_radius, masked_interior_crop)`.
    """
    ih, iw = gray.shape[:2]
    ibx, iby, ibw, ibh = ibbox
    d_min = float(min(ibw, ibh))
    d_max = float(max(ibw, ibh))
    if forced_radius is None:
        if d_min < 16.0 or d_max / max(1.0, d_min) > 1.65:
            return False, 0.0, None
        # Dense 10-step radius grid so thin 2-3px circle rings on huge r=45..55px Toshiba
        # badges never fall between coarse radius samples!
        cand_radii = [max(7.5, float(frac) * d_min) for frac in np.linspace(0.37, 0.55, 10)]
        pad = int(math.ceil(0.65 * d_max)) + 4
    else:
        cand_radii = [max(7.5, float(forced_radius) * f) for f in (0.90, 0.95, 1.0, 1.05, 1.10)]
        pad = int(math.ceil(1.35 * float(forced_radius))) + 4

    rx0, ry0 = max(0, int(round(px)) - pad), max(0, int(round(py)) - pad)
    rx1, ry1 = min(iw, int(round(px)) + pad + 1), min(ih, int(round(py)) + pad + 1)
    if rx1 - rx0 < 12 or ry1 - ry0 < 12:
        return False, 0.0, None

    roi_b = (clean_bin[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    ref_d = float(forced_radius) if forced_radius is not None else d_min
    dil_k = max(3, min(7, int(round(0.08 * ref_d)) | 1))
    roi_dil = cv2.dilate(roi_b, np.ones((dil_k, dil_k), dtype=np.uint8))
    lcx, lcy = px - rx0, py - ry0
    rh, rw = roi_dil.shape[:2]

    best_cov = 0.0
    best_qmin = 0.0
    best_r = float(forced_radius) if forced_radius is not None else (0.5 * d_min)
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    for r_c in cand_radii:
        xs = np.round(lcx + r_c * cos_a).astype(np.int32)
        ys = np.round(lcy + r_c * sin_a).astype(np.int32)
        valid = (xs >= 0) & (xs < rw) & (ys >= 0) & (ys < rh)
        if int(valid.sum()) < 20:
            continue
        hits = np.zeros(24, dtype=np.float32)
        hits[valid] = (roi_dil[ys[valid], xs[valid]] > 0).astype(np.float32)
        cov = float(hits[valid].mean())
        q_covs = [float(hits[q * 6 : (q + 1) * 6].mean()) for q in range(4)]
        q_min = min(q_covs)
        if cov > best_cov:
            best_cov = cov
            best_qmin = q_min
            best_r = r_c

    # Smooth badge-scale factor in [0, 1] replacing hard pixel radius cliffs:
    # compact rings require tighter coverage; larger circled badges tolerate thinner stroke/rim gaps.
    r_t = max(0.0, min(1.0, (best_r - 12.0) / 14.0))
    if forced_radius is not None:
        min_cov_req, min_quad_req = 0.54, 0.30
    else:
        min_cov_req = 0.78 - 0.10 * r_t
        min_quad_req = 0.50 - 0.17 * r_t
    if best_cov < min_cov_req or best_qmin < min_quad_req:
        return False, 0.0, None

    # Verify bright hollow interior moat (rejects solid black junction dots & straight walls slicing through!)
    r_in = max(4, int(round(best_r * 0.72)))
    iy0, iy1 = max(0, int(round(py)) - r_in), min(ih, int(round(py)) + r_in + 1)
    ix0, ix1 = max(0, int(round(px)) - r_in), min(iw, int(round(px)) + r_in + 1)
    patch = gray[iy0:iy1, ix0:ix1]
    if patch.size == 0 or float(np.percentile(patch, 75)) < 165.0:
        return False, 0.0, None
    # On un-forced compact checks, verify the inner annulus (0.70*R) is predominantly bright paper
    # rather than a straight IC frame wall + perpendicular wire running straight through `(px, py)`.
    if forced_radius is None and r_t < 0.85:
        ann_r = 0.70 * best_r
        axs = np.round(lcx + ann_r * cos_a).astype(np.int32)
        ays = np.round(lcy + ann_r * sin_a).astype(np.int32)
        aval = (axs >= 0) & (axs < rw) & (ays >= 0) & (ays < rh)
        if int(aval.sum()) >= 16:
            ann_ink = float((roi_b[ays[aval], axs[aval]] > 0).mean())
            if ann_ink > (0.34 + 0.14 * r_t):
                return False, 0.0, None

    # Build clean circular-masked crop (smoothly widens from 0.80*R to 0.85*R on larger badges so
    # leading '1' in two-digit badges is never clipped; white paper outside for strip_borders=False OCR)
    r_crop = int(math.ceil(best_r)) + 2
    cy0, cy1 = max(0, int(round(py)) - r_crop), min(ih, int(round(py)) + r_crop + 1)
    cx0, cx1 = max(0, int(round(px)) - r_crop), min(iw, int(round(px)) + r_crop + 1)
    raw_c = gray[cy0:cy1, cx0:cx1].copy()
    outer_r = round(float(max(7.0, best_r + 1.5 + 1.0 * r_t)), 1)
    if raw_c.size == 0:
        return True, outer_r, None
    yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
    r_mask = max(4.0, best_r * (0.80 + 0.05 * r_t))
    outside = ((xx - px) ** 2 + (yy - py) ** 2) > (r_mask * r_mask)
    raw_c[outside] = 255
    return True, outer_r, raw_c


def _verify_nn_pin_exit_wire(
    ink_u8: np.ndarray,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
    side: str,
    badge_radius: float,
) -> Tuple[bool, float, float]:
    """
    Verify exiting wire ink at/beyond an NN `ic_pin` `exit` keypoint along `side`.
    Returns `(connected, port_x, port_y)` clamped within image bounds.
    """
    ih, iw = ink_u8.shape[:2]
    dx_out = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
    dy_out = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)

    if badge_radius > 0.0:
        if ex is not None and ey is not None:
            ix_e = max(0, min(iw - 1, int(round(ex))))
            iy_e = max(0, min(ih - 1, int(round(ey))))
            # Check black wire ink directly around the NN `exit` keypoint + short outward run
            win = ink_u8[max(0, iy_e - 3) : min(ih, iy_e + 4), max(0, ix_e - 3) : min(iw, ix_e + 4)]
            if win.size > 0 and int(win.sum()) >= 2:
                # Verify outward continuity past exit point (8..18px along `side`)
                if side in ("L", "R"):
                    xa = max(0, ix_e - 14) if side == "L" else min(iw, ix_e)
                    xb = max(0, ix_e + 1) if side == "L" else min(iw, ix_e + 15)
                    ya, yb = max(0, iy_e - 5), min(ih, iy_e + 6)
                    if xb - xa >= 5 and yb > ya:
                        row_r = ink_u8[ya:yb, xa:xb].mean(axis=1)
                        bi = int(np.argmax(row_r))
                        if float(row_r[bi]) >= 0.45:
                            return True, float(ix_e), float(ya + bi)
                else:
                    ya = max(0, iy_e - 14) if side == "T" else min(ih, iy_e)
                    yb = max(0, iy_e + 1) if side == "T" else min(ih, iy_e + 15)
                    xa, xb = max(0, ix_e - 5), min(iw, ix_e + 6)
                    if yb - ya >= 5 and xb > xa:
                        col_r = ink_u8[ya:yb, xa:xb].mean(axis=0)
                        bi = int(np.argmax(col_r))
                        if float(col_r[bi]) >= 0.45:
                            return True, float(xa + bi), float(iy_e)
        _, conn, wpx, wpy = _probe_circled_badge_exit_wire(ink_u8, px, py, badge_radius, [side])
        if conn:
            return True, wpx, wpy
        nom_off = badge_radius + 5.0
        fx = float(ex) if ex is not None else (px + dx_out * nom_off)
        fy = float(ey) if ey is not None else (py + dy_out * nom_off)
        return False, max(0.0, min(float(iw - 1), fx)), max(0.0, min(float(ih - 1), fy))

    # Plain lead (non-badge): probe outward past wall contact `(px, py)` / `exit` `(ex, ey)`
    base_x = float(ex) if ex is not None else (px + dx_out * 6.0)
    base_y = float(ey) if ey is not None else (py + dy_out * 6.0)
    start_x = int(round(px + dx_out * 3.0))
    start_y = int(round(py + dy_out * 3.0))
    end_x = int(round(px + dx_out * 18.0))
    end_y = int(round(py + dy_out * 18.0))

    if side in ("L", "R"):
        xa, xb = max(0, min(start_x, end_x)), min(iw, max(start_x, end_x) + 1)
        cy_ref = int(round(base_y))
        ya, yb = max(0, cy_ref - 6), min(ih, cy_ref + 7)
        if xb - xa >= 5 and yb > ya:
            strip = ink_u8[ya:yb, xa:xb]
            row_r = strip.mean(axis=1)
            bi = int(np.argmax(row_r))
            if float(row_r[bi]) >= 0.45:
                port_x = max(0.0, min(float(iw - 1), base_x if abs(base_x - px) >= 4.0 else (px + dx_out * 8.0)))
                return True, port_x, float(ya + bi)
    else:
        ya, yb = max(0, min(start_y, end_y)), min(ih, max(start_y, end_y) + 1)
        cx_ref = int(round(base_x))
        xa, xb = max(0, cx_ref - 6), min(iw, cx_ref + 7)
        if yb - ya >= 5 and xb > xa:
            strip = ink_u8[ya:yb, xa:xb]
            col_r = strip.mean(axis=0)
            bi = int(np.argmax(col_r))
            if float(col_r[bi]) >= 0.45:
                port_y = max(0.0, min(float(ih - 1), base_y if abs(base_y - py) >= 4.0 else (py + dy_out * 8.0)))
                return True, float(xa + bi), port_y

    return (
        False,
        max(0.0, min(float(iw - 1), base_x)),
        max(0.0, min(float(ih - 1), base_y)),
    )


def _mask_exterior_alpha_text_for_ic(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    tokens: Sequence[AnnotatedTextToken],
) -> np.ndarray:
    """
    Mask exterior alpha-containing OCR text tokens (e.g. '35k', '1.9V', '5.6V', 'R28')
    near an IC perimeter before probing perimeter leads, while preserving all long (>=34px)
    straight wires.
    """
    if not tokens:
        return clean_bin
    ih, iw = clean_bin.shape[:2]
    fx_m, fy_m, fw_m, fh_m = frame
    ext_alpha_toks = []
    for tok in tokens:
        if not any(ch.isalpha() for ch in (tok.text or "")):
            continue
        tx_t, ty_t, tw_t, th_t = tok.bbox
        if (
            tx_t + tw_t < fx_m - 36
            or tx_t > fx_m + fw_m + 36
            or ty_t + th_t < fy_m - 36
            or ty_t > fy_m + fh_m + 36
        ):
            continue
        if fx_m + 4 <= tok.cx <= fx_m + fw_m - 4 and fy_m + 4 <= tok.cy <= fy_m + fh_m - 4:
            continue
        ext_alpha_toks.append((tx_t, ty_t, tw_t, th_t))
    if not ext_alpha_toks:
        return clean_bin
    lead_bin = clean_bin.copy()
    rx0_m = max(0, fx_m - 44)
    ry0_m = max(0, fy_m - 44)
    rx1_m = min(iw, fx_m + fw_m + 44)
    ry1_m = min(ih, fy_m + fh_m + 44)
    roi_m = (clean_bin[ry0_m:ry1_m, rx0_m:rx1_m] > 0).astype(np.uint8) * 255
    h_prot = cv2.morphologyEx(roi_m, cv2.MORPH_OPEN, np.ones((1, 34), np.uint8))
    v_prot = cv2.morphologyEx(roi_m, cv2.MORPH_OPEN, np.ones((34, 1), np.uint8))
    prot_w = cv2.bitwise_or(h_prot, v_prot)
    for tx_t, ty_t, tw_t, th_t in ext_alpha_toks:
        mx0 = max(rx0_m, int(tx_t) - 1)
        my0 = max(ry0_m, int(ty_t) - 1)
        mx1 = min(rx1_m, int(tx_t + tw_t) + 1)
        my1 = min(ih, min(ry1_m, int(ty_t + th_t) + 1))
        if mx1 > mx0 and my1 > my0:
            sub_prot = prot_w[my0 - ry0_m : my1 - ry0_m, mx0 - rx0_m : mx1 - rx0_m]
            patch = lead_bin[my0:my1, mx0:mx1]
            patch[sub_prot == 0] = 0
    return lead_bin


def _reverify_dip_unconnected_leads(
    clean_bin: np.ndarray,
    leads: Sequence[Dict[str, Any]],
) -> None:
    """Re-verify wire stubs right outside any DIP lead currently marked unconnected."""
    ih, iw = clean_bin.shape[:2]
    ink_bin = (clean_bin > 0).astype(np.uint8)
    for ld in leads:
        if ld.get("connected"):
            continue
        sd = ld["side"]
        lx_i, ly_i = int(round(ld["x"])), int(round(ld["y"]))
        if sd in ("T", "B"):
            ya = max(0, ly_i - 16) if sd == "T" else min(ih, ly_i + 3)
            yb = max(0, ly_i - 3) if sd == "T" else min(ih, ly_i + 16)
            xa, xb = max(0, lx_i - 18), min(iw, lx_i + 19)
            if yb - ya >= 8 and xb > xa:
                col_r = ink_bin[ya:yb, xa:xb].mean(axis=0)
                best_c = int(np.argmax(col_r))
                if float(col_r[best_c]) >= 0.85:
                    ld["x"] = round(float(xa + best_c), 1)
                    ld["connected"] = True
        else:
            xa = max(0, lx_i - 16) if sd == "L" else min(iw, lx_i + 3)
            xb = max(0, lx_i - 3) if sd == "L" else min(iw, lx_i + 16)
            ya, yb = max(0, ly_i - 18), min(ih, ly_i + 19)
            if xb - xa >= 8 and yb > ya:
                row_r = ink_bin[ya:yb, xa:xb].mean(axis=1)
                best_r = int(np.argmax(row_r))
                if float(row_r[best_r]) >= 0.85:
                    ld["y"] = round(float(ya + best_r), 1)
                    ld["connected"] = True


def _nn_dip_needs_hybrid_completion(
    leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> bool:
    """
    Determine whether a plain (non-badge) DIP IC's NN pin set is clearly incomplete or
    asymmetric (e.g. Q5 HA1137 3/16, Pioneer Q4 8/16, IC102 LA3311 13/16, IC201 19/20,
    or Q6 TA7061AP 6/7) and needs verified perimeter/interior wire-lead completion.
    """
    fx, fy, fw, fh = frame
    t_lds = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: float(d["x"]))
    b_lds = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: float(d["x"]))
    l_lds = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: float(d["y"]))
    r_lds = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: float(d["y"]))

    aspect = float(max(fw, fh)) / float(max(1, min(fw, fh)))
    if fw >= fh and aspect >= 1.8:
        if len(t_lds) != len(b_lds):
            return True
        if min(len(t_lds), len(b_lds)) < 4:
            return True
        for row in (t_lds, b_lds):
            xs = [float(d["x"]) for d in row]
            diffs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1) if xs[i + 1] - xs[i] > 6.0]
            if diffs:
                med_p = float(np.median(diffs))
                if max(diffs) > 1.65 * med_p:
                    return True
                # Missing outer end pins (large blank span from wall corner to first/last pin)
                if (xs[0] - float(fx)) > 1.55 * med_p or (float(fx + fw) - xs[-1]) > 1.55 * med_p:
                    return True
        return False
    if fh > fw and aspect >= 1.8:
        if len(l_lds) != len(r_lds):
            return True
        if min(len(l_lds), len(r_lds)) < 4:
            return True
        for col in (l_lds, r_lds):
            ys = [float(d["y"]) for d in col]
            diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1) if ys[i + 1] - ys[i] > 6.0]
            if diffs:
                med_p = float(np.median(diffs))
                if max(diffs) > 1.65 * med_p:
                    return True
                if (ys[0] - float(fy)) > 1.55 * med_p or (float(fy + fh) - ys[-1]) > 1.55 * med_p:
                    return True
        return False
    # Compact 4-sided rectangular IC (e.g. TA7061AP, HA1201): allow hybrid check when < 8 pins
    return len(leads) < 8


@dataclass
class _NNPinCtx:
    """Shared inputs for NN `ic_pin` lead extraction on one IC/op-amp."""

    gray: np.ndarray
    clean_bin: np.ndarray
    element: DetectedElement
    ink_u8: np.ndarray
    max_p: int
    ih: int
    iw: int
    work_frame: Tuple[int, int, int, int]
    valid_rect_frame: bool
    fx0: int
    fy0: int
    fw: int
    fh: int

    @property
    def fx1(self) -> int:
        return self.fx0 + self.fw

    @property
    def fy1(self) -> int:
        return self.fy0 + self.fh

    @property
    def fcx(self) -> float:
        return self.fx0 + 0.5 * self.fw

    @property
    def fcy(self) -> float:
        return self.fy0 + 0.5 * self.fh


def _is_triangle_like(element: DetectedElement) -> bool:
    """True for op-amps and ICs annotated with a triangular outline."""
    return element.comp_type in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"


def _make_nn_pin_ctx(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    snap_bbox: bool,
    snap_cache: Optional[_SnapCache] = None,
) -> _NNPinCtx:
    """
    Build the NN extraction context. A snapped DIP frame is adopted only when
    `has_valid_ic_frame` confirms all drawn walls (never on badge/triangle ICs).
    """
    ih, iw = gray.shape[:2]
    ctype = element.comp_type
    valid_rect_frame = False
    if ctype == "ic" and snap_bbox and not _is_triangle_like(element):
        cand_snap, cand_valid = _snap_ic_frame_cached(clean_bin, frame, snap_cache)
        if cand_valid:
            work_frame = cand_snap
            valid_rect_frame = True
        else:
            work_frame = frame
            valid_rect_frame = has_valid_ic_frame(clean_bin, frame)
    else:
        work_frame = frame
    fx0, fy0, fw, fh = [int(v) for v in work_frame]
    return _NNPinCtx(
        gray=gray,
        clean_bin=clean_bin,
        element=element,
        ink_u8=(clean_bin > 0).astype(np.uint8),
        max_p=14 if ctype in ("opamp", "opamp2") else 40,
        ih=ih,
        iw=iw,
        work_frame=work_frame,
        valid_rect_frame=valid_rect_frame,
        fx0=fx0,
        fy0=fy0,
        fw=fw,
        fh=fh,
    )


def _nn_pin_side(
    ctx: _NNPinCtx,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
) -> str:
    """Pin side from the NN (pin -> exit) keypoint vector, else from position relative to frame center."""
    if ex is not None and ey is not None:
        edx, edy = ex - px, ey - py
        if abs(edx) >= abs(edy):
            return "R" if edx > 0.0 else "L"
        return "B" if edy > 0.0 else "T"
    ndx = (px - ctx.fcx) / max(1.0, 0.5 * ctx.fw)
    ndy = (py - ctx.fcy) / max(1.0, 0.5 * ctx.fh)
    if abs(ndx) >= abs(ndy):
        return "L" if ndx < 0.0 else "R"
    return "T" if ndy < 0.0 else "B"


def _parse_nn_pin_leads(
    ctx: _NNPinCtx,
    assoc_pins: Sequence[Any],
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]]]:
    """Convert NN detections into lead dicts (side, exit-wire check, badge radius) plus raw metadata."""
    fx0, fy0, fx1, fy1, fw, fh = ctx.fx0, ctx.fy0, ctx.fx1, ctx.fy1, ctx.fw, ctx.fh
    ink_u8 = ctx.ink_u8
    is_tri_el_init = _is_triangle_like(ctx.element)
    parsed: List[Dict[str, Any]] = []
    raw_meta: List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]] = []

    for det in assoc_pins:
        px, py, ex, ey, ibbox, conf = _extract_nn_pin_keypoints(det)
        side = _nn_pin_side(ctx, px, py, ex, ey)

        is_badge, badge_r, badge_crop = _detect_nn_pin_circular_badge(ctx.gray, ctx.clean_bin, px, py, ibbox)
        connected, port_x, port_y = _verify_nn_pin_exit_wire(
            ink_u8, px, py, ex, ey, side, badge_r if is_badge else 0.0
        )

        # On validated rectangular ICs (non-badge): drop deep-interior stroke hallucinations
        # and snap slightly-inset wall pins onto the drawn wall to re-verify their exit wire.
        if ctx.valid_rect_frame and not is_badge and not is_tri_el_init:
            wall_inward = {
                "T": py - float(fy0),
                "B": float(fy1) - py,
                "L": px - float(fx0),
                "R": float(fx1) - px,
            }[side]
            max_inward = max(18.0, min(26.0, 0.20 * float(min(fw, fh))))
            if wall_inward > max_inward:
                continue
            if (not connected) and 2.5 <= wall_inward <= max_inward:
                px_w = float(fx0) if side == "L" else (float(fx1) if side == "R" else px)
                py_w = float(fy0) if side == "T" else (float(fy1) if side == "B" else py)
                conn_w, wpx, wpy = _verify_nn_pin_exit_wire(ink_u8, px_w, py_w, None, None, side, 0.0)
                if conn_w:
                    px, py = px_w, py_w
                    connected, port_x, port_y = True, wpx, wpy

        lead: Dict[str, Any] = {
            "side": side,
            "x": round(float(px), 1),
            "y": round(float(py), 1),
            "port_x": round(float(port_x), 1),
            "port_y": round(float(port_y), 1),
            "connected": bool(connected),
            "pin": "",
            "ocr_pin": None,
            "source": "nn",
            "nn_conf": round(float(conf), 4),
        }
        if is_badge and badge_r > 0.0:
            lead["badge_radius"] = float(badge_r)
        parsed.append(lead)
        raw_meta.append((px, py, ex, ey, ibbox, badge_crop))
    return parsed, raw_meta


def _match_nn_pins_to_circles(
    parsed: Sequence[Dict[str, Any]],
    loc_circles: Sequence[Tuple[float, float, float, np.ndarray]],
    match_tol_c: float,
) -> Dict[int, float]:
    """Map circle index -> best NN confidence among NN pins within `match_tol_c`."""
    nn_best_c: Dict[int, float] = {}
    for ld in parsed:
        lx_c, ly_c = float(ld["x"]), float(ld["y"])
        bi_c, bd_c = None, match_tol_c
        for ci, cc in enumerate(loc_circles):
            dc = math.hypot(lx_c - cc[0], ly_c - cc[1])
            if dc <= bd_c:
                bd_c, bi_c = dc, ci
        if bi_c is not None:
            nn_best_c[bi_c] = max(nn_best_c.get(bi_c, 0.0), float(ld.get("nn_conf", 0.0)))
    return nn_best_c


def _nn_badge_entry(
    fsd_r: str,
    gx: float,
    gy: float,
    gr: float,
    wpx_r: float,
    wpy_r: float,
    rel_r: float,
    c_ok: bool,
    ci: int,
    pv: Optional[int],
    nn_best_c: Dict[int, float],
) -> Dict[str, Any]:
    """Lead dict for a refined NN circled badge."""
    ent_r: Dict[str, Any] = {
        "side": fsd_r, "x": round(gx, 1), "y": round(gy, 1),
        "port_x": round(wpx_r, 1), "port_y": round(wpy_r, 1),
        "badge_radius": round(gr, 1),
        "rel_pos": round(float(max(0.0, min(1.0, rel_r))), 4),
        "connected": bool(c_ok),
        "nn_conf": round(float(nn_best_c.get(ci, 0.5)), 4),
    }
    if pv is not None:
        ent_r["ocr_pin"] = int(pv)
        ent_r["pin"] = str(int(pv))
        ent_r["source"] = "nn_ocr" if ci in nn_best_c else "ocr"
    return ent_r


def _nn_tri_badge_leads(
    ctx: _NNPinCtx,
    loc_circles: Sequence[Tuple[float, float, float, np.ndarray]],
    c_ocr: Sequence[Optional[int]],
    nn_best_c: Dict[int, float],
    rm_c: float,
) -> Optional[Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], _TriInfo, bool]]:
    """Rebuild a left/right-pointing triangular circled-badge IC from refined circles (None if not fitted)."""
    iw, ih = ctx.iw, ctx.ih
    ex0_t = max(0, int(min(ctx.fx0, min(c[0] - c[2] for c in loc_circles))) - 6)
    ey0_t = max(0, int(min(ctx.fy0, min(c[1] - c[2] for c in loc_circles))) - 6)
    ex1_t = min(iw - 1, int(max(ctx.fx1, max(c[0] + c[2] for c in loc_circles))) + 6)
    ey1_t = min(ih - 1, int(max(ctx.fy1, max(c[1] + c[2] for c in loc_circles))) + 6)
    va_t, vb_t, vap_t, ap_t, _, _, fok_t = _fit_opamp_triangle_geom(
        ctx.clean_bin, (ex0_t, ey0_t, ex1_t - ex0_t, ey1_t - ey0_t)
    )
    if not fok_t or ap_t not in ("R", "L"):
        return None
    tri_ref = (va_t, vb_t, vap_t, ap_t)
    tx0_r = max(0, int(round(min(va_t[0], vb_t[0], vap_t[0]))))
    ty0_r = max(0, int(round(min(va_t[1], vb_t[1], vap_t[1]))))
    tx1_r = min(iw - 1, int(round(max(va_t[0], vb_t[0], vap_t[0]))))
    ty1_r = min(ih - 1, int(round(max(va_t[1], vb_t[1], vap_t[1]))))
    ref_frame = (tx0_r, ty0_r, max(32, tx1_r - tx0_r), max(32, ty1_r - ty0_r))
    rec_leads: List[Dict[str, Any]] = []
    vt_r, vb_r = (va_t, vb_t) if va_t[1] <= vb_t[1] else (vb_t, va_t)
    bx_r, ax_r, ay_r = 0.5 * (vt_r[0] + vb_r[0]), vap_t[0], vap_t[1]
    bsd_r = "L" if ap_t == "R" else "R"
    asd_r = "R" if ap_t == "R" else "L"
    tw_r, th_r = max(1.0, abs(ax_r - bx_r)), max(1.0, abs(vb_r[1] - vt_r[1]))
    for ci, ((gx, gy, gr, _), pv) in enumerate(zip(loc_circles, c_ocr)):
        pref_r, gsd_r = _classify_lr_triangle_badge(gx, gy, bx_r, ax_r, ay_r, rm_c, tw_r, bsd_r, asd_r)
        esd_r, c_ok, wpx_r, wpy_r = _probe_circled_badge_exit_wire(ctx.ink_u8, gx, gy, gr, pref_r)
        fsd_r = esd_r if (gsd_r == asd_r or esd_r == gsd_r) else gsd_r
        rel_r = (gy - vt_r[1]) / th_r if fsd_r in ("L", "R") else (gx - min(bx_r, ax_r)) / tw_r
        rec_leads.append(_nn_badge_entry(fsd_r, gx, gy, gr, wpx_r, wpy_r, rel_r, c_ok, ci, pv, nn_best_c))
    return ref_frame, rec_leads, tri_ref, True


def _nn_rect_badge_leads(
    ctx: _NNPinCtx,
    loc_circles: Sequence[Tuple[float, float, float, np.ndarray]],
    c_ocr: Sequence[Optional[int]],
    nn_best_c: Dict[int, float],
    rm_c: float,
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], None, bool]:
    """Rebuild a rectangular circled-badge DIP IC (e.g. HA11211, uPC1161) from refined circles."""
    iw, ih = ctx.iw, ctx.ih
    xs_c = [c[0] for c in loc_circles]
    ys_c = [c[1] for c in loc_circles]
    mn_x, mx_x, mn_y, mx_y = min(xs_c), max(xs_c), min(ys_c), max(ys_c)
    fx0_r, fy0_r = max(0, int(round(mn_x))), max(0, int(round(mn_y)))
    fx1_r, fy1_r = min(iw - 1, int(round(mx_x))), min(ih - 1, int(round(mx_y)))
    fbw_r, fbh_r = max(32, fx1_r - fx0_r), max(32, fy1_r - fy0_r)
    rec_leads = []
    for ci, ((gx, gy, gr, _), pv) in enumerate(zip(loc_circles, c_ocr)):
        ds_r = {"L": abs(gx - mn_x), "R": abs(gx - mx_x), "T": abs(gy - mn_y), "B": abs(gy - mx_y)}
        ord_r = [k for k, _ in sorted(ds_r.items(), key=lambda kv: kv[1])]
        pref_r = (ord_r[0], ord_r[1]) if ds_r[ord_r[1]] <= rm_c * 1.4 else (ord_r[0],)
        esd_r, c_ok, wpx_r, wpy_r = _probe_circled_badge_exit_wire(ctx.ink_u8, gx, gy, gr, pref_r)
        fsd_r = esd_r if ds_r[esd_r] <= rm_c * 1.4 else ord_r[0]
        rel_r = (gx - fx0_r) / float(fbw_r) if fsd_r in ("T", "B") else (gy - fy0_r) / float(fbh_r)
        rec_leads.append(_nn_badge_entry(fsd_r, gx, gy, gr, wpx_r, wpy_r, rel_r, c_ok, ci, pv, nn_best_c))
    return (fx0_r, fy0_r, fbw_r, fbh_r), rec_leads, None, True


def _estimate_nn_pin_pitch(parsed: Sequence[Dict[str, Any]]) -> float:
    """Estimate median nearest-neighbor spacing between detected IC pin centers."""
    n = len(parsed)
    if n < 2:
        return 0.0
    pts = [(float(ld["x"]), float(ld["y"])) for ld in parsed]
    nn_dists: List[float] = []
    for i in range(n):
        best = min(
            math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            for j in range(n)
            if j != i
        )
        if best > 2.0:
            nn_dists.append(best)
    return float(np.median(nn_dists)) if nn_dists else 0.0


def _refine_large_nn_badges(
    ctx: _NNPinCtx,
    parsed: Sequence[Dict[str, Any]],
    med_r: float,
) -> Optional[Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], Optional[_TriInfo], bool]]:
    """
    For circled pin badges that are prominent relative to pin pitch & IC span, re-derive
    every badge from local white-circle components on the NN-established IC perimeter
    (exact centers/radii, exit wires, interior OCR) using purely `med_r`- and IC-span-relative
    dimensions (scale-invariant across DPIs).
    Returns a complete result, or None to continue with the NN badges as detected.
    """
    fx0, fy0, fx1, fy1 = ctx.fx0, ctx.fy0, ctx.fx1, ctx.fy1
    iw, ih = ctx.iw, ctx.ih
    min_ic_span = float(min(ctx.fw, ctx.fh))
    is_tri_like_init = _is_triangle_like(ctx.element)
    px_xs = [float(ld["x"]) for ld in parsed]
    px_ys = [float(ld["y"]) for ld in parsed]
    pad_b = int(round(max(med_r * 4.4, 0.35 * min_ic_span)))
    rx0_b = max(0, int(round(min(fx0, min(px_xs)))) - pad_b)
    ry0_b = max(0, int(round(min(fy0, min(px_ys)))) - pad_b)
    rx1_b = min(iw, int(round(max(fx1, max(px_xs)))) + pad_b)
    ry1_b = min(ih, int(round(max(fy1, max(px_ys)))) + pad_b)
    roi_g_b = ctx.gray[ry0_b:ry1_b, rx0_b:rx1_b]
    roi_b_b = (ctx.clean_bin[ry0_b:ry1_b, rx0_b:rx1_b] > 0).astype(np.uint8) * 255
    rh_b, rw_b = roi_b_b.shape[:2]
    if rh_b < max(32, int(round(med_r * 2.0))) or rw_b < max(32, int(round(med_r * 2.0))):
        return None
    md_dim = max(12, int(round(med_r * 1.25)))
    md_area = max(64, int(round(md_dim * md_dim * 0.36)))
    d_lo = max(10, int(round(med_r * 1.25)))
    d_hi = max(d_lo + 8, int(round(med_r * 2.75)))
    loc_circles = _find_white_circle_badges(
        roi_g_b, roi_b_b, rx0_b, ry0_b, md_dim, md_area, d_lo, d_hi
    )
    if len(loc_circles) < 3:
        return None

    # Keep radius-consistent circles lying on the NN-established IC hull
    rm_c = float(np.median([c[2] for c in loc_circles]))
    loc_circles = [c for c in loc_circles if abs(c[2] - rm_c) <= max(6.0, 0.30 * rm_c)]
    nn_min_x, nn_max_x = min(float(fx0), min(px_xs)), max(float(fx1), max(px_xs))
    nn_min_y, nn_max_y = min(float(fy0), min(px_ys)), max(float(fy1), max(px_ys))
    margin_c = max(rm_c * 2.70, 0.22 * min_ic_span)
    loc_circles = [
        c
        for c in loc_circles
        if (nn_min_x - margin_c <= c[0] <= nn_max_x + margin_c)
        and (nn_min_y - margin_c <= c[1] <= nn_max_y + margin_c)
    ]
    nn_best_c = _match_nn_pins_to_circles(parsed, loc_circles, max(12.0, 1.35 * rm_c))
    if len(nn_best_c) < 2:
        return None
    c_ocr = _recognize_isolated_pin_crops([c[3] for c in loc_circles], max_pin=ctx.max_p, strip_borders=False)
    if is_tri_like_init:
        return _nn_tri_badge_leads(ctx, loc_circles, c_ocr, nn_best_c, rm_c)
    return _nn_rect_badge_leads(ctx, loc_circles, c_ocr, nn_best_c, rm_c)


def _rescan_nn_badges_at_median_radius(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]],
    med_r: float,
) -> Tuple[List[int], List[np.ndarray]]:
    """
    Re-detect off-radius badges at `med_r` (recovering radius, crop and exit wire), re-probe
    unconnected triangle badges along geometric outward sides, and collect crops for OCR.
    """
    gray, ink_u8, ih, iw = ctx.gray, ctx.ink_u8, ctx.ih, ctx.iw
    badge_crop_indices: List[int] = []
    badge_crops: List[np.ndarray] = []
    for idx_ld, (ld, (px, py, ex, ey, ibbox, b_crop)) in enumerate(zip(parsed, raw_meta)):
        cur_r = float(ld.get("badge_radius", 0.0) or 0.0)
        if cur_r <= 0.0 or abs(cur_r - med_r) > max(8.0, 0.35 * med_r):
            ok2, r2, crop2 = _detect_nn_pin_circular_badge(
                gray, ctx.clean_bin, px, py, ibbox, forced_radius=med_r
            )
            if ok2 and r2 > 0.0:
                ld["badge_radius"] = float(r2)
                b_crop = crop2
                cur_r = float(r2)
            elif len(parsed) >= 4 and med_r >= max(12.0, 0.05 * float(min(ctx.fw, ctx.fh))):
                # Enforce uniform median badge radius for kissing-badge masking on multi-badge ICs
                ld["badge_radius"] = round(float(med_r), 1)
                cur_r = float(med_r)
                r_crop = int(math.ceil(med_r)) + 2
                cy0, cy1 = max(0, int(round(py)) - r_crop), min(ih, int(round(py)) + r_crop + 1)
                cx0, cx1 = max(0, int(round(px)) - r_crop), min(iw, int(round(px)) + r_crop + 1)
                raw_c = gray[cy0:cy1, cx0:cx1].copy()
                if raw_c.size > 0:
                    yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
                    outside = ((xx - px) ** 2 + (yy - py) ** 2) > ((med_r * 0.78) ** 2)
                    raw_c[outside] = 255
                    b_crop = raw_c
            if cur_r > 0.0:
                conn2, px2, py2 = _verify_nn_pin_exit_wire(ink_u8, px, py, ex, ey, ld["side"], cur_r)
                ld["connected"] = bool(conn2)
                ld["port_x"] = round(float(px2), 1)
                ld["port_y"] = round(float(py2), 1)
        # Triangular op-amps: an unconnected badge probes geometric outward sides
        # (never on rectangular DIP walls where an NC badge touches the frame line).
        eff_r = float(ld.get("badge_radius", 0.0) or 0.0)
        if eff_r > 0.0 and not ld["connected"] and _is_triangle_like(ctx.element):
            ndx = (px - ctx.fcx) / max(1.0, 0.5 * ctx.fw)
            ndy = (py - ctx.fcy) / max(1.0, 0.5 * ctx.fh)
            geom_order = (
                (["L" if ndx < 0 else "R", "T" if ndy < 0 else "B", "R" if ndx < 0 else "L", "B" if ndy < 0 else "T"])
                if abs(ndx) >= abs(ndy)
                else (["T" if ndy < 0 else "B", "L" if ndx < 0 else "R", "B" if ndy < 0 else "T", "R" if ndx < 0 else "L"])
            )
            probe_dirs = [ld["side"]] + [d for d in geom_order if d != ld["side"]]
            best_sd, conn_p, wpx, wpy = _probe_circled_badge_exit_wire(ink_u8, px, py, eff_r, probe_dirs)
            if conn_p:
                ld["side"] = best_sd
                ld["connected"] = True
                ld["port_x"] = round(float(wpx), 1)
                ld["port_y"] = round(float(wpy), 1)
        if b_crop is not None:
            badge_crop_indices.append(idx_ld)
            badge_crops.append(b_crop)
    return badge_crop_indices, badge_crops


def _enforce_rect_badge_outward_sides(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[Any, ...]],
    med_r: float,
) -> None:
    """On rectangular badge ICs, snap each badge's side to its nearest badge-hull wall and re-probe."""
    ink_u8, ih, iw = ctx.ink_u8, ctx.ih, ctx.iw
    b_xs = [float(ld["x"]) for ld in parsed]
    b_ys = [float(ld["y"]) for ld in parsed]
    b_min_x, b_max_x = min(b_xs), max(b_xs)
    b_min_y, b_max_y = min(b_ys), max(b_ys)
    if not ((b_max_x - b_min_x) >= 3.0 * med_r and (b_max_y - b_min_y) >= 2.5 * med_r):
        return
    margin_s = max(12.0, 0.55 * med_r)
    for ld, (px, py, ex, ey, _, _) in zip(parsed, raw_meta):
        d_t, d_b = abs(py - b_min_y), abs(b_max_y - py)
        d_l, d_r = abs(px - b_min_x), abs(b_max_x - px)
        min_tb, min_lr = min(d_t, d_b), min(d_l, d_r)
        geom_sd = None
        if min_tb + margin_s < min_lr:
            geom_sd = "T" if d_t <= d_b else "B"
        elif min_lr + margin_s < min_tb:
            geom_sd = "L" if d_l <= d_r else "R"
        if geom_sd is not None and geom_sd != ld["side"]:
            eff_r = float(ld.get("badge_radius", 0.0) or med_r)
            ld["side"] = geom_sd
            _, conn_g, wpx_g, wpy_g = _probe_circled_badge_exit_wire(
                ink_u8, px, py, eff_r, [geom_sd]
            )
            ld["connected"] = bool(conn_g)
            if conn_g:
                ld["port_x"] = round(float(wpx_g), 1)
                ld["port_y"] = round(float(wpy_g), 1)
            else:
                dx_g = -1.0 if geom_sd == "L" else (1.0 if geom_sd == "R" else 0.0)
                dy_g = -1.0 if geom_sd == "T" else (1.0 if geom_sd == "B" else 0.0)
                ld["port_x"] = round(max(0.0, min(float(iw - 1), px + dx_g * (eff_r + 5.0))), 1)
                ld["port_y"] = round(max(0.0, min(float(ih - 1), py + dy_g * (eff_r + 5.0))), 1)


def _align_tri_base_badges(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[Any, ...]],
    med_r: float,
) -> None:
    """Align triangular base-wall badges to the base outward normal when a wire exits there."""
    fitted_b = _fit_opamp_triangle_geom(ctx.clean_bin, ctx.work_frame)
    if not (fitted_b is not None and len(fitted_b) >= 5 and float(fitted_b[4]) >= 0.40):
        return
    va_b, vb_b, _, ap_b = fitted_b[0], fitted_b[1], fitted_b[2], fitted_b[3]
    base_sd_b = {"R": "L", "L": "R", "D": "T", "U": "B"}.get(ap_b)
    if base_sd_b not in ("L", "R"):
        return
    base_x_b = 0.5 * (va_b[0] + vb_b[0])
    y_lo_b, y_hi_b = min(va_b[1], vb_b[1]), max(va_b[1], vb_b[1])
    for ld, (px, py, _, _, _, _) in zip(parsed, raw_meta):
        if abs(px - base_x_b) <= max(16.0, 0.70 * med_r) and (y_lo_b + 0.3 * med_r) <= py <= (y_hi_b - 0.3 * med_r):
            if ld["side"] != base_sd_b:
                eff_r = float(ld.get("badge_radius", 0.0) or med_r)
                _, conn_g, wpx_g, wpy_g = _probe_circled_badge_exit_wire(
                    ctx.ink_u8, px, py, eff_r, [base_sd_b]
                )
                if conn_g:
                    ld["side"] = base_sd_b
                    ld["connected"] = True
                    ld["port_x"] = round(float(wpx_g), 1)
                    ld["port_y"] = round(float(wpy_g), 1)


def _dedup_nn_badges(parsed: List[Dict[str, Any]], med_r: float) -> List[Dict[str, Any]]:
    """Drop overlapping badge hits within `1.28 * med_r`, preferring connected, OCR'd, confident ones."""
    min_badge_sep = max(12.0, 1.28 * med_r)
    order_b = sorted(
        range(len(parsed)),
        key=lambda i: (
            int(bool(parsed[i].get("connected"))),
            int(parsed[i].get("ocr_pin") is not None),
            float(parsed[i].get("nn_conf", 0.0)),
        ),
        reverse=True,
    )
    kept_b: List[Dict[str, Any]] = []
    for i in order_b:
        ld = parsed[i]
        if any(
            math.hypot(float(ld["x"]) - float(k["x"]), float(ld["y"]) - float(k["y"])) < min_badge_sep
            for k in kept_b
        ):
            continue
        kept_b.append(ld)
    return kept_b


def _finalize_nn_badge_leads(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[Any, ...]],
    med_r: float,
) -> List[Dict[str, Any]]:
    """Radius rescan, outward-side enforcement, batch interior OCR and dedup for badge ICs."""
    badge_crop_indices, badge_crops = _rescan_nn_badges_at_median_radius(ctx, parsed, raw_meta, med_r)

    # Enforce true outward wall side whenever the NN exit keypoint tilted along an adjacent wall.
    is_tri_like = _is_triangle_like(ctx.element)
    if not is_tri_like and len(parsed) >= 4:
        _enforce_rect_badge_outward_sides(ctx, parsed, raw_meta, med_r)
    elif is_tri_like and len(parsed) >= 4:
        _align_tri_base_badges(ctx, parsed, raw_meta, med_r)

    # Batch-OCR clean circular-masked badge interiors (`strip_borders=False`)
    if badge_crops:
        b_preds = _recognize_isolated_pin_crops(badge_crops, max_pin=ctx.max_p, strip_borders=False)
        for idx_ld, pval in zip(badge_crop_indices, b_preds):
            if pval is not None:
                parsed[idx_ld]["ocr_pin"] = int(pval)
                parsed[idx_ld]["pin"] = str(int(pval))
                parsed[idx_ld]["source"] = "nn_ocr"

    return _dedup_nn_badges(parsed, med_r)


def _finalize_nn_plain_leads(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[Any, ...]],
) -> List[Dict[str, Any]]:
    """
    Plain (non-badge) IC/op-amp: clear lone spurious badge radii (re-verifying exit wires as
    plain wall leads) and drop near-duplicate NN hits on the same wall. `ocr_pin` stays None
    so downstream OCR / sequence fitting numbers the pins.
    """
    ink_u8 = ctx.ink_u8
    for ld, (px, py, ex, ey, _, _) in zip(parsed, raw_meta):
        if ld.pop("badge_radius", None) is not None:
            conn_p, px_p, py_p = _verify_nn_pin_exit_wire(ink_u8, px, py, ex, ey, ld["side"], 0.0)
            ld["connected"] = bool(conn_p)
            ld["port_x"] = round(float(px_p), 1)
            ld["port_y"] = round(float(py_p), 1)

    min_nn_sep = max(14.0, min(22.0, 0.16 * float(min(ctx.fw, ctx.fh))))
    order_nn = sorted(
        range(len(parsed)),
        key=lambda i: (int(bool(parsed[i].get("connected"))), float(parsed[i].get("nn_conf", 0.0))),
        reverse=True,
    )
    kept_nn: List[Dict[str, Any]] = []
    for i in order_nn:
        ld = parsed[i]
        sd_i = ld["side"]
        lx_i, ly_i = float(ld["x"]), float(ld["y"])
        is_dup = False
        for k in kept_nn:
            if k["side"] == sd_i:
                d_along = abs((lx_i - float(k["x"])) if sd_i in ("T", "B") else (ly_i - float(k["y"])))
                if d_along < min_nn_sep and math.hypot(lx_i - float(k["x"]), ly_i - float(k["y"])) < max(26.0, 1.8 * min_nn_sep):
                    is_dup = True
                    break
            elif math.hypot(lx_i - float(k["x"]), ly_i - float(k["y"])) < 12.0:
                is_dup = True
                break
        if not is_dup:
            kept_nn.append(ld)
    return kept_nn


def _nn_fallback_apex_dir(
    element: DetectedElement,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> str:
    """
    Apex direction when no triangle could be fitted: YOLO op-amp pose keypoints first, then
    the element's `apex_dir` annotation, then NN pin side counts, then element rotation.
    """
    ffw, ffh = final_frame[2], final_frame[3]
    ap_d: Optional[str] = None
    el_ports = element.ports or []
    p_out = next(
        (p for p in el_ports if str(p.get("name", "")).lower() == "out" and float(p.get("conf", 1.0)) >= 0.65),
        None,
    )
    p_ins = [
        p for p in el_ports
        if str(p.get("name", "")).lower() in ("in_pos", "in_neg") and float(p.get("conf", 1.0)) >= 0.65
    ]
    if p_out is not None and p_ins:
        in_mx = float(np.mean([float(p["x"]) for p in p_ins]))
        in_my = float(np.mean([float(p["y"]) for p in p_ins]))
        dx_k = float(p_out["x"]) - in_mx
        dy_k = float(p_out["y"]) - in_my
        if max(abs(dx_k), abs(dy_k)) >= 0.15 * float(min(ffw, ffh)):
            if abs(dx_k) >= abs(dy_k):
                ap_d = "R" if dx_k > 0.0 else "L"
            else:
                ap_d = "D" if dy_k > 0.0 else "U"
    if ap_d is None:
        ann_ap = str((element.annotations or {}).get("apex_dir") or "").upper()
        if ann_ap in ("R", "L", "U", "D"):
            ap_d = ann_ap
    if ap_d is None:
        s_cnt = {"L": 0, "R": 0, "T": 0, "B": 0}
        for ld in parsed:
            s_cnt[ld["side"]] += 1
        if s_cnt["R"] == 1 and s_cnt["L"] >= 1:
            ap_d = "R"
        elif s_cnt["L"] == 1 and s_cnt["R"] >= 1:
            ap_d = "L"
        elif s_cnt["B"] == 1 and s_cnt["T"] >= 1:
            ap_d = "D"
        elif s_cnt["T"] == 1 and s_cnt["B"] >= 1:
            ap_d = "U"
        else:
            ap_d = {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get((element.rotation or "R0").upper(), "R")
    return ap_d


def _nn_triangle_info(
    ctx: _NNPinCtx,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> _TriInfo:
    """Fitted triangle geometry for the final frame, else a canonical triangle for the inferred apex."""
    fitted = _fit_opamp_triangle_geom(ctx.clean_bin, final_frame)
    if fitted is not None and len(fitted) >= 4 and (len(fitted) < 5 or float(fitted[4]) >= 0.40):
        return (fitted[0], fitted[1], fitted[2], fitted[3])
    ap_d = _nn_fallback_apex_dir(ctx.element, parsed, final_frame)
    return _canonical_opamp_triangle_for_bbox(final_frame, apex_dir=ap_d)


def _apex_has_outward_wire(
    ctx: _NNPinCtx,
    vapex_g: Tuple[float, float],
    ap_g: str,
    tri_span_max: float,
) -> bool:
    """True when a genuine wire exits outward directly beyond the triangle apex."""
    ink_u8, ih, iw = ctx.ink_u8, ctx.ih, ctx.iw
    ax_g, ay_g = vapex_g
    probe_ap = max(10, min(20, int(round(tri_span_max * 0.16))))
    if ap_g in ("R", "L"):
        aya = max(0, int(round(ay_g)) - 12)
        ayb = min(ih, int(round(ay_g)) + 13)
        axa = min(iw, int(round(ax_g)) + 2) if ap_g == "R" else max(0, int(round(ax_g)) - probe_ap)
        axb = min(iw, int(round(ax_g)) + probe_ap) if ap_g == "R" else max(0, int(round(ax_g)) - 2)
        if ayb > aya + 2 and axb - axa >= 5:
            st_a = ink_u8[aya:ayb, axa:axb]
            if float(st_a.mean(axis=1).max()) >= 0.65:
                return True
    else:
        axa = max(0, int(round(ax_g)) - 12)
        axb = min(iw, int(round(ax_g)) + 13)
        aya = min(ih, int(round(ay_g)) + 2) if ap_g == "D" else max(0, int(round(ay_g)) - probe_ap)
        ayb = min(ih, int(round(ay_g)) + probe_ap) if ap_g == "D" else max(0, int(round(ay_g)) - 2)
        if axb > axa + 2 and ayb - aya >= 5:
            st_a = ink_u8[aya:ayb, axa:axb]
            if float(st_a.mean(axis=0).max()) >= 0.65:
                return True
    return False


def _reject_off_triangle_nn_pins(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    tri_info: _TriInfo,
    final_frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """
    On plain triangular ICs, drop deep-interior stroke phantoms and apex-side pins that are
    not near the apex or lack an outward wire (kept only if >= 2 pins survive).
    """
    ffw, ffh = final_frame[2], final_frame[3]
    va_g, vb_g, vapex_g, ap_g = tri_info
    ax_g, ay_g = vapex_g
    apex_sd_g = ap_g if ap_g in ("R", "L") else ("B" if ap_g == "D" else "T")
    tri_span_min = max(24.0, float(min(ffw, ffh)))
    tri_span_max = max(24.0, float(max(ffw, ffh)))
    max_edge_d = max(22.0, 0.19 * tri_span_min)
    max_apex_d = max(28.0, 0.25 * tri_span_max)
    apex_has_out_wire = _apex_has_outward_wire(ctx, vapex_g, ap_g, tri_span_max)

    cleaned_tri: List[Dict[str, Any]] = []
    for ld in parsed:
        lx_t, ly_t = float(ld["x"]), float(ld["y"])
        d_edge = _point_to_triangle_edge_dist(lx_t, ly_t, va_g, vb_g, vapex_g)
        if d_edge > max_edge_d:
            continue
        if ld["side"] == apex_sd_g:
            d_ap = math.hypot(lx_t - ax_g, ly_t - ay_g)
            if d_ap > max_apex_d or (not apex_has_out_wire):
                continue
        cleaned_tri.append(ld)
    if len(cleaned_tri) >= 2:
        return cleaned_tri
    return parsed


def _extract_leads_from_vision_ic_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    assoc_pins: Sequence[Any],
    *,
    snap_bbox: bool = True,
    snap_cache: Optional[_SnapCache] = None,
) -> Optional[
    Tuple[
        Tuple[int, int, int, int],
        List[Dict[str, Any]],
        Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]],
        bool,
    ]
]:
    """
    NN-native IC/op-amp pin extraction powered by 26-class YOLOv11n-Pose class-24
    (`ic_pin`) detections. Replaces ad-hoc perimeter-lead scanning when `>= 2` NN
    `ic_pin` detections associate with the IC/op-amp element.
    """
    if len(assoc_pins) < 2:
        return None

    ctx = _make_nn_pin_ctx(gray, clean_bin, element, frame, snap_bbox, snap_cache=snap_cache)
    parsed, raw_meta = _parse_nn_pin_leads(ctx, assoc_pins)

    # IC-wide circled-badge consensus: >= 35% of pins (and >= 2, or >= 3 when >= 5 pins) must be
    # confirmed hollow circles, so stray wall+digit coincidences never flip a plain DIP.
    badge_radii = [float(ld["badge_radius"]) for ld in parsed if float(ld.get("badge_radius", 0.0) or 0.0) > 0.0]
    min_badges_req = 2 if len(parsed) <= 4 else max(3, int(math.ceil(0.35 * len(parsed))))
    has_badges = len(badge_radii) >= min_badges_req

    if has_badges:
        med_r = float(np.median(badge_radii))
        min_span = float(min(ctx.fw, ctx.fh))
        nn_pitch = _estimate_nn_pin_pitch(parsed)
        # Trigger white-circle badge refinement via scale-invariant pin-pitch & IC-span ratios
        # (badges prominent relative to pitch on an IC spanning >= 6 badge radii, above 10px raster floor).
        is_large_badge_ic = (
            len(badge_radii) >= 3
            and med_r >= 10.0
            and min_span >= 6.0 * med_r
            and (nn_pitch <= 0.0 or med_r >= 0.25 * nn_pitch)
        )
        if is_large_badge_ic:
            refined = _refine_large_nn_badges(ctx, parsed, med_r)
            if refined is not None:
                return refined
        parsed = _finalize_nn_badge_leads(ctx, parsed, raw_meta, med_r)
    else:
        parsed = _finalize_nn_plain_leads(ctx, parsed, raw_meta)

    if not parsed:
        return None

    # Expand frame to encompass all NN pin contact centers, then set per-side `rel_pos`.
    final_frame = _expand_frame_to_leads(parsed, (ctx.fx0, ctx.fy0, ctx.fw, ctx.fh), ctx.iw, ctx.ih)
    ffx, ffy, ffw, ffh = final_frame
    for ld in parsed:
        sd = ld["side"]
        if sd in ("T", "B"):
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["x"]) - ffx) / max(1.0, float(ffw)))), 4)
        else:
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["y"]) - ffy) / max(1.0, float(ffh)))), 4)

    tri_info: Optional[_TriInfo] = None
    if _is_triangle_like(element):
        tri_info = _nn_triangle_info(ctx, parsed, final_frame)
        if tri_info is not None and not has_badges:
            parsed = _reject_off_triangle_nn_pins(ctx, parsed, tri_info, final_frame)

    return final_frame, parsed, tri_info, has_badges


def _round_tri_vertices(va: Any, vb: Any, vapex: Any) -> List[List[float]]:
    """Triangle vertices rounded to 0.1px for annotations."""
    return [
        [round(float(va[0]), 1), round(float(va[1]), 1)],
        [round(float(vb[0]), 1), round(float(vb[1]), 1)],
        [round(float(vapex[0]), 1), round(float(vapex[1]), 1)],
    ]


def _annotate_opamp_triangle(
    element: DetectedElement,
    clean_bin: np.ndarray,
    tri_info: _TriInfo,
    leads: List[Dict[str, Any]],
) -> None:
    """Detect input polarities on `leads` and record triangle geometry on `element`."""
    va_t, vb_t, vapex_t, apex_dir_t = tri_info
    pol_flipped = _detect_opamp_input_polarities(clean_bin, va_t, vb_t, vapex_t, apex_dir_t, leads)
    element.annotations["ic_shape"] = "triangle"
    element.annotations["apex_dir"] = apex_dir_t
    element.annotations["tri_vertices"] = _round_tri_vertices(va_t, vb_t, vapex_t)
    element.vector_evidence["ic_shape"] = "triangle"
    element.vector_evidence["apex_dir"] = apex_dir_t
    if pol_flipped is not None:
        element.annotations["invert_polarity_flipped"] = bool(pol_flipped)


def _expand_frame_to_leads(
    leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
    iw: int,
    ih: int,
) -> Tuple[int, int, int, int]:
    """Grow `frame` (x, y, w, h) to enclose every lead center with a 2px margin."""
    fx0, fy0, fw, fh = frame
    min_px = min(float(ld["x"]) for ld in leads)
    max_px = max(float(ld["x"]) for ld in leads)
    min_py = min(float(ld["y"]) for ld in leads)
    max_py = max(float(ld["y"]) for ld in leads)
    nfx0 = max(0, min(fx0, int(math.floor(min_px)) - 2))
    nfy0 = max(0, min(fy0, int(math.floor(min_py)) - 2))
    nfx1 = min(iw, max(fx0 + fw, int(math.ceil(max_px)) + 2))
    nfy1 = min(ih, max(fy0 + fh, int(math.ceil(max_py)) + 2))
    return (nfx0, nfy0, max(1, nfx1 - nfx0), max(1, nfy1 - nfy0))


def _side_min_separations(
    leads: Sequence[Dict[str, Any]],
    lo: float,
    hi: float,
) -> Dict[str, float]:
    """Per-side minimum lead separation: `clamp(0.45 * median_pitch, lo, hi)`."""
    out: Dict[str, float] = {}
    for sd in ("T", "B", "L", "R"):
        coords = sorted(
            float(d["x"] if sd in ("T", "B") else d["y"])
            for d in leads
            if d["side"] == sd
        )
        diffs = [coords[i + 1] - coords[i] for i in range(len(coords) - 1) if coords[i + 1] - coords[i] > 6.0]
        p = float(np.median(diffs)) if diffs else 32.0
        out[sd] = max(lo, min(hi, 0.45 * p))
    return out


def _extract_primary_nn_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    bbox: Tuple[int, int, int, int],
    vision_ic_pins: Sequence[Any],
    snap_bbox: bool,
    *,
    pins_preassociated: bool = False,
    snap_cache: Optional[_SnapCache] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], Optional[_TriInfo], bool]]:
    """Use associated NN `ic_pin` detections as the primary pin source (None if < 2 usable)."""
    ctype = element.comp_type
    if pins_preassociated:
        assoc_nn = list(vision_ic_pins)
    else:
        assoc_nn = _associate_vision_ic_pins(
            element, bbox, vision_ic_pins, clean_bin=clean_bin, _snap_cache=snap_cache
        )
    if len(assoc_nn) < 2:
        return None
    nn_res = _extract_leads_from_vision_ic_pins(
        gray,
        clean_bin,
        element,
        bbox,
        assoc_nn,
        snap_bbox=(snap_bbox and ctype == "ic"),
        snap_cache=snap_cache,
    )
    if nn_res is None:
        return None
    frame, leads, tri_info, used_circled_badges = nn_res
    element.annotations["ic_pin_source"] = "nn"
    if used_circled_badges:
        element.annotations["has_circled_badges"] = True
    is_tri_now = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
    if is_tri_now and tri_info is not None:
        _annotate_opamp_triangle(element, clean_bin, tri_info, leads)
    return frame, leads, tri_info, used_circled_badges


def _complete_nn_triangle_ic_leads(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: _TriInfo,
) -> List[Dict[str, Any]]:
    """Fill missed wired pins along the sloped edges of a triangular multi-pin IC; prune phantoms."""
    apex_d_ti = str(tri_info[3])
    leg_ti_leads, _ = _detect_opamp_perimeter_leads(clean_bin, frame, forced_apex_dir=apex_d_ti)
    side_min_sep_t = _side_min_separations(leg_ti_leads, 16.0, 30.0)
    for lld in leg_ti_leads:
        if not lld.get("connected"):
            continue
        sd_l = lld["side"]
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        sep_req = side_min_sep_t.get(sd_l, 18.0)
        if any(
            (nld["side"] == sd_l and abs((float(nld["x"]) - lx_l) if sd_l in ("T", "B") else (float(nld["y"]) - ly_l)) <= sep_req)
            or math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= 18.0
            for nld in leads
        ):
            continue
        new_ld = dict(lld)
        new_ld.setdefault("pin", "")
        new_ld.setdefault("ocr_pin", None)
        new_ld["source"] = "hybrid_perimeter"
        leads.append(new_ld)
    # Prune un-wired phantom NN pins that lack both wire ink and OCR digit
    wired_ti = [ld for ld in leads if ld.get("connected")]
    if len(wired_ti) >= 4:
        leads = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None]
    return leads


def _reverify_low_conf_nn_wall_pins(
    lead_bin_ic: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
) -> None:
    """
    Re-verify low-confidence un-OCR'd NN pins on a text-masked compact IC, probing from the
    outer frame wall, so adjacent text grazing a wall doesn't fake a connected exit wire.
    """
    ink_no_txt = (lead_bin_ic > 0).astype(np.uint8)
    fx_v, fy_v, fw_v, fh_v = frame
    for ld in leads:
        if ld.get("connected") and ld.get("ocr_pin") is None and float(ld.get("nn_conf", 1.0)) < 0.55:
            sd_v = ld["side"]
            px_v = float(fx_v) if sd_v == "L" else (float(fx_v + fw_v) if sd_v == "R" else float(ld["x"]))
            py_v = float(fy_v) if sd_v == "T" else (float(fy_v + fh_v) if sd_v == "B" else float(ld["y"]))
            conn_nt, _, _ = _verify_nn_pin_exit_wire(
                ink_no_txt, px_v, py_v, None, None, sd_v, 0.0
            )
            if not conn_nt:
                ld["connected"] = False


def _merge_hybrid_rect_leads(
    leads: List[Dict[str, Any]],
    leg_leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> None:
    """Add legacy perimeter/interior-digit leads that the NN missed (and copy OCR digits onto NN pins)."""
    ffx_h, ffy_h, ffw_h, ffh_h = frame
    is_compact_sq = float(max(ffw_h, ffh_h)) / float(max(1, min(ffw_h, ffh_h))) < 1.8
    corner_margin = max(14.0, 0.12 * float(min(ffw_h, ffh_h))) if is_compact_sq else 0.0
    side_min_sep = _side_min_separations(leg_leads, 14.0, 28.0)
    for lld in leg_leads:
        sd_l = lld["side"]
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        if not lld.get("connected") and lld.get("ocr_pin") is None:
            continue
        # On compact 4-sided boxed ICs, skip corner-grazing hybrid wires.
        if is_compact_sq:
            if sd_l in ("L", "R") and (
                (ly_l - float(ffy_h)) < corner_margin or (float(ffy_h + ffh_h) - ly_l) < corner_margin
            ):
                continue
            if sd_l in ("T", "B") and lld.get("ocr_pin") is None and (
                (lx_l - float(ffx_h)) < max(16.0, 0.16 * float(ffw_h))
                or (float(ffx_h + ffw_h) - lx_l) < max(16.0, 0.16 * float(ffw_h))
            ):
                continue
        sep_req = side_min_sep.get(sd_l, 18.0)
        near_existing = False
        for nld in leads:
            if nld["side"] == sd_l:
                d_along = abs((float(nld["x"]) - lx_l) if sd_l in ("T", "B") else (float(nld["y"]) - ly_l))
                if d_along <= sep_req:
                    near_existing = True
                    if nld.get("ocr_pin") is None and lld.get("ocr_pin") is not None:
                        nld["ocr_pin"] = int(lld["ocr_pin"])
                        nld["pin"] = str(int(lld["ocr_pin"]))
                        nld["source"] = "ocr"
                    break
            elif math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= (24.0 if is_compact_sq else 16.0):
                near_existing = True
                break
        if not near_existing:
            new_ld = dict(lld)
            if sd_l in ("T", "B"):
                new_ld["rel_pos"] = round(max(0.0, min(1.0, (lx_l - ffx_h) / max(1.0, float(ffw_h)))), 4)
            else:
                new_ld["rel_pos"] = round(max(0.0, min(1.0, (ly_l - ffy_h) / max(1.0, float(ffh_h)))), 4)
            leads.append(new_ld)


def _complete_nn_rect_ic_leads(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tokens: Sequence[AnnotatedTextToken],
) -> None:
    """Re-verify NN pins on a plain rectangular IC and fill clearly missed wired slots in-place."""
    lead_bin_ic = _mask_exterior_alpha_text_for_ic(clean_bin, frame, tokens)
    if float(max(frame[2], frame[3])) / float(max(1, min(frame[2], frame[3]))) < 1.8 and tokens:
        _reverify_low_conf_nn_wall_pins(lead_bin_ic, frame, leads)
    if len(leads) >= 3:
        _reverify_dip_unconnected_leads(lead_bin_ic, leads)
    if _nn_dip_needs_hybrid_completion(leads, frame):
        ext_leads = _detect_rect_perimeter_leads(lead_bin_ic, frame)
        pop_sides = {ld["side"] for ld in ext_leads} | {ld["side"] for ld in leads}
        int_digits = _discover_dip_interior_digit_pins(
            gray, clean_bin, frame, populated_sides=(pop_sides or None)
        )
        leg_leads = _fuse_rect_leads_and_interior_digits(ext_leads, int_digits, frame)
        _reverify_dip_unconnected_leads(clean_bin, leg_leads)
        if leg_leads:
            _merge_hybrid_rect_leads(leads, leg_leads, frame)
        # On wide horizontal/vertical DIPs with >= 4 regular-pitch leads on a side, drop
        # an un-OCR'd corner-grazing stray (e.g. '1.9V' voltage text stem hugging x0+14px!).
        fx_t, fy_t, fw_t, fh_t = frame
        horiz_t = fw_t >= fh_t
        if float(max(fw_t, fh_t)) / float(max(1, min(fw_t, fh_t))) >= 2.0:
            dom_sides = ("T", "B") if horiz_t else ("L", "R")
            dom_k = "x" if horiz_t else "y"
            lo_w = float(fx_t if horiz_t else fy_t)
            hi_w = float((fx_t + fw_t) if horiz_t else (fy_t + fh_t))
            drop_corner: Set[int] = set()
            for sd_c in dom_sides:
                s_lds = sorted([ld for ld in leads if ld["side"] == sd_c], key=lambda d: float(d[dom_k]))
                if len(s_lds) < 5:
                    continue
                ds_c = [float(s_lds[i + 1][dom_k]) - float(s_lds[i][dom_k]) for i in range(len(s_lds) - 1)]
                pos_c = [d for d in ds_c if d > 14.0]
                if not pos_c:
                    continue
                med_c = float(np.median(pos_c))
                for end_ld in (s_lds[0], s_lds[-1]):
                    if end_ld.get("ocr_pin") is not None or end_ld.get("source") == "nn":
                        continue
                    c_val = float(end_ld[dom_k])
                    d_wall = min(abs(c_val - lo_w), abs(hi_w - c_val))
                    if d_wall < max(20.0, 0.35 * med_c):
                        drop_corner.add(id(end_ld))
            if drop_corner:
                leads[:] = [ld for ld in leads if id(ld) not in drop_corner]


def _complete_nn_opamp_leads(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: Optional[_TriInfo],
) -> List[Dict[str, Any]]:
    """Prune un-wired phantom NC pins on plain op-amps and add wired perimeter leads the NN missed."""
    wired_nn = [ld for ld in leads if ld.get("connected")]
    if len(wired_nn) >= 2:
        leads = [
            ld
            for ld in leads
            if ld.get("connected")
            or (ld.get("ocr_pin") is not None and float(ld.get("nn_conf", 0.0)) >= 0.70)
        ]
    if tri_info is None:
        return leads
    apex_d_o = str(tri_info[3])
    leg_op_leads, _ = _detect_opamp_perimeter_leads(clean_bin, frame, forced_apex_dir=apex_d_o)
    ffx_o, ffy_o, ffw_o, ffh_o = frame
    min_op_sep = max(18.0, min(32.0, 0.14 * float(min(ffw_o, ffh_o))))
    base_sd_o = {"R": "L", "L": "R", "D": "T", "U": "B"}.get(apex_d_o, "L")
    for lld in leg_op_leads:
        if not lld.get("connected"):
            continue
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        sd_l = lld["side"]
        eff_sep = 16.0 if sd_l == base_sd_o else min_op_sep
        if any(math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= eff_sep for nld in leads):
            continue
        if sd_l == apex_d_o and any(nld["side"] == apex_d_o for nld in leads):
            continue
        new_ld = dict(lld)
        new_ld.setdefault("pin", "")
        new_ld.setdefault("ocr_pin", None)
        new_ld["source"] = "hybrid_perimeter"
        leads.append(new_ld)
    return leads


def _complete_nn_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: Optional[_TriInfo],
    used_circled_badges: bool,
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """
    Hybrid completion of NN-primary pins: keep NN pins authoritative, fill only clearly
    missed wired slots and prune phantom un-wired NC pins, per IC kind.
    """
    ctype = element.comp_type
    is_triangle_shape = (element.annotations or {}).get("ic_shape") == "triangle"
    is_tri_ic_nn = ctype == "ic" and is_triangle_shape
    if is_tri_ic_nn and not used_circled_badges and tri_info is not None:
        leads = _complete_nn_triangle_ic_leads(clean_bin, frame, leads, tri_info)
    elif ctype == "ic" and not used_circled_badges:
        _complete_nn_rect_ic_leads(gray, clean_bin, frame, leads, tokens)
    elif ctype in ("opamp", "opamp2") and not used_circled_badges:
        leads = _complete_nn_opamp_leads(clean_bin, frame, leads, tri_info)
    return frame, leads


def _extract_legacy_rect_ic_leads(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    bbox: Tuple[int, int, int, int],
    tokens: Sequence[AnnotatedTextToken],
    snap_bbox: bool,
    *,
    snap_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """Deterministic rectangular IC pins (fallback when < 2 NN pins): perimeter leads + interior digits."""
    element.annotations["ic_pin_source"] = "legacy"
    frame = _snap_ic_frame_cached(clean_bin, bbox, snap_cache)[0] if snap_bbox else bbox
    lead_bin = _mask_exterior_alpha_text_for_ic(clean_bin, frame, tokens)
    ext_leads = _detect_rect_perimeter_leads(lead_bin, frame)
    pop_sides = {ld["side"] for ld in ext_leads}
    int_digits = _discover_dip_interior_digit_pins(
        gray, clean_bin, frame, populated_sides=(pop_sides or None)
    )
    leads = _fuse_rect_leads_and_interior_digits(ext_leads, int_digits, frame)
    _reverify_dip_unconnected_leads(clean_bin, leads)
    return frame, leads


def _extract_legacy_opamp_leads(
    clean_bin: np.ndarray,
    element: DetectedElement,
    bbox: Tuple[int, int, int, int],
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], _TriInfo]:
    """Deterministic op-amp pins (fallback when < 2 NN pins): triangle-perimeter leads."""
    element.annotations["ic_pin_source"] = "legacy"
    leads, tri_info = _detect_opamp_perimeter_leads(clean_bin, bbox)
    _annotate_opamp_triangle(element, clean_bin, tri_info, leads)
    return bbox, leads, tri_info


def _collect_pin_and_voltage_cands(
    gray: np.ndarray,
    tokens: Sequence[AnnotatedTextToken],
    frame: Tuple[int, int, int, int],
    n_leads: int,
    max_p_tok: int,
) -> Tuple[List[Tuple[int, float, float]], List[Tuple[str, float, float]]]:
    """Gather pin-integer and DC-voltage OCR candidates around the IC frame."""
    ih, iw = gray.shape[:2]
    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    pin_cands: List[Tuple[int, float, float]] = []
    volt_cands: List[Tuple[str, float, float]] = []
    pad_tok = 46.0
    for tok in tokens:
        if not (fx0 - pad_tok <= tok.cx <= fx1 + pad_tok and fy0 - pad_tok <= tok.cy <= fy1 + pad_tok):
            continue
        v_str = _parse_voltage_callout(tok.text)
        if v_str:
            volt_cands.append((v_str, tok.cx, tok.cy))
            continue
        v_pin = _parse_pin_int(tok.text, max_pin=max_p_tok)
        if v_pin is not None:
            cand_cx, cand_cy = tok.cx, tok.cy
            # Pin token straddling a left/right IC wall (e.g. pin '1' + wall '|' read as '11'):
            # re-read the digit clipped strictly outside the wall.
            tx0, ty0, tbw, tbh = tok.bbox
            tx1, ty1 = tx0 + tbw, ty0 + tbh
            straddles_left = tx0 < (fx0 - 2) and tx1 > (fx0 + 2)
            straddles_right = tx0 < (fx1 - 2) and tx1 > (fx1 + 2)
            if (straddles_left or straddles_right) and (v_pin > n_leads or "1" in str(v_pin)):
                cx0_w = max(0, int(tx0)) if straddles_left else min(iw, int(fx1) + 2)
                cx1_w = min(iw, int(fx0) - 2) if straddles_left else min(iw, int(tx1))
                cy0_w, cy1_w = max(0, int(ty0)), min(ih, int(ty1))
                if cx1_w - cx0_w >= 5 and cy1_w - cy0_w >= 8:
                    wall_res = _recognize_isolated_pin_crops(
                        [gray[cy0_w:cy1_w, cx0_w:cx1_w]],
                        max_pin=max_p_tok,
                    )
                    if wall_res and wall_res[0] is not None:
                        v_pin = int(wall_res[0])
                        cand_cx = 0.5 * (cx0_w + cx1_w)
            pin_cands.append((v_pin, cand_cx, cand_cy))
    return pin_cands, volt_cands


def _ocr_missing_pin_cands(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    leads: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
    tri_info: Optional[_TriInfo],
    max_p_tok: int,
) -> List[Tuple[int, float, float]]:
    """Targeted strip / exterior-glyph OCR for leads still missing a pin number."""
    ctype = element.comp_type
    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    cands: List[Tuple[int, float, float]] = []
    if ctype == "ic" and (element.annotations or {}).get("ic_shape") == "triangle" and tri_info is not None:
        cands.extend(
            _discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads, max_pin=max_p_tok)
        )
    elif ctype == "ic":
        strip_depth_in = max(24, min(52, int(fbh * 0.34)))
        strip_depth_out = 30
        if any(ld["side"] == "T" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 + 3, fx1 - 4, fy0 + strip_depth_in))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 - strip_depth_out, fx1 - 4, fy0 - 3))
        if any(ld["side"] == "B" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 - strip_depth_in, fx1 - 4, fy1 - 3))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 + 3, fx1 - 4, fy1 + strip_depth_out))
        if any(ld["side"] == "L" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 3, fy0 + 4, fx0 + max(28, int(fbw * 0.30)), fy1 - 4))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 - strip_depth_out, fy0 + 4, fx0 - 3, fy1 - 4))
        if any(ld["side"] == "R" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx1 - max(28, int(fbw * 0.30)), fy0 + 4, fx1 - 3, fy1 - 4))
            cands.extend(_ocr_strip_pin_tokens(gray, fx1 + 3, fy0 + 4, fx1 + strip_depth_out, fy1 - 4))
    elif ctype in ("opamp", "opamp2") and tri_info is not None:
        cands.extend(_discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads))
    return cands


def _estimate_side_pitches(leads: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Median lead pitch per side (48px default)."""
    side_pitches: Dict[str, float] = {}
    for s in ("T", "B", "L", "R"):
        s_leads = [ld for ld in leads if ld["side"] == s]
        if len(s_leads) >= 2:
            coords = sorted(ld["x"] if s in ("T", "B") else ld["y"] for ld in s_leads)
            diffs = [coords[i + 1] - coords[i] for i in range(len(coords) - 1) if coords[i + 1] - coords[i] > 6]
            side_pitches[s] = float(np.median(diffs)) if diffs else 48.0
        else:
            side_pitches[s] = 48.0
    return side_pitches


def _match_rect_ic_pin_cands(
    leads: List[Dict[str, Any]],
    pin_cands: Sequence[Tuple[int, float, float]],
    side_pitches: Dict[str, float],
    frame: Tuple[int, int, int, int],
) -> None:
    """Greedy nearest pin-digit assignment for each unlabeled rectangular-IC lead."""
    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    populated_sides = {ld["side"] for ld in leads} or {"T", "B", "L", "R"}
    for ld in leads:
        if ld.get("ocr_pin") is not None:
            continue
        side = ld["side"]
        lx, ly = ld["x"], ld["y"]
        pitch = side_pitches.get(side, 48.0)
        max_along = max(16.0, pitch * 0.42)
        max_perp = 46.0

        best_pin: Optional[int] = None
        best_d = 1e9
        for pval, px, py in pin_cands:
            # Assign every interior digit strictly to its closest populated wall regardless of aspect ratio.
            if fx0 <= px <= fx1 and fy0 <= py <= fy1:
                d_w = {
                    s: (
                        abs(py - fy0) if s == "T"
                        else abs(fy1 - py) if s == "B"
                        else abs(px - fx0) if s == "L"
                        else abs(fx1 - px)
                    )
                    for s in populated_sides
                }
                if side in d_w and d_w[side] > 1.25 * min(d_w.values()):
                    continue
            if side in ("T", "B"):
                along, perp = abs(px - lx), abs(py - ly)
                inside_ok = (side == "T" and ly - 28 <= py <= ly + max_perp) or (
                    side == "B" and ly - max_perp <= py <= ly + 28
                )
            else:
                along, perp = abs(py - ly), abs(px - lx)
                inside_ok = (side == "L" and lx - 28 <= px <= lx + max_perp) or (
                    side == "R" and lx - max_perp <= px <= lx + 28
                )
            if not inside_ok or along > max_along or perp > max_perp:
                continue
            d = along * 1.5 + perp * 0.4
            if d < best_d:
                best_d = d
                best_pin = pval
        if best_pin is not None:
            ld["ocr_pin"] = best_pin
            ld["pin"] = str(best_pin)
            ld["source"] = "ocr"


def _cluster_pin_cands_by_value(
    pin_cands: Sequence[Tuple[int, float, float]],
    used_vals: Set[int],
) -> List[Tuple[int, float, float]]:
    """Merge same-digit candidates within 24px into one centroid (skipping already-used values)."""
    clusters_by_val: Dict[int, List[List[Tuple[float, float]]]] = {}
    for pval, px, py in pin_cands:
        iv = int(pval)
        if iv in used_vals:
            continue
        fpx, fpy = float(px), float(py)
        cl_list = clusters_by_val.setdefault(iv, [])
        merged = False
        for cl in cl_list:
            cx_m = sum(p[0] for p in cl) / len(cl)
            cy_m = sum(p[1] for p in cl) / len(cl)
            if math.hypot(fpx - cx_m, fpy - cy_m) <= 24.0:
                cl.append((fpx, fpy))
                merged = True
                break
        if not merged:
            cl_list.append([(fpx, fpy)])
    dedup_cands: List[Tuple[int, float, float]] = []
    for iv, cl_list in clusters_by_val.items():
        for cl in cl_list:
            dedup_cands.append((iv, sum(p[0] for p in cl) / len(cl), sum(p[1] for p in cl) / len(cl)))
    return dedup_cands


def _match_opamp_pin_cands(
    leads: List[Dict[str, Any]],
    pin_cands: Sequence[Tuple[int, float, float]],
    frame: Tuple[int, int, int, int],
) -> None:
    """Global min-cost 1-to-1 (Hungarian) pin-digit assignment for plain triangular op-amps."""
    from scipy.optimize import linear_sum_assignment

    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    used_vals = {int(ld["ocr_pin"]) for ld in leads if ld.get("ocr_pin") is not None}
    unlabeled_idxs = [li for li, ld in enumerate(leads) if ld.get("ocr_pin") is None]
    dedup_cands = _cluster_pin_cands_by_value(pin_cands, used_vals)
    if not (unlabeled_idxs and dedup_cands):
        return

    # Smooth wall-proximity cost (no step switch): exterior digits incur 0 inward penalty,
    # interior digits hugging the wall within `wall_band` incur minimal penalty, and deeper
    # interior distractors incur a smooth linear cost proportional to inward depth.
    max_op_d = max(58.0, min(84.0, 0.30 * float(max(fbw, fbh))))
    wall_band = max(10.0, 0.08 * float(min(fbw, fbh)))
    n_u = len(unlabeled_idxs)
    n_c = len(dedup_cands)
    big_m = 1e6
    dummy_cost = max_op_d + 8.0
    cost = np.full((n_u, n_c + n_u), big_m, dtype=np.float64)
    for r_i in range(n_u):
        cost[r_i, n_c + r_i] = dummy_cost
        ld = leads[unlabeled_idxs[r_i]]
        lx, ly = float(ld["x"]), float(ld["y"])
        sd = str(ld.get("side") or "")
        for c_i, (pval, px, py) in enumerate(dedup_cands):
            d = math.hypot(px - lx, py - ly)
            if d > max_op_d:
                continue
            if sd == "B":
                inward_d = max(0.0, ly - py)
            elif sd == "T":
                inward_d = max(0.0, py - ly)
            elif sd == "L":
                inward_d = max(0.0, px - lx)
            elif sd == "R":
                inward_d = max(0.0, lx - px)
            else:
                inward_d = 0.0
            pen = 0.35 * max(0.0, inward_d - wall_band)
            cost[r_i, c_i] = d + pen

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned_vals_now: Set[int] = set(used_vals)
    # Sort matched pairs by cost so if duplicate pval tokens existed, closest wins
    matched_ops = sorted(
        ((cost[r_i, c_i], r_i, c_i) for r_i, c_i in zip(row_ind, col_ind) if c_i < n_c and cost[r_i, c_i] < dummy_cost),
        key=lambda t: t[0],
    )
    for _, r_i, c_i in matched_ops:
        pval = dedup_cands[c_i][0]
        if pval in assigned_vals_now:
            continue
        li = unlabeled_idxs[r_i]
        leads[li]["ocr_pin"] = pval
        leads[li]["pin"] = str(pval)
        leads[li]["source"] = "ocr"
        assigned_vals_now.add(pval)


def _attach_voltage_callouts(
    leads: List[Dict[str, Any]],
    volt_cands: Sequence[Tuple[str, float, float]],
) -> None:
    """Attach the nearest DC voltage callout (within 48px, outside the pin) to each lead."""
    for ld in leads:
        side = ld["side"]
        lx, ly = ld["x"], ld["y"]
        best_v = None
        best_vd = 48.0
        for v_str, vx, vy in volt_cands:
            if side == "T" and vy > ly + 4:
                continue
            if side == "B" and vy < ly - 4:
                continue
            d = math.hypot(vx - lx, vy - ly)
            if d < best_vd:
                best_vd = d
                best_v = v_str
        if best_v:
            ld["voltage"] = best_v


def _infer_single_missing_opamp_pin(leads: List[Dict[str, Any]]) -> None:
    """If exactly one of 1..N is missing on a 4..10-lead op-amp, give it to the first unlabeled lead."""
    used_nums = {int(ld["pin"]) for ld in leads if ld.get("pin") and str(ld["pin"]).isdigit()}
    n_leads = len(leads)
    if 4 <= n_leads <= 10 and len(used_nums) == n_leads - 1 and used_nums.issubset(set(range(1, n_leads + 1))):
        missing = (set(range(1, n_leads + 1)) - used_nums).pop()
        for ld in leads:
            if not ld.get("pin"):
                ld["pin"] = str(missing)
                ld["source"] = "inferred"
                break


def _dedup_pin_numbers(
    leads: List[Dict[str, Any]],
    is_wide_dip_box: bool,
) -> List[Dict[str, Any]]:
    """
    Resolve duplicate pin numbers: keep the highest-evidence lead, clear weaker duplicates
    (or drop phantom end-wall duplicates on wide DIPs).
    """
    pin_groups: Dict[str, List[Dict[str, Any]]] = {}
    for ld in leads:
        p_s = str(ld.get("pin") or "").strip()
        if p_s:
            pin_groups.setdefault(p_s, []).append(ld)
    drop_dup_ids: Set[int] = set()

    def _dup_rank(d: Dict[str, Any]) -> Tuple[int, int, int]:
        on_dom = int((not is_wide_dip_box) or d.get("side") in ("T", "B"))
        src_prio = 2 if d.get("source") == "dip_seq" else (1 if d.get("source") == "ocr" else 0)
        conn_prio = int(bool(d.get("connected", True)))
        return (on_dom, src_prio, conn_prio)

    for p_s, grp in pin_groups.items():
        if len(grp) < 2:
            continue
        grp_sorted = sorted(grp, key=_dup_rank, reverse=True)
        for loser in grp_sorted[1:]:
            if is_wide_dip_box and loser.get("side") in ("L", "R"):
                drop_dup_ids.add(id(loser))
            else:
                loser["pin"] = ""
                loser["source"] = "ordinal"
    if drop_dup_ids:
        leads = [ld for ld in leads if id(ld) not in drop_dup_ids]
    return leads


def _assign_ordinal_pins(leads: List[Dict[str, Any]]) -> None:
    """Give remaining unlabeled leads the smallest free ordinal numbers; drop `ocr_pin`."""
    assigned = {str(ld["pin"]) for ld in leads if ld.get("pin")}
    next_num = 1
    for ld in leads:
        if not ld.get("pin"):
            while str(next_num) in assigned:
                next_num += 1
            ld["pin"] = str(next_num)
            ld["source"] = "ordinal"
            assigned.add(ld["pin"])
            next_num += 1
        ld.pop("ocr_pin", None)


def _extrapolate_tri_edge_sequence(leads: List[Dict[str, Any]]) -> None:
    """
    On multi-pin triangular ICs (e.g. TR-7046P with sloped-edge pins 14..8), fill ONLY
    unlabeled leads along a sloped side when >= 3 OCR-confirmed pins on that side already
    form an exact step +/-1 arithmetic progression aligned with regular physical pitch.
    Never overwrites any OCR-confirmed pin.
    """
    used_nums = {int(ld["pin"]) for ld in leads if ld.get("pin") and str(ld["pin"]).isdigit()}
    for sd in ("T", "B", "L", "R"):
        ax_k = "x" if sd in ("T", "B") else "y"
        s_lds = sorted([ld for ld in leads if ld["side"] == sd], key=lambda d: float(d[ax_k]))
        if len(s_lds) < 4:
            continue
        obs = [(i, int(ld["ocr_pin"]), float(ld[ax_k])) for i, ld in enumerate(s_lds) if ld.get("ocr_pin") is not None]
        if len(obs) < 3 or len(obs) == len(s_lds):
            continue
        diffs = [float(s_lds[i + 1][ax_k]) - float(s_lds[i][ax_k]) for i in range(len(s_lds) - 1)]
        pos_d = [d for d in diffs if d > 10.0]
        if not pos_d:
            continue
        med_p = float(np.median(pos_d))
        x0 = float(s_lds[0][ax_k])
        slots = [int(round((float(ld[ax_k]) - x0) / med_p)) for ld in s_lds]
        # Verify exact +/-1 slope across all observed OCR pins on this side
        best_step: Optional[int] = None
        best_start: Optional[int] = None
        for step in (1, -1):
            starts = [val - step * slots[idx] for idx, val, _ in obs]
            if len(set(starts)) == 1:
                best_step = step
                best_start = starts[0]
                break
        if best_step is None or best_start is None:
            continue
        for idx, ld in enumerate(s_lds):
            if ld.get("pin"):
                continue
            cand_p = best_start + best_step * slots[idx]
            if 1 <= cand_p <= 40 and cand_p not in used_nums:
                ld["pin"] = str(cand_p)
                ld["source"] = "tri_seq"
                used_nums.add(cand_p)


def _number_ic_leads(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tokens: Sequence[AnnotatedTextToken],
    tri_info: Optional[_TriInfo],
    used_nn_pins: bool,
    used_circled_badges: bool,
) -> List[Dict[str, Any]]:
    """Assign pin numbers (OCR, sequence fitting, inference, ordinals) and voltages to `leads`."""
    ctype = element.comp_type
    fbw, fbh = frame[2], frame[3]
    is_tri_ic = (
        ctype in ("opamp", "opamp2")
        or (element.annotations or {}).get("ic_shape") == "triangle"
        or tri_info is not None
    )
    max_p_tok = 16 if is_tri_ic else 40
    pin_cands, volt_cands = _collect_pin_and_voltage_cands(gray, tokens, frame, len(leads), max_p_tok)

    missing_ocr = any(ld.get("ocr_pin") is None for ld in leads)
    if missing_ocr and not used_circled_badges:
        extra_pin_cands = _ocr_missing_pin_cands(gray, clean_bin, element, leads, frame, tri_info, max_p_tok)
        # Skip exterior CC single-digit fragments overlapping an already-recognized global OCR
        # multi-digit token (e.g. '1' or '2' split out of global token '12' / '11'!)
        multi_tok_pts = [(tx, ty) for pv, tx, ty in pin_cands if pv >= 10]
        if is_tri_ic and multi_tok_pts:
            extra_pin_cands = [
                (pv, cx_e, cy_e)
                for pv, cx_e, cy_e in extra_pin_cands
                if pv >= 10 or not any(math.hypot(cx_e - tx, cy_e - ty) <= 24.0 for tx, ty in multi_tok_pts)
            ]
        pin_cands.extend(extra_pin_cands)

    side_pitches = _estimate_side_pitches(leads)
    if is_tri_ic:
        if not used_circled_badges:
            _match_opamp_pin_cands(leads, pin_cands, frame)
    elif ctype == "ic":
        _match_rect_ic_pin_cands(leads, pin_cands, side_pitches, frame)

    _attach_voltage_callouts(leads, volt_cands)

    # Prune un-wired & unnumbered phantom NN pins on plain rectangular ICs
    if used_nn_pins and ctype == "ic" and not is_tri_ic and not used_circled_badges:
        real_ic_pins = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None or bool(ld.get("pin"))]
        if len(real_ic_pins) >= 3 and len(real_ic_pins) < len(leads):
            leads = real_ic_pins

    # DIP sequence fitting (skipped on circled-badge & triangular ICs, whose numbering is
    # functional or gapped rather than rectangular 1..N).
    if ctype == "ic" and not is_tri_ic and not used_circled_badges:
        _fit_dip_pin_sequence(leads, frame)
    elif is_tri_ic and not used_circled_badges:
        _extrapolate_tri_edge_sequence(leads)
        _infer_single_missing_opamp_pin(leads)
    elif ctype in ("opamp", "opamp2"):
        _infer_single_missing_opamp_pin(leads)

    is_wide_dip_box = (ctype == "ic" and not is_tri_ic and fbw > 2.2 * max(1, fbh) and not used_circled_badges)
    leads = _dedup_pin_numbers(leads, is_wide_dip_box)
    _assign_ordinal_pins(leads)

    leads.sort(key=lambda d: (int(d["pin"]) if str(d["pin"]).isdigit() else 999, d["side"], d["x"], d["y"]))
    return leads


def extract_ic_pins_and_numbers(
    gray: np.ndarray,
    binary: np.ndarray,
    element: DetectedElement,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    snap_bbox: bool = True,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
    _pins_preassociated: bool = False,
    _clean_bin: Optional[np.ndarray] = None,
    _snap_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """
    Extract exact perimeter pins & pin numbers (`1..16`, `1..14`, `1..7`, etc.)
    for a single `ic` or multi-pin `opamp`/`opamp2` element.

    When `vision_ic_pins` (class 24 `ic_pin` detections from the 26-class NN) contains
    `>= 2` pins spatially associated with `element`, uses NN detections as the PRIMARY
    pin source (`element.annotations["ic_pin_source"] = "nn"`), falling back to legacy
    deterministic scanning only when `< 2` NN pins are available.

    Returns: `(snapped_bbox, ic_pins_list)`.
    """
    ctype = element.comp_type
    bx, by, bw, bh = [int(v) for v in element.bbox]
    bbox = (bx, by, bw, bh)
    tokens = list(ocr_tokens or [])
    clean_bin = _clean_bin if _clean_bin is not None else _strip_chromatic_red_pink(binary, bgr)

    tri_info: Optional[_TriInfo] = None
    used_circled_badges = False
    nn_res = None
    if ctype in ("ic", "opamp", "opamp2") and vision_ic_pins:
        nn_res = _extract_primary_nn_pins(
            gray,
            clean_bin,
            element,
            bbox,
            vision_ic_pins,
            snap_bbox,
            pins_preassociated=_pins_preassociated,
            snap_cache=_snap_cache,
        )
    used_nn_pins = nn_res is not None

    if nn_res is not None:
        frame, leads, tri_info, used_circled_badges = nn_res
        frame, leads = _complete_nn_pins(
            gray, clean_bin, element, frame, leads, tri_info, used_circled_badges, tokens
        )
    elif ctype == "ic":
        frame, leads = _extract_legacy_rect_ic_leads(
            gray, clean_bin, element, bbox, tokens, snap_bbox, snap_cache=_snap_cache
        )
    elif ctype in ("opamp", "opamp2"):
        frame, leads, tri_info = _extract_legacy_opamp_leads(clean_bin, element, bbox)
    else:
        return bbox, []

    if not leads:
        return frame, []

    leads = _number_ic_leads(
        gray, clean_bin, element, frame, leads, tokens, tri_info, used_nn_pins, used_circled_badges
    )
    return frame, leads


def _maybe_reclassify_boxed_opamp_as_ic(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    el: DetectedElement,
    snap_cache: Optional[_SnapCache] = None,
) -> None:
    """
    Reclassify an `opamp` that is really a boxed 4-walled rectangular IC with an internal
    amplifier triangle (e.g. TA7061AP, HA1201) back to `ic` when no circled badges exist.
    """
    _, _, _, _, _, _, tri_fit_ok = _fit_opamp_triangle_geom(clean_bin, el.bbox)
    snapped_sq, valid_sq = _snap_ic_frame_cached(clean_bin, el.bbox, snap_cache)
    sq_walls_min = min(measure_ic_frame_walls(clean_bin, snapped_sq))
    tight_box_match = (
        snapped_sq[2] <= int(el.bbox[2] * 1.25) + 12
        and snapped_sq[3] <= int(el.bbox[3] * 1.25) + 12
        and snapped_sq[2] >= int(el.bbox[2] * 0.65)
        and snapped_sq[3] >= int(el.bbox[3] * 0.65)
    )
    is_boxed_rect_ic = valid_sq and (
        (not tri_fit_ok and sq_walls_min >= 0.90)
        or (tri_fit_ok and tight_box_match and sq_walls_min >= 0.94)
    )
    if not is_boxed_rect_ic:
        return
    el.comp_type = "ic"
    el.bbox = snapped_sq
    el.cx = snapped_sq[0] + 0.5 * snapped_sq[2]
    el.cy = snapped_sq[1] + 0.5 * snapped_sq[3]
    el.rotation = "R0" if snapped_sq[2] >= snapped_sq[3] else "R90"
    el.annotations.pop("ic_shape", None)
    el.annotations.pop("apex_dir", None)


def _count_enclosed_components(
    elements: Sequence[DetectedElement],
    idx: int,
    x: Any,
    y: Any,
    w: Any,
    h: Any,
) -> int:
    """Count non-IC/non-GND elements (other than `idx`) centered inside the inset box."""
    return sum(
        1
        for j, other in enumerate(elements)
        if j != idx
        and other.comp_type not in ("ic", "gnd")
        and (x + 6) <= other.cx <= (x + w - 6)
        and (y + 6) <= other.cy <= (y + h - 6)
    )


def _promote_triangular_multi_pin_ic(
    clean_bin: np.ndarray,
    el: DetectedElement,
    bw: Any,
    bh: Any,
    has_nn_ic_pins: Union[bool, Callable[[], bool]],
) -> bool:
    """
    Promote a YOLO `ic` box that is really a strongly drawn triangle (e.g. TA-7054P) to
    `ic_shape = "triangle"` (or `opamp` when small). Returns True when promoted.
    """
    va_c, vb_c, vapex_c, tri_dir_c, tri_fill_c, tri_wc_c, tri_ok_c = _fit_opamp_triangle_geom(clean_bin, el.bbox)
    if not (
        tri_ok_c
        and tri_fill_c >= 0.72
        and min(tri_wc_c) >= 0.55
        and _is_isosceles_opamp_triangle(va_c, vb_c, vapex_c, tri_dir_c)
    ):
        return False
    txs_c = [va_c[0], vb_c[0], vapex_c[0]]
    tys_c = [va_c[1], vb_c[1], vapex_c[1]]
    tw_c = max(txs_c) - min(txs_c)
    th_c = max(tys_c) - min(tys_c)
    rect_wc_c = measure_ic_frame_walls(clean_bin, el.bbox)
    perp_rect_ok = (
        (max(rect_wc_c[0], rect_wc_c[1]) < 0.60)
        if tri_dir_c in ("L", "R")
        else (max(rect_wc_c[2], rect_wc_c[3]) < 0.60)
    )
    if not (
        tw_c >= 0.65 * bw
        and th_c >= 0.65 * bh
        and sum(1 for c in rect_wc_c if c >= 0.55) < 3
        and perp_rect_ok
    ):
        return False
    ih_c, iw_c = clean_bin.shape[:2]
    tx0_c = max(0, int(round(min(txs_c))))
    ty0_c = max(0, int(round(min(tys_c))))
    tx1_c = min(iw_c - 1, int(round(max(txs_c))))
    ty1_c = min(ih_c - 1, int(round(max(tys_c))))
    el.bbox = (tx0_c, ty0_c, max(1, tx1_c - tx0_c), max(1, ty1_c - ty0_c))
    el.cx = tx0_c + 0.5 * (tx1_c - tx0_c)
    el.cy = ty0_c + 0.5 * (ty1_c - ty0_c)
    el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir_c]
    el.annotations["ic_shape"] = "triangle"
    el.annotations["apex_dir"] = tri_dir_c
    el.annotations["tri_vertices"] = _round_tri_vertices(va_c, vb_c, vapex_c)
    el.vector_evidence["ic_shape"] = "triangle"
    el.vector_evidence["apex_dir"] = tri_dir_c
    if max(tw_c, th_c) < 240:
        has_nn = has_nn_ic_pins() if callable(has_nn_ic_pins) else bool(has_nn_ic_pins)
        if not has_nn:
            el.comp_type = "opamp"
    return True


def _resolve_ic_without_valid_frame(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    el: DetectedElement,
    bw: Any,
    bh: Any,
    sbw: int,
    sbh: int,
    has_nn_ic_pins: Union[bool, Callable[[], bool]],
    has_interior_ic_tok: bool,
) -> str:
    """
    Decide what to do with an `ic` whose snapped frame is not a valid drawn box.
    Returns `"keep"` (leave bbox as is), `"drop"`, or `"snap"` (adopt the snapped frame).
    """
    if _promote_triangular_multi_pin_ic(clean_bin, el, bw, bh, has_nn_ic_pins):
        return "keep"
    has_nn = has_nn_ic_pins() if callable(has_nn_ic_pins) else bool(has_nn_ic_pins)
    if has_nn:
        return "keep"
    # Keep only if confirmed by a part number (attached or interior OCR).
    if (
        (not el.part_number and not has_interior_ic_tok)
        or min(sbw, sbh) < 16
        or max(sbw, sbh) / max(1.0, float(min(sbw, sbh))) > 9.5
    ):
        return "drop"
    return "snap"


def _screen_ic_element(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    elements: List[DetectedElement],
    idx: int,
    el: DetectedElement,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    vision_ic_pins: Optional[Sequence[Any]],
    ic_pool_all: List[DetectedElement],
    *,
    snap_cache: Optional[_SnapCache] = None,
    assoc_cache: Optional[Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]]] = None,
) -> bool:
    """Validate / snap one `ic` element in-place. Returns True when it should be dropped."""
    cache = assoc_cache if assoc_cache is not None else {}

    def _has_nn_ic_pins() -> bool:
        if not vision_ic_pins:
            return False
        key = (id(el), el.comp_type, tuple(int(v) for v in el.bbox), len(ic_pool_all))
        if key not in cache:
            cache[key] = _associate_vision_ic_pins(
                el, el.bbox, vision_ic_pins, ic_pool_all, clean_bin=clean_bin, _snap_cache=snap_cache
            )
        return len(cache[key]) >= 2

    bx, by, bw, bh = el.bbox
    enclosed_other = _count_enclosed_components(elements, idx, bx, by, bw, bh)
    if enclosed_other >= 2 and not el.part_number and not _has_nn_ic_pins():
        return True
    snapped, valid_frame = _snap_ic_frame_cached(clean_bin, el.bbox, snap_cache)
    sx, sy, sbw, sbh = snapped
    has_interior_ic_tok = any(
        tok.role == "part_number"
        and tok.comp_hint in ("ic", "opamp", "opamp2", None)
        and (sx - 12) <= tok.cx <= (sx + sbw + 12)
        and (sy - 12) <= tok.cy <= (sy + sbh + 12)
        for tok in (ocr_tokens or ())
    )
    # Tiny single-circle terminal badges misdetected as a miniature 'ic'.
    if (
        max(sbw, sbh) < 56
        and max(bw, bh) < 56
        and not el.part_number
        and not has_interior_ic_tok
        and not _has_nn_ic_pins()
    ):
        return True
    enclosed_after = _count_enclosed_components(elements, idx, sx, sy, sbw, sbh)
    if enclosed_after >= 2 and not el.part_number and not _has_nn_ic_pins():
        return True
    if not valid_frame:
        action = _resolve_ic_without_valid_frame(
            gray, clean_bin, el, bw, bh, sbw, sbh, _has_nn_ic_pins, has_interior_ic_tok
        )
        if action == "keep":
            return False
        if action == "drop":
            return True
    el.bbox = snapped
    el.cx = snapped[0] + 0.5 * snapped[2]
    el.cy = snapped[1] + 0.5 * snapped[3]
    return False


def _prefilter_and_snap_ic_elements(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    elements: List[DetectedElement],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    vision_ic_pins: Optional[Sequence[Any]],
    *,
    snap_cache: Optional[_SnapCache] = None,
    assoc_cache: Optional[Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]]] = None,
) -> None:
    """Reclassify boxed op-amps, drop false-positive ICs and snap IC frames."""
    drop_indices: List[int] = []
    ic_pool_all = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
    for idx, el in enumerate(elements):
        if el.comp_type in ("opamp", "opamp2"):
            _maybe_reclassify_boxed_opamp_as_ic(gray, clean_bin, el, snap_cache=snap_cache)
            continue
        if el.comp_type != "ic":
            continue
        if _screen_ic_element(
            gray,
            clean_bin,
            elements,
            idx,
            el,
            ocr_tokens,
            vision_ic_pins,
            ic_pool_all,
            snap_cache=snap_cache,
            assoc_cache=assoc_cache,
        ):
            drop_indices.append(idx)
    for idx in reversed(drop_indices):
        elements.pop(idx)


def _build_ic_pin_ports(
    el: DetectedElement,
    pins: Sequence[Dict[str, Any]],
    image_shape: Tuple[int, ...],
) -> List[Dict[str, Any]]:
    """Build graph-tracer ports for every connected numbered IC pin."""
    ih_img, iw_img = image_shape[:2]
    out_off = 8.0 if el.comp_type == "ic" else 0.0
    port_src = "nn_ic_pin" if el.annotations.get("ic_pin_source") == "nn" else "ic_pin_extractor"
    pin_ports: List[Dict[str, Any]] = []
    for p in pins:
        if not p.get("connected", True):
            continue
        sd = p["side"]
        if "port_x" in p and "port_y" in p:
            px_p = float(p["port_x"])
            py_p = float(p["port_y"])
        else:
            px_p = float(p["x"]) + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))
            py_p = float(p["y"]) + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))
        px_p = max(0.0, min(float(iw_img - 1), px_p))
        py_p = max(0.0, min(float(ih_img - 1), py_p))
        pin_ports.append({
            "name": f"pin{p['pin']}",
            "pin": str(p["pin"]),
            "side": sd,
            "x": px_p,
            "y": py_p,
            "source": port_src,
        })
    return pin_ports


def enrich_ic_elements_with_pins(
    gray: np.ndarray,
    binary: np.ndarray,
    elements: List[DetectedElement],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
) -> int:
    """
    Enrich every `ic` and multi-pin `opamp`/`opamp2` element in-place with:
      - post-snap co-linear DIP frame unification (guaranteeing wide DIP ICs are ONE element),
      - snapped DIP ink frame bbox (`ic` only, or expanded frame for NN-pin ICs/badges),
      - `el.annotations["ic_pins"]` = list of numbered pins (`pin`, `side`, `x`, `y`, `rel_pos`, `connected`, optional `voltage`),
      - `el.annotations["ic_pin_source"]` = `"nn"` when driven by class-24 NN `ic_pin` detections else `"legacy"`,
      - `el.annotations["pin_count"]` = exact count,
      - exact perimeter wire ports added to `el.ports` so `graph_tracer` traces every numbered IC pin!

    Returns total number of IC/opamp elements enriched with pin numbers.
    """
    clean_bin = _strip_chromatic_red_pink(binary, bgr)
    snap_cache: _SnapCache = {}
    assoc_cache: Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]] = {}
    if isinstance(elements, list):
        _prefilter_and_snap_ic_elements(
            gray,
            clean_bin,
            elements,
            ocr_tokens,
            vision_ic_pins,
            snap_cache=snap_cache,
            assoc_cache=assoc_cache,
        )

    enriched = 0
    ic_pool_post = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
    post_drop_ids: Set[int] = set()
    for el in elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        if vision_ic_pins:
            el_key = (id(el), el.comp_type, tuple(int(v) for v in el.bbox), len(ic_pool_post))
            if el_key in assoc_cache:
                el_nn_pins = assoc_cache[el_key]
            else:
                el_nn_pins = _associate_vision_ic_pins(
                    el, el.bbox, vision_ic_pins, ic_pool_post, clean_bin=clean_bin, _snap_cache=snap_cache
                )
                assoc_cache[el_key] = el_nn_pins
        else:
            el_nn_pins = None
        frame, pins = extract_ic_pins_and_numbers(
            gray,
            binary,
            el,
            ocr_tokens=ocr_tokens,
            snap_bbox=(el.comp_type == "ic"),
            bgr=bgr,
            vision_ic_pins=el_nn_pins,
            _pins_preassociated=True,
            _clean_bin=clean_bin,
            _snap_cache=snap_cache,
        )
        if not pins:
            continue
        # Reject false-positive non-IC boxes (no part number, no NN pins, <= 2 leads).
        if (
            el.comp_type == "ic"
            and not el.part_number
            and el.annotations.get("ic_pin_source") != "nn"
            and not el.annotations.get("has_circled_badges")
            and len(pins) <= 2
        ):
            post_drop_ids.add(id(el))
            continue

        if (
            el.comp_type == "ic"
            or el.annotations.get("has_circled_badges")
            or el.annotations.get("ic_pin_source") == "nn"
        ):
            fx, fy, fw, fh = frame
            el.bbox = (fx, fy, fw, fh)
            el.cx = fx + 0.5 * fw
            el.cy = fy + 0.5 * fh

        el.annotations["ic_pins"] = pins
        el.annotations["pin_count"] = len(pins)
        el.vector_evidence["pin_count"] = len(pins)

        if el.comp_type == "ic" or len(pins) >= 4 or el.annotations.get("ic_pin_source") == "nn":
            pin_ports = _build_ic_pin_ports(el, pins, gray.shape)
            if pin_ports:
                el.ports = pin_ports
        enriched += 1

    if post_drop_ids:
        elements[:] = [el for el in elements if id(el) not in post_drop_ids]

    return enriched


def bind_traced_nets_to_ic_pins(
    elements: Sequence[DetectedElement],
    components: Sequence[Any],
    trace_result: Any,
) -> None:
    """
    Attach traced electrical net names (`"net"`) from `GraphTraceResult` onto each
    numbered pin entry in `comp.annotations["ic_pins"]` (and `el.annotations["ic_pins"]`).
    """
    if trace_result is None:
        return
    elem_pin_nets = getattr(trace_result, "element_pin_nets", None) or {}
    comp_touches = getattr(trace_result, "comp_touches", None) or {}
    traced_segs = getattr(trace_result, "traced_segments", None) or []

    def _pt_seg_dist(px: float, py: float, seg: Any) -> float:
        x1, y1, x2, y2 = float(seg.x1), float(seg.y1), float(seg.x2), float(seg.y2)
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    for comp_idx, (el, comp) in enumerate(zip(elements, components)):
        ic_pins = comp.annotations.get("ic_pins")
        if not ic_pins:
            continue
        net_map = elem_pin_nets.get(el.id) or {}
        touches = comp_touches.get(comp_idx) or []

        for pin_obj in ic_pins:
            pnum = str(pin_obj.get("pin", ""))
            if not pin_obj.get("connected", True):
                pin_obj["net"] = "NC"
                continue
            net = net_map.get(f"pin{pnum}") or net_map.get(pnum)
            px = float(pin_obj.get("port_x", pin_obj.get("x", 0.0)))
            py = float(pin_obj.get("port_y", pin_obj.get("y", 0.0)))
            if not net and touches:
                best_t = min(
                    touches,
                    key=lambda t: math.hypot(float(getattr(t, "x", 0.0)) - px, float(getattr(t, "y", 0.0)) - py),
                )
                if math.hypot(float(getattr(best_t, "x", 0.0)) - px, float(getattr(best_t, "y", 0.0)) - py) <= 28.0:
                    net = getattr(best_t, "net_name", None)
            if not net and traced_segs:
                best_s = None
                best_d = 22.0
                for seg in traced_segs:
                    if not getattr(seg, "net_name", None):
                        continue
                    d = _pt_seg_dist(px, py, seg)
                    if d < best_d:
                        best_d = d
                        best_s = seg
                if best_s is not None:
                    net = best_s.net_name
            if net:
                pin_obj["net"] = str(net)
        el.annotations["ic_pins"] = ic_pins
