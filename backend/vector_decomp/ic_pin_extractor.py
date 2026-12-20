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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .electronics_ocr import is_electronics_ocr_available, recognize_general_ocr_crops
from .ocr_annotator import _get_ocr_engine
from .schema import AnnotatedTextToken, DetectedElement
import logging

_log = logging.getLogger(__name__)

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
    if bw < 28 or bh < 24:
        return bx, by, bw, bh

    # Wide outward search ONLY along the major axis (horizontal for wide DIP, vertical for tall DIP);
    # keep perpendicular wall search tight (<= 34px) so boxes never jump onto unrelated adjacent ICs!
    pad_x = max(18, int(bw * 0.85)) if bw >= bh else min(34, max(16, int(bw * 0.22)))
    pad_y = min(34, max(16, int(bh * 0.22))) if bw >= bh else max(18, int(bh * 0.85))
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
) -> List[Dict[str, Any]]:
    """
    Discover printed interior pin numbers along the clean inner perimeter bands
    of a rectangular DIP/SIP IC box (top/bottom for horizontal DIP, left/right
    for vertical DIP) and recognize all of them in a single batched CRNN call.

    Captures even unwired NC pins (e.g. Pioneer HA1137 pin 15) and pin columns
    where exterior DC voltage text crowds the wire.
    """
    ih, iw = gray.shape[:2]
    x0, y0, bw, bh = frame
    x1, y1 = x0 + bw, y0 + bh
    horiz = bw >= bh
    near_square = (max(bw, bh) / float(max(1, min(bw, bh)))) <= 1.35

    band_entries: List[Tuple[str, float, float, np.ndarray]] = []  # (side, gx, gy, gray_crop)

    if near_square:
        # Compact 4-sided square IC (e.g. Pioneer TA7061AP): scan all 4 inner bands and
        # assign each interior digit to its strictly closest wall (T/B/L/R) so L/R pins
        # near the corners are never dumped onto T/B!
        band_h = max(22, min(42, int(bh * 0.30)))
        band_w = max(22, min(42, int(bw * 0.30)))
        sides_spec = [
            ("T", x0 + 6, y0 + 5, x1 - 6, min(y1 - 6, y0 + band_h), float(y0)),
            ("B", x0 + 6, max(y0 + 6, y1 - band_h), x1 - 6, y1 - 5, float(y1)),
            ("L", x0 + 5, y0 + 6, min(x1 - 6, x0 + band_w), y1 - 6, float(x0)),
            ("R", max(x0 + 6, x1 - band_w), y0 + 6, x1 - 5, y1 - 6, float(x1)),
        ]
    elif horiz:
        band_h = max(22, min(46, int(bh * 0.32)))
        sides_spec = [
            ("T", x0 + 6, y0 + 5, x1 - 6, min(y1 - 6, y0 + band_h), float(y0)),
            ("B", x0 + 6, max(y0 + 6, y1 - band_h), x1 - 6, y1 - 5, float(y1)),
        ]
    else:
        band_w = max(22, min(48, int(bw * 0.32)))
        sides_spec = [
            ("L", x0 + 5, y0 + 6, min(x1 - 6, x0 + band_w), y1 - 6, float(x0)),
            ("R", max(x0 + 6, x1 - band_w), y0 + 6, x1 - 5, y1 - 6, float(x1)),
        ]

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
        merge_kx = 7 if (horiz and not near_square) else 5
        merged = cv2.dilate(sub_bin, np.ones((3, merge_kx), np.uint8))
        n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(merged, connectivity=8)

        band_max_h = (yb_c - ya_c) - 1
        for lid in range(1, n_lbl):
            cw = int(stats[lid, cv2.CC_STAT_WIDTH])
            ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
            area = int(stats[lid, cv2.CC_STAT_AREA])
            lx = int(stats[lid, cv2.CC_STAT_LEFT])
            ly = int(stats[lid, cv2.CC_STAT_TOP])
            # Filter out tiny specks, long internal schematic words (`HA1137`), or frame-touching artifacts
            if ch < 9 or cw < 6 or area < 35:
                continue
            if cw > 56 or ch > max(38, band_max_h):
                continue
            cx = xa_c + float(cents[lid][0])
            cy = ya_c + float(cents[lid][1])
            if near_square:
                # Only keep glyph on the wall it is strictly closest to!
                d_walls = {"T": abs(cy - y0), "B": abs(y1 - cy), "L": abs(cx - x0), "R": abs(x1 - cx)}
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
        # Aspect-aware consistency prior: tall boxes (`bh >= 1.25*bw`, e.g. Yamaha uPC-16C)
        # strongly favor vertical-base R/L op-amps; wide boxes (`bw >= 1.35*bh`) favor U/D.
        asp_bonus = 0.0
        if adir_c in ("R", "L") and bh >= 1.25 * max(1, bw):
            asp_bonus = 0.14
        elif adir_c in ("U", "D") and bw >= 1.35 * max(1, bh):
            asp_bonus = 0.14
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
        sc_c = float(min(covs)) + 0.65 * (sum(covs) / 3.0) + 0.25 * float(covs[0]) + asp_bonus + edge_bonus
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


def has_valid_opamp_triangle(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[bool, str, Tuple[int, int, int, int]]:
    """
    Verify whether `bbox` encloses a genuine drawn triangular op-amp / triangular IC package
    (isosceles hollow triangle with high triangle fill ratio >= 0.72 and all 3 walls drawn,
    clearly distinct from a 4-walled rectangular DIP IC).

    Returns `(is_valid_triangle, apex_dir, snapped_bbox)`.
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    if min(bw, bh) < 24 or max(bw, bh) / float(max(1, min(bw, bh))) > 2.6:
        return False, "R", (bx, by, bw, bh)

    va, vb, vapex, apex_dir, fill_ratio, wall_covs, fitted_ok = _fit_opamp_triangle_geom(binary, (bx, by, bw, bh))
    if not _is_isosceles_opamp_triangle(va, vb, vapex, apex_dir):
        return False, apex_dir, (bx, by, bw, bh)
    xs = [va[0], vb[0], vapex[0]]
    ys = [va[1], vb[1], vapex[1]]
    tx0 = max(0, int(round(min(xs))))
    ty0 = max(0, int(round(min(ys))))
    tx1 = min(iw - 1, int(round(max(xs))))
    ty1 = min(ih - 1, int(round(max(ys))))
    tw, th = tx1 - tx0, ty1 - ty0
    if min(tw, th) < 24 or max(tw, th) / float(max(1, min(tw, th))) > 2.2:
        return False, apex_dir, (bx, by, bw, bh)
    # A genuine triangular op-amp fills most of its detection bbox (reject tiny internal
    # amplifier triangles drawn inside a large rectangular DIP IC block diagram like uPC1161!)
    if tw < 0.65 * bw or th < 0.65 * bh:
        return False, apex_dir, (bx, by, bw, bh)

    mean_cov = sum(wall_covs) / 3.0
    min_cov = min(wall_covs)
    # Reject 4-walled rectangles (even badged/shaded DIP frames with >=3 walls >= 0.55)
    rect_covs = measure_ic_frame_walls(binary, (bx, by, bw, bh))
    if sum(1 for c in rect_covs if c >= 0.55) >= 3:
        return False, apex_dir, (bx, by, bw, bh)

    if fitted_ok and fill_ratio >= 0.72 and mean_cov >= 0.60 and min_cov >= 0.42:
        return True, apex_dir, (tx0, ty0, tw, th)
    if (not fitted_ok) and mean_cov >= 0.74 and min_cov >= 0.60:
        return True, apex_dir, (tx0, ty0, tw, th)
    return False, apex_dir, (bx, by, bw, bh)


def _find_opamp_triangle_vertices(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], bool]:
    """
    Backwards-compatible wrapper returning `(v_base_a, v_base_b, v_apex, points_right)`.
    """
    va, vb, vapex, apex_dir, _, _, _ = _fit_opamp_triangle_geom(binary, bbox)
    return va, vb, vapex, (apex_dir in ("R", "D"))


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
    ih, iw = binary.shape[:2]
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
    leads: List[Dict[str, Any]] = []

    def _cluster_indices(hit: np.ndarray, min_gap: int = 8) -> List[float]:
        if hit.size == 0:
            return []
        groups: List[List[int]] = [[int(hit[0])]]
        for idx in hit[1:]:
            if int(idx) - groups[-1][-1] <= min_gap:
                groups[-1].append(int(idx))
            else:
                groups.append([int(idx)])
        return [0.5 * (g[0] + g[-1]) for g in groups if (g[-1] - g[0] + 1) <= 16]

    if apex_dir in ("R", "L"):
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
            for cy_rel in _cluster_indices(np.where(row_blend >= thr_b)[0], min_gap=max(6, min(10, int(tri_h * 0.14)))):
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
        x_max_s = int(round(max(base_x, ax) - max(12.0, tri_w * 0.12)))
        if x_max_s > x_min_s + 4:
            for side, v_start, direction in (
                ("T", v_top, -1),
                ("B", v_bot, +1),
            ):
                xs_hits: List[int] = []
                for x in range(max(0, x_min_s), min(iw, x_max_s + 1)):
                    denom_x = ax - v_start[0]
                    t = (x - v_start[0]) / denom_x if abs(denom_x) > 1e-6 else 0.0
                    if t < 0.04 or t > 0.92:
                        continue
                    y_edge = v_start[1] + t * (ay - v_start[1])
                    if direction < 0:
                        ya = max(0, int(round(y_edge)) - 26)
                        yb = max(0, int(round(y_edge)) - 3)
                        gap_a, gap_b = max(0, int(round(y_edge)) - 8), max(0, int(round(y_edge)) - 2)
                    else:
                        ya = min(ih, int(round(y_edge)) + 3)
                        yb = min(ih, int(round(y_edge)) + 26)
                        gap_a, gap_b = min(ih, int(round(y_edge)) + 2), min(ih, int(round(y_edge)) + 8)
                    if yb - ya < 12 or gap_b - gap_a < 4:
                        continue
                    col_raw = float(ink[ya:yb, x].mean())
                    col_3 = float(ink[ya:yb, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                    gap_touch = float(ink[gap_a:gap_b, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                    if 0.65 * col_raw + 0.35 * col_3 >= 0.82 and gap_touch >= 0.85:
                        xs_hits.append(x)

                for cx in _cluster_indices(np.array(xs_hits, dtype=np.int32), min_gap=8):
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
    else:
        # Vertical op-amp triangle (apex_dir == "D" or "U")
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
            for cx_rel in _cluster_indices(np.where(col_blend >= 0.78)[0], min_gap=10):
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
        y_max_s = int(round(max(base_y, ay) - max(12.0, tri_h * 0.12)))
        if y_max_s > y_min_s + 4:
            for side, v_start, direction in (
                ("L", v_left, -1),
                ("R", v_right, +1),
            ):
                ys_hits: List[int] = []
                for y in range(max(0, y_min_s), min(ih, y_max_s + 1)):
                    denom_y = ay - v_start[1]
                    t = (y - v_start[1]) / denom_y if abs(denom_y) > 1e-6 else 0.0
                    if t < 0.04 or t > 0.92:
                        continue
                    x_edge = v_start[0] + t * (ax - v_start[0])
                    if direction < 0:
                        xa = max(0, int(round(x_edge)) - 26)
                        xb = max(0, int(round(x_edge)) - 3)
                        gap_a, gap_b = max(0, int(round(x_edge)) - 8), max(0, int(round(x_edge)) - 2)
                    else:
                        xa = min(iw, int(round(x_edge)) + 3)
                        xb = min(iw, int(round(x_edge)) + 26)
                        gap_a, gap_b = min(iw, int(round(x_edge)) + 2), min(iw, int(round(x_edge)) + 8)
                    if xb - xa < 12 or gap_b - gap_a < 4:
                        continue
                    row_raw = float(ink[y, xa:xb].mean())
                    row_3 = float(ink[max(0, y - 1) : min(ih, y + 2), xa:xb].max(axis=0).mean())
                    gap_touch = float(ink[max(0, y - 1) : min(ih, y + 2), gap_a:gap_b].max(axis=0).mean())
                    if 0.65 * row_raw + 0.35 * row_3 >= 0.82 and gap_touch >= 0.85:
                        ys_hits.append(y)

                for cy in _cluster_indices(np.array(ys_hits, dtype=np.int32), min_gap=8):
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

    # Deduplicate any overlapping corner hits within 12px
    dedup: List[Dict[str, Any]] = []
    for ld in sorted(leads, key=lambda d: (d["side"], d["x"], d["y"])):
        if any(math.hypot(ld["x"] - d["x"], ld["y"] - d["y"]) < 12.0 for d in dedup):
            continue
        dedup.append(ld)
    return dedup, (v_a, v_b, v_apex, apex_dir)


def detect_triangular_opamps(
    binary: np.ndarray,
    existing_elements: Sequence[DetectedElement] = (),
    *,
    bgr: Optional[np.ndarray] = None,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    min_dim: int = 28,
    max_dim: int = 620,
) -> List[DetectedElement]:
    """
    Fast, wire-immune deterministic detector for hollow triangular integrated circuits
    (op-amps, comparators, triangular hybrid amp blocks) pointing Right, Left, Up, or Down.

    Uses the double geometric separation criterion on enclosed white interiors (plus red-channel
    recovery for pink-halftone shaded Toshiba/Japanese manual triangles):
      - `hull_area / minEnclosingTriangle_area >= 0.72` (triangles ~0.85-0.98 vs rects ~0.50),
      - `hull_area / (bbox_w * bbox_h) <= 0.64` (triangles ~0.50 vs rects ~0.95 / circles ~0.78),
      - all 3 drawn triangle walls verified in ink (`mean >= 0.58, min >= 0.42`),
      - at least 2 flat-base leads (or 1 base + >= 1 rail) AND >= 1 apex lead.
    """
    if binary is None or binary.size == 0:
        return []

    ih, iw = binary.shape[:2]
    # Build clean scan masks: primary binary + optional red-channel binary for pink-shaded triangles
    scan_bins: List[np.ndarray] = [(binary > 0).astype(np.uint8) * 255]
    if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (ih, iw):
        red_diff = bgr[:, :, 2].astype(np.int16) - bgr[:, :, 1].astype(np.int16)
        if float(np.mean(red_diff >= 12)) >= 0.004:
            red_ch = bgr[:, :, 2]
            red_bin = (red_ch < 175).astype(np.uint8) * 255
            scan_bins.append(red_bin)

    existing_boxes: List[Tuple[int, int, int, int, str]] = [
        (int(e.bbox[0]), int(e.bbox[1]), int(e.bbox[2]), int(e.bbox[3]), str(e.comp_type))
        for e in existing_elements
    ]
    excl_list = list(exclude_rects or [])
    rot_map = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}

    found: List[DetectedElement] = []

    def _overlaps_existing(tx0: int, ty0: int, tw: int, th: int) -> bool:
        tx1, ty1 = tx0 + tw, ty0 + th
        tcx, tcy = tx0 + 0.5 * tw, ty0 + 0.5 * th
        for rx0, ry0, rx1, ry1 in excl_list:
            if rx0 <= tcx <= rx1 and ry0 <= tcy <= ry1:
                return True
        area_t = float(max(1, tw * th))
        for ex, ey, ew, eh, ect in existing_boxes:
            ix0, iy0 = max(tx0, ex), max(ty0, ey)
            ix1, iy1 = min(tx1, ex + ew), min(ty1, ey + eh)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = float((ix1 - ix0) * (iy1 - iy0))
            area_e = float(max(1, ew * eh))
            iou = inter / max(1.0, area_t + area_e - inter)
            cov_min = inter / min(area_t, area_e)
            if ect in ("opamp", "opamp2", "ic") and (iou >= 0.25 or cov_min >= 0.45):
                return True
            if ect in ("diode", "zener", "gnd") and iou >= 0.40:
                return True
        for fe in found:
            fx, fy, fw, fh = fe.bbox
            ix0, iy0 = max(tx0, fx), max(ty0, fy)
            ix1, iy1 = min(tx1, fx + fw), min(ty1, fy + fh)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                if inter / min(area_t, float(max(1, fw * fh))) >= 0.35:
                    return True
        return False

    for bin_img in scan_bins:
        # Try both crisp raw white interiors AND 1px-sealed interiors (recovers low-DPI triangles
        # with a 1-2px scan crack in a diagonal edge while measuring walls & leads on raw bin_img!)
        sealed = cv2.dilate(bin_img, np.ones((3, 3), np.uint8))
        for search_bin, pad_out in ((bin_img, 2), (sealed, 3)):
            white = (search_bin == 0).astype(np.uint8) * 255
            n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)
            for lid in range(1, n_lbl):
                sx = int(stats[lid, cv2.CC_STAT_LEFT])
                sy = int(stats[lid, cv2.CC_STAT_TOP])
                sw = int(stats[lid, cv2.CC_STAT_WIDTH])
                sh = int(stats[lid, cv2.CC_STAT_HEIGHT])
                area = int(stats[lid, cv2.CC_STAT_AREA])
                if sx <= 1 or sy <= 1 or sx + sw >= iw - 1 or sy + sh >= ih - 1:
                    continue
                if sw < min_dim or sh < min_dim or sw > max_dim or sh > max_dim:
                    continue
                if area < 340:
                    continue
                aspect = max(sw, sh) / float(max(1, min(sw, sh)))
                if aspect > 2.35:
                    continue
                box_fill = area / float(max(1, sw * sh))
                if box_fill < 0.26 or box_fill > 0.62:
                    continue

                # Extract tight ROI mask for fast contour + minEnclosingTriangle check
                sub_m = (lbl_map[sy : sy + sh, sx : sx + sw] == lid).astype(np.uint8) * 255
                cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts:
                    continue
                big = max(cnts, key=cv2.contourArea)
                hull = cv2.convexHull(big)
                hull_area = float(cv2.contourArea(hull))
                if hull_area < 340.0 or (hull_area / float(max(1, sw * sh))) > 0.64:
                    continue
                tri_area, tri_pts = cv2.minEnclosingTriangle(hull)
                if tri_pts is None or tri_area < 360.0:
                    continue
                tri_fill = hull_area / max(1.0, float(tri_area))
                if tri_fill < 0.76:
                    continue

                pts_g = [(float(p[0] + sx), float(p[1] + sy)) for p in np.asarray(tri_pts, dtype=np.float32).reshape(-1, 2)]
                if len(pts_g) != 3:
                    continue
                va, vb, vapex, apex_dir = _classify_triangle_vertices(pts_g)
                if not _is_isosceles_opamp_triangle(va, vb, vapex, apex_dir):
                    continue
                # Expand slightly from interior white onto drawn ink wall centerline
                tx0 = max(0, int(round(min(p[0] for p in pts_g))) - pad_out)
                ty0 = max(0, int(round(min(p[1] for p in pts_g))) - pad_out)
                tx1 = min(iw - 1, int(round(max(p[0] for p in pts_g))) + pad_out)
                ty1 = min(ih - 1, int(round(max(p[1] for p in pts_g))) + pad_out)
                tw, th = tx1 - tx0, ty1 - ty0
                if min(tw, th) < min_dim or _overlaps_existing(tx0, ty0, tw, th):
                    continue

                # Verify all 3 drawn triangle walls have solid ink on the UN-DILATED binary!
                wall_covs = _measure_triangle_wall_coverage(bin_img, va, vb, vapex, tol=3)
                if (sum(wall_covs) / 3.0) < 0.62 or min(wall_covs) < 0.45:
                    continue

                # Reject if this triangle encloses >= 2 existing discrete components (wire frame triangle)
                enclosed_other = sum(
                    1
                    for ex, ey, ew, eh, ect in existing_boxes
                    if ect not in ("opamp", "opamp2", "ic", "gnd")
                    and (tx0 + 6) <= (ex + 0.5 * ew) <= (tx1 - 6)
                    and (ty0 + 6) <= (ey + 0.5 * eh) <= (ty1 - 6)
                )
                if enclosed_other >= 2:
                    continue

                # Verify real electrical leads on base & apex via perimeter lead detector
                leads, _ = _detect_opamp_perimeter_leads(bin_img, (tx0, ty0, tw, th))
                base_side = {"R": "L", "L": "R", "U": "B", "D": "T"}[apex_dir]
                apex_side = {"R": "R", "L": "L", "U": "T", "D": "B"}[apex_dir]
                base_leads = [ld for ld in leads if ld["side"] == base_side]
                apex_leads = [ld for ld in leads if ld["side"] == apex_side]
                rail_leads = [ld for ld in leads if ld["side"] not in (base_side, apex_side)]

                if not (len(apex_leads) >= 1 and (len(base_leads) >= 2 or (len(base_leads) >= 1 and len(rail_leads) >= 1))):
                    continue

                pol_flipped = _detect_opamp_input_polarities(bin_img, va, vb, vapex, apex_dir, leads)
                comp_type = "opamp2" if (len(leads) >= 4 or len(rail_leads) >= 1) else "opamp"
                conf = round(min(0.96, 0.85 + 0.07 * min(1.0, (tri_fill - 0.74) / 0.22) + 0.04 * (len(base_leads) >= 2)), 3)

                ports_out: List[Dict[str, Any]] = []
                for ld in leads:
                    pname = None
                    if ld["side"] == apex_side:
                        pname = "out"
                    elif ld.get("input_polarity") == "+":
                        pname = "in_pos"
                    elif ld.get("input_polarity") == "-":
                        pname = "in_neg"
                    ports_out.append({
                        "name": pname or f"p_{ld['side']}",
                        "side": ld["side"],
                        "x": float(ld["x"]),
                        "y": float(ld["y"]),
                        "source": "triangle_opamp",
                    })

                ann: Dict[str, Any] = {
                    "ic_shape": "triangle",
                    "apex_dir": apex_dir,
                }
                if pol_flipped is not None:
                    ann["invert_polarity_flipped"] = bool(pol_flipped)

                found.append(
                    DetectedElement(
                        id="",
                        comp_type=comp_type,
                        bbox=(tx0, ty0, tw, th),
                        cx=tx0 + 0.5 * tw,
                        cy=ty0 + 0.5 * th,
                        rotation=rot_map[apex_dir],
                        confidence=conf,
                        ports=ports_out,
                        annotations=ann,
                        vector_evidence={
                            "triangular_ic": True,
                            "ic_shape": "triangle",
                            "apex_dir": apex_dir,
                            "tri_fill": round(tri_fill, 3),
                            "wall_cov": round(sum(wall_covs) / 3.0, 3),
                            "base_port_count": len(base_leads),
                            "apex_port_count": len(apex_leads),
                            "rail_port_count": len(rail_leads),
                            "inferred_rotation": rot_map[apex_dir],
                        },
                    )
                )
    return found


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
    for lid in range(1, n_lbl):
        cw = int(stats[lid, cv2.CC_STAT_WIDTH])
        ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if ch < 7 or ch > 34 or cw < 3 or cw > 30 or area < 14:
            continue
        all_cands_raw.append((rx0 + float(cents[lid][0]), ry0 + float(cents[lid][1]), cw, ch))

    filtered_blobs: List[Tuple[float, float, np.ndarray]] = []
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
        crop = gray[max(0, ly - 3) : min(ih, ly + ch + 3), max(0, lx - 3) : min(iw, lx + cw + 3)]
        filtered_blobs.append((gx, gy, crop))

    if not filtered_blobs:
        return []

    rec_pins = _recognize_isolated_pin_crops([b[2] for b in filtered_blobs], max_pin=max_pin)
    out: List[Tuple[int, float, float]] = []
    for (gx, gy, _), pval in zip(filtered_blobs, rec_pins):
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
    (T/B for horizontal DIP, L/R for vertical DIP, or single-row SIP) using
    maximum-agreement arithmetic progression fitting over OCR-read digits.
    """
    bx, by, bw, bh = frame
    # Never run 2-sided DIP arithmetic sequence filling on compact 4-sided square ICs
    # (e.g. Pioneer TA7061AP where pins sit on all 4 sides L/R/T/B!).
    active_sides = {ld["side"] for ld in leads}
    if (max(bw, bh) / float(max(1, min(bw, bh)))) <= 1.35 and len(active_sides) >= 3:
        return
    horiz = bw >= bh
    if horiz:
        side_a = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
        side_b = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    else:
        side_a = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: d["y"])
        side_b = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: d["y"])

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
    if na >= 2 and nb >= 2:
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

    # Case 2: Single-row SIP or asymmetric DIP (fit each side independently if >= 2 leads)
    for side_leads in (side_a, side_b):
        n = len(side_leads)
        if n < 2:
            continue
        obs = [(i, ld["ocr_pin"]) for i, ld in enumerate(side_leads) if ld.get("ocr_pin") is not None]
        if len(obs) < 2:
            continue
        cands: List[List[int]] = []
        for idx, val in obs:
            for step in (1, -1):
                start = val - step * idx
                seq = [start + step * k for k in range(n)]
                if all(1 <= p <= 40 for p in seq):
                    cands.append(seq)
        hits, seq = _best_seq(side_leads, cands)
        if seq is not None and hits >= 2:
            for ld, p in zip(side_leads, seq):
                ld["pin"] = str(p)
                ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"


def _clean_wide_dip_tb_symmetry(
    leads: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
    clean_bin: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Enforce clean DIP package geometry on wide horizontal T/B-only DIPs (`bw > 2.2 * bh`,
    e.g. HA1137, LA3311, HA1156W, IC201) — compatible with BOTH `nn` and `legacy` paths:
      1. Drop phantom end-wall `L`/`R` stray wires when `T`/`B` already form the DIP rows
         (never touching 4-sided circled-badge ICs like HA11211/uPC1161!).
      2. Drop un-OCR'd extreme corner-grazing `T`/`B` leads sitting within `<= 8px` of the
         vertical `L`/`R` end wall (e.g. stray R26 wire grazing HA1137's right corner!).
      3. Repair asymmetric corner-pin swaps (`(k+1)` on one row with an un-OCR'd corner outlier
         outside an OCR-verified `1..k` block, while the opposite row has `k-1` complementary
         pins missing the exact matching corner pin `2k`, e.g. LA3311 pin 16!).
    """
    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    if fbw <= 2.2 * max(1, fbh):
        return leads

    t_lds = [ld for ld in leads if ld["side"] == "T"]
    b_lds = [ld for ld in leads if ld["side"] == "B"]
    l_lds = [ld for ld in leads if ld["side"] == "L"]
    r_lds = [ld for ld in leads if ld["side"] == "R"]

    # 1. Suppress phantom end-wall L/R leaks on wide T/B-only DIPs
    if len(t_lds) >= 4 and len(b_lds) >= 4 and (
        len(l_lds) == 0 or len(r_lds) == 0 or (len(l_lds) + len(r_lds) <= 2 and len(t_lds) + len(b_lds) >= 12)
    ):
        leads = [ld for ld in leads if ld["side"] in ("T", "B")]

    # 2. Drop extreme corner-grazing un-OCR'd leads within <= 8px of vertical L/R wall
    filtered: List[Dict[str, Any]] = []
    for ld in leads:
        if ld["side"] in ("T", "B") and ld.get("ocr_pin") is None:
            lx = float(ld["x"])
            if (lx - fx0) <= 8.0 or (fx1 - lx) <= 8.0:
                continue
        filtered.append(ld)
    leads = filtered

    # 3. Repair asymmetric (k+1) vs (k-1) corner-pin placement on verified T/B DIPs (e.g. LA3311 pin 16!)
    t_lds = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    b_lds = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    if abs(len(t_lds) - len(b_lds)) == 2 and min(len(t_lds), len(b_lds)) >= 5:
        long_side, short_side, short_name, short_y = (
            (b_lds, t_lds, "T", float(fy0)) if len(b_lds) > len(t_lds) else (t_lds, b_lds, "B", float(fy1))
        )
        k = len(short_side) + 1  # expected per-row DIP count (e.g. 8 for 16-pin DIP)
        # Check if `long_side` has an OCR-verified contiguous k-pin block `1..k` (or `k..1`)
        # with ONE un-OCR'd outlier sitting at the left or right end!
        for end_drop_idx, core in ((0, long_side[1:]), (len(long_side) - 1, long_side[:-1])):
            outlier = long_side[end_drop_idx]
            if outlier.get("ocr_pin") is not None:
                continue
            fwd_hits = sum(1 for ld, p in zip(core, range(1, k + 1)) if ld.get("ocr_pin") == p)
            rev_hits = sum(1 for ld, p in zip(core, range(k, 0, -1)) if ld.get("ocr_pin") == p)
            if max(fwd_hits, rev_hits) < max(4, k - 2):
                continue
            # Verify `short_side` matches the complementary `(k+1)..(2k)` sequence missing the SAME end!
            comp_seq_left_missing = list(range(2 * k - 1, k, -1)) if fwd_hits >= rev_hits else list(range(k + 2, 2 * k + 1))
            comp_seq_right_missing = list(range(2 * k, k + 1, -1)) if fwd_hits >= rev_hits else list(range(k + 1, 2 * k))
            if end_drop_idx == 0:
                short_hits = sum(1 for ld, p in zip(short_side, comp_seq_left_missing) if ld.get("ocr_pin") == p)
            else:
                short_hits = sum(1 for ld, p in zip(short_side, comp_seq_right_missing) if ld.get("ocr_pin") == p)
            if short_hits < max(3, k - 4):
                continue

            # Drop the stray corner outlier on `long_side` and place the missing corner pin on `short_side`!
            leads = [ld for ld in leads if ld is not outlier]
            xs_s = [float(ld["x"]) for ld in short_side]
            diffs_s = [xs_s[i + 1] - xs_s[i] for i in range(len(xs_s) - 1) if xs_s[i + 1] - xs_s[i] > 8.0]
            pitch_s = float(np.median(diffs_s)) if diffs_s else max(24.0, float(fbw) / float(k + 1))
            if end_drop_idx == 0:
                new_x = max(float(fx0) + 10.0, xs_s[0] - pitch_s)
            else:
                new_x = min(float(fx1) - 10.0, xs_s[-1] + pitch_s)
            # Snap to any real vertical wire stub right outside `short_y` within ±14px
            ih_b, iw_b = clean_bin.shape[:2]
            ink_b = (clean_bin > 0).astype(np.uint8)
            ya_s = max(0, int(round(short_y)) - 16) if short_name == "T" else min(ih_b, int(round(short_y)) + 3)
            yb_s = max(0, int(round(short_y)) - 3) if short_name == "T" else min(ih_b, int(round(short_y)) + 16)
            xa_s = max(fx0 + 6, int(round(new_x)) - 14)
            xb_s = min(fx1 - 6, int(round(new_x)) + 15)
            is_conn = False
            if yb_s - ya_s >= 6 and xb_s > xa_s:
                col_m = ink_b[ya_s:yb_s, xa_s:xb_s].mean(axis=0)
                if col_m.size and float(col_m.max()) >= 0.55:
                    new_x = float(xa_s + int(np.argmax(col_m)))
                    is_conn = True
            missing_pin_num = (2 * k if fwd_hits >= rev_hits else k + 1) if end_drop_idx == 0 else (k + 1 if fwd_hits >= rev_hits else 2 * k)
            leads.append(
                {
                    "side": short_name,
                    "x": round(new_x, 1),
                    "y": round(short_y, 1),
                    "pin": str(missing_pin_num),
                    "ocr_pin": None,
                    "source": "dip_seq",
                    "connected": is_conn,
                }
            )
            break

    # 3b. Complete missing single corner NC pin when one row has an OCR-verified full `k`-pin
    #     block (`1..k` or `k..1`, k >= 6) and the opposite row has `k-1` complementary pins
    #     missing strictly ONE end pin (`2k` or `k+1`, e.g. LA3311 pin 16 on T above pin 1!).
    t_lds = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    b_lds = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    if abs(len(t_lds) - len(b_lds)) == 1 and min(len(t_lds), len(b_lds)) >= 5:
        long_side, short_side, short_name, short_y = (
            (b_lds, t_lds, "T", float(fy0)) if len(b_lds) > len(t_lds) else (t_lds, b_lds, "B", float(fy1))
        )
        k = len(long_side)
        fwd_hits = sum(1 for ld, p in zip(long_side, range(1, k + 1)) if ld.get("ocr_pin") == p)
        rev_hits = sum(1 for ld, p in zip(long_side, range(k, 0, -1)) if ld.get("ocr_pin") == p)
        if max(fwd_hits, rev_hits) >= max(4, k - 2):
            xs_s = [float(ld["x"]) for ld in short_side]
            diffs_s = [xs_s[i + 1] - xs_s[i] for i in range(len(xs_s) - 1) if xs_s[i + 1] - xs_s[i] > 8.0]
            pitch_s = float(np.median(diffs_s)) if diffs_s else max(24.0, float(fbw) / float(k + 1))
            comp_left_missing = list(range(2 * k - 1, k, -1)) if fwd_hits >= rev_hits else list(range(k + 2, 2 * k + 1))
            comp_right_missing = list(range(2 * k, k + 1, -1)) if fwd_hits >= rev_hits else list(range(k + 1, 2 * k))
            left_hits = sum(1 for ld, p in zip(short_side, comp_left_missing) if ld.get("ocr_pin") == p)
            right_hits = sum(1 for ld, p in zip(short_side, comp_right_missing) if ld.get("ocr_pin") == p)
            min_s_hits = max(3, k - 4)
            add_end: Optional[str] = None
            if left_hits >= min_s_hits and left_hits > right_hits and (xs_s[0] - float(long_side[0]["x"])) >= -0.35 * pitch_s:
                if (xs_s[0] - float(fx0)) >= 0.70 * pitch_s:
                    add_end = "L"
            elif right_hits >= min_s_hits and right_hits > left_hits and (float(long_side[-1]["x"]) - xs_s[-1]) >= -0.35 * pitch_s:
                if (float(fx1) - xs_s[-1]) >= 0.70 * pitch_s:
                    add_end = "R"
            if add_end is not None:
                if add_end == "L":
                    new_x = max(float(fx0) + 10.0, xs_s[0] - pitch_s)
                    missing_pin_num = 2 * k if fwd_hits >= rev_hits else k + 1
                else:
                    new_x = min(float(fx1) - 10.0, xs_s[-1] + pitch_s)
                    missing_pin_num = k + 1 if fwd_hits >= rev_hits else 2 * k
                ih_b, iw_b = clean_bin.shape[:2]
                ink_b = (clean_bin > 0).astype(np.uint8)
                ya_s = max(0, int(round(short_y)) - 16) if short_name == "T" else min(ih_b, int(round(short_y)) + 3)
                yb_s = max(0, int(round(short_y)) - 3) if short_name == "T" else min(ih_b, int(round(short_y)) + 16)
                xa_s = max(fx0 + 6, int(round(new_x)) - 14)
                xb_s = min(fx1 - 6, int(round(new_x)) + 15)
                is_conn = False
                if yb_s - ya_s >= 6 and xb_s > xa_s:
                    col_m = ink_b[ya_s:yb_s, xa_s:xb_s].mean(axis=0)
                    if col_m.size and float(col_m.max()) >= 0.55:
                        new_x = float(xa_s + int(np.argmax(col_m)))
                        is_conn = True
                leads.append(
                    {
                        "side": short_name,
                        "x": round(new_x, 1),
                        "y": round(short_y, 1),
                        "pin": str(missing_pin_num),
                        "ocr_pin": None,
                        "source": "dip_seq",
                        "connected": is_conn,
                    }
                )

    return leads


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
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    is_red_pink = (r - g >= 24) & (r - b >= 20) & (r >= 105)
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


def _detect_circled_ic_pin_badges(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    *,
    is_triangle: bool = False,
) -> Tuple[
    List[Dict[str, Any]],
    Tuple[int, int, int, int],
    Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]],
]:
    """
    Detect crisp white-filled circled IC pin badges (`①..⑱`) sitting along the
    perimeter walls of Toshiba / vintage Japanese shaded DIP ICs (`Q103 HA11211`,
    `Q201 uPC1161`) and triangular op-amp / hybrid ICs (`Q301/Q401 RC4558P-L`,
    `Q501 STK-463`).

    When `>= 3` consistent circled badges are found:
      - Returns 1 authoritative pin entry per badge (never splitting a circle into
        2-3 phantom leads and never probing neighboring resistors like `R431`/`R432`!).
      - Batch-OCRs the masked white circle interiors (`0.78 * R`) directly with
        `electronics_ocr` for near-100% pin number accuracy.
      - Sets `(port_x, port_y)` cleanly outside each badge rim directly on its
        verified black exiting wire so `graph_tracer` connects every pin cleanly
        without adjacent touching badges (like `⑦` and `①`) shorting together!
    """
    ih, iw = gray.shape[:2]
    bx, by, bw, bh = [int(v) for v in frame]
    if min(bw, bh) < 90:
        return [], frame, None

    pad_x = max(160, int(round(max(bw * 0.25, bh * 0.38))))
    pad_y = max(145, int(round(max(bh * 0.25, bw * 0.22))))
    rx0, ry0 = max(0, bx - pad_x), max(0, by - pad_y)
    rx1, ry1 = min(iw, bx + bw + pad_x), min(ih, by + bh + pad_y)
    roi_gray = gray[ry0:ry1, rx0:rx1]
    roi_bin = (clean_bin[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    rh, rw = roi_bin.shape[:2]
    if rh < 40 or rw < 40:
        return [], frame, None

    # Strip small standalone black digit glyphs so closed circle outlines become
    # single clean white interior connected components.
    n_b, b_lbl, b_st, _ = cv2.connectedComponentsWithStats(roi_bin, connectivity=8)
    struct_ink = roi_bin.copy()
    max_digit_dim = max(38, min(60, int(round(min(bw, bh) * 0.14))))
    max_digit_area = max(650, int(round(max_digit_dim * max_digit_dim * 0.36)))
    for lid in range(1, n_b):
        cw = int(b_st[lid, cv2.CC_STAT_WIDTH])
        ch = int(b_st[lid, cv2.CC_STAT_HEIGHT])
        area = int(b_st[lid, cv2.CC_STAT_AREA])
        if cw <= max_digit_dim and ch <= max_digit_dim and area <= max_digit_area:
            struct_ink[b_lbl == lid] = 0

    ring_bin = cv2.morphologyEx(struct_ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    white = (ring_bin == 0).astype(np.uint8) * 255
    n_w, w_lbl, w_st, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    min_d = max(24, int(round(min(bw, bh) * 0.06)))
    max_d = min(140, int(round(min(bw, bh) * 0.30)))

    raw_badges: List[Tuple[float, float, float, np.ndarray]] = []  # (gx, gy, r_outer, masked_crop)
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
        # Verify solid black circular rim around radius fr + 1..5.5 px
        hits = 0
        for k in range(36):
            ang = 2.0 * math.pi * k / 36.0
            ca, sa = math.cos(ang), math.sin(ang)
            for dr in (1.0, 2.5, 4.0, 5.5):
                px_r = int(round(cx_l + (fr + dr) * ca))
                py_r = int(round(cy_l + (fr + dr) * sa))
                if 0 <= px_r < rw and 0 <= py_r < rh and ring_bin[py_r, px_r] > 0:
                    hits += 1
                    break
        if hits / 36.0 < 0.78:
            continue

        # Must contain dark pin-digit ink strictly inside the inner 85% disk
        # (wide enough to preserve leading '1' in two-digit badges like 13/15/16 without touching rim!)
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
        raw_badges.append((rx0 + cx_l, ry0 + cy_l, float(fr + 3.0), patch))

    if len(raw_badges) < 3:
        return [], frame, None

    # Keep only radius-consistent badges (within +-32% of median radius)
    r_med = float(np.median([b[2] for b in raw_badges]))
    badges = [b for b in raw_badges if abs(b[2] - r_med) <= max(8.0, 0.32 * r_med)]
    if len(badges) < 3:
        return [], frame, None

    # Filter out any stray circle far outside the IC's expected perimeter.
    # For rectangular circled-badge ICs (e.g. Toshiba Q103 HA11211), YOLO bboxes can stop
    # slightly inside the corner badges (leaving outer L/R or T/B badge columns ~2.2 * r_med
    # past the corner badges). Accept tight badges first, then absorb any collinear outer
    # wall column/row (>=2 badges within 2.65 * r_med of the tight badge hull)!
    ic_cx_est = bx + 0.5 * bw
    ic_cy_est = by + 0.5 * bh
    tight_reach_x = 0.5 * bw + max(r_med * 2.2, 95.0)
    tight_reach_y = 0.5 * bh + max(r_med * 2.2, 95.0)
    kept_indices: List[int] = [
        idx
        for idx, b in enumerate(badges)
        if abs(b[0] - ic_cx_est) <= tight_reach_x and abs(b[1] - ic_cy_est) <= tight_reach_y
    ]
    if (not is_triangle) and kept_indices:
        kxs = [badges[i][0] for i in kept_indices]
        kys = [badges[i][1] for i in kept_indices]
        k_min_x, k_max_x = min(kxs), max(kxs)
        k_min_y, k_max_y = min(kys), max(kys)
        step_reach = max(r_med * 2.65, 125.0)
        kept_set = set(kept_indices)
        for idx, b in enumerate(badges):
            if idx in kept_set:
                continue
            bx_c, by_c = b[0], b[1]
            # Outer L/R vertical badge column aligned with the IC's Y span
            if (
                (k_min_x - step_reach <= bx_c <= k_max_x + step_reach)
                and (k_min_y - r_med * 0.8 <= by_c <= k_max_y + r_med * 0.8)
            ):
                col_peers = sum(
                    1
                    for o in badges
                    if abs(o[0] - bx_c) <= r_med * 0.85
                    and (k_min_y - r_med * 0.8 <= o[1] <= k_max_y + r_med * 0.8)
                )
                if col_peers >= 2:
                    kept_indices.append(idx)
                    kept_set.add(idx)
                    continue
            # Outer T/B horizontal badge row aligned with the IC's X span
            if (
                (k_min_y - step_reach <= by_c <= k_max_y + step_reach)
                and (k_min_x - r_med * 0.8 <= bx_c <= k_max_x + r_med * 0.8)
            ):
                row_peers = sum(
                    1
                    for o in badges
                    if abs(o[1] - by_c) <= r_med * 0.85
                    and (k_min_x - r_med * 0.8 <= o[0] <= k_max_x + r_med * 0.8)
                )
                if row_peers >= 2:
                    kept_indices.append(idx)
                    kept_set.add(idx)
    badges = [badges[i] for i in kept_indices]
    if len(badges) < 3:
        return [], frame, None

    # Batch-OCR all masked circle interiors with electronics_ocr CRNN (`strip_borders=False`
    # because the circle rim is already masked out, so `strip_borders=True` would wrongly
    # strip the leading `'1'` off two-digit badges like `13`, `15`, `16`!).
    ocr_pins = _recognize_isolated_pin_crops([b[3] for b in badges], max_pin=40, strip_borders=False)
    ink_full = (clean_bin > 0).astype(np.uint8)

    if is_triangle:
        # Fit the exact triangle geometry on the pink-stripped black-ink mask!
        exp_x0 = max(0, int(min(bx, min(b[0] - b[2] for b in badges))) - 6)
        exp_y0 = max(0, int(min(by, min(b[1] - b[2] for b in badges))) - 6)
        exp_x1 = min(iw - 1, int(max(bx + bw, max(b[0] + b[2] for b in badges))) + 6)
        exp_y1 = min(ih - 1, int(max(by + bh, max(b[1] + b[2] for b in badges))) + 6)
        va, vb, vapex, apex_dir, _, _, fitted_ok = _fit_opamp_triangle_geom(
            clean_bin, (exp_x0, exp_y0, exp_x1 - exp_x0, exp_y1 - exp_y0)
        )
        # Refine fallback vertices if hollow interior was broken by large perimeter badges
        if not fitted_ok:
            xs_b = [b[0] for b in badges]
            ys_b = [b[1] for b in badges]
            # Detect vertical base side (left vs right) by counting badges clustered at min_x vs max_x
            min_bx, max_bx = min(xs_b), max(xs_b)
            n_left = sum(1 for x in xs_b if (x - min_bx) <= r_med * 1.4)
            n_right = sum(1 for x in xs_b if (max_bx - x) <= r_med * 1.4)
            if n_left >= n_right:
                apex_dir = "R"
                base_x = float(np.median([x for x in xs_b if (x - min_bx) <= r_med * 1.4]))
                va = (base_x, float(min(ys_b) - r_med * 0.45))
                vb = (base_x, float(max(ys_b) + r_med * 0.45))
                vapex = (float(max_bx + r_med * 1.6), 0.5 * (va[1] + vb[1]))
            else:
                apex_dir = "L"
                base_x = float(np.median([x for x in xs_b if (max_bx - x) <= r_med * 1.4]))
                va = (base_x, float(min(ys_b) - r_med * 0.45))
                vb = (base_x, float(max(ys_b) + r_med * 0.45))
                vapex = (float(min_bx - r_med * 1.6), 0.5 * (va[1] + vb[1]))

        tri_info = (va, vb, vapex, apex_dir)
        tx0 = max(0, int(round(min(va[0], vb[0], vapex[0]))))
        ty0 = max(0, int(round(min(va[1], vb[1], vapex[1]))))
        tx1 = min(iw - 1, int(round(max(va[0], vb[0], vapex[0]))))
        ty1 = min(ih - 1, int(round(max(va[1], vb[1], vapex[1]))))
        new_frame = (tx0, ty0, max(32, tx1 - tx0), max(32, ty1 - ty0))

        # Classify every badge onto base, top/bottom sloped edge, or apex!
        leads: List[Dict[str, Any]] = []
        if apex_dir in ("R", "L"):
            v_top, v_bot = (va, vb) if va[1] <= vb[1] else (vb, va)
            base_x = 0.5 * (v_top[0] + v_bot[0])
            ax, ay = vapex
            base_side = "L" if apex_dir == "R" else "R"
            apex_side = "R" if apex_dir == "R" else "L"
            tri_w = max(1.0, abs(ax - base_x))
            tri_h = max(1.0, abs(v_bot[1] - v_top[1]))

            for (gx, gy, gr, _), pval in zip(badges, ocr_pins):
                d_base = abs(gx - base_x)
                d_apex = math.hypot(gx - ax, gy - ay)
                if d_base <= max(r_med * 1.15, tri_w * 0.12):
                    pref = (base_side,)
                    geom_side = base_side
                elif d_apex <= r_med * 1.35 and abs(gy - ay) <= r_med * 0.65:
                    pref = (apex_side, "T" if gy <= ay else "B")
                    geom_side = apex_side
                elif gy <= ay:
                    # Top sloped edge (near-apex badge like Q401 pin 7 exits T, or R if right at apex)
                    pref = ("T", apex_side) if d_apex <= r_med * 2.4 else ("T",)
                    geom_side = "T"
                else:
                    pref = ("B", apex_side) if d_apex <= r_med * 2.4 else ("B",)
                    geom_side = "B"

                exit_side, connected, port_x, port_y = _probe_circled_badge_exit_wire(
                    ink_full, gx, gy, gr, pref
                )
                # Keep geometric side for sloped-edge pin placement (only flip to apex_side if clearly apex)
                final_side = exit_side if (geom_side == apex_side or exit_side == geom_side) else geom_side
                rel = (
                    (gy - v_top[1]) / tri_h
                    if final_side in ("L", "R")
                    else (gx - min(base_x, ax)) / tri_w
                )
                entry: Dict[str, Any] = {
                    "side": final_side,
                    "x": round(float(gx), 1),
                    "y": round(float(gy), 1),
                    "port_x": round(float(port_x), 1),
                    "port_y": round(float(port_y), 1),
                    "badge_radius": round(float(gr), 1),
                    "rel_pos": round(float(max(0.0, min(1.0, rel))), 4),
                    "connected": bool(connected),
                }
                if pval is not None:
                    entry["ocr_pin"] = int(pval)
                    entry["pin"] = str(pval)
                    entry["source"] = "ocr"
                leads.append(entry)
        else:
            # Up / Down pointing triangle
            v_left, v_right = (va, vb) if va[0] <= vb[0] else (vb, va)
            base_y = 0.5 * (v_left[1] + v_right[1])
            ax, ay = vapex
            base_side = "T" if apex_dir == "D" else "B"
            apex_side = "B" if apex_dir == "D" else "T"
            tri_w = max(1.0, abs(v_right[0] - v_left[0]))
            tri_h = max(1.0, abs(ay - base_y))
            for (gx, gy, gr, _), pval in zip(badges, ocr_pins):
                d_base = abs(gy - base_y)
                d_apex = math.hypot(gx - ax, gy - ay)
                if d_base <= max(r_med * 1.15, tri_h * 0.12):
                    pref = (base_side,)
                    geom_side = base_side
                elif d_apex <= r_med * 1.35 and abs(gx - ax) <= r_med * 0.65:
                    pref = (apex_side, "L" if gx <= ax else "R")
                    geom_side = apex_side
                elif gx <= ax:
                    pref = ("L", apex_side) if d_apex <= r_med * 2.4 else ("L",)
                    geom_side = "L"
                else:
                    pref = ("R", apex_side) if d_apex <= r_med * 2.4 else ("R",)
                    geom_side = "R"
                exit_side, connected, port_x, port_y = _probe_circled_badge_exit_wire(
                    ink_full, gx, gy, gr, pref
                )
                final_side = exit_side if (geom_side == apex_side or exit_side == geom_side) else geom_side
                rel = (
                    (gx - v_left[0]) / tri_w
                    if final_side in ("T", "B")
                    else (gy - min(base_y, ay)) / tri_h
                )
                entry = {
                    "side": final_side,
                    "x": round(float(gx), 1),
                    "y": round(float(gy), 1),
                    "port_x": round(float(port_x), 1),
                    "port_y": round(float(port_y), 1),
                    "badge_radius": round(float(gr), 1),
                    "rel_pos": round(float(max(0.0, min(1.0, rel))), 4),
                    "connected": bool(connected),
                }
                if pval is not None:
                    entry["ocr_pin"] = int(pval)
                    entry["pin"] = str(pval)
                    entry["source"] = "ocr"
                leads.append(entry)
        return leads, new_frame, tri_info

    # Rectangular DIP/SIP IC with circled pin badges (e.g. Toshiba Q103 HA11211, Q201 uPC1161)
    xs_b = [b[0] for b in badges]
    ys_b = [b[1] for b in badges]
    min_x, max_x = min(xs_b), max(xs_b)
    min_y, max_y = min(ys_b), max(ys_b)
    # Use badge extremal rows/cols as exact package wall bounds
    fx0 = max(0, int(round(min_x)))
    fy0 = max(0, int(round(min_y)))
    fx1 = min(iw - 1, int(round(max_x)))
    fy1 = min(ih - 1, int(round(max_y)))
    fbw = max(32, fx1 - fx0)
    fbh = max(32, fy1 - fy0)
    new_frame = (fx0, fy0, fbw, fbh)

    leads = []
    for (gx, gy, gr, _), pval in zip(badges, ocr_pins):
        dists = {
            "L": abs(gx - min_x),
            "R": abs(gx - max_x),
            "T": abs(gy - min_y),
            "B": abs(gy - max_y),
        }
        side = min(dists, key=dists.get)  # type: ignore[arg-type]
        # Ordered preference: nearest wall first, then 2nd nearest if badge sits right near a corner
        ordered_s = [k for k, _ in sorted(dists.items(), key=lambda kv: kv[1])]
        pref = (ordered_s[0], ordered_s[1]) if dists[ordered_s[1]] <= r_med * 1.4 else (ordered_s[0],)
        exit_side, connected, port_x, port_y = _probe_circled_badge_exit_wire(
            ink_full, gx, gy, gr, pref
        )
        final_side = exit_side if (dists[exit_side] <= r_med * 1.4) else side
        rel = (
            (gx - fx0) / float(fbw)
            if final_side in ("T", "B")
            else (gy - fy0) / float(fbh)
        )
        entry = {
            "side": final_side,
            "x": round(float(gx), 1),
            "y": round(float(gy), 1),
            "port_x": round(float(port_x), 1),
            "port_y": round(float(port_y), 1),
            "badge_radius": round(float(gr), 1),
            "rel_pos": round(float(max(0.0, min(1.0, rel))), 4),
            "connected": bool(connected),
        }
        if pval is not None:
            entry["ocr_pin"] = int(pval)
            entry["pin"] = str(pval)
            entry["source"] = "ocr"
        leads.append(entry)

    return leads, new_frame, None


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
        cand_snap = snap_ic_bbox_to_frame(clean_bin, work_frame)
        if has_valid_ic_frame(clean_bin, cand_snap):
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
    for conf, px, py, det in cands:
        if any((px - ax) ** 2 + (py - ay) ** 2 < 64.0 for ax, ay in kept_pts):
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
    dil_k = 5 if (forced_radius or d_min) >= 36.0 else 3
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

    if forced_radius is not None:
        min_cov_req, min_quad_req = 0.54, 0.30
    elif best_r >= 20.0:
        # Large Toshiba circled badges (r=20..55px) never occur on plain DIP wall leads
        min_cov_req, min_quad_req = 0.68, 0.33
    else:
        min_cov_req, min_quad_req = 0.78, 0.50
    if best_cov < min_cov_req or best_qmin < min_quad_req:
        return False, 0.0, None

    # Verify bright hollow interior moat (rejects solid black junction dots & straight walls slicing through!)
    r_in = max(4, int(round(best_r * 0.72)))
    iy0, iy1 = max(0, int(round(py)) - r_in), min(ih, int(round(py)) + r_in + 1)
    ix0, ix1 = max(0, int(round(px)) - r_in), min(iw, int(round(px)) + r_in + 1)
    patch = gray[iy0:iy1, ix0:ix1]
    if patch.size == 0 or float(np.percentile(patch, 75)) < 165.0:
        return False, 0.0, None
    # On an un-forced check, also verify the inner annulus (0.62*R..0.80*R) is predominantly bright paper
    # rather than a thick straight IC frame wall + perpendicular wire running straight through `(px, py)`.
    if forced_radius is None and best_r < 24.0:
        ann_r = 0.70 * best_r
        axs = np.round(lcx + ann_r * cos_a).astype(np.int32)
        ays = np.round(lcy + ann_r * sin_a).astype(np.int32)
        aval = (axs >= 0) & (axs < rw) & (ays >= 0) & (ays < rh)
        if int(aval.sum()) >= 16:
            ann_ink = float((roi_b[ays[aval], axs[aval]] > 0).mean())
            if ann_ink > 0.34:
                return False, 0.0, None

    # Build clean circular-masked crop (`0.85 * R` for large Toshiba badges so leading `'1'`
    # in two-digit badges `13/15/16` is NEVER clipped, white paper outside for strip_borders=False OCR)
    r_crop = int(math.ceil(best_r)) + 2
    cy0, cy1 = max(0, int(round(py)) - r_crop), min(ih, int(round(py)) + r_crop + 1)
    cx0, cx1 = max(0, int(round(px)) - r_crop), min(iw, int(round(px)) + r_crop + 1)
    raw_c = gray[cy0:cy1, cx0:cx1].copy()
    outer_r = round(float(max(7.0, min(75.0, best_r + (2.5 if best_r >= 24.0 else 1.5)))), 1)
    if raw_c.size == 0:
        return True, outer_r, None
    yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
    r_mask = max(4.0, best_r * (0.85 if best_r >= 24.0 else 0.80))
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


def _extract_leads_from_vision_ic_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: DetectedElement,
    frame: Tuple[int, int, int, int],
    assoc_pins: Sequence[Any],
    *,
    snap_bbox: bool = True,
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

    ih, iw = gray.shape[:2]
    ctype = element.comp_type
    ink_u8 = (clean_bin > 0).astype(np.uint8)
    max_p = 14 if ctype in ("opamp", "opamp2") else 40

    # Only adopt snapped DIP frame when `has_valid_ic_frame` confirms all drawn walls;
    # NEVER let an invalid runaway wire-snap blow up a circled-badge or triangular IC box!
    is_tri_el_init = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
    valid_rect_frame = False
    if ctype == "ic" and snap_bbox and not is_tri_el_init:
        cand_snap = snap_ic_bbox_to_frame(clean_bin, frame)
        if has_valid_ic_frame(clean_bin, cand_snap):
            work_frame = cand_snap
            valid_rect_frame = True
        else:
            work_frame = frame
            valid_rect_frame = has_valid_ic_frame(clean_bin, frame)
    else:
        work_frame = frame

    fx0, fy0, fw, fh = [int(v) for v in work_frame]
    fx1, fy1 = fx0 + fw, fy0 + fh
    fcx = fx0 + 0.5 * fw
    fcy = fy0 + 0.5 * fh

    parsed: List[Dict[str, Any]] = []
    raw_meta: List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]] = []

    for det in assoc_pins:
        px, py, ex, ey, ibbox, conf = _extract_nn_pin_keypoints(det)
        if ex is not None and ey is not None:
            edx, edy = ex - px, ey - py
            if abs(edx) >= abs(edy):
                side = "R" if edx > 0.0 else "L"
            else:
                side = "B" if edy > 0.0 else "T"
        else:
            ndx = (px - fcx) / max(1.0, 0.5 * fw)
            ndy = (py - fcy) / max(1.0, 0.5 * fh)
            if abs(ndx) >= abs(ndy):
                side = "L" if ndx < 0.0 else "R"
            else:
                side = "T" if ndy < 0.0 else "B"

        is_badge, badge_r, badge_crop = _detect_nn_pin_circular_badge(gray, clean_bin, px, py, ibbox)
        connected, port_x, port_y = _verify_nn_pin_exit_wire(
            ink_u8, px, py, ex, ey, side, badge_r if is_badge else 0.0
        )

        # On validated rectangular ICs (non-badge), guard against interior symbol-stroke
        # hallucinations (e.g. TA7061AP internal triangle vertex 32px inside bottom wall)
        # and snap slightly-inset wall pins (<= 18px inward, e.g. Q5 HA1201 bottom GND pin)
        # cleanly onto the drawn wall to re-verify their exiting wire!
        if valid_rect_frame and not is_badge and not is_tri_el_init:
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

    # IC-wide circled-badge consensus: real Toshiba circled-badge ICs have >= 35% (and >= 2, or >= 3 when >= 5 pins)
    # of pins confirmed as full 4-quadrant hollow circles. A plain DIP IC (HA1137, LA3311, TA7136P, IC101)
    # must NEVER be flipped into `has_badges=True` by 1-2 stray wall+digit coincidences!
    badge_radii = [float(ld["badge_radius"]) for ld in parsed if float(ld.get("badge_radius", 0.0) or 0.0) > 0.0]
    min_badges_req = 2 if len(parsed) <= 4 else max(3, int(math.ceil(0.35 * len(parsed))))
    has_badges = len(badge_radii) >= min_badges_req

    badge_crop_indices: List[int] = []
    badge_crops: List[np.ndarray] = []

    if has_badges:
        med_r = float(np.median(badge_radii))
        # For large Toshiba-scale circled pin badges (`med_r >= 26px`, e.g. Q401/Q301/Q103/Q201/Q501),
        # refine NN badge detections directly against local white-circle connected components on
        # the NN-established IC perimeter (sub-pixel exact centers, outer rim radii, outward wire
        # exits, 0.85*R two-digit OCR, and dropping low-conf apex non-badge phantoms like Q401 pin 9)
        # while staying 100% self-contained inside the NN path (never invoking legacy scanners!).
        if med_r >= 26.0 and min(fw, fh) >= 180:
            is_tri_like_init = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
            px_xs = [float(ld["x"]) for ld in parsed]
            px_ys = [float(ld["y"]) for ld in parsed]
            pad_b = int(round(max(210.0, med_r * 4.4)))
            rx0_b = max(0, int(round(min(fx0, min(px_xs)))) - pad_b)
            ry0_b = max(0, int(round(min(fy0, min(px_ys)))) - pad_b)
            rx1_b = min(iw, int(round(max(fx1, max(px_xs)))) + pad_b)
            ry1_b = min(ih, int(round(max(fy1, max(px_ys)))) + pad_b)
            roi_g_b = gray[ry0_b:ry1_b, rx0_b:rx1_b]
            roi_b_b = (clean_bin[ry0_b:ry1_b, rx0_b:rx1_b] > 0).astype(np.uint8) * 255
            rh_b, rw_b = roi_b_b.shape[:2]
            if rh_b >= 60 and rw_b >= 60:
                # Strip small interior digit strokes so badge interiors form clean circular white CCs
                nb_cc, b_lbl_c, b_st_c, _ = cv2.connectedComponentsWithStats(roi_b_b, connectivity=8)
                s_ink = roi_b_b.copy()
                md_dim = max(38, min(62, int(round(med_r * 1.25))))
                md_area = max(650, int(round(md_dim * md_dim * 0.36)))
                for lid in range(1, nb_cc):
                    if (
                        int(b_st_c[lid, cv2.CC_STAT_WIDTH]) <= md_dim
                        and int(b_st_c[lid, cv2.CC_STAT_HEIGHT]) <= md_dim
                        and int(b_st_c[lid, cv2.CC_STAT_AREA]) <= md_area
                    ):
                        s_ink[b_lbl_c == lid] = 0
                r_bin_b = cv2.morphologyEx(s_ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                nw_cc, w_lbl_c, w_st_c, _ = cv2.connectedComponentsWithStats(
                    (r_bin_b == 0).astype(np.uint8) * 255, connectivity=4
                )
                d_lo = max(24, int(round(med_r * 1.25)))
                d_hi = min(145, int(round(med_r * 2.75)))
                loc_circles: List[Tuple[float, float, float, np.ndarray]] = []
                for lid in range(1, nw_cc):
                    sx_c = int(w_st_c[lid, cv2.CC_STAT_LEFT])
                    sy_c = int(w_st_c[lid, cv2.CC_STAT_TOP])
                    sw_c = int(w_st_c[lid, cv2.CC_STAT_WIDTH])
                    sh_c = int(w_st_c[lid, cv2.CC_STAT_HEIGHT])
                    if sx_c <= 1 or sy_c <= 1 or sx_c + sw_c >= rw_b - 1 or sy_c + sh_c >= rh_b - 1:
                        continue
                    if not (d_lo <= sw_c <= d_hi and d_lo <= sh_c <= d_hi):
                        continue
                    if max(sw_c, sh_c) / float(max(1, min(sw_c, sh_c))) > 1.32:
                        continue
                    sub_w = (w_lbl_c[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] == lid).astype(np.uint8) * 255
                    cnts_w, _ = cv2.findContours(sub_w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if not cnts_w:
                        continue
                    hull_w = cv2.convexHull(max(cnts_w, key=cv2.contourArea))
                    ha_w = float(cv2.contourArea(hull_w))
                    per_w = float(cv2.arcLength(hull_w, True))
                    if per_w < 1e-3 or (4.0 * math.pi * ha_w / (per_w * per_w)) < 0.78:
                        continue
                    (fcx_w, fcy_w), fr_w = cv2.minEnclosingCircle(hull_w)
                    if ha_w / max(1.0, math.pi * fr_w * fr_w) < 0.76:
                        continue
                    cx_l, cy_l = sx_c + float(fcx_w), sy_c + float(fcy_w)
                    # Build clean 0.85*fr circular-masked interior crop for two-digit OCR
                    ri_w = max(6, int(round(fr_w * 0.85)))
                    x0_w, y0_w = max(0, int(round(cx_l - ri_w))), max(0, int(round(cy_l - ri_w)))
                    x1_w, y1_w = min(rw_b, int(round(cx_l + ri_w)) + 1), min(rh_b, int(round(cy_l + ri_w)) + 1)
                    patch_w = roi_g_b[y0_w:y1_w, x0_w:x1_w].copy()
                    yy_w, xx_w = np.ogrid[y0_w:y1_w, x0_w:x1_w]
                    dm_w = ((xx_w - cx_l) ** 2 + (yy_w - cy_l) ** 2) <= (ri_w ** 2)
                    patch_w[~dm_w] = 255
                    if int(((patch_w < 155) & dm_w).sum()) < 18:
                        continue
                    loc_circles.append((rx0_b + cx_l, ry0_b + cy_l, float(fr_w + 3.0), patch_w))

                # Keep radius-consistent circles lying on the NN-established IC hull
                if len(loc_circles) >= 3:
                    rm_c = float(np.median([c[2] for c in loc_circles]))
                    loc_circles = [c for c in loc_circles if abs(c[2] - rm_c) <= max(8.0, 0.30 * rm_c)]
                    nn_min_x, nn_max_x = min(float(fx0), min(px_xs)), max(float(fx1), max(px_xs))
                    nn_min_y, nn_max_y = min(float(fy0), min(px_ys)), max(float(fy1), max(px_ys))
                    margin_c = max(rm_c * 2.65, 130.0)
                    loc_circles = [
                        c
                        for c in loc_circles
                        if (nn_min_x - margin_c <= c[0] <= nn_max_x + margin_c)
                        and (nn_min_y - margin_c <= c[1] <= nn_max_y + margin_c)
                    ]
                    match_tol_c = max(24.0, 1.35 * rm_c)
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
                    if len(nn_best_c) >= 2:
                        c_ocr = _recognize_isolated_pin_crops([c[3] for c in loc_circles], max_pin=max_p, strip_borders=False)
                        if is_tri_like_init:
                            ex0_t = max(0, int(min(fx0, min(c[0] - c[2] for c in loc_circles))) - 6)
                            ey0_t = max(0, int(min(fy0, min(c[1] - c[2] for c in loc_circles))) - 6)
                            ex1_t = min(iw - 1, int(max(fx1, max(c[0] + c[2] for c in loc_circles))) + 6)
                            ey1_t = min(ih - 1, int(max(fy1, max(c[1] + c[2] for c in loc_circles))) + 6)
                            va_t, vb_t, vap_t, ap_t, _, _, fok_t = _fit_opamp_triangle_geom(
                                clean_bin, (ex0_t, ey0_t, ex1_t - ex0_t, ey1_t - ey0_t)
                            )
                            if fok_t:
                                tri_ref = (va_t, vb_t, vap_t, ap_t)
                                tx0_r = max(0, int(round(min(va_t[0], vb_t[0], vap_t[0]))))
                                ty0_r = max(0, int(round(min(va_t[1], vb_t[1], vap_t[1]))))
                                tx1_r = min(iw - 1, int(round(max(va_t[0], vb_t[0], vap_t[0]))))
                                ty1_r = min(ih - 1, int(round(max(va_t[1], vb_t[1], vap_t[1]))))
                                ref_frame = (tx0_r, ty0_r, max(32, tx1_r - tx0_r), max(32, ty1_r - ty0_r))
                                rec_leads: List[Dict[str, Any]] = []
                                if ap_t in ("R", "L"):
                                    vt_r, vb_r = (va_t, vb_t) if va_t[1] <= vb_t[1] else (vb_t, va_t)
                                    bx_r, ax_r, ay_r = 0.5 * (vt_r[0] + vb_r[0]), vap_t[0], vap_t[1]
                                    bsd_r = "L" if ap_t == "R" else "R"
                                    asd_r = "R" if ap_t == "R" else "L"
                                    tw_r, th_r = max(1.0, abs(ax_r - bx_r)), max(1.0, abs(vb_r[1] - vt_r[1]))
                                    for ci, ((gx, gy, gr, _), pv) in enumerate(zip(loc_circles, c_ocr)):
                                        db_r, da_r = abs(gx - bx_r), math.hypot(gx - ax_r, gy - ay_r)
                                        if db_r <= max(rm_c * 1.15, tw_r * 0.12):
                                            pref_r, gsd_r = (bsd_r,), bsd_r
                                        elif da_r <= rm_c * 1.35 and abs(gy - ay_r) <= rm_c * 0.65:
                                            pref_r, gsd_r = (asd_r, "T" if gy <= ay_r else "B"), asd_r
                                        elif gy <= ay_r:
                                            pref_r, gsd_r = (("T", asd_r) if da_r <= rm_c * 2.4 else ("T",)), "T"
                                        else:
                                            pref_r, gsd_r = (("B", asd_r) if da_r <= rm_c * 2.4 else ("B",)), "B"
                                        esd_r, c_ok, wpx_r, wpy_r = _probe_circled_badge_exit_wire(ink_u8, gx, gy, gr, pref_r)
                                        fsd_r = esd_r if (gsd_r == asd_r or esd_r == gsd_r) else gsd_r
                                        rel_r = (gy - vt_r[1]) / th_r if fsd_r in ("L", "R") else (gx - min(bx_r, ax_r)) / tw_r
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
                                        rec_leads.append(ent_r)
                                    return ref_frame, rec_leads, tri_ref, True
                        else:
                            # Rectangular circled-badge DIP IC (e.g. Q103 HA11211, Q201 uPC1161)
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
                                esd_r, c_ok, wpx_r, wpy_r = _probe_circled_badge_exit_wire(ink_u8, gx, gy, gr, pref_r)
                                fsd_r = esd_r if ds_r[esd_r] <= rm_c * 1.4 else ord_r[0]
                                rel_r = (gx - fx0_r) / float(fbw_r) if fsd_r in ("T", "B") else (gy - fy0_r) / float(fbh_r)
                                ent_r = {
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
                                rec_leads.append(ent_r)
                            return (fx0_r, fy0_r, fbw_r, fbh_r), rec_leads, None, True

        # Second pass at `med_r` for any remaining pin on this confirmed circled-badge IC whose
        # NN bbox was slightly oblong/clipped (recovers badge_radius, circular crop & clean exit wire!)
        for idx_ld, (ld, (px, py, ex, ey, ibbox, b_crop)) in enumerate(zip(parsed, raw_meta)):
            cur_r = float(ld.get("badge_radius", 0.0) or 0.0)
            if cur_r <= 0.0 or abs(cur_r - med_r) > max(8.0, 0.35 * med_r):
                ok2, r2, crop2 = _detect_nn_pin_circular_badge(
                    gray, clean_bin, px, py, ibbox, forced_radius=med_r
                )
                if ok2 and r2 > 0.0:
                    ld["badge_radius"] = float(r2)
                    b_crop = crop2
                    cur_r = float(r2)
                elif med_r >= 22.0:
                    # High-res Toshiba badge IC: enforce uniform badge radius for kissing-badge masking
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
            # On triangular op-amps (e.g. Q501 STK463), if a circled badge appears unconnected along
            # its predicted `(pin->exit)` side, probe the geometric outward sides (never re-probing
            # along rectangular DIP walls where an NC badge touches the horizontal IC frame line!).
            eff_r = float(ld.get("badge_radius", 0.0) or 0.0)
            is_tri_like = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
            if eff_r > 0.0 and not ld["connected"] and is_tri_like:
                ndx = (px - fcx) / max(1.0, 0.5 * fw)
                ndy = (py - fcy) / max(1.0, 0.5 * fh)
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

        # Enforce true outward wall side for confirmed circled-badge ICs/op-amps whenever the
        # NN `(pin->exit)` keypoint tilted slightly along an adjacent wall (e.g. Toshiba Q103/Q201
        # right-wall badges tilting up -> 'T', or Q501 right-base badge pin 3 tilting up -> 'T'!).
        is_tri_like = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
        if not is_tri_like and len(parsed) >= 4:
            b_xs = [float(ld["x"]) for ld in parsed]
            b_ys = [float(ld["y"]) for ld in parsed]
            b_min_x, b_max_x = min(b_xs), max(b_xs)
            b_min_y, b_max_y = min(b_ys), max(b_ys)
            if (b_max_x - b_min_x) >= 3.0 * med_r and (b_max_y - b_min_y) >= 2.5 * med_r:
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
        elif is_tri_like and len(parsed) >= 4:
            # Align triangular base-wall badges (e.g. Q501 R-base pins 1 & 3) cleanly to the base outward normal
            fitted_b = _fit_opamp_triangle_geom(clean_bin, work_frame)
            if fitted_b is not None and len(fitted_b) >= 5 and float(fitted_b[4]) >= 0.40:
                va_b, vb_b, _, ap_b = fitted_b[0], fitted_b[1], fitted_b[2], fitted_b[3]
                base_sd_b = {"R": "L", "L": "R", "D": "T", "U": "B"}.get(ap_b)
                if base_sd_b in ("L", "R"):
                    base_x_b = 0.5 * (va_b[0] + vb_b[0])
                    y_lo_b, y_hi_b = min(va_b[1], vb_b[1]), max(va_b[1], vb_b[1])
                    for ld, (px, py, _, _, _, _) in zip(parsed, raw_meta):
                        if abs(px - base_x_b) <= max(16.0, 0.70 * med_r) and (y_lo_b + 0.3 * med_r) <= py <= (y_hi_b - 0.3 * med_r):
                            if ld["side"] != base_sd_b:
                                eff_r = float(ld.get("badge_radius", 0.0) or med_r)
                                _, conn_g, wpx_g, wpy_g = _probe_circled_badge_exit_wire(
                                    ink_u8, px, py, eff_r, [base_sd_b]
                                )
                                if conn_g:
                                    ld["side"] = base_sd_b
                                    ld["connected"] = True
                                    ld["port_x"] = round(float(wpx_g), 1)
                                    ld["port_y"] = round(float(wpy_g), 1)

        # Batch-OCR clean circular-masked badge interiors (`strip_borders=False`)
        if badge_crops:
            b_preds = _recognize_isolated_pin_crops(badge_crops, max_pin=max_p, strip_borders=False)
            for idx_ld, pval in zip(badge_crop_indices, b_preds):
                if pval is not None:
                    parsed[idx_ld]["ocr_pin"] = int(pval)
                    parsed[idx_ld]["pin"] = str(int(pval))
                    parsed[idx_ld]["source"] = "nn_ocr"

        # Deduplicate overlapping badge detections within `1.28 * med_r` (e.g. duplicate NN hit
        # on the rim of a 96px Toshiba badge on Q301), preferring connected + OCR'd + higher conf!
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
        parsed = kept_b
    else:
        # Plain (non-badge) IC/op-amp: clear any lone spurious `badge_radius` and re-verify
        # exit wires cleanly as plain wall leads. Leave `ocr_pin = None` here so downstream
        # wire-erased Layer-2 OCR + interior strip OCR / Hungarian matching + `_fit_dip_pin_sequence`
        # anchor printed pin numbers cleanly without noisy wall+wire-stub CRNN misreads!
        for ld, (px, py, ex, ey, _, _) in zip(parsed, raw_meta):
            if ld.pop("badge_radius", None) is not None:
                conn_p, px_p, py_p = _verify_nn_pin_exit_wire(ink_u8, px, py, ex, ey, ld["side"], 0.0)
                ld["connected"] = bool(conn_p)
                ld["port_x"] = round(float(px_p), 1)
                ld["port_y"] = round(float(py_p), 1)

        # Deduplicate closely overlapping non-badge NN pin detections on the same wall
        # (e.g. duplicate NN hit 8-17px apart on TA-7054P bottom pin 5/6 or Q6 TA7061AP left wall!)
        min_nn_sep = max(14.0, min(22.0, 0.16 * float(min(fw, fh))))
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
        parsed = kept_nn

    if not parsed:
        return None

    # Expand frame cleanly to encompass all associated NN pin contact centers
    min_px = min(float(ld["x"]) for ld in parsed)
    max_px = max(float(ld["x"]) for ld in parsed)
    min_py = min(float(ld["y"]) for ld in parsed)
    max_py = max(float(ld["y"]) for ld in parsed)
    nfx0 = max(0, min(fx0, int(math.floor(min_px)) - 2))
    nfy0 = max(0, min(fy0, int(math.floor(min_py)) - 2))
    nfx1 = min(iw, max(fx1, int(math.ceil(max_px)) + 2))
    nfy1 = min(ih, max(fy1, int(math.ceil(max_py)) + 2))
    final_frame = (nfx0, nfy0, max(1, nfx1 - nfx0), max(1, nfy1 - nfy0))

    # Populate normalized `rel_pos` along each pin's side
    ffx, ffy, ffw, ffh = final_frame
    for ld in parsed:
        sd = ld["side"]
        if sd in ("T", "B"):
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["x"]) - ffx) / max(1.0, float(ffw)))), 4)
        else:
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["y"]) - ffy) / max(1.0, float(ffh)))), 4)

    tri_info: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]] = None
    if ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle":
        fitted = _fit_opamp_triangle_geom(clean_bin, final_frame)
        if fitted is not None and len(fitted) >= 4 and (len(fitted) < 5 or float(fitted[4]) >= 0.40):
            tri_info = (fitted[0], fitted[1], fitted[2], fitted[3])
        else:
            # First trust YOLO's own high-confidence op-amp pose keypoints (`in_pos`, `in_neg`, `out`)
            # before falling back to noisy NN `ic_pin` side counts (fixes blurry IC102 horizontal flip!)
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
            tri_info = _canonical_opamp_triangle_for_bbox(final_frame, apex_dir=ap_d)

        # On plain (non-badge) triangular ICs/op-amps, reject deep-interior stroke phantoms
        # and verify any `apex_side` pin actually sits near the triangle apex with outward wire ink
        # (prevents hallucinated apex pin 1 on Yamaha CR-1020 IC101 and interior pins on CR-800 IC101!).
        if tri_info is not None and not has_badges:
            va_g, vb_g, vapex_g, ap_g = tri_info
            ax_g, ay_g = vapex_g
            apex_sd_g = ap_g if ap_g in ("R", "L") else ("B" if ap_g == "D" else "T")
            tri_span_min = max(24.0, float(min(ffw, ffh)))
            tri_span_max = max(24.0, float(max(ffw, ffh)))
            max_edge_d = max(22.0, 0.19 * tri_span_min)
            max_apex_d = max(28.0, 0.25 * tri_span_max)
            # Check whether a genuine wire exits outward directly beyond `vapex_g`
            apex_has_out_wire = False
            probe_ap = max(10, min(20, int(round(tri_span_max * 0.16))))
            if ap_g in ("R", "L"):
                aya = max(0, int(round(ay_g)) - 12)
                ayb = min(ih, int(round(ay_g)) + 13)
                axa = min(iw, int(round(ax_g)) + 2) if ap_g == "R" else max(0, int(round(ax_g)) - probe_ap)
                axb = min(iw, int(round(ax_g)) + probe_ap) if ap_g == "R" else max(0, int(round(ax_g)) - 2)
                if ayb > aya + 2 and axb - axa >= 5:
                    st_a = ink_u8[aya:ayb, axa:axb]
                    if float(st_a.mean(axis=1).max()) >= 0.65:
                        apex_has_out_wire = True
            else:
                axa = max(0, int(round(ax_g)) - 12)
                axb = min(iw, int(round(ax_g)) + 13)
                aya = min(ih, int(round(ay_g)) + 2) if ap_g == "D" else max(0, int(round(ay_g)) - probe_ap)
                ayb = min(ih, int(round(ay_g)) + probe_ap) if ap_g == "D" else max(0, int(round(ay_g)) - 2)
                if axb > axa + 2 and ayb - aya >= 5:
                    st_a = ink_u8[aya:ayb, axa:axb]
                    if float(st_a.mean(axis=0).max()) >= 0.65:
                        apex_has_out_wire = True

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
                parsed = cleaned_tri

    return final_frame, parsed, tri_info, has_badges


def extract_ic_pins_and_numbers(
    gray: np.ndarray,
    binary: np.ndarray,
    element: DetectedElement,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    snap_bbox: bool = True,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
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
    ih, iw = gray.shape[:2]
    tokens = list(ocr_tokens or [])
    clean_bin = _strip_chromatic_red_pink(binary, bgr)

    tri_info = None
    used_circled_badges = False
    used_nn_pins = False

    if ctype in ("ic", "opamp", "opamp2") and vision_ic_pins:
        assoc_nn = _associate_vision_ic_pins(
            element, (bx, by, bw, bh), vision_ic_pins, clean_bin=clean_bin
        )
        if len(assoc_nn) >= 2:
            nn_res = _extract_leads_from_vision_ic_pins(
                gray,
                clean_bin,
                element,
                (bx, by, bw, bh),
                assoc_nn,
                snap_bbox=(snap_bbox and ctype == "ic"),
            )
            if nn_res is not None:
                frame, leads, tri_info, used_circled_badges = nn_res
                used_nn_pins = True
                element.annotations["ic_pin_source"] = "nn"
                if used_circled_badges:
                    element.annotations["has_circled_badges"] = True
                is_tri_now = ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle"
                if is_tri_now and tri_info is not None:
                    va_t, vb_t, vapex_t, apex_dir_t = tri_info
                    pol_flipped = _detect_opamp_input_polarities(clean_bin, va_t, vb_t, vapex_t, apex_dir_t, leads)
                    element.annotations["ic_shape"] = "triangle"
                    element.annotations["apex_dir"] = apex_dir_t
                    element.annotations["tri_vertices"] = [
                        [round(float(va_t[0]), 1), round(float(va_t[1]), 1)],
                        [round(float(vb_t[0]), 1), round(float(vb_t[1]), 1)],
                        [round(float(vapex_t[0]), 1), round(float(vapex_t[1]), 1)],
                    ]
                    element.vector_evidence["ic_shape"] = "triangle"
                    element.vector_evidence["apex_dir"] = apex_dir_t
                    if pol_flipped is not None:
                        element.annotations["invert_polarity_flipped"] = bool(pol_flipped)

    if used_nn_pins:
        is_tri_ic_nn = ctype == "ic" and (element.annotations or {}).get("ic_shape") == "triangle"
        # Hybrid Completion & Phantom-NC Pruning (keeps NN pins primary and authoritative,
        # filling ONLY clearly missed wired slots on incomplete DIPs or op-amps and pruning
        # phantom un-wired NC hallucinations that lack both black wire ink & printed digits!)
        if is_tri_ic_nn and not used_circled_badges and tri_info is not None:
            # Triangular multi-pin IC (e.g. Toshiba TA-7054P 16-pin triangle): complete missed
            # pins along the exact SLOPED triangle edges (never rectangular bbox walls!).
            apex_d_ti = str(tri_info[3])
            leg_ti_leads, _ = _detect_opamp_perimeter_leads(clean_bin, frame, forced_apex_dir=apex_d_ti)
            ffx_t, ffy_t, ffw_t, ffh_t = frame
            side_min_sep_t: Dict[str, float] = {}
            for sd_t in ("T", "B", "L", "R"):
                coords_t = sorted(
                    float(d["x"] if sd_t in ("T", "B") else d["y"])
                    for d in leg_ti_leads
                    if d["side"] == sd_t
                )
                diffs_t = [coords_t[i + 1] - coords_t[i] for i in range(len(coords_t) - 1) if coords_t[i + 1] - coords_t[i] > 6.0]
                p_t = float(np.median(diffs_t)) if diffs_t else 32.0
                side_min_sep_t[sd_t] = max(16.0, min(30.0, 0.45 * p_t))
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
            # Prune any un-wired phantom NN pins that lack both wire ink and OCR digit
            wired_ti = [ld for ld in leads if ld.get("connected")]
            if len(wired_ti) >= 4:
                leads = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None]
            # Symmetric multi-pin triangular IC (e.g. 16-pin TA-7054P with 8 pins on B & 7 on T):
            # if one sloped wall has exactly 1 fewer pin than its twin (>=6 pins) and a real
            # exiting wire (3..18px, allowing early 90° bend near the apex!) sits opposite the
            # unmatched twin pin, recover that exact mirrored pin cleanly.
            if apex_d_ti in ("R", "L"):
                va_t, vb_t, vap_t, _ = tri_info
                v_top_t, v_bot_t = (va_t, vb_t) if va_t[1] <= vb_t[1] else (vb_t, va_t)
                ax_t, ay_t = vap_t
                t_lds = [d for d in leads if d["side"] == "T"]
                b_lds = [d for d in leads if d["side"] == "B"]
                if abs(len(t_lds) - len(b_lds)) == 1 and max(len(t_lds), len(b_lds)) >= 6:
                    short_sd, short_lds, long_lds, v_st_s, dir_s = (
                        ("T", t_lds, b_lds, v_top_t, -1)
                        if len(t_lds) < len(b_lds)
                        else ("B", b_lds, t_lds, v_bot_t, +1)
                    )
                    ink_ti = (clean_bin > 0).astype(np.uint8)
                    ih_t, iw_t = ink_ti.shape[:2]
                    s_xs = [float(d["x"]) for d in short_lds]
                    unmatched_long = [
                        d for d in long_lds if all(abs(float(d["x"]) - sx) > 28.0 for sx in s_xs)
                    ]
                    if len(unmatched_long) == 1:
                        ux = float(unmatched_long[0]["x"])
                        denom_tx = ax_t - v_st_s[0]
                        best_cand: Optional[Tuple[float, int, float]] = None
                        for px_c in range(max(1, int(round(ux - 22))), min(iw_t - 1, int(round(ux + 23)))):
                            t_c = (px_c - v_st_s[0]) / denom_tx if abs(denom_tx) > 1e-6 else 0.0
                            if not (0.04 <= t_c <= 0.94):
                                continue
                            yw_c = v_st_s[1] + t_c * (ay_t - v_st_s[1])
                            ya_c = max(0, int(round(yw_c)) - 19) if dir_s < 0 else min(ih_t, int(round(yw_c)) + 3)
                            yb_c = max(0, int(round(yw_c)) - 3) if dir_s < 0 else min(ih_t, int(round(yw_c)) + 19)
                            if yb_c - ya_c < 10:
                                continue
                            cov3 = float(ink_ti[ya_c:yb_c, max(0, px_c - 1) : min(iw_t, px_c + 2)].max(axis=1).mean())
                            if cov3 >= 0.78:
                                score_c = cov3 - 0.002 * abs(px_c - ux)
                                if best_cand is None or score_c > best_cand[0]:
                                    best_cand = (score_c, px_c, yw_c)
                        if best_cand is not None:
                            _, bpx, byw = best_cand
                            tri_w_t = max(1.0, abs(ax_t - v_st_s[0]))
                            leads.append({
                                "side": short_sd,
                                "x": round(float(bpx), 1),
                                "y": round(float(byw), 1),
                                "rel_pos": round(float(max(0.0, min(1.0, (bpx - min(v_st_s[0], ax_t)) / tri_w_t))), 4),
                                "connected": True,
                                "pin": "",
                                "ocr_pin": None,
                                "source": "hybrid_perimeter",
                            })
        elif ctype == "ic" and not used_circled_badges:
            lead_bin_ic = _mask_exterior_alpha_text_for_ic(clean_bin, frame, tokens)
            # On compact boxed ICs (e.g. Q6 TA7061AP, Q5 HA1201), re-verify low-conf un-OCR'd
            # NN pins on exterior-text-masked `lead_bin_ic` so adjacent text ('3.3K', '1.5V')
            # grazing a wall doesn't fake a connected exit wire!
            if float(max(frame[2], frame[3])) / float(max(1, min(frame[2], frame[3]))) < 1.8 and tokens:
                ink_no_txt = (lead_bin_ic > 0).astype(np.uint8)
                fx_v, fy_v, fw_v, fh_v = frame
                for ld in leads:
                    if ld.get("connected") and ld.get("ocr_pin") is None and float(ld.get("nn_conf", 1.0)) < 0.55:
                        sd_v = ld["side"]
                        # Probe strictly from the outer frame wall (never from an inset NN coordinate,
                        # which could mistake the IC's own frame wall for an exiting wire!)
                        px_v = float(fx_v) if sd_v == "L" else (float(fx_v + fw_v) if sd_v == "R" else float(ld["x"]))
                        py_v = float(fy_v) if sd_v == "T" else (float(fy_v + fh_v) if sd_v == "B" else float(ld["y"]))
                        conn_nt, _, _ = _verify_nn_pin_exit_wire(
                            ink_no_txt, px_v, py_v, None, None, sd_v, 0.0
                        )
                        if not conn_nt:
                            ld["connected"] = False
            if len(leads) >= 3:
                _reverify_dip_unconnected_leads(lead_bin_ic, leads)
            if _nn_dip_needs_hybrid_completion(leads, frame):
                lead_bin = lead_bin_ic
                ext_leads = _detect_rect_perimeter_leads(lead_bin, frame)
                int_digits = _discover_dip_interior_digit_pins(gray, clean_bin, frame)
                leg_leads = _fuse_rect_leads_and_interior_digits(ext_leads, int_digits, frame)
                _reverify_dip_unconnected_leads(clean_bin, leg_leads)
                if leg_leads:
                    ffx_h, ffy_h, ffw_h, ffh_h = frame
                    is_compact_sq = float(max(ffw_h, ffh_h)) / float(max(1, min(ffw_h, ffh_h))) < 1.8
                    corner_margin = max(14.0, 0.12 * float(min(ffw_h, ffh_h))) if is_compact_sq else 0.0
                    side_min_sep: Dict[str, float] = {}
                    for sd_h in ("T", "B", "L", "R"):
                        coords_h = sorted(
                            float(d["x"] if sd_h in ("T", "B") else d["y"])
                            for d in leg_leads
                            if d["side"] == sd_h
                        )
                        diffs_h = [coords_h[i + 1] - coords_h[i] for i in range(len(coords_h) - 1) if coords_h[i + 1] - coords_h[i] > 6.0]
                        p_h = float(np.median(diffs_h)) if diffs_h else 32.0
                        side_min_sep[sd_h] = max(14.0, min(28.0, 0.45 * p_h))
                    for lld in leg_leads:
                        sd_l = lld["side"]
                        lx_l, ly_l = float(lld["x"]), float(lld["y"])
                        if not lld.get("connected") and lld.get("ocr_pin") is None:
                            continue
                        # On compact 4-sided boxed ICs (e.g. TA7061AP Q6), skip corner-grazing
                        # hybrid wires sitting right against the extreme corners (e.g. adjacent
                        # GND rake hovering above Q6's top-right corner at x=1076 vs x1=1096!).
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
        elif ctype in ("opamp", "opamp2") and not used_circled_badges:
            # 1. Prune un-wired phantom NC pins on plain op-amps (e.g. Q301 pin 3, IC01 pin 4,
            #    IC101 pin 7, Q5 HA1201 pins 2/4) that have NO black exiting wire & NO printed digit!
            wired_nn = [ld for ld in leads if ld.get("connected")]
            if len(wired_nn) >= 2:
                leads = [
                    ld
                    for ld in leads
                    if ld.get("connected")
                    or (ld.get("ocr_pin") is not None and float(ld.get("nn_conf", 0.0)) >= 0.70)
                ]
            # 2. Hybrid op-amp perimeter completion: recover obvious wired leads missed by NN
            #    (e.g. IC01 TA7060 left-wall inputs 1 & 2, IC101 bottom GND pin 4!)
            if tri_info is not None:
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
        elif (ctype in ("opamp", "opamp2") or (element.annotations or {}).get("ic_shape") == "triangle") and used_circled_badges:
            # Hybrid circled-badge completion for triangular op-amps (e.g. Q501 STK463 6/7 -> 7/7)
            b_radii_cur = [float(ld.get("badge_radius", 0.0) or 0.0) for ld in leads if float(ld.get("badge_radius", 0.0) or 0.0) > 0.0]
            med_br_o = float(np.median(b_radii_cur)) if b_radii_cur else 24.0
            leg_b_leads, _, _ = _detect_circled_ic_pin_badges(
                gray, clean_bin, frame, is_triangle=True
            )
            min_b_sep = max(16.0, 1.35 * med_br_o)
            for bld in leg_b_leads:
                if not bld.get("connected"):
                    continue
                bx_l, by_l = float(bld["x"]), float(bld["y"])
                if any(math.hypot(float(nld["x"]) - bx_l, float(nld["y"]) - by_l) <= min_b_sep for nld in leads):
                    continue
                leads.append(dict(bld))
            if leg_b_leads:
                min_px2 = min(float(ld["x"]) for ld in leads)
                max_px2 = max(float(ld["x"]) for ld in leads)
                min_py2 = min(float(ld["y"]) for ld in leads)
                max_py2 = max(float(ld["y"]) for ld in leads)
                nfx0 = max(0, min(frame[0], int(math.floor(min_px2)) - 2))
                nfy0 = max(0, min(frame[1], int(math.floor(min_py2)) - 2))
                nfx1 = min(iw, max(frame[0] + frame[2], int(math.ceil(max_px2)) + 2))
                nfy1 = min(ih, max(frame[1] + frame[3], int(math.ceil(max_py2)) + 2))
                frame = (nfx0, nfy0, max(1, nfx1 - nfx0), max(1, nfy1 - nfy0))
        elif ctype == "ic" and used_circled_badges and len(leads) >= 5:
            # Hybrid circled-badge completion for asymmetric large rectangular circled-badge ICs
            # (e.g. Toshiba Q103 HA11211 when NN gets 17/18 badges with L=2 vs R=3!).
            # Never runs on complete symmetric small badge ICs (len < 5 or T==B and L==R)!
            s_c = {"T": 0, "B": 0, "L": 0, "R": 0}
            for ld in leads:
                s_c[ld["side"]] += 1
            if (len(leads) % 2 == 1) or (s_c["T"] != s_c["B"]) or (s_c["L"] != s_c["R"]):
                b_radii_cur = [float(ld.get("badge_radius", 0.0) or 0.0) for ld in leads if float(ld.get("badge_radius", 0.0) or 0.0) > 0.0]
                med_br_r = float(np.median(b_radii_cur)) if b_radii_cur else 24.0
                leg_b_leads, _, _ = _detect_circled_ic_pin_badges(
                    gray, clean_bin, frame, is_triangle=False
                )
                min_b_sep = max(16.0, 1.35 * med_br_r)
                for bld in leg_b_leads:
                    if not bld.get("connected"):
                        continue
                    bx_l, by_l = float(bld["x"]), float(bld["y"])
                    if any(math.hypot(float(nld["x"]) - bx_l, float(nld["y"]) - by_l) <= min_b_sep for nld in leads):
                        continue
                    leads.append(dict(bld))
                if leg_b_leads:
                    min_px2 = min(float(ld["x"]) for ld in leads)
                    max_px2 = max(float(ld["x"]) for ld in leads)
                    min_py2 = min(float(ld["y"]) for ld in leads)
                    max_py2 = max(float(ld["y"]) for ld in leads)
                    nfx0 = max(0, min(frame[0], int(math.floor(min_px2)) - 2))
                    nfy0 = max(0, min(frame[1], int(math.floor(min_py2)) - 2))
                    nfx1 = min(iw, max(frame[0] + frame[2], int(math.ceil(max_px2)) + 2))
                    nfy1 = min(ih, max(frame[1] + frame[3], int(math.ceil(max_py2)) + 2))
                    frame = (nfx0, nfy0, max(1, nfx1 - nfx0), max(1, nfy1 - nfy0))
    elif ctype == "ic":
        element.annotations["ic_pin_source"] = "legacy"
        frame = snap_ic_bbox_to_frame(clean_bin, (bx, by, bw, bh)) if snap_bbox else (bx, by, bw, bh)
        badge_leads, badge_frame, _ = _detect_circled_ic_pin_badges(
            gray, clean_bin, frame, is_triangle=False
        )
        if len(badge_leads) >= 3:
            leads = badge_leads
            frame = badge_frame
            used_circled_badges = True
            element.annotations["has_circled_badges"] = True
        else:
            lead_bin = _mask_exterior_alpha_text_for_ic(clean_bin, frame, tokens)
            ext_leads = _detect_rect_perimeter_leads(lead_bin, frame)
            int_digits = _discover_dip_interior_digit_pins(gray, clean_bin, frame)
            leads = _fuse_rect_leads_and_interior_digits(ext_leads, int_digits, frame)
            _reverify_dip_unconnected_leads(clean_bin, leads)
    elif ctype in ("opamp", "opamp2"):
        element.annotations["ic_pin_source"] = "legacy"
        frame = (bx, by, bw, bh)
        badge_leads, badge_frame, badge_tri = _detect_circled_ic_pin_badges(
            gray, clean_bin, frame, is_triangle=True
        )
        if len(badge_leads) >= 3 and badge_tri is not None:
            leads = badge_leads
            frame = badge_frame
            tri_info = badge_tri
            used_circled_badges = True
            element.annotations["has_circled_badges"] = True
        else:
            leads, tri_info = _detect_opamp_perimeter_leads(clean_bin, frame)
        va_t, vb_t, vapex_t, apex_dir_t = tri_info
        pol_flipped = _detect_opamp_input_polarities(clean_bin, va_t, vb_t, vapex_t, apex_dir_t, leads)
        element.annotations["ic_shape"] = "triangle"
        element.annotations["apex_dir"] = apex_dir_t
        element.annotations["tri_vertices"] = [
            [round(float(va_t[0]), 1), round(float(va_t[1]), 1)],
            [round(float(vb_t[0]), 1), round(float(vb_t[1]), 1)],
            [round(float(vapex_t[0]), 1), round(float(vapex_t[1]), 1)],
        ]
        element.vector_evidence["ic_shape"] = "triangle"
        element.vector_evidence["apex_dir"] = apex_dir_t
        if pol_flipped is not None:
            element.annotations["invert_polarity_flipped"] = bool(pol_flipped)
    else:
        return (bx, by, bw, bh), []

    if not leads:
        return frame, []

    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh

    # Gather pin-integer & voltage OCR candidates around the IC
    pin_cands: List[Tuple[int, float, float]] = []
    volt_cands: List[Tuple[str, float, float]] = []

    pad_tok = 46.0
    max_p_tok = 14 if ctype in ("opamp", "opamp2") else 40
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
            # Wall-clipped exterior pin guard: if an exterior pin token bbox straddles the
            # IC/opamp left or right vertical border wall (e.g. TA7136P pin '1' + left wall '|'
            # read as '11'), clip strictly outside the wall and re-read the isolated digit!
            tx0, ty0, tbw, tbh = tok.bbox
            tx1, ty1 = tx0 + tbw, ty0 + tbh
            straddles_left = tx0 < (fx0 - 2) and tx1 > (fx0 + 2)
            straddles_right = tx0 < (fx1 - 2) and tx1 > (fx1 + 2)
            if (straddles_left or straddles_right) and (v_pin > len(leads) or "1" in str(v_pin)):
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

    # Targeted strip/glyph OCR for any leads still missing an OCR pin number
    missing_ocr = any(ld.get("ocr_pin") is None for ld in leads)
    if missing_ocr and not used_circled_badges:
        if ctype == "ic" and (element.annotations or {}).get("ic_shape") == "triangle" and tri_info is not None:
            pin_cands.extend(
                _discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads, max_pin=max_p_tok)
            )
        elif ctype == "ic":
            strip_depth_in = max(24, min(52, int(fbh * 0.34)))
            strip_depth_out = 30
            if any(ld["side"] == "T" and ld.get("ocr_pin") is None for ld in leads):
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 + 3, fx1 - 4, fy0 + strip_depth_in))
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 - strip_depth_out, fx1 - 4, fy0 - 3))
            if any(ld["side"] == "B" and ld.get("ocr_pin") is None for ld in leads):
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 - strip_depth_in, fx1 - 4, fy1 - 3))
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 + 3, fx1 - 4, fy1 + strip_depth_out))
            if any(ld["side"] == "L" and ld.get("ocr_pin") is None for ld in leads):
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 3, fy0 + 4, fx0 + max(28, int(fbw * 0.30)), fy1 - 4))
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx0 - strip_depth_out, fy0 + 4, fx0 - 3, fy1 - 4))
            if any(ld["side"] == "R" and ld.get("ocr_pin") is None for ld in leads):
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx1 - max(28, int(fbw * 0.30)), fy0 + 4, fx1 - 3, fy1 - 4))
                pin_cands.extend(_ocr_strip_pin_tokens(gray, fx1 + 3, fy0 + 4, fx1 + strip_depth_out, fy1 - 4))
        elif ctype in ("opamp", "opamp2") and tri_info is not None:
            pin_cands.extend(_discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads))

    # Estimate per-side pitch
    side_pitches: Dict[str, float] = {}
    for s in ("T", "B", "L", "R"):
        s_leads = [ld for ld in leads if ld["side"] == s]
        if len(s_leads) >= 2:
            coords = sorted(ld["x"] if s in ("T", "B") else ld["y"] for ld in s_leads)
            diffs = [coords[i + 1] - coords[i] for i in range(len(coords) - 1) if coords[i + 1] - coords[i] > 6]
            side_pitches[s] = float(np.median(diffs)) if diffs else 48.0
        else:
            side_pitches[s] = 48.0

    # Match remaining pin_cands cleanly to unlabeled leads
    if ctype == "ic":
        near_sq_ic = (max(fbw, fbh) / float(max(1, min(fbw, fbh)))) <= 1.35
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
                # On compact 4-sided square ICs, an interior pin digit belongs to its closest wall
                # (prevents e.g. R-wall pin '3' from being stolen by a nearby T-wall lead!).
                if near_sq_ic and (fx0 <= px <= fx1 and fy0 <= py <= fy1):
                    d_w = {"T": abs(py - fy0), "B": abs(fy1 - py), "L": abs(px - fx0), "R": abs(fx1 - px)}
                    if d_w[side] > 1.25 * min(d_w.values()):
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
    elif not used_circled_badges:
        # For plain triangular op-amps: global minimum-cost 1-to-1 Hungarian assignment
        # (`linear_sum_assignment`) with wider scaled search radius (`max(52, 0.28*span)`)
        # and gentle sloped-wall side consistency so adjacent pins (e.g. Q302 pins 1 & 5)
        # NEVER swap when one label sits slightly farther than 36px!
        from scipy.optimize import linear_sum_assignment

        used_vals = {int(ld["ocr_pin"]) for ld in leads if ld.get("ocr_pin") is not None}
        unlabeled_idxs = [li for li, ld in enumerate(leads) if ld.get("ocr_pin") is None]
        # Spatially cluster duplicate detections of the same pin digit within 24px
        # (so e.g. an OCR token and an exterior-crop detection of '5' 1.2px apart never
        # appear as two separate '5' columns that Hungarian could assign to two adjacent pins!)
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

        if unlabeled_idxs and dedup_cands:
            # Check whether pin numbers on this op-amp are printed INSIDE the triangle walls
            # (e.g. Toshiba TA7060 IC01 where '2','3','4','5' sit inside the triangle): when >= 2
            # candidate pin digits lie inside the frame, don't penalize inward-offset tokens and
            # allow slightly wider reach for the narrow apex digit!
            inside_digit_cnt = sum(
                1
                for _, px, py in dedup_cands
                if (fx0 + 4.0) <= px <= (fx1 - 4.0) and (fy0 + 4.0) <= py <= (fy1 - 4.0)
            )
            has_interior_op_digits = inside_digit_cnt >= 2
            max_op_d = max(62.0 if has_interior_op_digits else 52.0, min(84.0, 0.30 * float(max(fbw, fbh))))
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
                    pen = 0.0
                    if not has_interior_op_digits:
                        # Gentle directional preference along sloped walls: tokens outside the wall win
                        if sd == "B" and py < ly - 10.0:
                            pen += 14.0
                        elif sd == "T" and py > ly + 10.0:
                            pen += 14.0
                        elif sd == "L" and px > lx + 14.0:
                            pen += 14.0
                        elif sd == "R" and px < lx - 14.0:
                            pen += 14.0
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

    # Attach optional DC voltage callout outside each pin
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

    # Prune un-wired & unnumbered phantom NN pins on plain rectangular ICs
    # (e.g. Q5 HA1201 phantom middle-right apex hit with conn=False & no printed digit,
    # or Q5 HA1137 stray un-wired right-wall pin; preserves real printed NC pins like HA1137 pin 5!)
    if used_nn_pins and ctype == "ic" and not used_circled_badges:
        real_ic_pins = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None or bool(ld.get("pin"))]
        if len(real_ic_pins) >= 3 and len(real_ic_pins) < len(leads):
            leads = real_ic_pins

    # 3. Wide DIP T/B symmetry cleanup + sequence completion & validation
    #    Skip monotone DIP sequence overwriting on 4-sided circled-badge ICs (e.g. HA11211
    #    whose pin numbers are arranged functionally like 11,14,13,12,15,16, not 1..9!)
    if ctype == "ic" and not used_circled_badges:
        if (element.annotations or {}).get("ic_shape") != "triangle":
            leads = _clean_wide_dip_tb_symmetry(leads, frame, clean_bin)
        _fit_dip_pin_sequence(leads, frame)
    elif ctype in ("opamp", "opamp2"):
        used_nums = {int(ld["pin"]) for ld in leads if ld.get("pin") and str(ld["pin"]).isdigit()}
        n_leads = len(leads)
        if 4 <= n_leads <= 10 and len(used_nums) == n_leads - 1 and used_nums.issubset(set(range(1, n_leads + 1))):
            missing = (set(range(1, n_leads + 1)) - used_nums).pop()
            for ld in leads:
                if not ld.get("pin"):
                    ld["pin"] = str(missing)
                    ld["source"] = "inferred"
                    break

    # Deduplicate any duplicate pin numbers cleanly (never emit phantom '14_2' duplicates!)
    # Keep the highest-evidence lead (dominant T/B row on wide DIP, dip_seq/ocr, connected)
    # and clear weaker duplicates (or drop phantom end-wall duplicates on wide DIPs).
    pin_groups: Dict[str, List[Dict[str, Any]]] = {}
    for ld in leads:
        p_s = str(ld.get("pin") or "").strip()
        if p_s:
            pin_groups.setdefault(p_s, []).append(ld)
    drop_dup_ids: Set[int] = set()
    is_wide_dip_box = (ctype == "ic" and fbw > 2.2 * max(1, fbh) and not used_circled_badges)
    for p_s, grp in pin_groups.items():
        if len(grp) < 2:
            continue

        def _dup_rank(d: Dict[str, Any]) -> Tuple[int, int, int]:
            on_dom = int((not is_wide_dip_box) or d.get("side") in ("T", "B"))
            src_prio = 2 if d.get("source") == "dip_seq" else (1 if d.get("source") == "ocr" else 0)
            conn_prio = int(bool(d.get("connected", True)))
            return (on_dom, src_prio, conn_prio)

        grp_sorted = sorted(grp, key=_dup_rank, reverse=True)
        for loser in grp_sorted[1:]:
            if is_wide_dip_box and loser.get("side") in ("L", "R"):
                drop_dup_ids.add(id(loser))
            else:
                loser["pin"] = ""
                loser["source"] = "ordinal"
    if drop_dup_ids:
        leads = [ld for ld in leads if id(ld) not in drop_dup_ids]

    # Assign clean fallback ordinal numbers for any remaining unlabeled leads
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

    leads.sort(key=lambda d: (int(d["pin"]) if str(d["pin"]).isdigit() else 999, d["side"], d["x"], d["y"]))
    return frame, leads


def _unify_snapped_ic_frames(
    binary: np.ndarray,
    elements: List[DetectedElement],
    *,
    already_snapped: bool = False,
) -> None:
    """
    After snapping every rectangular `ic` bbox to its exact drawn black ink frame,
    unify any two `ic` elements sharing the same horizontal top/bottom rails (or
    vertical left/right rails) that overlap or sit within <= 28px into ONE IC element
    in-place, preserving any OCR `refdes`/`part_number`/`value` from either half.
    """
    ic_indices = [i for i, e in enumerate(elements) if e.comp_type == "ic"]
    if len(ic_indices) <= 1:
        return

    # Pre-snap all `ic` boxes onto their exact ink frame rails (skip if caller already snapped)
    if not already_snapped:
        for i in ic_indices:
            el = elements[i]
            fx, fy, fw, fh = snap_ic_bbox_to_frame(binary, el.bbox)
            el.bbox = (fx, fy, fw, fh)
            el.cx = fx + 0.5 * fw
            el.cy = fy + 0.5 * fh

    non_ic_centers = [(e.cx, e.cy) for e in elements if e.comp_type not in ("ic", "gnd")]

    def _has_comp_between(gx0: float, gy0: float, gx1: float, gy1: float) -> bool:
        if gx1 <= gx0 or gy1 <= gy0:
            return False
        return any(gx0 <= cx <= gx1 and gy0 <= cy <= gy1 for cx, cy in non_ic_centers)

    def _same_frame(a: DetectedElement, b: DetectedElement) -> bool:
        ax0, ay0, aw, ah = a.bbox
        bx0, by0, bw, bh = b.bbox
        ax1, ay1 = ax0 + aw, ay0 + ah
        bx1, by1 = bx0 + bw, by0 + bh
        # Same horizontal top & bottom frame rails (within 14px) and touching/overlapping horizontally
        if abs(ay0 - by0) <= 14 and abs(ay1 - by1) <= 14:
            h_gap = max(ax0, bx0) - min(ax1, bx1)
            if h_gap <= 28:
                if h_gap > 4 and _has_comp_between(min(ax1, bx1), min(ay0, by0), max(ax0, bx0), max(ay1, by1)):
                    return False
                return True
        # Same vertical left & right frame rails (within 14px) and touching/overlapping vertically
        if abs(ax0 - bx0) <= 14 and abs(ax1 - bx1) <= 14:
            v_gap = max(ay0, by0) - min(ay1, by1)
            if v_gap <= 28:
                if v_gap > 4 and _has_comp_between(min(ax0, bx0), min(ay1, by1), max(ax1, bx1), max(ay0, by0)):
                    return False
                return True
        return False

    changed = True
    while changed:
        changed = False
        cur_ics = [i for i, e in enumerate(elements) if e.comp_type == "ic"]
        for ii in range(len(cur_ics)):
            for jj in range(ii + 1, len(cur_ics)):
                ia, ib = cur_ics[ii], cur_ics[jj]
                a, b = elements[ia], elements[ib]
                if _same_frame(a, b):
                    ax0, ay0, aw, ah = a.bbox
                    bx0, by0, bw, bh = b.bbox
                    ux0 = min(ax0, bx0)
                    uy0 = min(ay0, by0)
                    ux1 = max(ax0 + aw, bx0 + bw)
                    uy1 = max(ay0 + ah, by0 + bh)
                    sx, sy, sw, sh = snap_ic_bbox_to_frame(binary, (ux0, uy0, ux1 - ux0, uy1 - uy0))
                    a.bbox = (sx, sy, sw, sh)
                    a.cx = sx + 0.5 * sw
                    a.cy = sy + 0.5 * sh
                    a.confidence = max(a.confidence, b.confidence)
                    a.rotation = "R0" if sw >= sh else "R90"
                    if not a.part_number and b.part_number:
                        a.part_number = b.part_number
                    if not a.refdes and b.refdes:
                        a.refdes = b.refdes
                    if not a.value and b.value:
                        a.value = b.value
                    for k, v in (b.annotations or {}).items():
                        if k not in a.annotations or a.annotations[k] is None:
                            a.annotations[k] = v
                    elements.pop(ib)
                    changed = True
                    break
            if changed:
                break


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
    if isinstance(elements, list):
        # Drop vision-only false-positive `ic` detections that fail rectangular frame geometry
        # or enclose >= 2 other detected discrete components (e.g. open wire loops enclosing D3/D4, R/C!)
        drop_indices: List[int] = []
        ic_pool_all = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
        for idx, el in enumerate(elements):
            if el.comp_type in ("opamp", "opamp2"):
                # Reclassify boxed 4-walled rectangular ICs with an internal amplifier triangle
                # (e.g. Pioneer TA7061AP Q6 & Pioneer HA1201 Q5) that YOLO labeled 'opamp' back
                # to rectangular 'ic' whenever a tight 4-walled rectangle (`min_wall >= 0.90` when
                # no triangle fits, OR `min_wall >= 0.94` tightly matching `el.bbox` around an
                # internal triangle!) encloses the symbol without Toshiba circled badges.
                _, _, _, _, _, _, tri_fit_ok = _fit_opamp_triangle_geom(clean_bin, el.bbox)
                snapped_sq = snap_ic_bbox_to_frame(clean_bin, el.bbox)
                sq_walls_min = min(measure_ic_frame_walls(clean_bin, snapped_sq))
                tight_box_match = (
                    snapped_sq[2] <= int(el.bbox[2] * 1.25) + 12
                    and snapped_sq[3] <= int(el.bbox[3] * 1.25) + 12
                    and snapped_sq[2] >= int(el.bbox[2] * 0.65)
                    and snapped_sq[3] >= int(el.bbox[3] * 0.65)
                )
                is_boxed_rect_ic = has_valid_ic_frame(clean_bin, snapped_sq) and (
                    (not tri_fit_ok and sq_walls_min >= 0.90)
                    or (tri_fit_ok and tight_box_match and sq_walls_min >= 0.94)
                )
                if is_boxed_rect_ic:
                    badge_sq, _, _ = _detect_circled_ic_pin_badges(
                        gray, clean_bin, el.bbox, is_triangle=True
                    )
                    if len(badge_sq) < 3:
                        el.comp_type = "ic"
                        el.bbox = snapped_sq
                        el.cx = snapped_sq[0] + 0.5 * snapped_sq[2]
                        el.cy = snapped_sq[1] + 0.5 * snapped_sq[3]
                        el.rotation = "R0" if snapped_sq[2] >= snapped_sq[3] else "R90"
                        el.annotations.pop("ic_shape", None)
                        el.annotations.pop("apex_dir", None)
                continue
            if el.comp_type != "ic":
                continue
            has_nn_ic_pins = (
                bool(vision_ic_pins)
                and len(_associate_vision_ic_pins(el, el.bbox, vision_ic_pins, ic_pool_all, clean_bin=clean_bin)) >= 2
            )
            bx, by, bw, bh = el.bbox
            enclosed_other = sum(
                1
                for j, other in enumerate(elements)
                if j != idx
                and other.comp_type not in ("ic", "gnd")
                and (bx + 6) <= other.cx <= (bx + bw - 6)
                and (by + 6) <= other.cy <= (by + bh - 6)
            )
            if enclosed_other >= 2 and not el.part_number and not has_nn_ic_pins:
                drop_indices.append(idx)
                continue
            snapped = snap_ic_bbox_to_frame(clean_bin, el.bbox)
            sx, sy, sbw, sbh = snapped
            has_interior_ic_tok = any(
                tok.role == "part_number"
                and tok.comp_hint in ("ic", "opamp", "opamp2", None)
                and (sx - 12) <= tok.cx <= (sx + sbw + 12)
                and (sy - 12) <= tok.cy <= (sy + sbh + 12)
                for tok in (ocr_tokens or ())
            )
            # Reject tiny single-circle terminal badges misdetected as a miniature 'ic'
            # (e.g. toshiba_sa304_val_005 40x36 circled terminal '8' — a real DIP/square IC
            # is never a <=54px single circle without a part number or >=2 NN ic_pins!).
            if (
                max(sbw, sbh) < 56
                and max(bw, bh) < 56
                and not el.part_number
                and not has_interior_ic_tok
                and not has_nn_ic_pins
            ):
                drop_indices.append(idx)
                continue
            enclosed_after = sum(
                1
                for j, other in enumerate(elements)
                if j != idx
                and other.comp_type not in ("ic", "gnd")
                and (sx + 6) <= other.cx <= (sx + sbw - 6)
                and (sy + 6) <= other.cy <= (sy + sbh - 6)
            )
            if enclosed_after >= 2 and not el.part_number and not has_nn_ic_pins:
                drop_indices.append(idx)
                continue
            if not has_valid_ic_frame(clean_bin, snapped):
                # Check FIRST whether a YOLO `15:ic` box is actually a strongly drawn triangular
                # multi-pin IC (e.g. Toshiba TA-7054P 16-pin triangle!). Require strict triangle
                # geometry (`fill_ratio >= 0.72` AND all 3 triangle walls `>= 0.55`) AND verify it
                # does NOT have 3+ rectangular box walls so rectangular DIPs (Q103/Q201/HA1137/IC201)
                # are NEVER flipped! Keep `comp_type == "ic"` (so 16+ pin numbers stay valid) and
                # promote `ic_shape = "triangle"` with exact `tri_vertices` & `apex_dir`!
                va_c, vb_c, vapex_c, tri_dir_c, tri_fill_c, tri_wc_c, tri_ok_c = _fit_opamp_triangle_geom(
                    clean_bin, el.bbox
                )
                if (
                    tri_ok_c
                    and tri_fill_c >= 0.72
                    and min(tri_wc_c) >= 0.55
                    and _is_isosceles_opamp_triangle(va_c, vb_c, vapex_c, tri_dir_c)
                ):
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
                    if (
                        tw_c >= 0.65 * bw
                        and th_c >= 0.65 * bh
                        and sum(1 for c in rect_wc_c if c >= 0.55) < 3
                        and perp_rect_ok
                    ):
                        ih_c, iw_c = clean_bin.shape[:2]
                        tx0_c = max(0, int(round(min(txs_c))))
                        ty0_c = max(0, int(round(min(tys_c))))
                        tx1_c = min(iw_c - 1, int(round(max(txs_c))))
                        ty1_c = min(ih_c - 1, int(round(max(tys_c))))
                        if max(tw_c, th_c) < 240 and not has_nn_ic_pins:
                            el.comp_type = "opamp"
                        el.bbox = (tx0_c, ty0_c, max(1, tx1_c - tx0_c), max(1, ty1_c - ty0_c))
                        el.cx = tx0_c + 0.5 * (tx1_c - tx0_c)
                        el.cy = ty0_c + 0.5 * (ty1_c - ty0_c)
                        el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir_c]
                        el.annotations["ic_shape"] = "triangle"
                        el.annotations["apex_dir"] = tri_dir_c
                        el.annotations["tri_vertices"] = [
                            [round(float(va_c[0]), 1), round(float(va_c[1]), 1)],
                            [round(float(vb_c[0]), 1), round(float(vb_c[1]), 1)],
                            [round(float(vapex_c[0]), 1), round(float(vapex_c[1]), 1)],
                        ]
                        el.vector_evidence["ic_shape"] = "triangle"
                        el.vector_evidence["apex_dir"] = tri_dir_c
                        continue
                # Preserve any IC supported by >=2 native NN `ic_pin` detections, keeping
                # the original tight YOLO bbox (NEVER overwriting with an invalid runaway wire snap!).
                if has_nn_ic_pins:
                    continue
                # Check whether this YOLO 'ic' box is actually a triangular op-amp IC!
                is_tri, tri_dir, tri_box = has_valid_opamp_triangle(clean_bin, el.bbox)
                if is_tri:
                    el.comp_type = "opamp"
                    el.bbox = tri_box
                    el.cx = tri_box[0] + 0.5 * tri_box[2]
                    el.cy = tri_box[1] + 0.5 * tri_box[3]
                    el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir]
                    el.annotations["ic_shape"] = "triangle"
                    el.annotations["apex_dir"] = tri_dir
                    continue
                # Also preserve circled-badge shaded DIP ICs (e.g. Toshiba uPC1161 / HA11211)
                # whose wall ink is broken by perimeter circled pin badges (keeping tight bbox!).
                badge_chk, badge_fr, _ = _detect_circled_ic_pin_badges(gray, clean_bin, el.bbox, is_triangle=False)
                if len(badge_chk) >= 4:
                    el.bbox = badge_fr
                    el.cx = badge_fr[0] + 0.5 * badge_fr[2]
                    el.cy = badge_fr[1] + 0.5 * badge_fr[3]
                    continue
                # Preserve an IC confirmed by an explicit OCR part number (either already attached
                # OR sitting inside the frame in Layer 2 `ocr_tokens`) OR a deterministic vector DIP IC
                # (`pin_count >= 6`) on low-DPI dense scans!
                is_vec_dip = (
                    el.annotations.get("source") != "vision"
                    and int((el.vector_evidence or {}).get("pin_count", 0)) >= 6
                )
                if (
                    (not el.part_number and not has_interior_ic_tok and not is_vec_dip)
                    or min(sbw, sbh) < 16
                    or max(sbw, sbh) / max(1.0, float(min(sbw, sbh))) > 9.5
                ):
                    drop_indices.append(idx)
                    continue
            el.bbox = snapped
            el.cx = snapped[0] + 0.5 * snapped[2]
            el.cy = snapped[1] + 0.5 * snapped[3]
        for idx in reversed(drop_indices):
            elements.pop(idx)

        _unify_snapped_ic_frames(clean_bin, elements, already_snapped=True)

    enriched = 0
    ic_pool_post = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
    post_drop_ids: Set[int] = set()
    for el in elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        el_nn_pins = (
            _associate_vision_ic_pins(el, el.bbox, vision_ic_pins, ic_pool_post, clean_bin=clean_bin)
            if vision_ic_pins
            else None
        )
        frame, pins = extract_ic_pins_and_numbers(
            gray,
            binary,
            el,
            ocr_tokens=ocr_tokens,
            snap_bbox=(el.comp_type == "ic"),
            bgr=bgr,
            vision_ic_pins=el_nn_pins,
        )
        if not pins:
            continue
        # Reject false-positive non-IC boxes (e.g. transformer/shield/switch frames misdetected
        # as `15:ic` with no part number, no NN ic_pins, and <=2 exiting leads — a real IC has >=3 pins!).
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

        # For DIP ICs (and multi-pin >=4 op-amps like TA7136P / RC4558 / STK463 / IG02950),
        # supply exact perimeter pin ports directly to the wire graph tracer!
        # - NN `ic_pin` and circled pin badges already provide `(port_x, port_y)` right on the exiting wire!
        # - Plain DIP ICs offset 8px outside the thick black frame wall onto the clean lead stem.
        if el.comp_type == "ic" or len(pins) >= 4 or el.annotations.get("ic_pin_source") == "nn":
            ih_img, iw_img = gray.shape[:2]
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
