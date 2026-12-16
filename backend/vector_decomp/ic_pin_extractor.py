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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .electronics_ocr import is_electronics_ocr_available, recognize_general_ocr_crops
from .ocr_annotator import _get_ocr_engine
from .schema import AnnotatedTextToken, DetectedElement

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
            preds_strip = recognize_general_ocr_crops(raw_valid, strip_borders=True)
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
            pass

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
    pad_x = max(18, int(bw * 0.48)) if bw >= bh else min(34, max(16, int(bw * 0.22)))
    pad_y = min(34, max(16, int(bh * 0.22))) if bw >= bh else max(18, int(bh * 0.48))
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
    if new_w > max(bw * 1.75, bw + 220) or new_w > int(iw * 0.85):
        snapped_x0, snapped_x1 = bx, bx + bw
    if new_h > max(bh * 1.75, bh + 120) or new_h > int(ih * 0.75):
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
        for g in groups:
            # If a wide text/wire cluster survived, pick the narrowest highest-continuity wire peak!
            if (g[-1] - g[0] + 1) <= 14:
                out.append(0.5 * (g[0] + g[-1]))
            else:
                g_arr = np.array(g, dtype=np.int32)
                peak = float(ratios[g_arr].max())
                best_cols = g_arr[ratios[g_arr] >= max(min_ratio, peak - 0.05)]
                if best_cols.size > 0 and (best_cols[-1] - best_cols[0] + 1) <= 14:
                    out.append(0.5 * (float(best_cols[0]) + float(best_cols[-1])))
        return out

    # Top (T) and Bottom (B) vertical exiting wires
    x_lo = max(0, x0 + 6)
    x_hi = min(iw, x1 - 6)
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

            near_a = max(0, border_y - 5) if side == "T" else border_y
            near_b = border_y + 1 if side == "T" else min(ih, border_y + 6)
            near_ok = ink[near_a:near_b, x_lo:x_hi].max(axis=0) > 0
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
    y_lo = max(0, y0 + 6)
    y_hi = min(ih, y1 - 6)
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

            near_a = max(0, border_x - 5) if side == "L" else border_x
            near_b = border_x + 1 if side == "L" else min(iw, border_x + 6)
            near_ok = ink[y_lo:y_hi, near_a:near_b].max(axis=1) > 0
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

    band_entries: List[Tuple[str, float, float, np.ndarray]] = []  # (side, gx, gy, gray_crop)

    if horiz:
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
        merge_kx = 7 if horiz else 5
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
            # Undo dilation padding to crop the crisp raw glyph
            gx0 = max(xa_c, xa_c + lx - 2)
            gy0 = max(ya_c, ya_c + ly - 2)
            gx1 = min(xb_c, xa_c + lx + cw + 2)
            gy1 = min(yb_c, ya_c + ly + ch + 2)
            crop = gray[gy0:gy1, gx0:gx1]
            cx = xa_c + float(cents[lid][0])
            cy = ya_c + float(cents[lid][1])
            if horiz:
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
        wall_covs = _measure_triangle_wall_coverage(binary, va, vb, vapex)
        return va, vb, vapex, apex_dir, fill_ratio, wall_covs, True

    # Fallback: snap dominant straight base line inside bbox
    ink = (binary > 0).astype(np.uint8)
    cy = by + 0.5 * bh
    cx = bx + 0.5 * bw
    if max(left_ink, right_ink) >= max(top_ink, bot_ink) * 0.85:
        if points_right:
            search_x0, search_x1 = max(0, bx - 8), min(iw, bx + max(10, int(bw * 0.22)))
            col_cov = ink[max(0, by + 6) : min(ih, by + bh - 6), search_x0:search_x1].mean(axis=0)
            base_x = float(search_x0 + int(np.argmax(col_cov))) if col_cov.size and float(col_cov.max()) >= 0.50 else float(bx)
            va, vb, vapex, apex_dir = (base_x, float(by)), (base_x, float(by + bh)), (float(bx + bw), cy), "R"
        else:
            search_x0, search_x1 = max(0, bx + bw - max(10, int(bw * 0.22))), min(iw, bx + bw + 8)
            col_cov = ink[max(0, by + 6) : min(ih, by + bh - 6), search_x0:search_x1].mean(axis=0)
            base_x = float(search_x0 + int(np.argmax(col_cov))) if col_cov.size and float(col_cov.max()) >= 0.50 else float(bx + bw)
            va, vb, vapex, apex_dir = (base_x, float(by)), (base_x, float(by + bh)), (float(bx), cy), "L"
    else:
        if top_ink >= bot_ink:
            search_y0, search_y1 = max(0, by - 8), min(ih, by + max(10, int(bh * 0.22)))
            row_cov = ink[search_y0:search_y1, max(0, bx + 6) : min(iw, bx + bw - 6)].mean(axis=1)
            base_y = float(search_y0 + int(np.argmax(row_cov))) if row_cov.size and float(row_cov.max()) >= 0.50 else float(by)
            va, vb, vapex, apex_dir = (float(bx), base_y), (float(bx + bw), base_y), (cx, float(by + bh)), "D"
        else:
            search_y0, search_y1 = max(0, by + bh - max(10, int(bh * 0.22))), min(ih, by + bh + 8)
            row_cov = ink[search_y0:search_y1, max(0, bx + 6) : min(iw, bx + bw - 6)].mean(axis=1)
            base_y = float(search_y0 + int(np.argmax(row_cov))) if row_cov.size and float(row_cov.max()) >= 0.50 else float(by + bh)
            va, vb, vapex, apex_dir = (float(bx), base_y), (float(bx + bw), base_y), (cx, float(by)), "U"

    wall_covs = _measure_triangle_wall_coverage(binary, va, vb, vapex)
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
) -> Tuple[List[Dict[str, Any]], Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]]:
    """
    Detect ALL physical wires entering a triangular op-amp IC along its 3 exact
    geometric edges (flat base, two slanted edges, and apex) across ALL 4 orientations
    (`R`, `L`, `U`, `D`) without morphological ring merging — cleanly capturing 3-pin,
    5-pin, 7-pin TA7136P, 8-pin RC4558P-L, 9/15-pin Yamaha IG02980/IG02950, and STK-463!
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    v_a, v_b, v_apex, apex_dir, _, _, _ = _fit_opamp_triangle_geom(binary, bbox)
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

    rec_pins = _recognize_isolated_pin_crops([b[2] for b in filtered_blobs], max_pin=14)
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


def extract_ic_pins_and_numbers(
    gray: np.ndarray,
    binary: np.ndarray,
    element: DetectedElement,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    snap_bbox: bool = True,
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """
    Extract exact perimeter pins & pin numbers (`1..16`, `1..14`, `1..7`, etc.)
    for a single `ic` or multi-pin `opamp`/`opamp2` element.

    Returns: `(snapped_bbox, ic_pins_list)`.
    """
    ctype = element.comp_type
    bx, by, bw, bh = [int(v) for v in element.bbox]
    ih, iw = gray.shape[:2]
    tokens = list(ocr_tokens or [])

    tri_info = None
    if ctype == "ic":
        frame = snap_ic_bbox_to_frame(binary, (bx, by, bw, bh)) if snap_bbox else (bx, by, bw, bh)
        ext_leads = _detect_rect_perimeter_leads(binary, frame)
        int_digits = _discover_dip_interior_digit_pins(gray, binary, frame)
        leads = _fuse_rect_leads_and_interior_digits(ext_leads, int_digits, frame)
        # Re-verify wire connection right outside any interior-digit pin marked unconnected
        # (catches real wires that turn early or sit right beside voltage text, while leaving true NC pins False!)
        ink_bin = (binary > 0).astype(np.uint8)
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
    elif ctype in ("opamp", "opamp2"):
        frame = (bx, by, bw, bh)
        leads, tri_info = _detect_opamp_perimeter_leads(binary, frame)
        va_t, vb_t, vapex_t, apex_dir_t = tri_info
        pol_flipped = _detect_opamp_input_polarities(binary, va_t, vb_t, vapex_t, apex_dir_t, leads)
        element.annotations["ic_shape"] = "triangle"
        element.annotations["apex_dir"] = apex_dir_t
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
    if missing_ocr:
        if ctype == "ic":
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
            pin_cands.extend(_discover_opamp_exterior_digit_cands(gray, binary, tri_info, leads))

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
    else:
        # For triangular op-amps: greedy nearest 1-to-1 assignment so two leads never steal the same digit
        pairs: List[Tuple[float, int, int]] = []  # (dist, lead_idx, pval)
        for li, ld in enumerate(leads):
            lx, ly = ld["x"], ld["y"]
            for pval, px, py in pin_cands:
                d = math.hypot(px - lx, py - ly)
                if d <= 36.0:
                    pairs.append((d, li, pval))
        pairs.sort(key=lambda t: t[0])
        used_leads = set()
        used_vals = set()
        for d, li, pval in pairs:
            if li in used_leads or pval in used_vals:
                continue
            leads[li]["ocr_pin"] = pval
            leads[li]["pin"] = str(pval)
            leads[li]["source"] = "ocr"
            used_leads.add(li)
            used_vals.add(pval)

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

    # 3. Sequence completion & validation
    if ctype == "ic":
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
) -> int:
    """
    Enrich every `ic` and multi-pin `opamp`/`opamp2` element in-place with:
      - post-snap co-linear DIP frame unification (guaranteeing wide DIP ICs are ONE element),
      - snapped DIP ink frame bbox (`ic` only),
      - `el.annotations["ic_pins"]` = list of numbered pins (`pin`, `side`, `x`, `y`, `rel_pos`, `connected`, optional `voltage`),
      - `el.annotations["pin_count"]` = exact count,
      - exact perimeter wire ports added to `el.ports` so `graph_tracer` traces every numbered IC pin!

    Returns total number of IC/opamp elements enriched with pin numbers.
    """
    if isinstance(elements, list):
        # Drop vision-only false-positive `ic` detections that fail rectangular frame geometry
        # or enclose >= 2 other detected discrete components (e.g. open wire loops enclosing D3/D4, R/C!)
        drop_indices: List[int] = []
        for idx, el in enumerate(elements):
            if el.comp_type != "ic":
                continue
            bx, by, bw, bh = el.bbox
            enclosed_other = sum(
                1
                for j, other in enumerate(elements)
                if j != idx
                and other.comp_type not in ("ic", "gnd")
                and (bx + 6) <= other.cx <= (bx + bw - 6)
                and (by + 6) <= other.cy <= (by + bh - 6)
            )
            if enclosed_other >= 2 and not el.part_number:
                drop_indices.append(idx)
                continue
            snapped = snap_ic_bbox_to_frame(binary, el.bbox)
            sx, sy, sbw, sbh = snapped
            enclosed_after = sum(
                1
                for j, other in enumerate(elements)
                if j != idx
                and other.comp_type not in ("ic", "gnd")
                and (sx + 6) <= other.cx <= (sx + sbw - 6)
                and (sy + 6) <= other.cy <= (sy + sbh - 6)
            )
            if enclosed_after >= 2 and not el.part_number:
                drop_indices.append(idx)
                continue
            if not has_valid_ic_frame(binary, snapped):
                # Check whether this YOLO 'ic' box is actually a triangular op-amp IC!
                is_tri, tri_dir, tri_box = has_valid_opamp_triangle(binary, el.bbox)
                if is_tri:
                    el.comp_type = "opamp"
                    el.bbox = tri_box
                    el.cx = tri_box[0] + 0.5 * tri_box[2]
                    el.cy = tri_box[1] + 0.5 * tri_box[3]
                    el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir]
                    el.annotations["ic_shape"] = "triangle"
                    el.annotations["apex_dir"] = tri_dir
                    continue
                # Preserve an IC confirmed by an explicit OCR part number (either already attached
                # OR sitting inside the frame in Layer 2 `ocr_tokens`) OR a deterministic vector DIP IC
                # (`pin_count >= 6`) on low-DPI dense scans!
                has_interior_ic_tok = any(
                    tok.role == "part_number"
                    and tok.comp_hint in ("ic", "opamp", "opamp2", None)
                    and (sx - 12) <= tok.cx <= (sx + sbw + 12)
                    and (sy - 12) <= tok.cy <= (sy + sbh + 12)
                    for tok in (ocr_tokens or ())
                )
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

        _unify_snapped_ic_frames(binary, elements, already_snapped=True)

    enriched = 0
    for el in elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        frame, pins = extract_ic_pins_and_numbers(
            gray,
            binary,
            el,
            ocr_tokens=ocr_tokens,
            snap_bbox=(el.comp_type == "ic"),
        )
        if not pins:
            continue

        if el.comp_type == "ic":
            fx, fy, fw, fh = frame
            el.bbox = (fx, fy, fw, fh)
            el.cx = fx + 0.5 * fw
            el.cy = fy + 0.5 * fh

        el.annotations["ic_pins"] = pins
        el.annotations["pin_count"] = len(pins)
        el.vector_evidence["pin_count"] = len(pins)

        # For DIP ICs (and multi-pin >=4 op-amps like TA7136P), supply exact perimeter pin ports
        # directly to the wire graph tracer! Offset DIP IC port probes 8px outside the thick black
        # frame wall onto the clean separated lead stem so adjacent IC pins never short.
        if el.comp_type == "ic" or len(pins) >= 4:
            ih_img, iw_img = gray.shape[:2]
            out_off = 8.0 if el.comp_type == "ic" else 0.0
            pin_ports: List[Dict[str, Any]] = []
            for p in pins:
                if not p.get("connected", True):
                    continue
                sd = p["side"]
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
                    "source": "ic_pin_extractor",
                })
            if pin_ports:
                el.ports = pin_ports
        enriched += 1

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
            px, py = float(pin_obj.get("x", 0.0)), float(pin_obj.get("y", 0.0))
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
