"""
Production Wire-Safe, Symbol-Safe Schematic Text Removal Engine.

Removes recognized OCR text glyphs cleanly from both binary (`no_text_binary` /
`symbol_no_text_binary`) and grayscale/color (`no_text_gray` / `no_text_bgr`)
canvases while strictly preserving:
  1. Solid orthogonal AND 45° diagonal wires, bus lines, T-junctions, and L-corners
     (via box-local external-extending wire-arm detection with cross-axis bus-leak
     suppression + `heal_wire_intersections_across_mask`).
  2. Circuit symbols: resistor zigzags & European IEC rectangular resistor boxes
     (full outer wall thickness protected), capacitor plates & electrolytic `+`
     polarity marks (`cap_plus`), filled diode / Zener / 45° bridge triangles &
     solid junction dots (scale-invariant distance-transform ratio >= 2.05x stroke_w),
     coils/transformers, transistor arrows & circles, op-amp triangles & pin circles,
     ground symbols, and DIP IC frames.
  3. Faint gray and red-ink DC voltage labels (including red-ink voltage annotation
     frames on Toshiba/Yamaha color scans, strictly whitening red ink only while
     keeping black circuit wires 100% untouched).

Supports Pass-1 removal (`ocr_annotator.extract_ocr_tokens`), lightweight closed-loop
Pass-2 verify-and-clean (`layers.extract_text_layer`), and tile-local & preview text
masking (`large_sheet_pipeline.py`).

Zero `rapidocr` dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .ocr_recall_config import OCRRecallConfig
from ..common.color import chromatic_mask
from ..common.geometry import stroke_width
from ..common.scale import area as _sarea, param as _sp, px as _spx
import logging

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TextRemovalBox:
    """Candidate detected text box submitted to the schematic text remover."""

    x0: int
    y0: int
    x1: int
    y1: int
    raw_text: str = ""
    score: float = 0.0
    det_conf: float = 0.0
    direction: str = "H"          # "H" | "V" | "V_DOWN"
    source: str = "yolo_text"     # "yolo_text" | "upscale" | "cc_residual" | "pass2_yolo"
    is_prose: bool = False
    is_red_ink: bool = False
    has_domain_token: bool = False
    domain_roles: Tuple[str, ...] = ()
    has_hinted_value: bool = False
    overlaps_pass1: bool = False

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def is_vertical(self) -> bool:
        return self.direction in ("V", "V_DOWN") or (self.height > int(round(self.width * 1.35)))

    @property
    def char_h(self) -> float:
        return float(max(6, self.width if self.is_vertical else self.height))


@dataclass
class TextRemovalResult:
    """Output masks and telemetry produced by `remove_text_from_schematic`."""

    no_text_binary: np.ndarray
    bin_erase_mask: np.ndarray
    gray_erase_mask: np.ndarray
    erased_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text / Symbol Gibberish & Polarity Patterns
# ---------------------------------------------------------------------------

_RE_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_RE_COIL_LOOP_GIBBERISH = re.compile(r"^(?:0[0Oo8Qq1Il]+|[0Oo8Qq]{2,}|[1Il][0Oo8Qq]{4,})$")
# Repeating zigzag / bus-wire OCR hallucinations (e.g. 'AAA', 'VVV', 'WWW', 'MMM', 'WAAAHAAA', 'AAHAAAHAA')
_RE_ZIGZAG_OR_WIRE_GIBBERISH = re.compile(
    r"^(?:[Aa]{2,}|[Vv]{2,}|[Ww]{2,}|[Mm]{2,}|[Nn]{3,}|[Zz]{3,}|[Hh]{3,}|[Il1]{4,}|[4]{4,})$"
)
# Signed voltage / rail labels where a leading '+' is genuinely part of the text ('+12V', '+B', '+ve', '+0.6')
_RE_SIGNED_PLUS_VOLTAGE = re.compile(
    r"^\+\s*(?:\d+(?:\.\d+)?\s*(?:m?[Vv])?|[BbVv][A-Za-z0-9]*|VCC|VDD|VEE|VE)$",
    re.IGNORECASE,
)
# Clean single-character schematic labels safe to erase when isolated and verified
_SAFE_SINGLE_DIGITS: Set[str] = set("0123456789")
_SAFE_SINGLE_LETTERS: Set[str] = {
    "A", "B", "C", "D", "E", "F", "G", "H", "K", "M", "N", "P", "R", "S", "U", "V", "W", "X", "Y", "Z",
}
_AMBIGUOUS_SINGLE_CHARS: Set[str] = {"I", "L", "T", "O", "1", "0"}
_RE_REPEAT_DASH_NOISE = re.compile(r"^[\-_=.|~:;]+$")


def has_ascii_alnum(s: str) -> bool:
    return bool(_RE_ASCII_ALNUM.search(s or ""))


def is_symbol_gibberish(raw_txt: str) -> bool:
    """
    Return True when `raw_txt` is a known false OCR reading on circuit symbols
    (coil loops like '0000'/'00', resistor zigzags like 'AAA'/'VVV'/'WWW'/'MMM',
    or bus-wire prose hallucinations like 'WAAAHAAA'/'AAHAAAHAA').

    NEVER rejects genuine decimal or fractional values like '0.0022', '0.001',
    '0.0047', '0.01', '100/25', or '4.7/35'.
    """
    s = (raw_txt or "").strip()
    if not s:
        return True
    if _RE_REPEAT_DASH_NOISE.fullmatch(s):
        return True
    compact = re.sub(r"[^A-Za-z0-9]", "", s)
    if not compact:
        return True

    # Never reject decimal or slash-rated electronic values (e.g. '0.0022', '0.001', '4.7/35')
    if ("." in s or "/" in s) and re.search(r"[1-9]", compact):
        return False

    if "." not in s and "/" not in s and len(compact) >= 2:
        if _RE_COIL_LOOP_GIBBERISH.fullmatch(compact):
            return True
    if _RE_ZIGZAG_OR_WIRE_GIBBERISH.fullmatch(compact):
        return True

    # Long repetitive zigzag / wire-bus hallucinations ('WAAAHAAA', 'AAHAAAHAA', 'WA0AAAAAA')
    if len(compact) >= 5:
        up = compact.upper()
        zigzag_chars = sum(1 for ch in up if ch in "AVWMHO0@")
        if zigzag_chars / float(len(up)) >= 0.80 and len(set(up)) <= 4:
            if not re.search(r"[1-9]", up):
                return True
        # Repeating single/dual-character non-numeric noise (never reject digit-bearing values!)
        if len(set(up)) <= 2 and not re.search(r"[1-9]", up):
            return True
    return False


# ---------------------------------------------------------------------------
# Fast Scale-Invariant Structural Protection Masks
# ---------------------------------------------------------------------------


def is_plus_cross_cc(patch_bool: np.ndarray) -> bool:
    """
    Return True if a compact binary CC patch `(ch, cw)` matches an electrolytic
    capacitor `+` polarity cross (both thin crisp `+` marks AND slightly bold
    vintage `+` marks such as Pioneer SX-780 `+C29`).
    """
    if patch_bool is None or patch_bool.size == 0:
        return False
    ch, cw = patch_bool.shape[:2]
    if cw < 6 or ch < 6 or cw > 38 or ch > 38:
        return False
    aspect = float(cw) / float(max(1, ch))
    if not (0.58 <= aspect <= 1.72):
        return False

    patch_01 = (patch_bool > 0).astype(np.uint8)
    try:
        from .cap_polarity_detector import _score_plus_cross_patch

        scored = _score_plus_cross_patch(patch_01)
        if scored is not None and float(scored[0]) >= 0.65:
            return True
    except Exception:
        _log.warning("text_remover.is_plus_cross_cc: optional step failed", exc_info=True)

    # Explicit 4-white-corner-quadrant + 4-protruding-arm cross check (catches bold-bar '+'
    # marks like Pioneer SX-780 '+C29' where one bar is ~40% of box height!)
    area = int(np.count_nonzero(patch_01))
    fill = float(area) / float(max(1, cw * ch))
    if not (0.16 <= fill <= 0.68):
        return False

    row_sums = np.sum(patch_01, axis=1)
    col_sums = np.sum(patch_01, axis=0)
    r_lo, r_hi = max(1, int(round(0.20 * ch))), min(ch - 1, int(round(0.80 * ch)))
    c_lo, c_hi = max(1, int(round(0.20 * cw))), min(cw - 1, int(round(0.80 * cw)))
    if r_hi <= r_lo or c_hi <= c_lo:
        return False

    best_r = r_lo + int(np.argmax(row_sums[r_lo:r_hi]))
    best_c = c_lo + int(np.argmax(col_sums[c_lo:c_hi]))

    h_band = patch_01[max(0, best_r - 1) : min(ch, best_r + 2), :]
    v_band = patch_01[:, max(0, best_c - 1) : min(cw, best_c + 2)]
    h_span = float(np.count_nonzero(np.any(h_band, axis=0))) / float(cw)
    v_span = float(np.count_nonzero(np.any(v_band, axis=1))) / float(ch)
    if h_span < 0.78 or v_span < 0.78:
        return False

    # Contiguous central H bar rows and central V bar columns
    h_rows = np.nonzero(row_sums >= 0.55 * cw)[0]
    v_cols = np.nonzero(col_sums >= 0.55 * ch)[0]
    if h_rows.size == 0 or v_cols.size == 0:
        return False
    h_top, h_bot = int(h_rows[0]), int(h_rows[-1])
    v_lft, v_rgt = int(v_cols[0]), int(v_cols[-1])
    h_thick = h_bot - h_top + 1
    v_thick = v_rgt - v_lft + 1
    if h_thick > max(2, int(round(0.52 * ch))) or v_thick > max(2, int(round(0.52 * cw))):
        return False

    # All 4 arms must protrude clearly outside the opposite bar
    min_arm = max(2, int(round(0.18 * min(cw, ch))))
    if h_top < min_arm or (ch - 1 - h_bot) < min_arm or v_lft < min_arm or (cw - 1 - v_rgt) < min_arm:
        return False

    # All 4 corner quadrants strictly outside the two bars MUST be crisp white!
    q_tl = patch_01[:h_top, :v_lft]
    q_tr = patch_01[:h_top, v_rgt + 1 :]
    q_bl = patch_01[h_bot + 1 :, :v_lft]
    q_br = patch_01[h_bot + 1 :, v_rgt + 1 :]
    q_dens = [
        float(np.mean(q_tl)) if q_tl.size > 0 else 1.0,
        float(np.mean(q_tr)) if q_tr.size > 0 else 1.0,
        float(np.mean(q_bl)) if q_bl.size > 0 else 1.0,
        float(np.mean(q_br)) if q_br.size > 0 else 1.0,
    ]
    return max(q_dens) <= 0.14 and float(np.mean(q_dens)) <= 0.06


def build_iec_wall_protection_mask(
    binary: np.ndarray,
    stroke_w: float = 2.0,
    *,
    bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Protect the FULL outer perimeter wall thickness of genuine axis-aligned
    rectangular circuit frames (European IEC rectangular resistors, DIP IC bodies,
    transformer shield cans) WITHOUT ever flagging rounded isolated digits like `0`/`O`
    and WITHOUT protecting text sitting strictly inside the hollow interior (e.g. `2k7`)!
    """
    h, w = binary.shape[:2]
    protect = np.zeros((h, w), dtype=np.uint8)
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    if not np.any(bin_u8):
        return protect

    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    contours, _ = cv2.findContours(bin_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sw_i = max(2, int(round(stroke_w)))
    wall_band = max(2, min(6, sw_i + 1))
    corner_sz = max(2, min(5, sw_i + 1))

    has_color = (
        bgr is not None
        and isinstance(bgr, np.ndarray)
        and bgr.ndim == 3
        and bgr.shape[:2] == (h, w)
        and not np.array_equal(bgr[:, :, 0], bgr[:, :, 2])
    )

    max_box_area = max(350_000, int(round(0.45 * float(h * w))))
    min_box_area = _sarea("text_rm_min_box_area")
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_box_area or area > max_box_area:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 32:
            continue
        approx = cv2.approxPolyDP(cnt, 0.035 * perim, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        rx, ry, rw, rh = cv2.boundingRect(approx)
        if min(rw, rh) < 7 or max(rw, rh) > max(w, h) * 0.85 or (rw > w * 0.88 and rh > h * 0.88):
            continue
        aspect = max(rw, rh) / float(max(1, min(rw, rh)))
        fill_r = area / float(max(1, rw * rh))
        if not (1.0 <= aspect <= 6.5 and fill_r >= 0.84):
            continue

        # 1. Verify crisp straight axis-aligned walls on all 4 sides
        sub = bin_u8[ry : ry + rh, rx : rx + rw] > 0
        wb = min(wall_band, max(1, min(rw, rh) // 4))
        top_cov = float(np.mean(np.any(sub[:wb, :], axis=0)))
        bot_cov = float(np.mean(np.any(sub[-wb:, :], axis=0)))
        lft_cov = float(np.mean(np.any(sub[:, :wb], axis=1)))
        rgt_cov = float(np.mean(np.any(sub[:, -wb:], axis=1)))
        if min(top_cov, bot_cov, lft_cov, rgt_cov) < 0.78:
            continue

        # 2. Verify sharp rectangular corners contain ink (eliminates rounded '0'/'O' ovals!)
        cs = min(corner_sz, max(1, min(rw, rh) // 4))
        c_tl = bool(np.any(sub[:cs, :cs]))
        c_tr = bool(np.any(sub[:cs, -cs:]))
        c_bl = bool(np.any(sub[-cs:, :cs]))
        c_br = bool(np.any(sub[-cs:, -cs:]))
        if (int(c_tl) + int(c_tr) + int(c_bl) + int(c_br)) < 3:
            continue
        if max(rw, rh) < 44 and not (c_tl and c_tr and c_bl and c_br):
            continue

        # 3. Verify hollow interior (solid dark blocks are not IEC frames)
        ins = max(wb + 1, min(rw, rh) // 4)
        if rw > 2 * ins + 2 and rh > 2 * ins + 2:
            interior = sub[ins : rh - ins, ins : rw - ins]
            if float(np.mean(interior)) > 0.58:
                continue

        # 4. External connectivity check: genuine IEC resistors & DIP ICs connect to external leads
        is_large_ic = min(rw, rh) >= 36 and max(rw, rh) >= 52
        if not is_large_ic:
            top_pts = np.nonzero(sub[:wb, :])
            if top_pts[0].size == 0:
                continue
            cid = int(cc_lbl[ry + int(top_pts[0][0]), rx + int(top_pts[1][0])])
            if cid <= 0:
                continue
            cx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
            cy = int(cc_stats[cid, cv2.CC_STAT_TOP])
            cw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            ext_l = max(0, rx - cx)
            ext_r = max(0, (cx + cw_c) - (rx + rw))
            ext_t = max(0, ry - cy)
            ext_b = max(0, (cy + ch_c) - (ry + rh))
            if max(ext_l, ext_r, ext_t, ext_b) < 6:
                continue

        # 5. Exclude pure red-ink voltage annotation frames (e.g. Toshiba red boxes around '29.5V')
        if has_color and bgr is not None and max(rw, rh) <= 180:
            border_mask = np.zeros((rh, rw), dtype=np.bool_)
            border_mask[:wb, :] = True
            border_mask[-wb:, :] = True
            border_mask[:, :wb] = True
            border_mask[:, -wb:] = True
            pix = bgr[ry : ry + rh, rx : rx + rw][border_mask & sub]
            if pix.shape[0] >= 12:
                b_c = pix[:, 0].astype(np.int16)
                g_c = pix[:, 1].astype(np.int16)
                r_c = pix[:, 2].astype(np.int16)
                red_frac = float(np.mean((r_c - np.maximum(g_c, b_c) >= 35) & (r_c >= 110)))
                if red_frac >= 0.55:
                    continue

        # Protect the FULL outer wall thickness (inward 1px + outward `out_pad` px intersected
        # with actual foreground ink `bin_u8`), keeping the hollow interior open for internal text!
        out_pad = max(3, min(8, int(round(stroke_w * 2.2))))
        in_pad = 1
        ox0, oy0 = max(0, rx - out_pad), max(0, ry - out_pad)
        ox1, oy1 = min(w, rx + rw + out_pad), min(h, ry + rh + out_pad)
        ix0, iy0 = min(ox1, rx + in_pad), min(oy1, ry + in_pad)
        ix1, iy1 = max(ix0, rx + rw - in_pad), max(iy0, ry + rh - in_pad)
        ring = np.zeros((oy1 - oy0, ox1 - ox0), dtype=np.uint8)
        ring[:, :] = 255
        if ix1 > ix0 and iy1 > iy0:
            ring[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0] = 0
        wall_ink = cv2.bitwise_and(ring, bin_u8[oy0:oy1, ox0:ox1])
        if np.any(wall_ink):
            # Keep ONLY foreground CCs in `ring` physically connected to the actual frame wall
            # so `out_pad` protects full thick walls without ever jumping across a 1-2px white
            # air gap onto adjacent floating labels (e.g. `R3`/`22k`/`R5` on esp_p37-fig1.gif)!
            _, w_lbl = cv2.connectedComponents(wall_ink, connectivity=8)
            core_slice = w_lbl[ry - oy0 : ry + rh - oy0, rx - ox0 : rx + rw - ox0]
            wall_ids = [int(v) for v in np.unique(core_slice) if int(v) > 0]
            if wall_ids:
                keep_wall = np.isin(w_lbl, wall_ids)
                protect[oy0:oy1, ox0:ox1][keep_wall] = 255

    return protect


def build_filled_symbol_protection_mask(
    binary: np.ndarray,
    stroke_w: float,
    med_char_h: float,
    *,
    min_wire_length: int = 24,
) -> np.ndarray:
    """
    Protect genuine compact solid-filled graphical symbols — H/V diodes, Zeners,
    45° diagonal diode bridges, solid junction dots, and filled transistor emitter
    arrows — WITHOUT ever flagging bold text letters (like `TR801`, `TR803`,
    `2SC1312`, `M4C-41`, `PA3001-A`, `POWER`, `11K`)!

    Empirically verified distance-transform separation:
      - Bold schematic letters have `dt_max / stroke_w <= 1.87`.
      - Solid filled diode triangles & junction dots have `dt_max / stroke_w >= 2.39`.
      - Requiring `dt_max >= max(3.2, stroke_w * 2.05)` plus connectivity to either a
        long H/V wire OR a large connected circuit structure (capturing 45° diagonal
        diode bridges!) achieves clean separation across all DPI scales.
    """
    h, w = binary.shape[:2]
    filled = np.zeros((h, w), dtype=np.uint8)
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    if not np.any(bin_u8):
        return filled

    wk = max(int(min_wire_length) + 8, int(round(max(24.0, med_char_h * 1.85))))
    wk = min(wk, max(24, min(h, w) // 3))
    true_long_wires = cv2.bitwise_or(
        cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1))),
        cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk))),
    )

    # Distance transform for exact thickness discrimination vs bold text strokes
    dt = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 3)
    dt_req = max(3.2, float(stroke_w) * 2.05)

    # Parent CC stats in `binary` so 45° diagonal diode bridges & their solid junction dots
    # (which sit on large diagonal wire networks rather than H/V wires) are 100% protected,
    # while isolated bold merged words like `2SA8` (~107x65px, 0 wire pixels) are NOT!
    _, p_lbl, p_stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    min_circuit_span = max(140, int(round(med_char_h * 3.8)))

    fk = max(5, int(round(stroke_w * 2.15)) | 1)
    fk = min(fk, 11)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fk, fk))
    f_opened = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, kern)
    if not np.any(f_opened):
        return filled

    fn_cc, f_lbl, f_stats, _ = cv2.connectedComponentsWithStats(f_opened, connectivity=8)
    min_blob_area = max(30, int(round(fk * fk * 1.05)))
    max_blob_dim = max(60, int(round(max(stroke_w * 24.0, med_char_h * 2.3))))
    wire_margin = max(4, int(round(stroke_w * 1.8)))

    for fi in range(1, fn_cc):
        f_area = int(f_stats[fi, cv2.CC_STAT_AREA])
        fbw = int(f_stats[fi, cv2.CC_STAT_WIDTH])
        fbh = int(f_stats[fi, cv2.CC_STAT_HEIGHT])
        if f_area < min_blob_area:
            continue
        if min(fbw, fbh) < max(5, fk - 1) or max(fbw, fbh) > max_blob_dim:
            continue
        aspect = float(max(fbw, fbh)) / float(max(1, min(fbw, fbh)))
        if aspect > 2.25:
            continue
        fill_r = float(f_area) / float(max(1, fbw * fbh))
        if fill_r < 0.42:
            continue

        fx = int(f_stats[fi, cv2.CC_STAT_LEFT])
        fy = int(f_stats[fi, cv2.CC_STAT_TOP])
        blob_mask = f_lbl[fy : fy + fbh, fx : fx + fbw] == fi

        # Scale-invariant solid thickness gate: rejects bold font strokes (<= 1.87x sw),
        # preserves diodes, Zeners, 45° bridge triangles, and solid junction dots (>= 2.39x sw)!
        blob_dt_max = float(dt[fy : fy + fbh, fx : fx + fbw][blob_mask].max())
        if blob_dt_max < dt_req:
            continue

        # Must belong to circuit wiring: the blob's ACTUAL connected component `pid` in `binary`
        # must span >= min_circuit_span OR physically contain true_long_wires pixels!
        # (Checking the parent CC rather than a loose dilated window guarantees isolated bold
        # text like '2SA816' sitting near a wire is NEVER flagged as a filled diode symbol!)
        p_ids = p_lbl[fy : fy + fbh, fx : fx + fbw][blob_mask]
        if p_ids.size == 0:
            continue
        pid = int(p_ids[0])
        if pid <= 0:
            continue
        pw_p = int(p_stats[pid, cv2.CC_STAT_WIDTH])
        ph_p = int(p_stats[pid, cv2.CC_STAT_HEIGHT])
        in_large_circuit = max(pw_p, ph_p) >= min_circuit_span
        touches_hv_wire = False
        if not in_large_circuit and max(pw_p, ph_p) >= max(24, int(round(med_char_h * 1.4))):
            px0 = int(p_stats[pid, cv2.CC_STAT_LEFT])
            py0 = int(p_stats[pid, cv2.CC_STAT_TOP])
            p_sub = p_lbl[py0 : py0 + ph_p, px0 : px0 + pw_p] == pid
            touches_hv_wire = bool(np.any(p_sub & (true_long_wires[py0 : py0 + ph_p, px0 : px0 + pw_p] > 0)))

        if touches_hv_wire or in_large_circuit:
            filled[fy : fy + fbh, fx : fx + fbw][blob_mask] = 255

    if np.any(filled):
        dil_k = max(3, min(5, int(round(stroke_w * 1.2)) | 1))
        filled = cv2.dilate(
            filled,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k)),
            iterations=1,
        )
    return filled


# ---------------------------------------------------------------------------
# Box-Local External Wire Detection (H, V, and 45° Diagonal) & Symbol Guards
# ---------------------------------------------------------------------------


def _make_diag_kernel(k: int, anti: bool = False) -> np.ndarray:
    """Thin 45° or 135° diagonal morphological line kernel (thickness ~2px for anti-aliased scans)."""
    sz = max(9, int(k))
    kern = np.zeros((sz, sz), dtype=np.uint8)
    for i in range(sz):
        j = (sz - 1 - i) if anti else i
        kern[i, j] = 1
    return kern


def _build_local_external_wire_masks(
    sub_bin: np.ndarray,
    lbx0: int,
    lby0: int,
    lbx1: int,
    lby1: int,
    *,
    char_h: float,
    stroke_w: float,
    is_vertical: bool,
    min_wire_length: int,
    is_tiny_overview: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build box-local `(ext_h_wires, ext_v_wires, ext_diag_wires)` inside window
    `sub_bin` around local box `[lbx0..lbx1, lby0..lby1]`.

    Cross-axis bus-leak fix:
      When a horizontal text label sits directly above or below a thick horizontal bus
      wire (e.g. Yamaha `2SD438` / `2SC1815` / `TR803` / `D804` or Toshiba `RC4558P-L`),
      a vertical letter stem grazing the bus wire appears to protrude into the bus wire's
      thickness. Measuring each V-run's external protrusion STRICTLY OUTSIDE `ext_h`
      (and each H-run's external protrusion strictly outside `ext_v`) completely eliminates
      false bus-leak protection of letter stems while keeping 100% of real crossing wires!

    Also detects 45° / 135° diagonal lines extending well outside the text box (e.g.
    diode bridge arms, op-amp diagonal walls, varres/varcap arrows, transistor leads).
    """
    wh, ww = sub_bin.shape[:2]
    ext_h = np.zeros((wh, ww), dtype=np.uint8)
    ext_v = np.zeros((wh, ww), dtype=np.uint8)
    ext_d = np.zeros((wh, ww), dtype=np.uint8)

    # Scale morphological wire lengths down cleanly ONLY on ultra-low-res full-page overview
    # scans (`is_tiny_overview=True`, where resistors are ~12x5px and BJTs are ~18x18px!)
    # while keeping the proven 14px minimum on all standard/hi-res tiles & clean vintage GIFs.
    min_k_floor = 7 if is_tiny_overview else 14
    min_ext_floor = 3 if is_tiny_overview else 6
    k_local = max(min_k_floor, min(int(min_wire_length), int(round(max(float(min_k_floor), 0.72 * char_h)))))
    ext_min = max(min_ext_floor, int(round(max(2.2 * stroke_w, 0.25 * char_h))))
    span_protect_h = max(24 if is_tiny_overview else 44, int(round((1.95 if not is_vertical else 2.10) * char_h)))
    span_protect_v = max(24 if is_tiny_overview else 44, int(round((2.10 if not is_vertical else 1.95) * char_h)))

    h_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_local, 1)))
        if ww >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )
    v_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_local)))
        if wh >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )

    # Pass 1: Identify strong horizontal runs extending well past the box horizontally
    raw_h_ext = np.zeros((wh, ww), dtype=np.uint8)
    if np.any(h_open):
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats(h_open, connectivity=8)
        for cid in range(1, nh):
            hx = int(hst[cid, cv2.CC_STAT_LEFT])
            hw_c = int(hst[cid, cv2.CC_STAT_WIDTH])
            hx1 = hx + hw_c
            extends_out = (hx <= lbx0 - ext_min) or (hx1 >= lbx1 + ext_min)
            spans_both_edges = (
                (hx <= lbx0 + 1)
                and (hx1 >= lbx1 - 1)
                and (hw_c >= max(16, int(round(1.25 * char_h))))
            )
            if extends_out or spans_both_edges or hw_c >= span_protect_h:
                raw_h_ext[hlbl == cid] = 255

    # Pass 2: Identify strong vertical runs extending well past the box vertically
    raw_v_ext = np.zeros((wh, ww), dtype=np.uint8)
    if np.any(v_open):
        nv, vlbl, vst, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)
        for cid in range(1, nv):
            vy = int(vst[cid, cv2.CC_STAT_TOP])
            vh_c = int(vst[cid, cv2.CC_STAT_HEIGHT])
            vy1 = vy + vh_c
            extends_out = (vy <= lby0 - ext_min) or (vy1 >= lby1 + ext_min)
            spans_both_edges = (
                (vy <= lby0 + 1)
                and (vy1 >= lby1 - 1)
                and (vh_c >= max(16, int(round(1.25 * char_h))))
            )
            if extends_out or spans_both_edges or vh_c >= span_protect_v:
                raw_v_ext[vlbl == cid] = 255

    # Pass 3 (Cross-axis bus-leak suppression!):
    # Filter `h_open` requiring horizontal protrusion outside `[lbx0..lbx1]` NOT explained by `raw_v_ext`,
    # and filter `v_open` requiring vertical protrusion outside `[lby0..lby1]` NOT explained by `raw_h_ext`!
    if np.any(raw_h_ext):
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats(raw_h_ext, connectivity=8)
        for cid in range(1, nh):
            hx = int(hst[cid, cv2.CC_STAT_LEFT])
            hy = int(hst[cid, cv2.CC_STAT_TOP])
            hw_c = int(hst[cid, cv2.CC_STAT_WIDTH])
            hh_c = int(hst[cid, cv2.CC_STAT_HEIGHT])
            hx1 = hx + hw_c
            if hw_c >= span_protect_h:
                ext_h[hlbl == cid] = 255
                continue
            cm = hlbl[hy : hy + hh_c, hx : hx1] == cid
            non_v = cm & (raw_v_ext[hy : hy + hh_c, hx : hx1] == 0)
            cols_nv = np.nonzero(np.any(non_v, axis=0))[0]
            if cols_nv.size == 0:
                continue
            nv_x0 = hx + int(cols_nv[0])
            nv_x1 = hx + int(cols_nv[-1]) + 1
            real_ext_l = max(0, lbx0 - nv_x0)
            real_ext_r = max(0, nv_x1 - lbx1)
            spans_both = (nv_x0 <= lbx0 + 1) and (nv_x1 >= lbx1 - 1) and ((nv_x1 - nv_x0) >= max(16, int(round(1.25 * char_h))))
            if max(real_ext_l, real_ext_r) >= ext_min or spans_both:
                ext_h[hlbl == cid] = 255

    if np.any(raw_v_ext):
        nv, vlbl, vst, _ = cv2.connectedComponentsWithStats(raw_v_ext, connectivity=8)
        for cid in range(1, nv):
            vx = int(vst[cid, cv2.CC_STAT_LEFT])
            vy = int(vst[cid, cv2.CC_STAT_TOP])
            vw_c = int(vst[cid, cv2.CC_STAT_WIDTH])
            vh_c = int(vst[cid, cv2.CC_STAT_HEIGHT])
            vy1 = vy + vh_c
            if vh_c >= span_protect_v:
                ext_v[vlbl == cid] = 255
                continue
            cm = vlbl[vy : vy1, vx : vx + vw_c] == cid
            non_h = cm & (raw_h_ext[vy : vy1, vx : vx + vw_c] == 0)
            rows_nh = np.nonzero(np.any(non_h, axis=1))[0]
            if rows_nh.size == 0:
                continue
            nh_y0 = vy + int(rows_nh[0])
            nh_y1 = vy + int(rows_nh[-1]) + 1
            real_ext_t = max(0, lby0 - nh_y0)
            real_ext_b = max(0, nh_y1 - lby1)
            spans_both = (nh_y0 <= lby0 + 1) and (nh_y1 >= lby1 - 1) and ((nh_y1 - nh_y0) >= max(16, int(round(1.25 * char_h))))
            if max(real_ext_t, real_ext_b) >= ext_min or spans_both:
                ext_v[vlbl == cid] = 255

    # Pass 3b: Short inter-wire H/V connector protection (e.g. a 25-45px horizontal lead
    # running from a capacitor plate `ext_v` to a vertical bus wire `ext_v` right under a
    # tight label like `C73`, which terminates at both vertical wires instead of protruding
    # past the box!). A thin `h_open` bar bridging two DISTINCT `ext_v` components (or a
    # thin `v_open` bar bridging two DISTINCT `ext_h` components) is always a circuit wire.
    max_conn_thick = max(7, int(round(stroke_w * 2.5)))
    if np.any(h_open) and np.any(ext_v):
        nv_e, ev_lbl = cv2.connectedComponents(ext_v, connectivity=8)
        if nv_e >= 3:
            nh2, h2_lbl, h2_st, _ = cv2.connectedComponentsWithStats(h_open, connectivity=8)
            for cid in range(1, nh2):
                hx = int(h2_st[cid, cv2.CC_STAT_LEFT])
                hy = int(h2_st[cid, cv2.CC_STAT_TOP])
                hw_c = int(h2_st[cid, cv2.CC_STAT_WIDTH])
                hh_c = int(h2_st[cid, cv2.CC_STAT_HEIGHT])
                if hw_c < k_local or hh_c > max_conn_thick:
                    continue
                hx1 = hx + hw_c
                y0_p = max(0, hy - 2)
                y1_p = min(wh, hy + hh_c + 2)
                l_ids = {
                    int(v)
                    for v in np.unique(ev_lbl[y0_p:y1_p, max(0, hx - 3) : min(ww, hx + 4)])
                    if int(v) > 0
                }
                r_ids = {
                    int(v)
                    for v in np.unique(ev_lbl[y0_p:y1_p, max(0, hx1 - 4) : min(ww, hx1 + 3)])
                    if int(v) > 0
                }
                if l_ids and r_ids and (l_ids != r_ids or len(l_ids | r_ids) >= 2):
                    ext_h[h2_lbl == cid] = 255

    if np.any(v_open) and np.any(ext_h):
        nh_e, eh_lbl = cv2.connectedComponents(ext_h, connectivity=8)
        if nh_e >= 3:
            nv2, v2_lbl, v2_st, _ = cv2.connectedComponentsWithStats(v_open, connectivity=8)
            for cid in range(1, nv2):
                vx = int(v2_st[cid, cv2.CC_STAT_LEFT])
                vy = int(v2_st[cid, cv2.CC_STAT_TOP])
                vw_c = int(v2_st[cid, cv2.CC_STAT_WIDTH])
                vh_c = int(v2_st[cid, cv2.CC_STAT_HEIGHT])
                if vh_c < k_local or vw_c > max_conn_thick:
                    continue
                vy1 = vy + vh_c
                x0_p = max(0, vx - 2)
                x1_p = min(ww, vx + vw_c + 2)
                t_ids = {
                    int(v)
                    for v in np.unique(eh_lbl[max(0, vy - 3) : min(wh, vy + 4), x0_p:x1_p])
                    if int(v) > 0
                }
                b_ids = {
                    int(v)
                    for v in np.unique(eh_lbl[max(0, vy1 - 4) : min(wh, vy1 + 3), x0_p:x1_p])
                    if int(v) > 0
                }
                if t_ids and b_ids and (t_ids != b_ids or len(t_ids | b_ids) >= 2):
                    ext_v[v2_lbl == cid] = 255

    # Pass 4: 45° / 135° external diagonal wire protection (protects diode bridge arms,
    # op-amp diagonal walls, varres/varcap arrows, transistor slanted legs extending outside box!)
    min_diag_floor = 7 if is_tiny_overview else 11
    k_diag = max(min_diag_floor, min(25, int(round(max(float(min_diag_floor), 0.52 * char_h)))))
    if wh >= k_diag and ww >= k_diag:
        d_ext_req = max(4 if is_tiny_overview else 7, int(round(max(2.4 * stroke_w, 0.28 * char_h))))
        for anti in (False, True):
            dk = _make_diag_kernel(k_diag, anti=anti)
            d_open = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, dk)
            if not np.any(d_open):
                continue
            nd, dlbl, dst, _ = cv2.connectedComponentsWithStats(d_open, connectivity=8)
            for cid in range(1, nd):
                dx = int(dst[cid, cv2.CC_STAT_LEFT])
                dy = int(dst[cid, cv2.CC_STAT_TOP])
                dw_c = int(dst[cid, cv2.CC_STAT_WIDTH])
                dh_c = int(dst[cid, cv2.CC_STAT_HEIGHT])
                dx1, dy1 = dx + dw_c, dy + dh_c
                # Must extend clearly OUTSIDE the text box! (Glyph slashes '/' stay inside!)
                out_dist = max(lbx0 - dx, dx1 - lbx1, lby0 - dy, dy1 - lby1)
                if out_dist >= d_ext_req:
                    ext_d[dlbl == cid] = 255
        if np.any(ext_d):
            ext_d = cv2.bitwise_and(cv2.dilate(ext_d, np.ones((3, 3), dtype=np.uint8), iterations=1), sub_bin)

    return ext_h, ext_v, ext_d


def _is_coaxial_wire_bridging_cc(
    cc_mask: np.ndarray,
    ext_h_dil: np.ndarray,
    ext_v_dil: np.ndarray,
    *,
    cw: int,
    ch: int,
) -> bool:
    """
    Detect a 2-terminal circuit symbol (resistor zigzag, coil loop, capacitor, diode)
    bridging two opposite COAXIAL external wire leads.
    """
    if max(cw, ch) < 12:
        return False

    if cw >= 12:
        hw_touch = cc_mask & ext_h_dil
        if np.any(hw_touch):
            ys, xs = np.nonzero(hw_touch)
            x_min, x_max = int(xs.min()), int(xs.max())
            if (x_max - x_min) >= max(10, int(0.58 * cw)):
                # A true 2-terminal symbol (resistor/diode/cap) sits IN A GAP between
                # left and right horizontal wires; if `ext_h_dil` ALREADY runs unbroken
                # across >= 80% of `[x_min..x_max]` (e.g. `-48V` sitting on top of a
                # continuous bus wire), the CC is NOT bridging a gap!
                h_col_cov = float(np.mean(np.any(ext_h_dil[:, x_min : x_max + 1], axis=0)))
                if h_col_cov < 0.80:
                    left_ys = ys[xs <= x_min + max(3, cw // 6)]
                    right_ys = ys[xs >= x_max - max(3, cw // 6)]
                    if left_ys.size > 0 and right_ys.size > 0:
                        if abs(float(np.median(left_ys)) - float(np.median(right_ys))) <= max(10.0, 0.52 * ch):
                            return True

    if ch >= 12:
        vw_touch = cc_mask & ext_v_dil
        if np.any(vw_touch):
            ys, xs = np.nonzero(vw_touch)
            y_min, y_max = int(ys.min()), int(ys.max())
            if (y_max - y_min) >= max(10, int(0.58 * ch)):
                v_row_cov = float(np.mean(np.any(ext_v_dil[y_min : y_max + 1, :], axis=1)))
                if v_row_cov < 0.80:
                    top_xs = xs[ys <= y_min + max(3, ch // 6)]
                    bot_xs = xs[ys >= y_max - max(3, ch // 6)]
                    if top_xs.size > 0 and bot_xs.size > 0:
                        if abs(float(np.median(top_xs)) - float(np.median(bot_xs))) <= max(10.0, 0.52 * cw):
                            return True

    return False


def _is_hollow_terminal_ring(cc_mask: np.ndarray) -> bool:
    """Detect a small hollow terminal post ring (circle) that could be misread as '0'/'O'."""
    ch, cw = cc_mask.shape[:2]
    if min(cw, ch) < 8 or max(cw, ch) > 36:
        return False
    aspect = float(max(cw, ch)) / float(max(1, min(cw, ch)))
    if aspect > 1.25:
        return False
    u8 = cc_mask.astype(np.uint8) * 255
    contours, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(contours) < 2:
        return False
    outer_area = cv2.contourArea(contours[0])
    outer_perim = cv2.arcLength(contours[0], True)
    if outer_perim < 22.0 or outer_area < 36.0:
        return False
    circ = 4.0 * math.pi * outer_area / (outer_perim * outer_perim)
    return circ >= 0.78


_RE_COIL_CONFUSABLE = re.compile(r"^[0Oo8B3EemMwW.,\-\s]+$")


def _looks_like_wire_attached_coil_cc(
    cc_mask: np.ndarray,
    *,
    cw: int,
    ch: int,
    box_long_span: int,
) -> bool:
    """
    Detect a cursive multi-loop inductor/transformer coil winding attached to an
    external wire that OCR misread as coil-confusable characters (e.g. '0.0', '88', '33').
    A single connected component spanning >= 65% of a multi-char box with >= 2 enclosed
    internal loops (holes) attached to a wire is a coil winding, never text!
    """
    if max(cw, ch) < max(20, int(round(0.65 * float(box_long_span)))):
        return False
    u8 = cc_mask.astype(np.uint8) * 255
    contours, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None or len(contours) < 3:
        return False
    holes = 0
    for i in range(len(contours)):
        if int(hier[0][i][3]) != -1 and cv2.contourArea(contours[i]) >= 6.0:
            holes += 1
    return holes >= 2


def _looks_like_ground_symbol(
    cc_mask: np.ndarray,
    ext_v_dil: np.ndarray,
    *,
    cw: int,
    ch: int,
) -> bool:
    """Protect vintage schematic ground symbols (inverted-T, stepped, or hatched ground)."""
    if cw < 10 or ch < 6:
        return False
    top_band = cc_mask[: max(2, ch // 4), :] & ext_v_dil[: max(2, ch // 4), :]
    if not np.any(top_band):
        return False
    row_spans = []
    for r in range(ch):
        cols = np.nonzero(cc_mask[r])[0]
        row_spans.append(int(cols[-1] - cols[0] + 1) if cols.size > 0 else 0)
    top_w = max(row_spans[: max(2, ch // 3)], default=0)
    return top_w >= max(10, int(0.75 * cw))


# ---------------------------------------------------------------------------
# Erasure Eligibility Policy
# ---------------------------------------------------------------------------


def should_erase_box(
    box: TextRemovalBox,
    img_w: int,
    img_h: int,
    cfg: OCRRecallConfig,
    *,
    stroke_w: float = 2.0,
    is_pass2: bool = False,
    gray: Optional[np.ndarray] = None,
    med_char_h: float = 0.0,
) -> Tuple[bool, bool]:
    """
    Decide whether `box` is eligible for safe text removal.

    Returns `(eligible, is_single_char_mode)`.
    """
    bw, bh = box.width, box.height
    if bw <= 1 or bh <= 1:
        return False, False

    raw_s = (box.raw_text or "").strip()
    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_s)
    det_conf = float(box.det_conf)
    score = float(box.score)
    src = box.source

    # 1. `text_prose` boxes (headers, section titles, legends, notes)
    if box.is_prose:
        if not cfg.erase_prose_in_no_text_bin:
            return False, False
        if src == "upscale" and not cfg.text_remover_erase_upscale:
            return False, False
        # Guard against ultra-thin horizontal/vertical bus-wire prose hallucinations
        min_dim = min(bw, bh)
        max_dim = max(bw, bh)
        if min_dim <= max(9, int(round(stroke_w * 3.4))) and max_dim >= 8 * max(1, min_dim):
            return False, False
        if raw_s and is_symbol_gibberish(raw_s):
            return False, False
        # Guard against embedded dark/shaded photographic regions (e.g. ferrite coil photo on GIFs)
        if gray is not None:
            x0c = max(0, min(img_w - 1, box.x0))
            y0c = max(0, min(img_h - 1, box.y0))
            x1c = max(x0c + 1, min(img_w, box.x1))
            y1c = max(y0c + 1, min(img_h, box.y1))
            patch_g = gray[y0c:y1c, x0c:x1c]
            if patch_g.size >= 64:
                if (not raw_s or score < 0.55) and float(np.percentile(patch_g, 75)) < 180.0:
                    return False, False
                if bw * bh >= 4000 and not re.search(r"[A-Za-z]{3,}", raw_s):
                    img_paper = float(np.percentile(gray[::4, ::4], 90))
                    shaded_frac = float(np.mean((patch_g >= 60) & (patch_g <= max(180.0, img_paper - 8.0))))
                    if shaded_frac >= 0.42:
                        return False, False
        min_prose_conf = 0.34 if (is_pass2 and not box.overlaps_pass1) else 0.28
        if det_conf < min_prose_conf:
            return False, False
        if bw > img_w * 0.94 or bh > img_h * 0.38:
            return False, False
        return True, False

    # 2. Reject empty, non-ASCII, or coil/zigzag/wire-bus gibberish
    if not raw_s or not has_ascii_alnum(raw_s) or is_symbol_gibberish(raw_s):
        return False, False

    # 3. Source-specific gates
    if src == "upscale" and not cfg.text_remover_erase_upscale:
        return False, False

    # 4. Giant wide/tall non-prose banners (e.g. 'LED TORCH CIRCUIT', 'RC4558P', 'STK-46')
    is_vert = box.is_vertical and bw <= max(90, int(img_w * 0.14)) and bh <= int(img_h * 0.55)
    if bw > img_w * 0.34 or (bh > img_h * 0.15 and not is_vert):
        if src == "cc_residual":
            return False, False
        if bw > img_w * 0.94 or bh > img_h * 0.28:
            return False, False
        # Never let a giant short non-domain hallucination (e.g. Pass-2 'MH' 282x165px spanning
        # adjacent ceramic filters F2+F3!) wipe out circuit symbols!
        if (not box.has_domain_token) and (not box.is_red_ink):
            if len(stripped_alnum) <= 3 and (is_pass2 or min(bw, bh) >= 90):
                return False, False
            if is_pass2 and (det_conf < 0.45 or score < 0.72):
                return False, False
        if (box.has_domain_token and score >= 0.85 and det_conf >= 0.22) or (det_conf >= 0.28 and score >= 0.40):
            return True, False
        return False, False

    # 5. Single-character labels ('1'..'9', '0', 'B', 'E', 'C', 'G', 'D', 'S', etc.)
    if len(stripped_alnum) <= 1:
        if len(stripped_alnum) == 0 or "+" in raw_s or raw_s in ("-", "~", ".", ",", ":", ";"):
            return False, False
        if src == "cc_residual":
            return False, False
        allow_single = bool(cfg.erase_single_char_in_no_text_bin or cfg.text_remover_erase_safe_single_char)
        if not allow_single:
            return False, False

        ch_u = stripped_alnum.upper()
        if ch_u not in _SAFE_SINGLE_DIGITS and ch_u not in _SAFE_SINGLE_LETTERS and ch_u not in _AMBIGUOUS_SINGLE_CHARS:
            return False, False

        is_ambig = ch_u in _AMBIGUOUS_SINGLE_CHARS
        if is_pass2 and not box.overlaps_pass1:
            req_det = 0.50 if is_ambig else (0.32 if score >= 0.92 else 0.42)
            req_sc = 0.90 if is_ambig else 0.84
        elif is_pass2 and box.overlaps_pass1:
            req_det = 0.24
            req_sc = 0.62 if is_ambig else 0.55
        else:
            req_det = 0.32 if is_ambig else 0.26
            req_sc = max(float(cfg.text_remover_single_char_min_score), 0.78 if is_ambig else 0.72)

        if det_conf >= req_det and score >= req_sc:
            return True, True
        return False, False

    # 6. `cc_residual` multi-character boxes:
    #    ONLY erase high-confidence verified domain refdes / part_number / unit-hinted value
    if src == "cc_residual":
        allow_cc = bool(cfg.erase_cc_residual_in_no_text_bin or cfg.text_remover_erase_safe_cc_residual)
        if not allow_cc:
            return False, False
        if re.fullmatch(r"(\d)\1+", stripped_alnum):
            return False, False
        strong_role = any(r in ("refdes", "part_number", "multi_refdes") for r in box.domain_roles) or box.has_hinted_value
        if strong_role and score >= 0.88:
            return True, False
        return False, False

    # 7. Pass-2 multi-character boxes
    if is_pass2:
        # Guard against oversized non-domain Pass-2 symbol hallucinations (char_h >> median text height)
        if (
            (not box.has_domain_token)
            and (not box.is_red_ink)
            and med_char_h >= 12.0
            and box.char_h > 2.4 * med_char_h
            and len(stripped_alnum) <= 3
        ):
            return False, False
        if box.overlaps_pass1:
            if det_conf >= 0.22 and (box.has_domain_token or box.is_red_ink or score >= 0.40):
                return True, False
            return False, False
        if box.has_domain_token and det_conf >= 0.32 and score >= 0.60:
            return True, False
        if box.is_red_ink and det_conf >= 0.28 and score >= 0.52:
            return True, False
        if det_conf >= 0.38 and score >= 0.66:
            return True, False
        return False, False

    # 8. Standard Pass-1 native `yolo_text` & `upscale` multi-character boxes
    min_det = float(cfg.text_remover_min_det_conf)
    if box.has_domain_token or box.is_red_ink:
        # Allow high-confidence recognized domain tokens (e.g. 'RC4558P-1' det=0.29 rec=0.99) down to 0.18
        req_d = 0.18 if score >= 0.82 else max(0.18, min_det - 0.02)
        if det_conf >= req_d and score >= float(cfg.native_eocr_min_score):
            return True, False
        return False, False

    other_min_sc = float(cfg.text_remover_other_min_score)
    if (det_conf >= max(0.26, min_det + 0.04) and score >= other_min_sc) or (
        det_conf >= min_det and score >= max(0.60, other_min_sc + 0.18)
    ):
        return True, False
    return False, False


# ---------------------------------------------------------------------------
# Core Box-Local Surgical Text Eraser
# ---------------------------------------------------------------------------


def _compute_local_red_ink_mask(
    sub_bgr: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return boolean mask of saturated red-ink pixels (never black circuit wires!)."""
    if sub_bgr is None or sub_bgr.ndim != 3 or sub_bgr.shape[2] < 3 or sub_bgr.size == 0:
        return None
    if np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
        return None
    # R - max(G, B) >= 30 & R >= 100
    return chromatic_mask(sub_bgr, "red_ink_text")


def _erase_single_box(
    box: TextRemovalBox,
    *,
    is_single_char: bool,
    binary: np.ndarray,
    no_text_bin: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
    gray_erase_mask: np.ndarray,
    iec_walls: np.ndarray,
    filled_symbols: np.ndarray,
    extra_protect: Optional[np.ndarray],
    stroke_w: float,
    min_wire_length: int,
    enable_narrow_neck_cut: bool,
    enable_gray_red_whitening: bool,
    is_tiny_overview: bool = False,
    is_pass2: bool = False,
) -> Tuple[int, int]:
    """
    Surgically erase text glyph pixels belonging to `box` from `no_text_bin` (and
    record faint-gray / red-ink pixels in `gray_erase_mask`), while strictly
    protecting external-extending H/V/45° wires, IEC walls, filled symbols,
    `+` polarity marks, and coaxial wire-bridging circuit symbols.
    """
    h, w = binary.shape[:2]
    bx0 = max(0, min(w - 1, int(box.x0)))
    by0 = max(0, min(h - 1, int(box.y0)))
    bx1 = max(bx0 + 1, min(w, int(box.x1)))
    by1 = max(by0 + 1, min(h, int(box.y1)))
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 1 or bh <= 1:
        return 0, 0

    char_h = box.char_h
    is_vert = box.is_vertical
    raw_s = (box.raw_text or "").strip()
    allow_leading_plus_erase = (
        (not is_single_char)
        and (not box.is_prose)
        and bool(_RE_SIGNED_PLUS_VOLTAGE.fullmatch(raw_s))
    )
    allow_infix_plus_erase = (
        (not is_single_char)
        and bool(re.search(r"[A-Za-z0-9]\s*\+\s*[A-Za-z0-9]", raw_s))
    )

    pad_w = max(28, min(96, int(round(max(1.6 * char_h, min_wire_length * 1.2)))))
    wx0 = max(0, bx0 - pad_w)
    wy0 = max(0, by0 - pad_w)
    wx1 = min(w, bx1 + pad_w)
    wy1 = min(h, by1 + pad_w)

    sub_bin = binary[wy0:wy1, wx0:wx1]
    sub_out = no_text_bin[wy0:wy1, wx0:wx1]
    sub_bgr = (
        bgr[wy0:wy1, wx0:wx1]
        if (bgr is not None and isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
        else None
    )

    lbx0, lby0 = bx0 - wx0, by0 - wy0
    lbx1, lby1 = bx1 - wx0, by1 - wy0
    wh, ww = sub_bin.shape[:2]

    # On color scans, compute local red-ink / red-highlighter mask:
    #   1. For confirmed red-ink DC voltages (e.g. Toshiba red boxes, Yamaha red numbers),
    #      wire protection is computed strictly from NON-RED (black circuit) pixels so red
    #      voltage borders & red digits touching black wires lift cleanly with 0px black loss.
    #   2. Even for BLACK labels sitting flush against Yamaha's thick red-highlighted bus
    #      wires (e.g. '2SD438', 'D804', 'TR803', '2SC1815', 'R812'), excluding bright red/pink
    #      highlighter halo pixels from wire detection keeps `ext_h`/`ext_v` tight to the true
    #      black wire core instead of swallowing the adjacent black letters!
    local_red_mask = _compute_local_red_ink_mask(sub_bgr)
    if local_red_mask is not None and np.any(local_red_mask):
        wire_src_bin = np.where((sub_bin > 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
    else:
        wire_src_bin = sub_bin

    ext_h, ext_v, ext_d = _build_local_external_wire_masks(
        wire_src_bin,
        lbx0,
        lby0,
        lbx1,
        lby1,
        char_h=char_h,
        stroke_w=stroke_w,
        is_vertical=is_vert,
        min_wire_length=min_wire_length,
        is_tiny_overview=is_tiny_overview,
    )
    ext_wires = cv2.bitwise_or(cv2.bitwise_or(ext_h, ext_v), ext_d)

    local_iec = iec_walls[wy0:wy1, wx0:wx1]
    local_filled = filled_symbols[wy0:wy1, wx0:wx1]
    local_protect = cv2.bitwise_or(cv2.bitwise_or(ext_wires, local_iec), local_filled)
    if extra_protect is not None:
        local_protect = cv2.bitwise_or(local_protect, extra_protect[wy0:wy1, wx0:wx1])

    touches_iec = bool(np.any(local_iec[lby0:lby1, lbx0:lbx1] > 0))
    # Tiny tolerance for tight YOLO boxes (never expand across IEC walls, single-char boxes,
    # or ultra-low-res dense-overview boxes where +2px bleeds straight into 18px BJTs!)
    if touches_iec or is_single_char or is_tiny_overview:
        tol_x = 0
        tol_y = 0
    elif box.is_red_ink and local_red_mask is not None:
        # Encompass Toshiba/Yamaha red voltage box frame edges cleanly (incl. vertical `[ ]` sides!)
        tol_x = max(8, min(22, int(round(0.32 * char_h))))
        tol_y = max(4, min(10, int(round(0.15 * char_h))))
    else:
        tol_x = 2 if char_h >= 22.0 else 1
        tol_y = tol_x

    pbx0 = max(0, lbx0 - tol_x)
    pby0 = max(0, lby0 - tol_y)
    pbx1 = min(ww, lbx1 + tol_x)
    pby1 = min(wh, lby1 + tol_y)

    # Build CC candidates from `sub_out` (current remaining foreground) while keeping ALL wire/wall/
    # symbol protection masks strictly from untouched `sub_bin`: once an adjacent stacked label
    # (e.g. `Q16` touching `2SA816` by 1-2px) is cleanly erased, the neighboring label detaches into
    # clean standalone letters with `frac_pad ~ 1.0` instead of staying stuck to already-erased pixels!
    if (not box.is_red_ink) and local_red_mask is not None and np.any(local_red_mask):
        cc_src = np.where((sub_out > 0) & (local_protect == 0) & (~local_red_mask), np.uint8(255), np.uint8(0))
        if not np.any(cc_src[pby0:pby1, pbx0:pbx1]):
            cc_src = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))
    else:
        cc_src = cv2.bitwise_and(sub_out, cv2.bitwise_not(local_protect))
    unprot = cc_src

    k3 = np.ones((3, 3), dtype=np.uint8)
    ext_h_dil = cv2.dilate(ext_h, k3, iterations=1) > 0 if np.any(ext_h) else np.zeros((wh, ww), dtype=np.bool_)
    ext_v_dil = cv2.dilate(ext_v, k3, iterations=1) > 0 if np.any(ext_v) else np.zeros((wh, ww), dtype=np.bool_)
    iec_dil = cv2.dilate(local_iec, k3, iterations=1) > 0 if np.any(local_iec) else np.zeros((wh, ww), dtype=np.bool_)

    erased_bin_px = 0
    if np.any(unprot[pby0:pby1, pbx0:pbx1] > 0):
        n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(unprot, connectivity=8)
        roi_lbl = cc_lbl[pby0:pby1, pbx0:pbx1]
        uniq_ids = np.unique(roi_lbl)

        alnum_u = re.sub(r"[^A-Za-z0-9]", "", raw_s).upper()
        single_ch = alnum_u if len(alnum_u) == 1 else ""
        max_prose_glyph_dim = max(44, int(round(min(bw, bh) * 1.35)))
        max_leak_px = max(4, int(round(0.24 * char_h)))

        # --- GUARD 0: Coaxial 2-plate capacitor symbol ('—| |—' misread as '1P', '11', 'II') ---
        # Two distinct parallel-plate CCs inside a <=2-char box, one attached to an external wire
        # entering from one side and the other attached to a collinear external wire exiting the
        # opposite side, with both plates spanning >=55% of the perpendicular box dimension.
        if (not box.is_red_ink) and (not box.is_prose) and len(alnum_u) <= 2 and len(uniq_ids) >= 3:
            _l_ids: Set[int] = set()
            _r_ids: Set[int] = set()
            _t_ids: Set[int] = set()
            _b_ids: Set[int] = set()
            _edge_tol = max(5, int(round(stroke_w * 2.2)))
            for _cid_np in uniq_ids:
                _cid = int(_cid_np)
                if _cid == 0:
                    continue
                _cx = int(cc_stats[_cid, cv2.CC_STAT_LEFT])
                _cy = int(cc_stats[_cid, cv2.CC_STAT_TOP])
                _cw = int(cc_stats[_cid, cv2.CC_STAT_WIDTH])
                _ch = int(cc_stats[_cid, cv2.CC_STAT_HEIGHT])
                _patch = cc_lbl[_cy : _cy + _ch, _cx : _cx + _cw] == _cid
                if _ch >= max(12, int(0.55 * bh)) and np.any(_patch & ext_h_dil[_cy : _cy + _ch, _cx : _cx + _cw]):
                    if _cx <= lbx0 + _edge_tol:
                        _l_ids.add(_cid)
                    if (_cx + _cw) >= lbx1 - _edge_tol:
                        _r_ids.add(_cid)
                if _cw >= max(12, int(0.55 * bw)) and np.any(_patch & ext_v_dil[_cy : _cy + _ch, _cx : _cx + _cw]):
                    if _cy <= lby0 + _edge_tol:
                        _t_ids.add(_cid)
                    if (_cy + _ch) >= lby1 - _edge_tol:
                        _b_ids.add(_cid)
            if (any(a != b for a in _l_ids for b in _r_ids)) or (any(a != b for a in _t_ids for b in _b_ids)):
                return 0, 0

        box_mask_local = np.zeros((wh, ww), dtype=np.bool_)
        box_mask_local[pby0:pby1, pbx0:pbx1] = True
        # Tighter core box mask for black pixels when `tol_x` was expanded for red voltage frames
        core_mask_local = np.zeros((wh, ww), dtype=np.bool_)
        core_mask_local[lby0:lby1, lbx0:lbx1] = True

        for cid_np in uniq_ids:
            cid = int(cid_np)
            if cid == 0:
                continue
            cc_area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if cc_area <= 0:
                continue
            cx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
            cy = int(cc_stats[cid, cv2.CC_STAT_TOP])
            cw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            cx1, cy1 = cx + cw, cy + ch

            in_pad_mask = roi_lbl == cid
            in_pad_area = int(np.count_nonzero(in_pad_mask))
            if in_pad_area <= 0:
                continue
            frac_pad = float(in_pad_area) / float(cc_area)
            cc_patch = cc_lbl[cy:cy1, cx:cx1] == cid

            # --- GUARD 1: Electrolytic capacitor '+' polarity cross ---
            if is_plus_cross_cc(cc_patch):
                is_text_plus = False
                if allow_leading_plus_erase:
                    if not is_vert:
                        is_text_plus = cx <= lbx0 + max(6, int(round(0.35 * char_h)))
                    else:
                        is_text_plus = (cy <= lby0 + max(6, int(round(0.35 * char_h)))) or (
                            cy1 >= lby1 - max(6, int(round(0.35 * char_h)))
                        )
                if (not is_text_plus) and allow_infix_plus_erase:
                    if not is_vert and bw >= 24:
                        is_text_plus = (cx >= lbx0 + int(0.15 * bw)) and (cx1 <= lbx1 - int(0.15 * bw))
                    elif is_vert and bh >= 24:
                        is_text_plus = (cy >= lby0 + int(0.15 * bh)) and (cy1 <= lby1 - int(0.15 * bh))
                if not is_text_plus:
                    continue

            # --- GUARD 1b: Hollow circular terminal/switch contact ring sitting on a wire ---
            # Protects tiny switch contacts (e.g. 'on-off switch' on te_BlockingOscillator misread
            # as '10'/'0') and PCB terminal posts sitting directly on wires!
            touches_h = bool(np.any(cc_patch & ext_h_dil[cy:cy1, cx:cx1]))
            touches_v = bool(np.any(cc_patch & ext_v_dil[cy:cy1, cx:cx1]))
            if (touches_h or touches_v) and (not box.is_red_ink) and _is_hollow_terminal_ring(cc_patch):
                continue

            # --- GUARD 1b2: Non-domain short Pass-2 hallucination attached to circuit wires ---
            # Prevents Pass-2 2-char symbol hallucinations (e.g. 'TL' inside a JFET/BJT body)
            # from chewing through wire-connected symbol strokes.
            if (
                is_pass2
                and (not box.overlaps_pass1)
                and (not box.has_domain_token)
                and (not box.is_red_ink)
                and len(alnum_u) <= 2
                and (touches_h or touches_v)
            ):
                continue

            # --- GUARD 1c: Wire-attached cursive inductor/transformer coil winding ---
            # Protects multi-loop cursive coil windings (e.g. T2 3-loop coil on tile_02 misread
            # as vertical '0.0') from ever being erased as text!
            if (
                (touches_h or touches_v)
                and (not box.is_red_ink)
                and (not box.has_domain_token)
                and (not is_single_char)
                and bool(_RE_COIL_CONFUSABLE.fullmatch(raw_s))
                and _looks_like_wire_attached_coil_cc(
                    cc_patch, cw=cw, ch=ch, box_long_span=max(bw, bh)
                )
            ):
                continue

            # --- Special Red-Ink-Only Erasure inside confirmed red voltage boxes/numbers ---
            # Runs BEFORE single-char/bridging skips so red digits touching black wires ('-2.9',
            # '1.9', '0') and Toshiba red voltage box `[ ]` frames lift cleanly with 0px black loss!
            if box.is_red_ink and local_red_mask is not None:
                in_red = in_pad_mask & local_red_mask[pby0:pby1, pbx0:pbx1]
                in_red_px = int(np.count_nonzero(in_red))
                if in_red_px >= 6 and (float(in_red_px) / float(in_pad_area)) >= 0.45:
                    # Also ensure strictly outside black-wire protection
                    safe_red = in_red & (local_protect[pby0:pby1, pbx0:pbx1] == 0)
                    if np.any(safe_red):
                        prev_nz = int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_red] > 0))
                        sub_out[pby0:pby1, pbx0:pbx1][safe_red] = 0
                        erased_bin_px += prev_nz
                    continue

            # --- GUARD 1d: Ultra-low-res dense full-page overview protection ---
            # On tiny full-page overview scans (e.g. pioneer_sx550_overview.jpg where resistors
            # are 12x5px and transistor circles are 18x18px), never erase a CC that touches a
            # wire OR leaks outside a tiny <12px box (protects tiny BJT circles/leads & 10px
            # resistors from dense OCR boxes without affecting clean vintage GIFs!).
            if is_tiny_overview:
                if (touches_h or touches_v) and (
                    char_h < _spx("text_rm_small_char_h") or is_single_char or (not box.has_domain_token) or frac_pad < 0.90
                ):
                    continue
                if char_h < 12.0 and frac_pad < 0.92:
                    continue

            # --- GUARD 2: Coaxial 2-terminal symbol bridging flag (blocks whole-CC Case A,
            #     while still allowing narrow-neck Case B to sever a kissing glyph like '6' off 'R59'!) ---
            is_coaxial_bridge = _is_coaxial_wire_bridging_cc(
                cc_patch,
                ext_h_dil[cy:cy1, cx:cx1],
                ext_v_dil[cy:cy1, cx:cx1],
                cw=cw,
                ch=ch,
            )

            # --- GUARD 3: Single-character extra structural guards ---
            if is_single_char:
                if is_coaxial_bridge:
                    continue
                if frac_pad < 0.84:
                    continue
                if cw > max(56, int(round(char_h * 1.6))) or ch > max(56, int(round(char_h * 1.6))):
                    continue
                if touches_h and touches_v:
                    continue
                if single_ch in _AMBIGUOUS_SINGLE_CHARS:
                    is_safe_pin_digit = (
                        single_ch in ("0", "1")
                        and box.det_conf >= 0.38
                        and box.score >= 0.88
                        and (not _is_hollow_terminal_ring(cc_patch))
                        and (single_ch != "1" or (not touches_v) or cw > int(round(stroke_w * 2.2)))
                        and (single_ch != "0" or (not touches_h and not touches_v))
                    )
                    if (touches_h or touches_v) and not is_safe_pin_digit:
                        continue
                if _looks_like_ground_symbol(cc_patch, ext_v_dil[cy:cy1, cx:cx1], cw=cw, ch=ch):
                    continue

            # Only treat an analysis-window edge as an external circuit connection when it is
            # strictly an INTERIOR window edge (never block letters touching the image border!)
            touches_interior_win_edge = (
                (cx <= 0 and wx0 > 0)
                or (cy <= 0 and wy0 > 0)
                or (cx1 >= ww and wx1 < w)
                or (cy1 >= wh and wy1 < h)
            )

            # --- GUARD 4: Prose box safety ---
            if box.is_prose:
                if is_coaxial_bridge or touches_interior_win_edge:
                    continue
                if (cw >= int(0.82 * bw) and ch <= max(6, int(round(stroke_w * 2.5)))) or (
                    ch >= int(0.82 * bh) and cw <= max(6, int(round(stroke_w * 2.5)))
                ):
                    continue
                if min(cw, ch) > max_prose_glyph_dim and frac_pad < 0.90:
                    continue

            # --- CASE A: Cleanly contained glyph CC ---
            leak_l = max(0, pbx0 - cx)
            leak_r = max(0, cx1 - pbx1)
            leak_t = max(0, pby0 - cy)
            leak_b = max(0, cy1 - pby1)
            max_leak = max(leak_l, leak_r, leak_t, leak_b)

            if (not is_coaxial_bridge) and (
                frac_pad >= 0.72
                or (
                    (not is_single_char)
                    and (not touches_interior_win_edge)
                    and frac_pad >= 0.58
                    and max_leak <= max_leak_px
                    and cc_area <= max(480, int(round(char_h * char_h * 1.4)))
                )
            ):
                if max_leak <= max(3, int(round(0.18 * char_h))) and (not touches_iec):
                    prev_nz = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][cc_patch] > 0))
                    sub_out[cy:cy1, cx:cx1][cc_patch] = 0
                    erased_bin_px += prev_nz
                else:
                    safe_m = (in_pad_mask & (~iec_dil[pby0:pby1, pbx0:pbx1])) if touches_iec else in_pad_mask
                    if np.any(safe_m):
                        prev_nz = int(np.count_nonzero(sub_out[pby0:pby1, pbx0:pbx1][safe_m] > 0))
                        sub_out[pby0:pby1, pbx0:pbx1][safe_m] = 0
                        erased_bin_px += prev_nz
                continue

            # --- CASE B: Narrow-Neck Boundary Severing for glyph kissing wire stub / resistor / symbol ---
            # Also runs when `is_coaxial_bridge` is True (e.g. digit '6' in '1.6K' kissing resistor R59!):
            # verifies `c_in_patch` ITSELF is NOT a coaxial bridge and keeps a 1px safety buffer at
            # the contact neck so the resistor zigzag stays 100% intact while '6' is cleanly removed!
            if (
                enable_narrow_neck_cut
                and (not is_tiny_overview)
                and (not is_single_char)
                and (not touches_iec)
                and (box.has_domain_token or box.is_red_ink or (box.det_conf >= 0.36 and box.score >= 0.58))
                and 0.08 <= frac_pad < 0.72
                and in_pad_area >= max(16, int(round(stroke_w * stroke_w * 2.5)))
            ):
                active_bmask = core_mask_local if (box.is_red_ink and tol_x > 2) else box_mask_local
                c_in_patch = cc_patch & active_bmask[cy:cy1, cx:cx1]
                c_out_patch = cc_patch & (~active_bmask[cy:cy1, cx:cx1])
                if not np.any(c_in_patch) or not np.any(c_out_patch):
                    continue
                c_in_area = int(np.count_nonzero(c_in_patch))
                if c_in_area < max(16, int(round(stroke_w * stroke_w * 2.5))):
                    continue
                c_out_dil = cv2.dilate(c_out_patch.astype(np.uint8), k3, iterations=1) > 0
                contact_px = int(np.count_nonzero(c_in_patch & c_out_dil))
                max_neck_px = max(int(_spx("text_rm_neck_floor")), int(round(stroke_w * _sp("text_rm_neck_k"))))

                in_ys, in_xs = np.nonzero(c_in_patch)
                in_w = int(in_xs.max() - in_xs.min() + 1)
                in_h = int(in_ys.max() - in_ys.min() + 1)
                in_cross_span = float(in_w if is_vert else in_h)
                in_min_span = float(min(in_w, in_h))

                if (
                    contact_px <= max_neck_px
                    and float(contact_px) / float(max(1, c_in_area)) <= 0.18
                    and in_cross_span >= max(6.0, 0.42 * char_h)
                    and in_min_span >= max(4.0, 1.4 * stroke_w)
                ):
                    in_y0_r, in_y1_r = int(in_ys.min()), int(in_ys.max()) + 1
                    in_x0_r, in_x1_r = int(in_xs.min()), int(in_xs.max()) + 1
                    sub_in_crop = c_in_patch[in_y0_r:in_y1_r, in_x0_r:in_x1_r]
                    in_is_bridge = _is_coaxial_wire_bridging_cc(
                        sub_in_crop,
                        ext_h_dil[cy + in_y0_r : cy + in_y1_r, cx + in_x0_r : cx + in_x1_r],
                        ext_v_dil[cy + in_y0_r : cy + in_y1_r, cx + in_x0_r : cx + in_x1_r],
                        cw=in_w,
                        ch=in_h,
                    )
                    # Topological 2-terminal symbol bridge guard: if removing `c_in_patch` splits
                    # `cc_patch` into >= 2 substantial disconnected exterior leads (e.g., an
                    # inductor coil like T2 misread as "0.0", a zigzag resistor, or a diode),
                    # `c_in_patch` is a series circuit component — NEVER sever it!
                    is_topo_bridge = False
                    if not in_is_bridge:
                        c_in_dil = cv2.dilate(c_in_patch.astype(np.uint8), k3, iterations=1) > 0
                        n_out_cc, out_lbl, out_st, _ = cv2.connectedComponentsWithStats(
                            c_out_patch.astype(np.uint8) * 255, connectivity=8
                        )
                        min_lead_area = max(10, int(round(stroke_w * 4.0)))
                        touched_sig_leads = [
                            int(oid)
                            for oid in np.unique(out_lbl[c_in_dil])
                            if int(oid) > 0 and int(out_st[int(oid), cv2.CC_STAT_AREA]) >= min_lead_area
                        ]
                        if len(touched_sig_leads) >= 2:
                            is_topo_bridge = True
                        elif not box.has_domain_token:
                            # Also catch a 2-port symbol sitting inside a closed circuit loop
                            # (two distinct contact necks at opposite ends of `c_in_patch`).
                            n_ct, _, ct_st, ct_cent = cv2.connectedComponentsWithStats(
                                (c_in_patch & c_out_dil).astype(np.uint8) * 255, connectivity=8
                            )
                            if n_ct >= 3:
                                pts = [
                                    (float(ct_cent[ci][0]), float(ct_cent[ci][1]))
                                    for ci in range(1, n_ct)
                                    if int(ct_st[ci, cv2.CC_STAT_AREA]) >= 1
                                ]
                                max_ct_sep = 0.0
                                for ai in range(len(pts)):
                                    for bi in range(ai + 1, len(pts)):
                                        d_ab = math.hypot(pts[ai][0] - pts[bi][0], pts[ai][1] - pts[bi][1])
                                        if d_ab > max_ct_sep:
                                            max_ct_sep = d_ab
                                if max_ct_sep >= 0.50 * float(max(in_w, in_h)):
                                    is_topo_bridge = True
                    if (not in_is_bridge) and (not is_topo_bridge) and (not is_plus_cross_cc(sub_in_crop)):
                        safe_in = c_in_patch & (~c_out_dil)
                        if np.any(safe_in):
                            prev_nz = int(np.count_nonzero(sub_out[cy:cy1, cx:cx1][safe_in] > 0))
                            sub_out[cy:cy1, cx:cx1][safe_in] = 0
                            erased_bin_px += prev_nz

    # --- Faint Gray & Red-Ink Whitening Mask ---
    erased_gray_px = 0
    if enable_gray_red_whitening and gray is not None and gray.shape[:2] == (h, w):
        sub_gray = gray[wy0:wy1, wx0:wx1]
        bright = sub_gray[sub_bin == 0]
        paper_local = float(np.percentile(bright, 85)) if bright.size >= 32 else 248.0
        paper_local = max(210.0, min(255.0, paper_local))

        faint_thr = min(232.0, paper_local - 16.0)
        vis_ink = sub_gray < faint_thr

        if sub_bgr is not None and not np.array_equal(sub_bgr[:, :, 0], sub_bgr[:, :, 2]):
            b_c = sub_bgr[:, :, 0].astype(np.int16)
            g_c = sub_bgr[:, :, 1].astype(np.int16)
            r_c = sub_bgr[:, :, 2].astype(np.int16)
            red_ink = ((r_c - np.maximum(g_c, b_c)) >= 24) & (g_c < int(round(paper_local - 16.0)))
            vis_ink = vis_ink | red_ink

        surv_local = sub_out > 0
        surv_local_dil = cv2.dilate(surv_local.astype(np.uint8) * 255, k3, iterations=1) > 0
        prot_dil = cv2.dilate(local_protect, k3, iterations=1) > 0
        cand_gray = vis_ink & (~surv_local_dil) & (~prot_dil)

        if np.any(cand_gray[pby0:pby1, pbx0:pbx1]):
            ng, glbl, gst, _ = cv2.connectedComponentsWithStats(cand_gray.astype(np.uint8) * 255, connectivity=8)
            g_roi = glbl[pby0:pby1, pbx0:pbx1]
            sub_g_erase = gray_erase_mask[wy0:wy1, wx0:wx1]
            for gid_np in np.unique(g_roi):
                gid = int(gid_np)
                if gid == 0:
                    continue
                g_area = int(gst[gid, cv2.CC_STAT_AREA])
                if g_area <= 0:
                    continue
                in_g = g_roi == gid
                in_g_area = int(np.count_nonzero(in_g))
                if in_g_area / float(g_area) >= 0.72:
                    sub_g_erase[pby0:pby1, pbx0:pbx1][in_g] = 255
                    erased_gray_px += in_g_area
                elif box.is_red_ink and local_red_mask is not None:
                    # Red voltage box faint halos inside `[pby0:pby1, pbx0:pbx1]`
                    in_g_red = in_g & local_red_mask[pby0:pby1, pbx0:pbx1]
                    if np.any(in_g_red):
                        sub_g_erase[pby0:pby1, pbx0:pbx1][in_g_red] = 255
                        erased_gray_px += int(np.count_nonzero(in_g_red))

    return erased_bin_px, erased_gray_px


# ---------------------------------------------------------------------------
# Public Entry Point 1: Schematic Text Removal (Pass 1 & Pass 2)
# ---------------------------------------------------------------------------


def remove_text_from_schematic(
    binary: np.ndarray,
    boxes: Sequence[TextRemovalBox],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    min_wire_length: int = 24,
    stroke_w: Optional[float] = None,
    cfg: Optional[OCRRecallConfig] = None,
    extra_protect_mask: Optional[np.ndarray] = None,
    is_pass2: bool = False,
    med_char_h_hint: Optional[float] = None,
) -> TextRemovalResult:
    """
    Erase approved text boxes from `binary` (producing `no_text_binary` with STRICTLY
    ZERO invented foreground pixels) and compute `gray_erase_mask` for faint-gray /
    red-ink pixels strictly inside erased text boxes.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    no_text_bin = bin_u8.copy()
    gray_erase_mask = np.zeros((h, w), dtype=np.uint8)

    if not boxes or not np.any(bin_u8):
        return TextRemovalResult(
            no_text_binary=no_text_bin,
            bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
            gray_erase_mask=gray_erase_mask,
            erased_boxes=[],
            stats={
                "boxes_in": len(boxes),
                "boxes_eligible": 0,
                "boxes_erased": 0,
                "bin_pixels_erased": 0,
                "gray_extra_pixels": 0,
            },
        )

    eff_cfg = cfg if cfg is not None else OCRRecallConfig()
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else stroke_width(bin_u8)

    char_hs = [
        b.char_h
        for b in boxes
        if (not b.is_prose) and 6.0 <= b.char_h <= 120.0
    ]
    if med_char_h_hint is not None and med_char_h_hint >= 6.0:
        med_char_h = float(med_char_h_hint)
    else:
        med_char_h = float(np.median(char_hs)) if char_hs else max(16.0, sw * 8.0)

    # Ultra-low-res full-page overview scans (e.g. pioneer_sx550_overview.jpg where an entire
    # receiver fits in 1024x644: med_char_h ~ 11px, 800+ boxes, resistors ~ 12x5px, BJTs ~ 18x18px).
    # Restrict erasure strictly to high-confidence native multi-char domain tokens so tiny
    # 12px resistors and 18px transistor circles are never clipped by dense upscale/other boxes!
    is_tiny_overview = (med_char_h < _spx("text_rm_tiny_overview_char_h")) and (len(boxes) >= 120)
    small_char_h = _spx("text_rm_small_char_h")

    eligible_pairs: List[Tuple[TextRemovalBox, bool]] = []
    for box in boxes:
        ok, is_single = should_erase_box(
            box, w, h, eff_cfg, stroke_w=sw, is_pass2=is_pass2, gray=gray, med_char_h=med_char_h
        )
        if not ok:
            continue
        if is_tiny_overview:
            if (
                is_single
                or box.char_h < small_char_h
                or box.source == "upscale"
                or (not box.has_domain_token and not box.is_prose)
                or box.det_conf < 0.32
                or box.score < 0.72
            ):
                continue
        eligible_pairs.append((box, is_single))

    if not eligible_pairs:
        return TextRemovalResult(
            no_text_binary=no_text_bin,
            bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
            gray_erase_mask=gray_erase_mask,
            erased_boxes=[],
            stats={
                "boxes_in": len(boxes),
                "boxes_eligible": 0,
                "boxes_erased": 0,
                "bin_pixels_erased": 0,
                "gray_extra_pixels": 0,
            },
        )

    iec_walls = build_iec_wall_protection_mask(bin_u8, stroke_w=sw, bgr=bgr)
    filled_symbols = build_filled_symbol_protection_mask(
        bin_u8,
        stroke_w=sw,
        med_char_h=med_char_h,
        min_wire_length=min_wire_length,
    )

    # Process eligible boxes in top-to-bottom reading order so when stacked labels touch by 1-2px
    # (e.g. `Q16` above `2SA816`), erasing the upper label detaches the lower label cleanly!
    eligible_pairs.sort(key=lambda pair: (pair[0].y0, pair[0].x0))

    erased_boxes: List[Tuple[int, int, int, int]] = []
    total_bin_erased = 0
    total_gray_extra = 0

    for box, is_single in eligible_pairs:
        eb, eg = _erase_single_box(
            box,
            is_single_char=is_single,
            binary=bin_u8,
            no_text_bin=no_text_bin,
            gray=gray,
            bgr=bgr,
            gray_erase_mask=gray_erase_mask,
            iec_walls=iec_walls,
            filled_symbols=filled_symbols,
            extra_protect=extra_protect_mask,
            stroke_w=sw,
            min_wire_length=min_wire_length,
            enable_narrow_neck_cut=bool(eff_cfg.text_remover_enable_narrow_neck_cut),
            enable_gray_red_whitening=bool(eff_cfg.text_remover_enable_gray_red_whitening),
            is_tiny_overview=is_tiny_overview,
            is_pass2=is_pass2,
        )
        if eb > 0 or eg > 0:
            erased_boxes.append((box.x0, box.y0, box.x1, box.y1))
            total_bin_erased += eb
            total_gray_extra += eg

    no_text_bin = cv2.bitwise_and(no_text_bin, bin_u8)
    bin_erase_mask = ((bin_u8 > 0) & (no_text_bin == 0)).astype(np.uint8) * 255

    return TextRemovalResult(
        no_text_binary=no_text_bin,
        bin_erase_mask=bin_erase_mask,
        gray_erase_mask=gray_erase_mask,
        erased_boxes=erased_boxes,
        stats={
            "boxes_in": len(boxes),
            "boxes_eligible": len(eligible_pairs),
            "boxes_erased": len(erased_boxes),
            "bin_pixels_erased": int(np.count_nonzero(bin_erase_mask)),
            "gray_extra_pixels": int(np.count_nonzero(gray_erase_mask)),
            "stroke_width": round(sw, 2),
            "med_char_h": round(med_char_h, 1),
        },
    )


# ---------------------------------------------------------------------------
# Public Entry Point 2: Lightweight Pass-2 Closed-Loop Verify-and-Clean
# ---------------------------------------------------------------------------


def _box_overlaps_any_pass1(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    pass1_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    margin: Optional[int] = None,
) -> bool:
    if not pass1_boxes:
        return False
    bw_a = max(1, x1 - x0)
    bh_a = max(1, y1 - y0)
    char_h_a = float(min(bw_a, bh_a))
    # Expand generously along the reading axis so clipped remnants like '-A' beside 'PA3001'
    # or 'r' beside 'or' recognize their Pass-1 parent box cleanly, while capping expansion
    # so giant hallucinated boxes cannot graze distant Pass-1 labels above/below them.
    mx = int(margin) if margin is not None else min(40, max(8, int(round(0.55 * char_h_a))))
    my = int(margin) if margin is not None else min(28, max(6, int(round(0.35 * char_h_a))))
    ax0, ay0, ax1, ay1 = x0 - mx, y0 - my, x1 + mx, y1 + my
    area_a = float(bw_a * bh_a)
    for px0, py0, px1, py1 in pass1_boxes:
        ix0 = max(ax0, px0)
        iy0 = max(ay0, py0)
        ix1 = min(ax1, px1)
        iy1 = min(ay1, py1)
        if ix1 > ix0 and iy1 > iy0:
            area_p1 = float(max(1, (px1 - px0) * (py1 - py0)))
            ux0, uy0, ux1, uy1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
            u_inter = float(max(0, ux1 - ux0) * max(0, uy1 - uy0))
            if area_a > 3.5 * area_p1 and u_inter / area_a < 0.12:
                continue
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / area_a >= 0.18:
                return True
    return False


def verify_and_clean_residual_text_pass2(
    no_text_gray: np.ndarray,
    no_text_binary: np.ndarray,
    *,
    no_text_bgr: Optional[np.ndarray] = None,
    pass1_boxes: Sequence[Tuple[int, int, int, int]] = (),
    min_wire_length: int = 24,
    stroke_w: Optional[float] = None,
    cfg: Optional[OCRRecallConfig] = None,
) -> Tuple[TextRemovalResult, Dict[str, Any]]:
    """
    Lightweight closed-loop Pass-2 text verifier & surgical cleaner:
      1. Runs a SINGLE fast `YOLOv11n-Text` detection pass (`snap_boxes=False`, no
         upscale, no CC residual) on `no_text_gray` reusing the cached singleton ONNX engine.
      2. If zero residual boxes are found -> exits immediately!
      3. Batch-recognizes ONLY the surviving residual boxes with `electronics_ocr`,
         tags whether each overlaps a Pass-1 box (prior boost), applies strict
         symbol/wire/`+` safety guards, and surgically removes verified residual text.
    """
    bin_u8 = np.where(no_text_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    empty_res = TextRemovalResult(
        no_text_binary=bin_u8.copy(),
        bin_erase_mask=np.zeros((h, w), dtype=np.uint8),
        gray_erase_mask=np.zeros((h, w), dtype=np.uint8),
        erased_boxes=[],
        stats={"boxes_in": 0, "boxes_eligible": 0, "boxes_erased": 0, "bin_pixels_erased": 0, "gray_extra_pixels": 0},
    )
    telem: Dict[str, Any] = {
        "pass2_ran": False,
        "pass2_detected": 0,
        "pass2_cleaned": 0,
        "pass2_pixels_cleaned": 0,
    }

    if no_text_gray is None or no_text_gray.size == 0 or not np.any(bin_u8):
        return empty_res, telem

    # Skip Pass-2 on ultra-low-res full-page overview scans (`med_char_h < 15px` AND `>= 120`
    # Pass-1 boxes, where discrete resistors are ~12x5px and transistors are ~18x18px!).
    # Zero effect on standard/hi-res tiles or clean vintage GIFs (`< 120` boxes).
    pass1_med_char_h: Optional[float] = None
    if pass1_boxes:
        _p1_hs = [
            float(min(px1 - px0, py1 - py0))
            for px0, py0, px1, py1 in pass1_boxes
            if px1 > px0 and py1 > py0
        ]
        if _p1_hs:
            pass1_med_char_h = float(np.median(_p1_hs))
        if len(_p1_hs) >= 120 and pass1_med_char_h is not None and pass1_med_char_h < 15.0:
            return empty_res, telem

    eff_cfg = cfg if cfg is not None else OCRRecallConfig()
    try:
        from .ocr_annotator import _get_ocr_engine, _is_red_ink_bbox, classify_text_token
    except Exception:
        return empty_res, telem

    eng = _get_ocr_engine()
    if eng is None or not hasattr(eng, "detect_boxes") or not hasattr(eng, "recognize_boxes"):
        return empty_res, telem

    telem["pass2_ran"] = True
    try:
        det_boxes = eng.detect_boxes(
            no_text_gray,
            conf_thresh=float(eff_cfg.text_remover_pass2_conf_thresh),
            iou_thresh=float(eff_cfg.yolo_text_iou_thresh),
            include_prose=bool(eff_cfg.yolo_text_include_prose),
            snap_boxes=False,
        )
    except Exception:
        return empty_res, telem

    telem["pass2_detected"] = len(det_boxes)
    if not det_boxes:
        return empty_res, telem

    try:
        recognized = eng.recognize_boxes(no_text_gray, det_boxes, strip_borders=True)
    except Exception:
        return empty_res, telem

    p2_boxes: List[TextRemovalBox] = []
    for det, txt, sc, tdir in recognized:
        bx, by, bw_b, bh_b = det.bbox
        x0, y0, x1, y1 = int(bx), int(by), int(bx + bw_b), int(by + bh_b)
        txt_s = (txt or "").strip()
        sc_f = float(sc)
        info = classify_text_token(txt_s) if (txt_s and not det.is_prose) else {"role": "other", "comp_hint": None}
        role = str(info.get("role", "other"))
        has_dom = role != "other"
        is_red = bool(
            no_text_bgr is not None
            and _is_red_ink_bbox(no_text_bgr, x0, y0, x1, y1, src_w=w, src_h=h)
        )
        ov_p1 = _box_overlaps_any_pass1(x0, y0, x1, y1, pass1_boxes)

        p2_boxes.append(
            TextRemovalBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                raw_text=txt_s,
                score=sc_f,
                det_conf=float(det.confidence),
                direction=str(tdir or det.orientation or "H"),
                source="pass2_yolo",
                is_prose=bool(det.is_prose),
                is_red_ink=is_red,
                has_domain_token=has_dom,
                domain_roles=(role,) if has_dom else (),
                has_hinted_value=bool(role == "value" and info.get("comp_hint") is not None),
                overlaps_pass1=ov_p1,
            )
        )

    res = remove_text_from_schematic(
        bin_u8,
        p2_boxes,
        gray=no_text_gray,
        bgr=no_text_bgr,
        min_wire_length=min_wire_length,
        stroke_w=stroke_w,
        cfg=eff_cfg,
        is_pass2=True,
        med_char_h_hint=pass1_med_char_h,
    )
    telem["pass2_cleaned"] = len(res.erased_boxes)
    telem["pass2_pixels_cleaned"] = int(res.stats.get("bin_pixels_erased", 0)) + int(
        res.stats.get("gray_extra_pixels", 0)
    )
    return res, telem


# ---------------------------------------------------------------------------
# Public Entry Point 3: Large-Sheet Tile Masking & Wire-Safe Preview Helpers
# ---------------------------------------------------------------------------


def mask_tile_ocr_tokens_safe(
    binary: np.ndarray,
    local_ocr_tokens: Sequence[Any],
    local_elements: Sequence[Any],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    min_wire_length: int = 22,
    stroke_w: Optional[float] = None,
) -> np.ndarray:
    """
    Wire-safe, component-safe OCR text erasure for `large_sheet_pipeline.py` tile-local
    wire tracing: replaces legacy blind `wire_k=26` masking with external-extending
    wire protection, `+` cross protection, and detected component body protection.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    if not local_ocr_tokens or not np.any(bin_u8):
        return bin_u8.copy()

    h, w = bin_u8.shape[:2]
    comp_protect = np.zeros((h, w), dtype=np.uint8)
    for el in local_elements:
        bx, by, bw, bh = el.bbox
        # Never mask interior of DIP ICs/opamps (pin numbers sit inside/along edges!),
        # but strictly protect discrete symbol bodies (res, cap, polcap, diode, coil, BJT, gnd)!
        if getattr(el, "comp_type", "") in ("ic", "opamp", "opamp2"):
            continue
        x0, y0 = max(0, int(bx) - 2), max(0, int(by) - 2)
        x1, y1 = min(w, int(bx + bw) + 2), min(h, int(by + bh) + 2)
        if x1 > x0 and y1 > y0:
            comp_protect[y0:y1, x0:x1] = 255

    rem_boxes: List[TextRemovalBox] = []
    for tok in local_ocr_tokens:
        tx, ty, tw_t, th_t = tok.bbox
        if tw_t <= 1 or th_t <= 1:
            continue
        x0 = max(0, min(w - 1, int(tx)))
        y0 = max(0, min(h - 1, int(ty)))
        x1 = max(x0 + 1, min(w, int(tx + tw_t)))
        y1 = max(y0 + 1, min(h, int(ty + th_t)))
        role = str(getattr(tok, "role", "other") or "other")
        extra = getattr(tok, "extra", None) or {}
        src = str(extra.get("source") or "yolo_text")
        is_red = bool(extra.get("is_red_ink"))
        sc = float(getattr(tok, "score", 0.85))
        rem_boxes.append(
            TextRemovalBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                raw_text=str(getattr(tok, "raw_text", None) or getattr(tok, "text", "") or ""),
                score=sc,
                det_conf=max(0.55, sc),
                direction=str(getattr(tok, "direction", "H") or "H"),
                source=src,
                is_prose=False,
                is_red_ink=is_red,
                has_domain_token=(role != "other"),
                domain_roles=(role,) if role != "other" else (),
                has_hinted_value=bool(role == "value" and getattr(tok, "comp_hint", None) is not None),
            )
        )

    res = remove_text_from_schematic(
        bin_u8,
        rem_boxes,
        gray=gray,
        bgr=bgr,
        min_wire_length=min_wire_length,
        stroke_w=stroke_w,
        extra_protect_mask=comp_protect,
        is_pass2=False,
    )
    return res.no_text_binary


def render_wire_safe_text_removed_preview(
    gray_small: np.ndarray,
    scale: float,
    ocr_tokens: Sequence[Any],
    elements: Sequence[Any],
) -> np.ndarray:
    """
    Build a crisp wire-safe & component-safe `layer_text_removed` BGR preview for
    `large_sheet_pipeline.py` (instead of stamping blind solid rectangles that chop
    through crossing wires & component outlines).
    """
    ph, pw = gray_small.shape[:2]
    if not ocr_tokens:
        return cv2.cvtColor(gray_small, cv2.COLOR_GRAY2BGR)

    # Fast local adaptive ink mask at preview resolution
    bg_p = float(np.percentile(gray_small, 88)) if gray_small.size >= 64 else 250.0
    paper_g = int(np.clip(round(bg_p), 242, 255))
    thr = max(140, min(225, int(round(bg_p - 28.0))))
    bin_small = (gray_small < thr).astype(np.uint8) * 255
    sw_s = stroke_width(bin_small)

    # Protect discrete detected component bodies (scaled to preview space)
    comp_protect = np.zeros((ph, pw), dtype=np.uint8)
    for el in elements:
        if getattr(el, "comp_type", "") in ("ic", "opamp", "opamp2"):
            continue
        bx, by, bw, bh = el.bbox
        x0 = max(0, int(math.floor(bx * scale)) - 1)
        y0 = max(0, int(math.floor(by * scale)) - 1)
        x1 = min(pw, int(math.ceil((bx + bw) * scale)) + 1)
        y1 = min(ph, int(math.ceil((by + bh) * scale)) + 1)
        if x1 > x0 and y1 > y0:
            comp_protect[y0:y1, x0:x1] = 255

    rem_boxes: List[TextRemovalBox] = []
    for tok in ocr_tokens:
        tx, ty, tw_t, th_t = tok.bbox
        x0 = max(0, min(pw - 1, int(math.floor(tx * scale))))
        y0 = max(0, min(ph - 1, int(math.floor(ty * scale))))
        x1 = max(x0 + 1, min(pw, int(math.ceil((tx + tw_t) * scale))))
        y1 = max(y0 + 1, min(ph, int(math.ceil((ty + th_t) * scale))))
        if (x1 - x0) <= 1 or (y1 - y0) <= 1:
            continue
        role = str(getattr(tok, "role", "other") or "other")
        extra = getattr(tok, "extra", None) or {}
        src = str(extra.get("source") or "yolo_text")
        sc = float(getattr(tok, "score", 0.85))
        rem_boxes.append(
            TextRemovalBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                raw_text=str(getattr(tok, "raw_text", None) or getattr(tok, "text", "") or ""),
                score=sc,
                det_conf=max(0.55, sc),
                direction=str(getattr(tok, "direction", "H") or "H"),
                source=src,
                is_prose=False,
                is_red_ink=bool(extra.get("is_red_ink")),
                has_domain_token=(role != "other"),
                domain_roles=(role,) if role != "other" else (),
                has_hinted_value=bool(role == "value" and getattr(tok, "comp_hint", None) is not None),
            )
        )

    res = remove_text_from_schematic(
        bin_small,
        rem_boxes,
        gray=gray_small,
        bgr=None,
        min_wire_length=max(14, int(round(22 * scale))),
        stroke_w=sw_s,
        extra_protect_mask=comp_protect,
        is_pass2=False,
    )

    erased = (bin_small > 0) & (res.no_text_binary == 0)
    k3 = np.ones((3, 3), dtype=np.uint8)
    surv_dil = cv2.dilate((res.no_text_binary > 0).astype(np.uint8) * 255, k3) > 0
    extra_safe = (res.gray_erase_mask > 0) & (~surv_dil)
    erased_all = erased | extra_safe
    halo_safe = (cv2.dilate(erased_all.astype(np.uint8) * 255, k3) > 0) & (~surv_dil)
    clear_mask = erased_all | halo_safe

    clean_g = gray_small.copy()
    clean_g[clear_mask] = paper_g
    return cv2.cvtColor(clean_g, cv2.COLOR_GRAY2BGR)


__all__ = [
    "TextRemovalBox",
    "TextRemovalResult",
    "build_filled_symbol_protection_mask",
    "build_iec_wall_protection_mask",
    "has_ascii_alnum",
    "is_plus_cross_cc",
    "is_symbol_gibberish",
    "mask_tile_ocr_tokens_safe",
    "remove_text_from_schematic",
    "render_wire_safe_text_removed_preview",
    "should_erase_box",
    "verify_and_clean_residual_text_pass2",
]
