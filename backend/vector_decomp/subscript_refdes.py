"""
Vintage Subscript RefDes Normalization, Constrained CTC Decoding, and
Component-Anchored RefDes Rescue.

Vintage Japanese & European service-manual schematics (Pioneer SX-550, Yamaha,
Toshiba, Sony, Kenwood) commonly typeset component reference designators with a
tall uppercase prefix letter followed by lowered smaller subscript digits
(`R₅₇`, `R₆₁`, `C₇₅`, `C₁₀₇`, `C₅₀`, `Q₁₆`, `D₁₄`) and a hooked `7`.

This module provides fast, batched, 100% RapidOCR-free local ONNX passes powered
exclusively by our dedicated vintage `electronics_ocr` CRNN:
  1. `decode_subscript_crop`: decodes a single RefDes crop using a pure
     `electronics_ocr` multi-view ensemble (`RAW` smooth border-stripped +
     `ORIG` isolated subscript + `COMB` lifted baseline + `SPLIT` CC-separated
     prefix/subscript views).
  2. `rescue_subscript_refdes_tokens`: rescues garbled `role="other"` tokens,
     noisy `role="refdes"` tokens, and combined `RefDes + Value` boxes in one
     batched `electronics_ocr` forward pass.
  3. `rescue_missing_component_refdes`: component-anchored RefDes rescue for ALL
     detected components (vertical/horizontal 2-terminal parts, transistors,
     diodes, ICs, op-amps, transformers) still lacking a compatible nearby RefDes
     token, constraining prefix decoding to that component's valid prefixes.
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .schema import AnnotatedTextToken, DetectedElement

BBox = Tuple[int, int, int, int]

# Position-aware CTC visual alias weights (real character = 1.0, strong visual lookalikes < 1.0)
_DIGIT_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    "0": [("0", 1.00), ("O", 0.90), ("o", 0.88), ("Q", 0.35), ("D", 0.28)],
    "1": [("1", 1.00), ("I", 0.88), ("l", 0.88), ("i", 0.72), ("|", 0.75), ("t", 0.52), ("!", 0.45)],
    "2": [("2", 1.00), ("Z", 0.82), ("z", 0.78)],
    "3": [("3", 1.00)],
    "4": [("4", 1.00), ("A", 0.38)],
    "5": [("5", 1.00), ("S", 0.90), ("s", 0.88), ("$", 0.70)],
    "6": [("6", 1.00), ("G", 0.55), ("b", 0.62), ("e", 0.40)],
    "7": [("7", 1.00), ("T", 0.82), ("?", 0.78), ("n", 0.58), ("r", 0.52)],
    "8": [("8", 1.00), ("B", 0.78)],
    "9": [("9", 1.00), ("g", 0.82), ("q", 0.72)],
}

_PREFIX_WEIGHTS: Dict[str, List[Tuple[str, float]]] = {
    "R": [("R", 1.00), ("r", 0.60), ("P", 0.42), ("K", 0.24), ("B", 0.20), ("3", 0.16)],
    "C": [("C", 1.00), ("c", 0.85), ("(", 0.30), ("G", 0.28)],
    "Q": [("Q", 1.00), ("q", 0.65), ("O", 0.46), ("0", 0.36)],
    "D": [("D", 1.00), ("d", 0.55), ("O", 0.30), ("0", 0.30)],
    "L": [("L", 1.00), ("l", 0.50)],
    "T": [("T", 1.00), ("t", 0.45)],
    "V": [("V", 1.00), ("v", 0.70)],
    "U": [("U", 1.00), ("u", 0.70)],
    "I": [("I", 1.00), ("1", 0.40), ("l", 0.45)],
    "Z": [("Z", 1.00), ("z", 0.65)],
    "J": [("J", 1.00), ("j", 0.55)],
}

_TWO_LETTER_PREFIXES: Set[str] = {"VR", "RV", "TC", "VC", "IC", "ZD", "TR", "CR"}
_PUNCT_SKIP: Set[str] = set(".,-_'\"`~:;* ")

# Valid RefDes first-letter prefixes per component type (used for component-anchored rescue)
_COMP_ALLOWED_PREFIXES: Dict[str, List[str]] = {
    "res": ["R", "V"],
    "varres": ["V", "R"],
    "cap": ["C", "T", "V"],
    "varcap": ["V", "T", "C"],
    "polcap": ["C"],
    "ind": ["L", "T"],
    "transformer": ["T", "L"],
    "diode": ["D", "C", "Z"],
    "zener": ["D", "Z", "C"],
    "npn": ["Q", "T"],
    "pnp": ["Q", "T"],
    "njf": ["Q", "J", "T"],
    "pjf": ["Q", "J", "T"],
    "nmos": ["Q", "M", "T"],
    "pmos": ["Q", "M", "T"],
    "ic": ["Q", "I", "U"],
    "opamp": ["Q", "U", "I"],
    "opamp2": ["Q", "U", "I"],
}

_COMP_VALID_FULL_PREFIXES: Dict[str, Set[str]] = {
    "res": {"R", "VR", "RV"},
    "varres": {"VR", "RV", "R"},
    "cap": {"C", "TC", "VC"},
    "varcap": {"VC", "TC", "C"},
    "polcap": {"C"},
    "ind": {"L", "T"},
    "transformer": {"T", "L"},
    "diode": {"D", "CR", "ZD"},
    "zener": {"D", "ZD", "CR"},
    "npn": {"Q", "TR"},
    "pnp": {"Q", "TR"},
    "njf": {"Q", "J", "TR"},
    "pjf": {"Q", "J", "TR"},
    "nmos": {"Q", "M", "TR"},
    "pmos": {"Q", "M", "TR"},
    "ic": {"Q", "IC", "U"},
    "opamp": {"Q", "U", "IC"},
    "opamp2": {"Q", "U", "IC"},
}

# Raw tokens that are definitely NOT garbled RefDes (pure prose, units, part families, voltages)
_RE_NOT_REFDES_CAND = re.compile(
    r"^(?:"
    r"AC|DC|IN|OUT|GND|COM|VCC|VEE|VDD|VSS|NC|TP|CH|AM|FM|IF|RF|AF|PHONO|AUX|MIC|TAPE|"
    r"[+-]?\d+(?:\.\d+)?[VvKkMmUuPpNnΩ]|"
    r"\d+(?:\.\d+)?/\d+(?:\.\d+)?[Vv]?|"
    r"2S[ABCDKJ]\d+|1[SN]\d{3,4}|HA\d{4}|TA\d{4}|LA\d{4}|LM\d{3,4}|NE\d{3,4}|RC\d{4}|"
    r"BC\d{3}|BD\d{3}|2N\d{3,4}|WZ-?\d+|BZ-?\d+|ERC\d+"
    r")$",
    re.IGNORECASE,
)

# Valid RefDes prefix characters + common OCR prefix confusions
_CAND_FIRST_CHARS: Set[str] = set("RCQLDTUVIZJPrckqdlvuiPBOGK01389")

# RefDes tokens whose raw_text has suspicious digit-alias suffixes worth re-verifying from pixels
_RE_SUSPICIOUS_RAW_REFDES = re.compile(
    r"^(?:VR|TC|VC|IC|ZD|TR|CR|[RCLDQTUJ])(?:\d{1,2}[soOgqTtIiZl!]|[soOgqIi]\d{1,2}|[1-9]\d?!)$"
)


# ---------------------------------------------------------------------------
# 1. Smooth-Grayscale Border Wire & Symbol-Tooth Stripping
# ---------------------------------------------------------------------------

def strip_crop_borders_smooth(crop_gray: np.ndarray) -> np.ndarray:
    """
    Strip border-touching wire slivers and intruding resistor/capacitor teeth
    while preserving original anti-aliased grayscale ink inside surviving glyphs.
    """
    if crop_gray is None or crop_gray.size == 0:
        return crop_gray
    gray = cv2.cvtColor(crop_gray, cv2.COLOR_BGR2GRAY) if crop_gray.ndim == 3 else crop_gray
    h, w = gray.shape[:2]
    if h < 6 or w < 6:
        return gray.copy()

    bg = float(np.percentile(gray, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(210, max(130, int(round(bg - 35))))
    # Pre-strip continuous horizontal wire/box-frame rows touching the outer 4 top/bottom rows
    # BEFORE connected-components analysis so C-shaped port-box borders ('[ IN ]', '[ GND ]')
    # break cleanly into separate vertical side bars that get stripped too!
    work = gray.copy()
    edge_rows = list(range(0, min(4, h))) + list(range(max(0, h - 4), h))
    stripped_any_row = False
    for ry in edge_rows:
        if float(np.mean(work[ry, :] < thr)) >= 0.62:
            work[ry, :] = paper
            stripped_any_row = True
    if stripped_any_row and int(np.count_nonzero(work < thr)) < 12:
        work = gray.copy()

    bw = (work < thr).astype(np.uint8)

    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    # Median height of interior (non-border-spanning) glyphs so a real '1' on a tight
    # crop (same height as neighbors) is NEVER confused with a full-height border wire!
    interior_hs = [
        int(st[cid, cv2.CC_STAT_HEIGHT])
        for cid in range(1, n_l)
        if int(st[cid, cv2.CC_STAT_AREA]) >= 12
        and int(st[cid, cv2.CC_STAT_LEFT]) > 1
        and (int(st[cid, cv2.CC_STAT_LEFT]) + int(st[cid, cv2.CC_STAT_WIDTH])) < (w - 1)
    ]
    med_interior_h = float(np.median(interior_hs)) if interior_hs else float(h)

    erase = np.zeros((h, w), dtype=np.bool_)
    top_cut = int(round(0.36 * h))
    bot_cut = int(round(0.64 * h))
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        touch_t = y <= 1
        touch_b = (y + hc) >= (h - 1)
        touch_l = x <= 1
        touch_r = (x + wc) >= (w - 1)

        if (touch_t or touch_b) and wc >= max(12, int(0.55 * w)) and hc <= max(4, int(0.24 * h)):
            erase |= lbl == cid
        elif touch_t and not touch_b and (y + hc) <= top_cut and hc <= max(8, int(0.36 * h)):
            erase |= lbl == cid
        elif touch_b and not touch_t and y >= bot_cut and hc <= max(14, int(0.36 * h)):
            erase |= lbl == cid
        elif (touch_l or touch_r) and wc <= (4 if stripped_any_row else 3) and hc >= int(0.55 * h):
            erase |= lbl == cid
        elif (
            (x == 0 or (x + wc) == w)
            and y == 0
            and (y + hc) == h
            and wc <= max(6, int(0.15 * h))
            and hc >= int(round(1.22 * med_interior_h))
            and w >= int(1.6 * h)
        ):
            erase |= lbl == cid
        elif (touch_l or touch_r) and area < 24 and hc < int(0.35 * h):
            erase |= lbl == cid

    out = work.copy()
    rem = int(np.count_nonzero((bw > 0) & (~erase)))
    if rem >= 12:
        surv = ((bw > 0) & (~erase)).astype(np.uint8)
        k3 = np.ones((3, 3), dtype=np.uint8)
        surv_dil = cv2.dilate(surv, k3) > 0
        er_dil = cv2.dilate(erase.astype(np.uint8), k3) > 0
        out[erase | (er_dil & (~surv_dil))] = paper

    return out


# ---------------------------------------------------------------------------
# 2. Smooth-Grayscale CC + Column-Top Subscript Segmentation
# ---------------------------------------------------------------------------

def segment_prefix_and_subscript(
    crop_gray: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Detect lowered-subscript RefDes geometry (`R₅₇`, `C₇₅`, `C₁₀₀`, `R₆₁`, `Q₁₆`)
    in an upright horizontal-reading crop and synthesize 4 smooth-grayscale BGR views:
      - `orig_bgr`: isolated prefix + subscript region (trailing values & borders stripped)
      - `comb_bgr`: prefix + lifted/scaled subscript aligned on shared baseline
      - `pref_bgr`: prefix glyph(s) alone
      - `sub_bgr`:  subscript digit(s) alone (breaks BiLSTM lowercase-word bias!)

    Returns `None` if the crop does NOT exhibit lowered subscript geometry (acting
    as a high-precision geometric filter against ordinary full-height labels/values).
    """
    clean = strip_crop_borders_smooth(crop_gray)
    if clean is None or clean.size == 0:
        return None
    ch_in, cw_in = clean.shape[:2]
    if ch_in < 10 or cw_in < 10:
        return None

    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    bw = (clean < thr).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    ccs: List[Tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 5 or max(wc, hc) < 3:
            continue
        ccs.append((x, y, wc, hc, area, cid))
    if not ccs:
        return None
    ccs.sort(key=lambda c: c[0])

    y_min = min(c[1] for c in ccs)
    y_max = max(c[1] + c[3] for c in ccs)
    H_line = max(1, y_max - y_min)
    if H_line < 10:
        return None

    tall_top_lim = y_min + max(3, int(round(0.22 * H_line)))
    start_idx = 0
    while start_idx < len(ccs) and ccs[start_idx][3] < 0.42 * H_line and ccs[start_idx][4] < 16:
        start_idx += 1
    if start_idx >= len(ccs):
        return None

    px0, py0, pw0, ph0, _, pcid0 = ccs[start_idx]
    if py0 > tall_top_lim or ph0 < 0.48 * H_line:
        return None

    prefix_mask = np.zeros_like(bw)
    sub_mask = np.zeros_like(bw)
    sub_first_y0: Optional[int] = None
    sub_first_h: Optional[int] = None
    did_touch_split = False

    # Case A: Leading CC is wide enough to contain prefix touching first subscript digit
    # (e.g. Pioneer C100, C69, R67, R61 where C's curve or R's foot touches the first digit)
    if pw0 >= 0.78 * ph0:
        cmask = lbl == pcid0
        sub_bw_c = cmask[py0 : py0 + ph0, px0 : px0 + pw0]
        tall_t = max(3, int(round(ph0 * 0.22)))
        min_px = max(4, int(round(0.40 * ph0)))
        split_rel = -1
        for rx in range(min_px, pw0 - 3):
            rows = np.nonzero(sub_bw_c[:, rx])[0]
            if rows.size == 0 or int(rows[0]) >= tall_t:
                right_tops = [
                    int(np.nonzero(sub_bw_c[:, xx])[0][0])
                    for xx in range(rx, pw0)
                    if np.any(sub_bw_c[:, xx])
                ]
                if len(right_tops) >= 4 and min(right_tops) >= tall_t:
                    split_rel = rx
                    break
        if split_rel != -1:
            # Skip low bottom-bridge columns right at the join (e.g. C's bottom serif touching '100')
            sub_col_start = split_rel
            while sub_col_start < pw0 - 3:
                rows_s = np.nonzero(sub_bw_c[:, sub_col_start])[0]
                if rows_s.size == 0 or (
                    int(rows_s[0]) >= int(round(0.65 * ph0))
                    and (int(rows_s[-1]) - int(rows_s[0]) + 1) <= max(4, int(round(0.22 * ph0)))
                ):
                    sub_col_start += 1
                else:
                    break
            prefix_mask[py0 : py0 + ph0, px0 : px0 + split_rel] = sub_bw_c[:, :split_rel].astype(np.uint8)
            sub_mask[py0 : py0 + ph0, px0 + sub_col_start : px0 + pw0] = sub_bw_c[:, sub_col_start:].astype(np.uint8)
            sy_tmp = np.nonzero(sub_mask)[0]
            if sy_tmp.size >= 8:
                sub_first_y0 = int(sy_tmp.min())
                sub_first_h = int(sy_tmp.max()) - sub_first_y0 + 1
                did_touch_split = True

    if did_touch_split:
        rest_ccs = ccs[start_idx + 1 :]
    else:
        prefix_mask[lbl == pcid0] = 1
        rest_ccs = ccs[start_idx + 1 :]
        # Support 2-letter prefixes (`VR`, `TC`, `VC`, `IC`, `ZD`, `TR`, `CR`) before lowered subscripts
        if len(rest_ccs) >= 2:
            c2 = rest_ccs[0]
            if (
                c2[1] <= tall_top_lim
                and c2[3] >= 0.72 * ph0
                and (c2[0] - (px0 + pw0)) <= max(6, int(0.45 * ph0))
            ):
                c3 = rest_ccs[1]
                if c3[1] >= py0 + max(2, int(round(0.18 * ph0))) and c3[3] <= 0.82 * ph0:
                    prefix_mask[lbl == c2[5]] = 1
                    rest_ccs = rest_ccs[1:]

    sub_ccs_used = 1 if did_touch_split else 0
    last_x1 = (
        int(np.nonzero(sub_mask)[1].max()) + 1
        if did_touch_split
        else int(np.nonzero(prefix_mask)[1].max()) + 1
    )
    sub_top_min = py0 + max(2, int(round(0.16 * ph0)))

    for cx, cy, cw_c, ch_c, carea, ccid in rest_ccs:
        gap_x = cx - last_x1
        # Wide whitespace gap after subscript digits started -> trailing value or neighboring token
        if sub_ccs_used > 0 and gap_x > max(6, int(round(0.28 * ph0))):
            break
        if gap_x > max(12, int(round(0.85 * ph0))):
            break
        # Full-height CC -> trailing nominal value (e.g. 'R61 1.1K', 'C100 5', 'C69 4')
        if cy < sub_top_min and ch_c >= 0.75 * ph0:
            break
        # Upward baseline jump + taller glyph after subscript started -> trailing value (e.g. 'C50 10', 'R56 15')
        if sub_ccs_used > 0 and sub_first_y0 is not None and sub_first_h is not None:
            if (cy <= sub_first_y0 - max(4, int(round(0.14 * ph0)))) and (ch_c >= sub_first_h * 1.08):
                break
        # Clipped stray edge fragment at far-right border
        if (
            sub_ccs_used > 0
            and sub_first_h is not None
            and (cx + cw_c >= cw_in - 1)
            and gap_x >= max(4, int(round(0.20 * ph0)))
            and ch_c < sub_first_h * 0.80
        ):
            break
        if ch_c < 4 and cw_c < 4 and carea < 9:
            continue
        is_lowered = (cy >= sub_top_min) and (ch_c <= 0.85 * ph0 or (cy + ch_c) > py0 + ph0 + 1)
        if not is_lowered:
            break
        sub_mask[lbl == ccid] = 1
        if sub_first_y0 is None:
            sub_first_y0 = cy
            sub_first_h = ch_c
        sub_ccs_used += 1
        last_x1 = max(last_x1, cx + cw_c)

    if sub_ccs_used == 0 or not np.any(sub_mask):
        return None

    k3 = np.ones((3, 3), dtype=np.uint8)

    def _extract_smooth_patch(mask_u8: np.ndarray, other_u8: np.ndarray) -> Tuple[np.ndarray, int, int]:
        ys, xs = np.nonzero(mask_u8)
        y0_m, y1_m = int(ys.min()), int(ys.max()) + 1
        x0_m, x1_m = int(xs.min()), int(xs.max()) + 1
        dil = cv2.dilate(mask_u8, k3) > 0
        keep = dil & (other_u8 == 0)
        by0, by1 = max(0, y0_m - 1), min(ch_in, y1_m + 1)
        bx0, bx1 = max(0, x0_m - 1), min(cw_in, x1_m + 1)
        patch = np.full((by1 - by0, bx1 - bx0), paper, dtype=np.uint8)
        ksub = keep[by0:by1, bx0:bx1]
        patch[ksub] = clean[by0:by1, bx0:bx1][ksub]
        return patch, (y1_m - y0_m), (x1_m - x0_m)

    p_patch, p_hc, _ = _extract_smooth_patch(prefix_mask, sub_mask)
    s_patch, s_hc, s_wc = _extract_smooth_patch(sub_mask, prefix_mask)
    both_mask = np.clip(prefix_mask + sub_mask, 0, 1).astype(np.uint8)
    orig_patch, _, _ = _extract_smooth_patch(both_mask, np.zeros_like(both_mask))
    if p_hc < 8 or s_hc < 4 or s_wc < 3:
        return None

    # View A: Clean original prefix + subscript (border junk & trailing value stripped)
    sc_o = 34.0 / float(max(1, orig_patch.shape[0]))
    orig_res = cv2.resize(
        orig_patch,
        (max(8, int(round(orig_patch.shape[1] * sc_o))), 34),
        interpolation=cv2.INTER_CUBIC,
    )
    orig_im = cv2.copyMakeBorder(orig_res, 7, 7, 14, 14, cv2.BORDER_CONSTANT, value=paper)

    # View B: Combined prefix + lifted/scaled subscript aligned on shared baseline
    t_ph, t_sh = 34, 31
    t_pw = max(6, int(round(p_patch.shape[1] * (t_ph / float(max(1, p_patch.shape[0]))))))
    t_sw = max(6, int(round(s_patch.shape[1] * (t_sh / float(max(1, s_patch.shape[0]))))))
    p_res = cv2.resize(p_patch, (t_pw, t_ph), interpolation=cv2.INTER_CUBIC)
    s_res = cv2.resize(s_patch, (t_sw, t_sh), interpolation=cv2.INTER_CUBIC)
    gap = max(3, int(round(0.10 * t_ph)))
    comb = np.full((t_ph + 14, t_pw + gap + t_sw + 28), paper, dtype=np.uint8)
    comb[7 : 7 + t_ph, 14 : 14 + t_pw] = p_res
    comb[7 + (t_ph - t_sh) : 7 + t_ph, 14 + t_pw + gap : 14 + t_pw + gap + t_sw] = s_res

    # View C: Prefix alone + Subscript digits alone (h=30 balances bold 2-3 digit subscripts!)
    pref_im = cv2.copyMakeBorder(p_res, 7, 7, 16, 16, cv2.BORDER_CONSTANT, value=paper)
    t_sub_only = 30
    t_sw_only = max(8, int(round(s_patch.shape[1] * (t_sub_only / float(max(1, s_patch.shape[0]))))))
    s_only_res = cv2.resize(s_patch, (t_sw_only, t_sub_only), interpolation=cv2.INTER_CUBIC)
    sub_im = cv2.copyMakeBorder(s_only_res, 9, 9, 16, 16, cv2.BORDER_CONSTANT, value=paper)

    sub_aspect = float(s_wc) / float(max(1, s_hc))
    return (
        cv2.cvtColor(orig_im, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(comb, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(pref_im, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sub_im, cv2.COLOR_GRAY2BGR),
        sub_aspect,
    )


def prepare_plain_refdes_view(crop_gray: np.ndarray) -> Optional[np.ndarray]:
    """Border-stripped smooth grayscale crop for non-subscript or full-height RefDes."""
    clean = strip_crop_borders_smooth(crop_gray)
    if clean is None or clean.size == 0:
        return None
    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    ys, xs = np.nonzero(clean < thr)
    if ys.size < 10:
        return None
    tight = clean[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    if tight.shape[0] < 6 or tight.shape[1] < 6:
        return None
    sc = 34.0 / float(max(1, tight.shape[0]))
    res = cv2.resize(
        tight,
        (max(8, int(round(tight.shape[1] * sc))), 34),
        interpolation=cv2.INTER_CUBIC,
    )
    padded = cv2.copyMakeBorder(res, 7, 7, 14, 14, cv2.BORDER_CONSTANT, value=paper)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# 3. Position-Aware Constrained CTC Decode & Pure electronics_ocr Multi-View Ensemble
# ---------------------------------------------------------------------------


def _first_run_exact_prefix_prob(
    prob_tv: np.ndarray,
    pref_ch: str,
    c2i: Dict[str, int],
    blank_idx: int = 0,
) -> float:
    """Return peak probability of `pref_ch` inside the first non-blank CTC run."""
    ci = c2i.get(pref_ch.upper())
    if ci is None or ci >= prob_tv.shape[1]:
        return 0.0
    nonblank = np.nonzero(1.0 - prob_tv[:, blank_idx] >= 0.35)[0]
    if nonblank.size == 0:
        return 0.0
    t0 = int(nonblank[0])
    t1 = t0
    while t1 + 1 < prob_tv.shape[0] and (1.0 - float(prob_tv[t1 + 1, blank_idx])) >= 0.35:
        t1 += 1
    return float(np.max(prob_tv[t0 : t1 + 1, ci]))


def _decode_electronics_full_view(
    prob_tv: Optional[np.ndarray],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    strict_exact_prefix_min: float = 0.0,
    blank_idx: int = 0,
) -> Tuple[Optional[str], float]:
    """
    Decode a full RefDes view from `electronics_ocr` `(T, V)` CTC probabilities:
    prefers native greedy grammar decoding (`_validate_and_decode_refdes`) and
    falls back to constrained alias-aware CTC (`decode_full_refdes_ctc`).
    """
    if prob_tv is None:
        return None, 0.0
    from .electronics_ocr import _validate_and_decode_refdes

    cand, sc = _validate_and_decode_refdes(
        prob_tv,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        blank_idx=blank_idx,
    )
    if cand and sc > 0.0:
        if strict_exact_prefix_min > 0.0:
            exact_p = _first_run_exact_prefix_prob(prob_tv, cand[0], c2i, blank_idx=blank_idx)
            if exact_p < strict_exact_prefix_min:
                cand, sc = None, 0.0
        if cand:
            return cand, float(sc)

    return decode_full_refdes_ctc(
        prob_tv,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
    )


def _build_score_matrix(
    prob_tv: np.ndarray,
    weights_dict: Dict[str, List[Tuple[str, float]]],
    keys: Sequence[str],
    c2i: Dict[str, int],
) -> np.ndarray:
    T = prob_tv.shape[0]
    out = np.zeros((T, len(keys)), dtype=np.float32)
    for ki, k in enumerate(keys):
        acc = np.zeros(T, dtype=np.float32)
        for ch, wt in weights_dict.get(k, ()):
            ci = c2i.get(ch)
            if ci is not None and ci < prob_tv.shape[1]:
                acc += wt * prob_tv[:, ci]
        out[:, ki] = acc
    return out


def _extract_nonblank_runs(
    prob_tv: np.ndarray,
    nonblank_thr: float = 0.40,
    symbol_scores: Optional[np.ndarray] = None,
) -> List[List[int]]:
    """
    Segment `(T, V)` CTC probabilities into distinct character peaks separated by
    genuine blank valleys (`1 - P(blank) < nonblank_thr`).

    NEVER splits oscillating frames of the SAME physical character (e.g. `s`->`5`,
    `g`->`9`, `?`->`7`, `O`->`0`) into duplicate digits (`R54->R554`, `C92->C992`,
    `R57->R577`)! Only splits adjacent non-blank frames without a blank between
    them when BOTH frames are sharply peaked (`>= 0.72` on `symbol_scores` or raw
    argmax) AND map to strictly DIFFERENT target symbols.
    """
    T = prob_tv.shape[0]
    p_nonblank = 1.0 - prob_tv[:, 0]
    top_idx = np.argmax(prob_tv, axis=1)
    sym_top = np.argmax(symbol_scores, axis=1) if symbol_scores is not None else None
    sym_max = np.max(symbol_scores, axis=1) if symbol_scores is not None else None

    runs: List[List[int]] = []
    cur: List[int] = []
    for t in range(T):
        if p_nonblank[t] >= nonblank_thr:
            should_split = False
            if cur:
                prev_t = cur[-1]
                if sym_top is not None and sym_max is not None:
                    # Only split adjacent non-blank frames if they map to DIFFERENT digits/prefixes
                    # with very high confidence on both sides (never split same-digit aliases!)
                    if (
                        int(sym_top[t]) != int(sym_top[prev_t])
                        and float(sym_max[t]) >= 0.72
                        and float(sym_max[prev_t]) >= 0.72
                    ):
                        should_split = True
                else:
                    if (
                        int(top_idx[t]) != int(top_idx[prev_t])
                        and float(prob_tv[t, int(top_idx[t])]) >= 0.78
                        and float(prob_tv[prev_t, int(top_idx[prev_t])]) >= 0.78
                    ):
                        should_split = True
            if should_split:
                runs.append(cur)
                cur = [t]
            else:
                cur.append(t)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    return runs


def decode_full_refdes_ctc(
    prob_tv: np.ndarray,
    vocab: Sequence[str],
    c2i: Dict[str, int],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    strict_exact_prefix_min: float = 0.0,
) -> Tuple[Optional[str], float]:
    """Decode `PREFIX + 1..3 DIGITS` from a full RefDes crop's `(T, V)` CTC probabilities."""
    p_nonblank = 1.0 - prob_tv[:, 0]
    top_idx = np.argmax(prob_tv, axis=1)
    prefixes = list(allowed_prefixes) if allowed_prefixes else ["R", "C", "Q", "D", "L", "T", "V", "U", "J", "I", "Z"]
    digits = list("0123456789")

    ps = _build_score_matrix(prob_tv, _PREFIX_WEIGHTS, prefixes, c2i)
    ds = _build_score_matrix(prob_tv, _DIGIT_WEIGHTS, digits, c2i)

    # Combine prefix & digit score columns for alias-safe nonblank splitting
    runs = _extract_nonblank_runs(prob_tv, nonblank_thr=0.40, symbol_scores=ds)
    clean_runs: List[List[int]] = []
    for r in runs:
        peak_t = r[int(np.argmax(p_nonblank[r]))]
        top_ch = vocab[int(top_idx[peak_t])]
        if top_ch in _PUNCT_SKIP and float(np.max(ds[r])) < 0.25 and float(np.max(ps[r])) < 0.25:
            continue
        clean_runs.append(r)

    if len(clean_runs) < 2 or len(clean_runs) > 5:
        return None, 0.0

    p0 = np.max(ps[clean_runs[0]], axis=0)
    pi = int(np.argmax(p0))
    psc = float(p0[pi])
    if psc < 0.38:
        return None, 0.0
    pref = prefixes[pi]
    if strict_exact_prefix_min > 0.0:
        exact_ci = c2i.get(pref)
        exact_p = float(np.max(prob_tv[clean_runs[0], exact_ci])) if exact_ci is not None else 0.0
        if exact_p < strict_exact_prefix_min:
            return None, 0.0
    dig_start = 1

    # Check 2-letter prefixes (`VR`, `TC`, `VC`, `IC`, `ZD`, `TR`, `CR`)
    if len(clean_runs) >= 3:
        r1 = clean_runs[1]
        raw1 = vocab[int(top_idx[r1[int(np.argmax(p_nonblank[r1]))]])].upper()
        c2_idx = c2i.get(raw1)
        if (
            (pref + raw1) in _TWO_LETTER_PREFIXES
            and c2_idx is not None
            and float(np.max(prob_tv[r1, c2_idx])) > float(np.max(ds[r1]))
        ):
            pref = pref + raw1
            dig_start = 2

    if valid_full_prefixes is not None and pref not in valid_full_prefixes:
        return None, 0.0

    d_chars: List[str] = []
    d_confs: List[float] = []
    for r in clean_runs[dig_start:]:
        dv = np.max(ds[r], axis=0)
        di = int(np.argmax(dv))
        dsc = float(dv[di])
        if dsc < 0.18:
            return None, 0.0
        d_chars.append(digits[di])
        d_confs.append(min(1.0, dsc))

    if not d_chars or len(d_chars) > 3 or d_chars[0] == "0":
        return None, 0.0
    return f"{pref}{''.join(d_chars)}", float(np.mean([min(1.0, psc)] + d_confs))


def decode_prefix_only_ctc(
    prob_tv: np.ndarray,
    c2i: Dict[str, int],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    strict_exact_prefix_min: float = 0.0,
) -> Tuple[Optional[str], float]:
    prefixes = list(allowed_prefixes) if allowed_prefixes else ["R", "C", "Q", "D", "L", "T", "V", "U", "J", "I", "Z"]
    ps = _build_score_matrix(prob_tv, _PREFIX_WEIGHTS, prefixes, c2i)
    runs = _extract_nonblank_runs(prob_tv, nonblank_thr=0.40, symbol_scores=ps)
    if not runs or len(runs) > 2:
        return None, 0.0

    chars: List[str] = []
    confs: List[float] = []
    for r in runs:
        pv = np.max(ps[r], axis=0)
        pi = int(np.argmax(pv))
        psc = float(pv[pi])
        if psc < 0.35:
            return None, 0.0
        pref_ch = prefixes[pi]
        if strict_exact_prefix_min > 0.0:
            exact_ci = c2i.get(pref_ch)
            exact_p = float(np.max(prob_tv[r, exact_ci])) if exact_ci is not None else 0.0
            if exact_p < strict_exact_prefix_min:
                return None, 0.0
        chars.append(pref_ch)
        confs.append(min(1.0, psc))

    pstr = "".join(chars)
    if len(pstr) == 2 and pstr not in _TWO_LETTER_PREFIXES:
        idx_b = int(np.argmax(confs))
        pstr = chars[idx_b]
        conf = confs[idx_b]
    else:
        conf = float(np.mean(confs))

    if valid_full_prefixes is not None and pstr not in valid_full_prefixes:
        return None, 0.0
    return pstr, conf


def decode_digits_only_ctc(
    prob_tv: np.ndarray,
    vocab: Sequence[str],
    c2i: Dict[str, int],
) -> Tuple[Optional[str], float]:
    p_nonblank = 1.0 - prob_tv[:, 0]
    top_idx = np.argmax(prob_tv, axis=1)
    digits = list("0123456789")
    ds = _build_score_matrix(prob_tv, _DIGIT_WEIGHTS, digits, c2i)
    runs = _extract_nonblank_runs(prob_tv, nonblank_thr=0.40, symbol_scores=ds)

    out_d: List[str] = []
    out_c: List[float] = []
    for r in runs:
        peak_t = r[int(np.argmax(p_nonblank[r]))]
        top_ch = vocab[int(top_idx[peak_t])]
        dv = np.max(ds[r], axis=0)
        di = int(np.argmax(dv))
        dsc = float(dv[di])
        if top_ch in _PUNCT_SKIP and dsc < 0.25:
            continue
        if dsc < 0.16:
            return None, 0.0
        out_d.append(digits[di])
        out_c.append(min(1.0, dsc))

    if not out_d or len(out_d) > 3 or out_d[0] == "0":
        return None, 0.0
    return "".join(out_d), float(np.mean(out_c))


def decode_refdes_3view_ensemble(
    prob_orig: np.ndarray,
    prob_comb: np.ndarray,
    prob_pref: np.ndarray,
    prob_sub: np.ndarray,
    vocab: Sequence[str],
    c2i: Dict[str, int],
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    sub_aspect: float = 0.0,
    strict_exact_prefix_min: float = 0.0,
    elec_vote: Optional[Tuple[Optional[str], float]] = None,
) -> Tuple[Optional[str], float]:
    """
    Combine 3 complementary RapidOCR views (`ORIG`, `COMB`, `SPLIT = pref + sub_digits`)
    plus an optional 4th high-precision vote from the dedicated vintage `electronics_ocr`
    CRNN (`elec_vote`) with weighted agreement voting + width-aware truncation guard so
    both crisp original strokes (`R57`, `R71`) and pure-numeric readings (`R61`, `R123`,
    `C50`, `R56`, `C75`, `C107`, `R11`) win cleanly.
    """
    o_cand, o_sc = decode_full_refdes_ctc(
        prob_orig,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
    )
    c_cand, c_sc = decode_full_refdes_ctc(
        prob_comb,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
    )
    p_cand, p_sc = decode_prefix_only_ctc(
        prob_pref,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
    )
    d_cand, d_sc = decode_digits_only_ctc(prob_sub, vocab, c2i)
    sp_cand = f"{p_cand}{d_cand}" if (p_cand and d_cand) else None
    sp_sc = 0.5 * (p_sc + d_sc) if sp_cand else 0.0

    vote_scores: Dict[str, float] = {}
    vote_counts: Dict[str, int] = {}
    best_single: Dict[str, float] = {}

    raw_cands: List[Tuple[Optional[str], float, float]] = [
        (o_cand, o_sc, 1.04),
        (c_cand, c_sc, 1.00),
        (sp_cand, sp_sc, 1.02),
    ]
    if elec_vote is not None:
        e_cand, e_sc = elec_vote
        if e_cand and e_sc >= 0.45:
            raw_cands.append((e_cand, float(e_sc), 1.38))
    has_multi_digit = any(
        c is not None and len(re.sub(r"^[A-Z]+", "", c)) >= 2 for c, sc, _ in raw_cands if sc > 0.0
    )

    for cand, sc, wt in raw_cands:
        if not cand or sc <= 0.0:
            continue
        n_dig = len(re.sub(r"^[A-Z]+", "", cand))
        eff_wt = wt
        # When the subscript ink is physically 2+ digits wide (`sub_aspect >= 0.85`)
        # and another view decoded 2+ digits, penalize 1-digit truncations (`Rs6->R5`, `Res->R6`)!
        if n_dig == 1 and sub_aspect >= 0.85 and has_multi_digit:
            eff_wt *= 0.68
        vote_scores[cand] = vote_scores.get(cand, 0.0) + eff_wt * sc
        vote_counts[cand] = vote_counts.get(cand, 0) + 1
        best_single[cand] = max(best_single.get(cand, 0.0), sc)

    if not vote_scores:
        return None, 0.0

    # Mild bonus when 2+ views agree on the exact RefDes
    for cand, cnt in vote_counts.items():
        if cnt >= 2:
            vote_scores[cand] += 0.22 * (cnt - 1)

    winner = max(vote_scores.items(), key=lambda kv: (kv[1], best_single.get(kv[0], 0.0)))[0]
    w_cnt = vote_counts[winner]
    eff_conf = min(0.99, best_single[winner] + (0.04 if w_cnt >= 2 else 0.0))
    return winner, float(eff_conf)


def decode_refdes_multiview_electronics(
    prob_orig: Optional[np.ndarray],
    prob_comb: Optional[np.ndarray],
    prob_pref: Optional[np.ndarray],
    prob_sub: Optional[np.ndarray],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    *,
    prob_raw: Optional[np.ndarray] = None,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    sub_aspect: float = 0.0,
    strict_exact_prefix_min: float = 0.0,
    blank_idx: int = 0,
) -> Tuple[Optional[str], float]:
    """
    Pure `electronics_ocr` multi-view ensemble combining:
      - `ORIG`: isolated prefix + natural lowered subscript (native training domain)
      - `RAW`:  smooth border-stripped unsegmented crop (guards against CC over-splitting)
      - `COMB`: lifted/scaled subscript aligned on shared baseline
      - `SPLIT`: CC-split prefix-only + subscript-digits-only views
    Zero RapidOCR dependencies.
    """
    o_cand, o_sc = _decode_electronics_full_view(
        prob_orig,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
        blank_idx=blank_idx,
    )
    r_cand, r_sc = _decode_electronics_full_view(
        prob_raw,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
        blank_idx=blank_idx,
    )
    c_cand, c_sc = _decode_electronics_full_view(
        prob_comb,
        vocab,
        c2i,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        strict_exact_prefix_min=strict_exact_prefix_min,
        blank_idx=blank_idx,
    )
    p_cand, p_sc = (
        decode_prefix_only_ctc(
            prob_pref,
            c2i,
            allowed_prefixes=allowed_prefixes,
            valid_full_prefixes=valid_full_prefixes,
            strict_exact_prefix_min=strict_exact_prefix_min,
        )
        if prob_pref is not None
        else (None, 0.0)
    )
    d_cand, d_sc = (
        decode_digits_only_ctc(prob_sub, vocab, c2i)
        if prob_sub is not None
        else (None, 0.0)
    )
    sp_cand = f"{p_cand}{d_cand}" if (p_cand and d_cand) else None
    sp_sc = 0.5 * (p_sc + d_sc) if sp_cand else 0.0

    raw_cands: List[Tuple[Optional[str], float, float]] = [
        (o_cand, o_sc, 1.32),
        (r_cand, r_sc, 1.18),
        (c_cand, c_sc, 1.04),
        (sp_cand, sp_sc, 1.00),
    ]

    has_multi_digit = any(
        c is not None and len(re.sub(r"^[A-Z]+", "", c)) >= 2 for c, sc, _ in raw_cands if sc > 0.0
    )

    vote_scores: Dict[str, float] = {}
    vote_counts: Dict[str, int] = {}
    best_single: Dict[str, float] = {}
    for cand, sc, wt in raw_cands:
        if not cand or sc <= 0.0:
            continue
        n_dig = len(re.sub(r"^[A-Z]+", "", cand))
        eff_wt = wt
        if n_dig == 1 and sub_aspect >= 0.85 and has_multi_digit:
            eff_wt *= 0.68
        vote_scores[cand] = vote_scores.get(cand, 0.0) + eff_wt * sc
        vote_counts[cand] = vote_counts.get(cand, 0) + 1
        best_single[cand] = max(best_single.get(cand, 0.0), sc)

    if not vote_scores:
        return None, 0.0

    for cand, cnt in vote_counts.items():
        if cnt >= 2:
            vote_scores[cand] += 0.22 * (cnt - 1)

    winner = max(vote_scores.items(), key=lambda kv: (kv[1], best_single.get(kv[0], 0.0)))[0]
    w_cnt = vote_counts[winner]
    eff_conf = min(0.99, best_single[winner] + (0.04 if w_cnt >= 2 else 0.0))
    return winner, float(eff_conf)


def decode_subscript_crop(
    crop_gray: np.ndarray,
    *,
    allowed_prefixes: Optional[Sequence[str]] = None,
    valid_full_prefixes: Optional[Set[str]] = None,
    strict_exact_prefix_min: float = 0.0,
    include_raw_view: bool = True,
    weights_path: Optional[Any] = None,
) -> Tuple[Optional[str], float]:
    """
    Decode a single RefDes grayscale crop using a 100% RapidOCR-free
    `electronics_ocr` multi-view ensemble (raw border-stripped + smooth
    isolated subscript + lifted baseline + CC-split prefix/subscript views).
    """
    from .electronics_ocr import _infer_probs_batched, is_electronics_ocr_available

    if crop_gray is None or not isinstance(crop_gray, np.ndarray) or crop_gray.size == 0:
        return None, 0.0
    if not is_electronics_ocr_available(weights_path=weights_path):
        return None, 0.0

    g = cv2.cvtColor(crop_gray, cv2.COLOR_BGR2GRAY) if crop_gray.ndim == 3 else crop_gray
    seg = segment_prefix_and_subscript(g)
    pv = prepare_plain_refdes_view(g) if include_raw_view else None

    if seg is None:
        if pv is None:
            return None, 0.0
        probs, meta = _infer_probs_batched(
            [cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY)],
            weights_path=weights_path,
            strip_borders=False,
        )
        if meta is None or not probs or probs[0] is None:
            return None, 0.0
        return _decode_electronics_full_view(
            probs[0],
            meta["vocab"],
            meta["c2i"],
            allowed_prefixes=allowed_prefixes,
            valid_full_prefixes=valid_full_prefixes,
            strict_exact_prefix_min=strict_exact_prefix_min,
            blank_idx=int(meta.get("blank_idx", 0)),
        )

    o_im, c_im, p_im, s_im, sub_aspect = seg
    batch: List[np.ndarray] = [
        cv2.cvtColor(o_im, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(c_im, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(p_im, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(s_im, cv2.COLOR_BGR2GRAY),
    ]
    has_raw = pv is not None
    if has_raw and pv is not None:
        batch.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))

    probs, meta = _infer_probs_batched(batch, weights_path=weights_path, strip_borders=False)
    if meta is None or len(probs) < 4:
        return None, 0.0

    return decode_refdes_multiview_electronics(
        probs[0],
        probs[1],
        probs[2],
        probs[3],
        meta["vocab"],
        meta["c2i"],
        prob_raw=probs[4] if (has_raw and len(probs) > 4) else None,
        allowed_prefixes=allowed_prefixes,
        valid_full_prefixes=valid_full_prefixes,
        sub_aspect=sub_aspect,
        strict_exact_prefix_min=strict_exact_prefix_min,
        blank_idx=int(meta.get("blank_idx", 0)),
    )


# ---------------------------------------------------------------------------
# 4. Pass A: Rescue Garbled Subscript Tokens (in extract_ocr_tokens / local OCR)
# ---------------------------------------------------------------------------

def _is_garbled_refdes_candidate(tok: AnnotatedTextToken) -> bool:
    raw = (tok.raw_text or tok.text or "").strip()
    if not raw or len(raw) < 2 or len(raw) > 16:
        return False
    bw, bh = tok.bbox[2], tok.bbox[3]
    if min(bw, bh) < 10 or max(bw, bh) > 260:
        return False
    if tok.role == "refdes":
        # Only re-check refdes whose raw_text had trailing '!' or non-repaired lowercase noise
        # (Never clobber already-clean 'R6s->R65' 2-digit repairs!)
        if raw.endswith("!"):
            return True
        return bool(_RE_SUSPICIOUS_RAW_REFDES.fullmatch(raw)) and len(re.sub(r"[^0-9]", "", tok.text)) < 2
    if tok.role == "value":
        # Combined vintage 'RefDes + Value' boxes (e.g. 'C₇₇ 4.7/25', 'R₆₃ 75K', 'C₄₃ 100/25',
        # 'R₇₁ 11K', 'C₁₀₀ 56P') where CRNN read the full-height value cleanly while dropping or
        # garbling the leading lowered-subscript RefDes!
        long_side = max(bw, bh)
        short_side = max(1, min(bw, bh))
        return long_side >= 58 and (long_side / float(short_side)) >= 1.75
    if tok.role != "other":
        return False
    if raw[0] not in _CAND_FIRST_CHARS:
        return False
    if _RE_NOT_REFDES_CAND.fullmatch(raw):
        return False
    # Reject multi-word English prose phrases
    if len(raw.split()) >= 3:
        return False
    return True


def _has_overlapping_refdes_token(
    tok: AnnotatedTextToken,
    ref_tokens: Sequence[AnnotatedTextToken],
) -> bool:
    tx, ty, tw, th = tok.bbox
    ta = float(max(1, tw * th))
    for rt in ref_tokens:
        rx, ry, rw, rh = rt.bbox
        ix0, iy0 = max(tx, rx), max(ty, ry)
        ix1, iy1 = min(tx + tw, rx + rw), min(ty + th, ry + rh)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / max(1.0, min(ta, float(max(1, rw * rh)))) >= 0.45:
                return True
    return False


def rescue_subscript_refdes_tokens(
    gray: np.ndarray,
    tokens: List[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    eng: Optional[Any] = None,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    classify_cat_fn: Optional[Callable[[AnnotatedTextToken], str]] = None,
    min_conf: float = 0.56,
) -> int:
    """
    100% RapidOCR-free in-place batched rescue of garbled vintage subscript RefDes tokens
    powered exclusively by `electronics_ocr` multi-view ensemble across:
      1. `role="other"` garbled subscripts (`RsT->R57`, `Cns->C75`, `Cso->C50`, `Rs1->R61`, `Rn!->R71`)
      2. Truncated/noisy `role="refdes"` (`R12!->R121`) and lowered-subscript verification
      3. Combined `RefDes + Value` boxes (`C₇₇ 4.7/25`, `R₆₃ 75K`, `C₄₃ 100/25`, `R₇₁ 11K`)
         where initial OCR emitted only the `value` token and dropped the leading subscript RefDes
         (appends a new `refdes` token WITHOUT disturbing the existing `value` token!).

    Returns the number of tokens rescued / appended.
    """
    _ = eng  # Kept in signature for API backwards compatibility; pure electronics_ocr is used.
    from .electronics_ocr import (
        _infer_probs_batched as _elec_infer_probs_batched,
        _validate_and_decode_refdes as _elec_decode_refdes,
        is_electronics_ocr_available,
    )

    if gray is None or gray.size == 0 or not tokens or not is_electronics_ocr_available():
        return 0

    if classify_fn is None or classify_cat_fn is None:
        from .ocr_annotator import classify_text_token, classify_token_category

        classify_fn = classify_fn or classify_text_token
        classify_cat_fn = classify_cat_fn or classify_token_category

    src_gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == src_gray.shape[:2]:
        b_c = bgr[:, :, 0].astype(np.int16)
        g_c = bgr[:, :, 1].astype(np.int16)
        r_c = bgr[:, :, 2].astype(np.int16)
        red_hi = (((r_c - g_c) >= 18) & (r_c >= 95)) | (((r_c - b_c) >= 22) & (r_c >= 135) & (g_c >= 85))
        dark_ink = (r_c < 115) & (g_c < 115) & (b_c < 115)
        if np.any(red_hi & (~dark_ink)):
            src_gray = src_gray.copy()
            src_gray[red_hi & (~dark_ink)] = 255

    H, W = src_gray.shape[:2]
    existing_refs = [t for t in tokens if t.role in ("refdes", "multi_refdes")]

    # Candidate entries: (tok, used_dir, mode ['other'|'refdes'|'combined_val'], sub_aspect, raw_view_idx)
    cand_entries: List[Tuple[AnnotatedTextToken, str, str, float, int]] = []
    batch_orig: List[np.ndarray] = []
    batch_comb: List[np.ndarray] = []
    batch_pref: List[np.ndarray] = []
    batch_sub: List[np.ndarray] = []
    batch_raw: List[np.ndarray] = []

    elec_ref_verify: List[Tuple[AnnotatedTextToken, str, np.ndarray, bool]] = []
    elec_other_plain: List[Tuple[AnnotatedTextToken, str, np.ndarray]] = []

    for tok in list(tokens):
        is_garbled = _is_garbled_refdes_candidate(tok)
        if not is_garbled:
            # Also verify existing role='refdes' tokens with lowered-subscript geometry or moderate confidence
            # (equal-length native electronics_ocr replacements require beating tok.score + 0.04 below!)
            if tok.role == "refdes":
                bw_t, bh_t = tok.bbox[2], tok.bbox[3]
                if 10 <= min(bw_t, bh_t) and max(bw_t, bh_t) <= 220:
                    x, y, w, h = tok.bbox
                    x0, y0 = max(0, int(x)), max(0, int(y))
                    x1, y1 = min(W, int(x + w)), min(H, int(y + h))
                    if x1 - x0 >= 10 and y1 - y0 >= 10:
                        rc = src_gray[y0:y1, x0:x1]
                        is_v = (tok.direction in ("V", "V_DOWN")) or (h > 1.35 * max(1, w))
                        if is_v:
                            rot_c = cv2.ROTATE_90_COUNTERCLOCKWISE if tok.direction == "V_DOWN" else cv2.ROTATE_90_CLOCKWISE
                            crop_u = cv2.rotate(rc, rot_c)
                            udir = tok.direction if tok.direction in ("V", "V_DOWN") else "V"
                        else:
                            crop_u = rc
                            udir = "H"
                        seg_r = segment_prefix_and_subscript(crop_u)
                        if seg_r is not None:
                            elec_ref_verify.append((tok, udir, cv2.cvtColor(seg_r[0], cv2.COLOR_BGR2GRAY), True))
                        elif tok.score < 0.86:
                            pv_r = prepare_plain_refdes_view(crop_u)
                            if pv_r is not None:
                                elec_ref_verify.append((tok, udir, cv2.cvtColor(pv_r, cv2.COLOR_BGR2GRAY), False))
            continue

        mode = "combined_val" if tok.role == "value" else ("refdes" if tok.role == "refdes" else "other")
        if mode == "combined_val" and _has_overlapping_refdes_token(tok, existing_refs):
            continue

        x, y, w, h = tok.bbox
        # For combined_val boxes, pad by 2px so slightly clipped leading prefix letters stay intact
        pad = 2 if mode == "combined_val" else 0
        x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
        x1, y1 = min(W, int(x + w) + pad), min(H, int(y + h) + pad)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        raw_crop = src_gray[y0:y1, x0:x1]
        is_vert = (tok.direction in ("V", "V_DOWN")) or (h > 1.35 * max(1, w))
        if is_vert:
            rot_code = cv2.ROTATE_90_COUNTERCLOCKWISE if tok.direction == "V_DOWN" else cv2.ROTATE_90_CLOCKWISE
            crop_up = cv2.rotate(raw_crop, rot_code)
            seg = segment_prefix_and_subscript(crop_up)
            used_dir = tok.direction if tok.direction in ("V", "V_DOWN") else "V"
            if seg is None:
                crop_alt = cv2.rotate(crop_up, cv2.ROTATE_180)
                seg_alt = segment_prefix_and_subscript(crop_alt)
                if seg_alt is not None:
                    seg = seg_alt
                    crop_up = crop_alt
                    used_dir = "V_DOWN" if used_dir == "V" else "V"
        else:
            used_dir = "H"
            crop_up = raw_crop
            seg = segment_prefix_and_subscript(raw_crop)

        if seg is None:
            if mode == "other":
                pv_o = prepare_plain_refdes_view(crop_up)
                if pv_o is not None:
                    elec_other_plain.append((tok, used_dir, cv2.cvtColor(pv_o, cv2.COLOR_BGR2GRAY)))
            continue

        o_im, c_im, p_im, s_im, sub_aspect = seg
        raw_idx = -1
        if mode != "combined_val":
            pv_c = prepare_plain_refdes_view(crop_up)
            if pv_c is not None:
                raw_idx = len(batch_raw)
                batch_raw.append(cv2.cvtColor(pv_c, cv2.COLOR_BGR2GRAY))
        cand_entries.append((tok, used_dir, mode, sub_aspect, raw_idx))
        batch_orig.append(cv2.cvtColor(o_im, cv2.COLOR_BGR2GRAY))
        batch_comb.append(cv2.cvtColor(c_im, cv2.COLOR_BGR2GRAY))
        batch_pref.append(cv2.cvtColor(p_im, cv2.COLOR_BGR2GRAY))
        batch_sub.append(cv2.cvtColor(s_im, cv2.COLOR_BGR2GRAY))

    if not cand_entries and not elec_ref_verify and not elec_other_plain:
        return 0

    n = len(cand_entries)
    n_raw = len(batch_raw)
    n_ref = len(elec_ref_verify)
    elec_inputs = (
        batch_orig
        + batch_comb
        + batch_pref
        + batch_sub
        + batch_raw
        + [item[2] for item in elec_ref_verify]
        + [item[2] for item in elec_other_plain]
    )
    elec_probs_all, elec_meta = _elec_infer_probs_batched(elec_inputs, strip_borders=False)
    if elec_meta is None or len(elec_probs_all) != len(elec_inputs):
        return 0

    vocab: Sequence[str] = elec_meta["vocab"]
    c2i: Dict[str, int] = elec_meta["c2i"]
    blank_idx = int(elec_meta.get("blank_idx", 0))

    p_orig_list = elec_probs_all[0:n]
    p_comb_list = elec_probs_all[n : 2 * n]
    p_pref_list = elec_probs_all[2 * n : 3 * n]
    p_sub_list = elec_probs_all[3 * n : 4 * n]
    raw_off = 4 * n
    ref_off = raw_off + n_raw
    oth_off = ref_off + n_ref

    rescued_count = 0
    appended_tokens: List[AnnotatedTextToken] = []

    for idx, (tok, used_dir, mode, sub_aspect, raw_idx) in enumerate(cand_entries):
        raw_s = (tok.raw_text or tok.text or "").strip()
        # Constrain prefix & exactness based on token origin so pin numbers ('123') never become 'T123'!
        is_all_digits = bool(re.fullmatch(r"\d+", raw_s))
        allowed_p: Optional[List[str]] = None
        valid_fp: Optional[Set[str]] = None
        strict_exact = 0.0

        if mode == "combined_val":
            # Only decode RefDes prefixes compatible with this value token's component family!
            if tok.comp_hint in ("res", "varres"):
                allowed_p, valid_fp = ["R", "V"], {"R", "VR", "RV"}
            elif tok.comp_hint in ("cap", "polcap", "varcap"):
                allowed_p, valid_fp = ["C", "T", "V"], {"C", "TC", "VC"}
            elif tok.comp_hint in ("ind", "transformer"):
                allowed_p, valid_fp = ["L", "T"], {"L", "T"}
            elif tok.comp_hint in ("diode", "zener"):
                allowed_p, valid_fp = ["D", "Z", "C"], {"D", "ZD", "CR"}
            else:
                allowed_p, valid_fp = ["R", "C", "L", "D"], {"R", "C", "L", "D"}
            strict_exact = 0.48
            eff_min_conf = 0.62
        elif is_all_digits:
            allowed_p, valid_fp = ["R", "C", "Q", "D"], {"R", "C", "Q", "D"}
            strict_exact = 0.45
            eff_min_conf = max(min_conf, 0.65)
        else:
            eff_min_conf = min_conf if raw_s[0].upper() in "RCQLDTUVIZJ" else max(min_conf, 0.64)

        prob_raw = elec_probs_all[raw_off + raw_idx] if raw_idx >= 0 else None
        cand, conf = decode_refdes_multiview_electronics(
            p_orig_list[idx],
            p_comb_list[idx],
            p_pref_list[idx],
            p_sub_list[idx],
            vocab,
            c2i,
            prob_raw=prob_raw,
            allowed_prefixes=allowed_p,
            valid_full_prefixes=valid_fp,
            sub_aspect=sub_aspect,
            strict_exact_prefix_min=strict_exact,
            blank_idx=blank_idx,
        )
        if not cand or conf < eff_min_conf:
            continue

        info = classify_fn(cand)
        if info.get("role") != "refdes":
            continue

        new_text = str(info["text"])
        if mode == "refdes":
            old_p = re.match(r"^[A-Z]+", tok.text.upper())
            new_p = re.match(r"^[A-Z]+", new_text.upper())
            if old_p and new_p and old_p.group(0)[0] != new_p.group(0)[0]:
                continue
            # Never shorten an existing valid RefDes (`R65` -> `R1`)!
            old_digs = re.sub(r"[^0-9]", "", tok.text)
            new_digs = re.sub(r"[^0-9]", "", new_text)
            if len(new_digs) < len(old_digs):
                continue

        if mode == "combined_val":
            # Emit a dedicated RefDes token on the leading half of the combined box, keeping `tok` intact!
            bx, by, bw_b, bh_b = tok.bbox
            if used_dir == "V":
                # Reading bottom-to-top: leading RefDes sits on the bottom half
                ry0 = by + bh_b // 2
                rbbox = (bx, ry0, bw_b, max(10, by + bh_b - ry0))
            elif used_dir == "V_DOWN":
                # Reading top-to-bottom: leading RefDes sits on the top half
                rbbox = (bx, by, bw_b, max(10, bh_b // 2))
            else:
                # Reading left-to-right: leading RefDes sits on the left half
                rbbox = (bx, by, max(10, bw_b // 2), bh_b)
            new_tok = AnnotatedTextToken(
                text=new_text,
                raw_text=raw_s,
                cx=rbbox[0] + 0.5 * rbbox[2],
                cy=rbbox[1] + 0.5 * rbbox[3],
                bbox=rbbox,
                score=round(float(conf), 3),
                role="refdes",
                comp_hint=info.get("comp_hint"),
                direction=used_dir,
                angle_deg=270.0 if used_dir == "V_DOWN" else (90.0 if used_dir == "V" else 0.0),
            )
            new_tok.category = classify_cat_fn(new_tok)
            appended_tokens.append(new_tok)
            existing_refs.append(new_tok)
            rescued_count += 1
        else:
            tok.text = new_text
            tok.role = "refdes"
            tok.comp_hint = info.get("comp_hint")
            tok.score = max(float(tok.score), round(float(conf), 3))
            tok.direction = used_dir
            tok.angle_deg = 270.0 if used_dir == "V_DOWN" else (90.0 if used_dir == "V" else 0.0)
            tok.category = classify_cat_fn(tok)
            rescued_count += 1

    # Verification of existing lowered-subscript / moderate-conf RefDes tokens
    if elec_ref_verify:
        for k, (tok, used_dir, _crop_g, has_sub_geom) in enumerate(elec_ref_verify):
            p_tv = elec_probs_all[ref_off + k] if (ref_off + k) < len(elec_probs_all) else None
            if p_tv is None:
                continue
            old_m = re.match(r"^([A-Z]+)(\d+)", tok.text.strip().upper())
            if not old_m:
                continue
            old_pref, old_digs = old_m.group(1), old_m.group(2)
            # Keep same prefix letter family (guards against flipping C <-> R on unrelated ink!)
            e_cand, e_sc = _elec_decode_refdes(
                p_tv,
                vocab,
                c2i,
                allowed_prefixes=[old_pref[0]],
                blank_idx=blank_idx,
            )
            if not e_cand or e_cand.upper() == tok.text.strip().upper():
                continue
            info = classify_fn(e_cand)
            if info.get("role") != "refdes":
                continue
            new_text = str(info["text"])
            new_digs = re.sub(r"[^0-9]", "", new_text)
            if len(new_digs) > len(old_digs):
                # Fixing dropped lowered-subscript digits (e.g. R13->R123, C1->C100, D4->D14)
                min_bar = 0.80 if has_sub_geom else 0.88
            elif len(new_digs) == len(old_digs):
                # Fixing misread lowered-subscript digits (e.g. C307->C107, C105->C109, R51->R61),
                # never allowing a lower-scoring view to overwrite a stronger native electronics_ocr read!
                min_bar = 0.85 if (has_sub_geom or tok.score < 0.85) else 0.93
                _tex = tok.extra or {}
                if _tex.get("native_eocr") or _tex.get("source") == "yolo_text":
                    min_bar = max(min_bar, float(tok.score) + 0.04)
            else:
                # Only shorten if previous OCR was clearly uncertain and electronics_ocr is near-certain
                min_bar = 0.95 if tok.score < 0.72 else 1.01
            if e_sc >= min_bar:
                tok.text = new_text
                tok.comp_hint = info.get("comp_hint")
                tok.score = max(float(tok.score), round(float(e_sc), 3))
                tok.category = classify_cat_fn(tok)
                rescued_count += 1

    # Rescue of non-subscript garbled `role="other"` tokens
    if elec_other_plain:
        for k, (tok, used_dir, _crop_g) in enumerate(elec_other_plain):
            p_tv = elec_probs_all[oth_off + k] if (oth_off + k) < len(elec_probs_all) else None
            if p_tv is None:
                continue
            raw_s = (tok.raw_text or tok.text or "").strip()
            is_all_digs = bool(re.fullmatch(r"\d+", raw_s))
            ap = ["R", "C", "Q", "D"] if is_all_digs else None
            e_cand, e_sc = _elec_decode_refdes(
                p_tv,
                vocab,
                c2i,
                allowed_prefixes=ap,
                blank_idx=blank_idx,
            )
            min_bar = 0.90 if is_all_digs else 0.80
            if not e_cand or e_sc < min_bar:
                continue
            info = classify_fn(e_cand)
            if info.get("role") != "refdes":
                continue
            tok.text = str(info["text"])
            tok.role = "refdes"
            tok.comp_hint = info.get("comp_hint")
            tok.score = max(float(tok.score), round(float(e_sc), 3))
            tok.direction = used_dir
            tok.angle_deg = 270.0 if used_dir == "V_DOWN" else (90.0 if used_dir == "V" else 0.0)
            tok.category = classify_cat_fn(tok)
            rescued_count += 1

    if appended_tokens:
        tokens.extend(appended_tokens)

    return rescued_count


# ---------------------------------------------------------------------------
# 5. Pass B: Component-Anchored RefDes Rescue (All Missing Components!)
# ---------------------------------------------------------------------------

def _is_vertical_element(el: DetectedElement) -> bool:
    bx, by, bw, bh = el.bbox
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


def _extract_compact_horizontal_boxes(strip_gray: np.ndarray) -> List[BBox]:
    """Segment compact horizontal text-word candidate boxes `(x0, y0, x1, y1)` in a clean strip."""
    sh, sw = strip_gray.shape[:2]
    if sh < 12 or sw < 14:
        return []
    bw = (strip_gray < 175).astype(np.uint8)
    n_l, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    glyphs: List[Tuple[int, int, int, int]] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 5 or max(wc, hc) < 4:
            continue
        if wc > 52 or hc > 48:
            continue
        if wc > int(0.88 * sw) and hc > int(0.88 * sh):
            continue
        glyphs.append((x, y, x + wc, y + hc))

    if not glyphs:
        return []

    # Group glyphs into horizontal text rows by vertical overlap
    glyphs.sort(key=lambda b: (b[1], b[0]))
    rows: List[List[Tuple[int, int, int, int]]] = []
    for gb in glyphs:
        placed = False
        for row in rows:
            ry0 = min(b[1] for b in row)
            ry1 = max(b[3] for b in row)
            if gb[1] <= ry1 + 5 and gb[3] >= ry0 - 5 and (max(ry1, gb[3]) - min(ry0, gb[1])) <= 46:
                row.append(gb)
                placed = True
                break
        if not placed:
            rows.append([gb])

    out_boxes: List[BBox] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        # Split row into compact word runs separated by > 16px horizontal whitespace
        runs: List[List[Tuple[int, int, int, int]]] = [[row[0]]]
        for gb in row[1:]:
            prev_x1 = max(b[2] for b in runs[-1])
            if gb[0] - prev_x1 > 16:
                runs.append([gb])
            else:
                runs[-1].append(gb)
        for run in runs:
            rx0 = max(0, min(b[0] for b in run) - 3)
            ry0 = max(0, min(b[1] for b in run) - 3)
            rx1 = min(sw, max(b[2] for b in run) + 3)
            ry1 = min(sh, max(b[3] for b in run) + 3)
            rw_b, rh_b = rx1 - rx0, ry1 - ry0
            if 16 <= rw_b <= 185 and 12 <= rh_b <= 50 and rw_b >= 0.78 * rh_b:
                out_boxes.append((rx0, ry0, rx1, ry1))

    return out_boxes


def _extract_compact_vertical_boxes(strip_gray: np.ndarray) -> List[BBox]:
    """Segment compact vertical text-word candidate boxes `(x0, y0, x1, y1)` in a clean strip."""
    # Rotate 90° CW -> reuse horizontal box finder -> rotate boxes back!
    sh, sw = strip_gray.shape[:2]
    if sh < 16 or sw < 12:
        return []
    rot = cv2.rotate(strip_gray, cv2.ROTATE_90_CLOCKWISE)
    # rot has shape (sw, sh): point (xr, yr) in rot comes from (x_orig = yr, y_orig = sh - 1 - xr)
    hboxes = _extract_compact_horizontal_boxes(rot)
    out: List[BBox] = []
    for rx0, ry0, rx1, ry1 in hboxes:
        ox0 = max(0, ry0)
        ox1 = min(sw, ry1)
        oy0 = max(0, sh - rx1)
        oy1 = min(sh, sh - rx0)
        if ox1 - ox0 >= 12 and oy1 - oy0 >= 18:
            out.append((ox0, oy0, ox1, oy1))
    return out


def _element_has_nearby_compatible_refdes(
    el: DetectedElement,
    near_tokens: Sequence[AnnotatedTextToken],
) -> bool:
    valid_prefs = _COMP_VALID_FULL_PREFIXES.get(el.comp_type)
    if not valid_prefs:
        return True
    ex, ey, ew, eh = el.bbox
    rad = max(76.0, 1.45 * max(ew, eh))
    for tok in near_tokens:
        if tok.role not in ("refdes", "multi_refdes") or tok.score < 0.42:
            continue
        tx, ty, tw, th = tok.bbox
        dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
        dy = max(0.0, ey - (ty + th), ty - (ey + eh))
        if math.hypot(dx, dy) > rad:
            continue
        cand_refs = tok.refdes_list if (tok.role == "multi_refdes" and tok.refdes_list) else [tok.text]
        for r in cand_refs:
            m = re.match(r"^([A-Z]+)", (r or "").strip().upper())
            if m and m.group(1) in valid_prefs:
                return True
    return False


def rescue_missing_component_refdes(
    gray: np.ndarray,
    binary: Optional[np.ndarray],
    elements: Sequence[DetectedElement],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    eng: Optional[Any] = None,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> List[AnnotatedTextToken]:
    """
    100% RapidOCR-free component-anchored RefDes rescue for ALL detected components
    still lacking a nearby compatible RefDes token:
      - Inspects left/right/top/bottom flanking strips (plus IC/op-amp interiors),
        masking neighboring component bodies & long orthogonal wires.
      - Runs ONE single batched `electronics_ocr` ONNX forward pass over our
        multi-view smooth subscript + plain crops constrained strictly to each
        component's valid RefDes prefixes!
    """
    _ = eng  # Kept in signature for API backwards compatibility; pure electronics_ocr is used.
    from .electronics_ocr import (
        _infer_probs_batched as _elec_infer_probs_batched,
        is_electronics_ocr_available,
    )

    if not elements or gray is None or gray.size == 0 or not is_electronics_ocr_available():
        return []

    from .ocr_annotator import classify_text_token, classify_token_category
    from .vertical_ocr import clean_image_for_vertical_ocr

    H, W = gray.shape[:2]
    src_gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray

    # Spatial indices for O(1) neighbor lookup on giant 9527x6806 sheets
    cell = 160
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tk in existing_tokens:
        tok_grid[(int(tk.cx // cell), int(tk.cy // cell))].append(tk)

    el_grid: Dict[Tuple[int, int], List[BBox]] = defaultdict(list)
    for e in elements:
        if e.comp_type != "gnd":
            el_grid[(int(e.cx // cell), int(e.cy // cell))].append(e.bbox)

    target_els: List[DetectedElement] = []
    for el in elements:
        if el.comp_type not in _COMP_ALLOWED_PREFIXES:
            continue
        gx, gy = int(el.cx // cell), int(el.cy // cell)
        near_toks = [
            t
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            for t in tok_grid.get((gx + dx, gy + dy), ())
        ]
        if not _element_has_nearby_compatible_refdes(el, near_toks):
            target_els.append(el)

    if not target_els:
        return []

    # Candidate records: (gx0, gy0, gx1, gy1, direction, comp_type, sub_aspect, raw_idx)
    cand_meta: List[Tuple[int, int, int, int, str, str, float, int]] = []
    sub_orig: List[np.ndarray] = []
    sub_comb: List[np.ndarray] = []
    sub_pref: List[np.ndarray] = []
    sub_only: List[np.ndarray] = []
    sub_raw: List[np.ndarray] = []
    plain_meta: List[Tuple[int, int, int, int, str, str]] = []
    plain_imgs: List[np.ndarray] = []

    seen_boxes: List[Tuple[int, int, int, int, str]] = []

    def _is_dup_or_covered(
        bx0: int,
        by0: int,
        bx1: int,
        by1: int,
        direction: str,
        near_toks: Sequence[AnnotatedTextToken],
    ) -> bool:
        if exclude_rects:
            cx_m, cy_m = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            for rx0, ry0, rx1, ry1 in exclude_rects:
                if rx0 <= cx_m <= rx1 and ry0 <= cy_m <= ry1:
                    return True
        ba = float(max(1, (bx1 - bx0) * (by1 - by0)))
        for tk in near_toks:
            # Skip ONLY boxes already covered by an existing RefDes or PartNumber!
            # NEVER skip a box covered by a 'value' token, because combined 'C77 4.7/25'
            # or 'R63 75K' lines carry BOTH the RefDes and Value inside one bbox!
            if tk.role in ("refdes", "multi_refdes", "part_number") and tk.score >= 0.50:
                tx, ty, tw, th = tk.bbox
                ix0, iy0 = max(bx0, tx), max(by0, ty)
                ix1, iy1 = min(bx1, tx + tw), min(by1, ty + th)
                if ix1 > ix0 and iy1 > iy0:
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    if inter / max(1.0, min(ba, float(max(1, tw * th)))) >= 0.65:
                        return True
        for px0, py0, px1, py1, pdir in seen_boxes:
            if pdir != direction:
                continue
            ix0, iy0 = max(bx0, px0), max(by0, py0)
            ix1, iy1 = min(bx1, px1), min(by1, py1)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                pa = float(max(1, (px1 - px0) * (py1 - py0)))
                if inter / max(1.0, min(ba, pa)) >= 0.68:
                    return True
        return False

    for el in target_els:
        ex, ey, ew, eh = el.bbox
        gx, gy = int(el.cx // cell), int(el.cy // cell)
        near_toks = [
            t
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            for t in tok_grid.get((gx + dx, gy + dy), ())
        ]

        span = max(ew, eh)
        is_ic = el.comp_type in ("ic", "opamp", "opamp2")
        pad_x = max(56, min(115, int(round(1.55 * span)))) if not is_ic else max(48, min(95, int(round(0.45 * span))))
        pad_y = max(46, min(95, int(round(1.20 * span)))) if not is_ic else max(48, min(95, int(round(0.45 * span))))
        rx0, ry0 = max(0, ex - pad_x), max(0, ey - pad_y)
        rx1, ry1 = min(W, ex + ew + pad_x), min(H, ey + eh + pad_y)
        if rx1 - rx0 < 24 or ry1 - ry0 < 24:
            continue

        roi_bgr = (
            bgr[ry0:ry1, rx0:rx1]
            if (bgr is not None and bgr.shape[:2] == (H, W))
            else cv2.cvtColor(src_gray[ry0:ry1, rx0:rx1], cv2.COLOR_GRAY2BGR)
        )
        # Mask other component bodies (and this component's body UNLESS it is an IC/op-amp whose RefDes sits inside!)
        near_boxes: List[BBox] = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for bx, by, bw_o, bh_o in el_grid.get((gx + dx, gy + dy), ()):
                    if is_ic and (bx, by, bw_o, bh_o) == (ex, ey, ew, eh):
                        continue
                    if (bx + bw_o) >= rx0 and bx <= rx1 and (by + bh_o) >= ry0 and by <= ry1:
                        near_boxes.append((bx - rx0, by - ry0, bw_o, bh_o))

        clean_roi_bgr = clean_image_for_vertical_ocr(
            roi_bgr,
            None,
            bgr=roi_bgr if (bgr is not None and bgr.shape[:2] == (H, W)) else None,
            component_bboxes=near_boxes,
            min_wire_len=44,
        )
        clean_roi_g = cv2.cvtColor(clean_roi_bgr, cv2.COLOR_BGR2GRAY)
        rh, rw = clean_roi_g.shape[:2]
        lx0, ly0 = ex - rx0, ey - ry0
        lx1, ly1 = lx0 + ew, ly0 + eh

        # Build candidate strips around the component depending on its geometry
        strips: List[Tuple[int, int, int, int, str]] = []  # (sx0, sy0, sx1, sy1, mode: 'H'|'V'|'BOTH')
        if is_ic:
            # Check inside IC/op-amp AND immediately above/below/left/right
            strips.append((max(0, lx0 - 16), max(0, ly0 - 42), min(rw, lx1 + 16), min(rh, ly1 + 42), "H"))
        elif _is_vertical_element(el):
            # Left & right flanking strips (both V and H labels can sit beside vertical components!)
            strips.append((0, max(0, ly0 - 38), max(0, lx0 + 2), min(rh, ly1 + 38), "BOTH"))
            strips.append((min(rw, lx1 - 2), max(0, ly0 - 38), rw, min(rh, ly1 + 38), "BOTH"))
            # Top/bottom strips also check BOTH H and V (e.g. Pioneer vertical C61 / C73 above a cap!)
            strips.append((max(0, lx0 - 36), 0, min(rw, lx1 + 36), max(0, ly0 + 2), "BOTH"))
            strips.append((max(0, lx0 - 36), min(rh, ly1 - 2), min(rw, lx1 + 36), rh, "BOTH"))
        else:
            # Horizontal 2-pin, transistor, diode, transformer: top/bottom + left/right strips
            strips.append((max(0, lx0 - 36), 0, min(rw, lx1 + 36), max(0, ly0 + 2), "H"))
            strips.append((max(0, lx0 - 36), min(rh, ly1 - 2), min(rw, lx1 + 36), rh, "H"))
            strips.append((0, max(0, ly0 - 28), max(0, lx0 + 2), min(rh, ly1 + 28), "BOTH"))
            strips.append((min(rw, lx1 - 2), max(0, ly0 - 28), rw, min(rh, ly1 + 28), "BOTH"))

        for sx0, sy0, sx1, sy1, mode in strips:
            if sx1 - sx0 < 14 or sy1 - sy0 < 14:
                continue
            sub_strip = clean_roi_g[sy0:sy1, sx0:sx1]

            if mode in ("H", "BOTH"):
                for cx0, cy0, cx1, cy1 in _extract_compact_horizontal_boxes(sub_strip):
                    gx0, gy0 = rx0 + sx0 + cx0, ry0 + sy0 + cy0
                    gx1, gy1 = rx0 + sx0 + cx1, ry0 + sy0 + cy1
                    if _is_dup_or_covered(gx0, gy0, gx1, gy1, "H", near_toks):
                        continue
                    crop_g = src_gray[gy0:gy1, gx0:gx1]
                    seg = segment_prefix_and_subscript(crop_g)
                    seen_boxes.append((gx0, gy0, gx1, gy1, "H"))
                    if seg is not None:
                        pv = prepare_plain_refdes_view(crop_g)
                        r_idx = -1
                        if pv is not None:
                            r_idx = len(sub_raw)
                            sub_raw.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))
                        cand_meta.append((gx0, gy0, gx1, gy1, "H", el.comp_type, seg[4], r_idx))
                        sub_orig.append(cv2.cvtColor(seg[0], cv2.COLOR_BGR2GRAY))
                        sub_comb.append(cv2.cvtColor(seg[1], cv2.COLOR_BGR2GRAY))
                        sub_pref.append(cv2.cvtColor(seg[2], cv2.COLOR_BGR2GRAY))
                        sub_only.append(cv2.cvtColor(seg[3], cv2.COLOR_BGR2GRAY))
                    else:
                        pv = prepare_plain_refdes_view(crop_g)
                        if pv is not None:
                            plain_meta.append((gx0, gy0, gx1, gy1, "H", el.comp_type))
                            plain_imgs.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))

            if mode in ("V", "BOTH"):
                for cx0, cy0, cx1, cy1 in _extract_compact_vertical_boxes(sub_strip):
                    gx0, gy0 = rx0 + sx0 + cx0, ry0 + sy0 + cy0
                    gx1, gy1 = rx0 + sx0 + cx1, ry0 + sy0 + cy1
                    if _is_dup_or_covered(gx0, gy0, gx1, gy1, "V", near_toks):
                        continue
                    crop_90 = cv2.rotate(src_gray[gy0:gy1, gx0:gx1], cv2.ROTATE_90_CLOCKWISE)
                    crop_used = crop_90
                    seg = segment_prefix_and_subscript(crop_90)
                    used_dir = "V"
                    if seg is None:
                        crop_270 = cv2.rotate(crop_90, cv2.ROTATE_180)
                        seg_alt = segment_prefix_and_subscript(crop_270)
                        if seg_alt is not None:
                            seg = seg_alt
                            crop_used = crop_270
                            used_dir = "V_DOWN"
                    seen_boxes.append((gx0, gy0, gx1, gy1, "V"))
                    if seg is not None:
                        pv = prepare_plain_refdes_view(crop_used)
                        r_idx = -1
                        if pv is not None:
                            r_idx = len(sub_raw)
                            sub_raw.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))
                        cand_meta.append((gx0, gy0, gx1, gy1, used_dir, el.comp_type, seg[4], r_idx))
                        sub_orig.append(cv2.cvtColor(seg[0], cv2.COLOR_BGR2GRAY))
                        sub_comb.append(cv2.cvtColor(seg[1], cv2.COLOR_BGR2GRAY))
                        sub_pref.append(cv2.cvtColor(seg[2], cv2.COLOR_BGR2GRAY))
                        sub_only.append(cv2.cvtColor(seg[3], cv2.COLOR_BGR2GRAY))
                    else:
                        pv = prepare_plain_refdes_view(crop_90)
                        if pv is not None:
                            plain_meta.append((gx0, gy0, gx1, gy1, "V", el.comp_type))
                            plain_imgs.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))

    if not cand_meta and not plain_meta:
        return []

    # Single unified batched electronics_ocr ONNX call across ALL subscript + plain candidates!
    n_sub = len(cand_meta)
    n_raw = len(sub_raw)
    all_batch = sub_orig + sub_comb + sub_pref + sub_only + sub_raw + plain_imgs
    all_probs, elec_meta = _elec_infer_probs_batched(all_batch, strip_borders=False)
    if elec_meta is None or len(all_probs) != len(all_batch):
        return []

    vocab: Sequence[str] = elec_meta["vocab"]
    c2i: Dict[str, int] = elec_meta["c2i"]
    blank_idx = int(elec_meta.get("blank_idx", 0))
    raw_offset = 4 * n_sub
    plain_offset = raw_offset + n_raw

    new_tokens: List[AnnotatedTextToken] = []

    # Decode subscript candidates via pure electronics_ocr multi-view ensemble
    for i, (gx0, gy0, gx1, gy1, tdir, ctype, sub_aspect, r_idx) in enumerate(cand_meta):
        allowed_p = _COMP_ALLOWED_PREFIXES.get(ctype)
        valid_fp = _COMP_VALID_FULL_PREFIXES.get(ctype)
        # Guard transformers/ICs against bare pin-number strings ('123' -> 'T123')!
        strict_exact = 0.55 if ctype in ("transformer", "ind", "ic", "opamp", "opamp2") else 0.42
        prob_raw = all_probs[raw_offset + r_idx] if r_idx >= 0 else None
        cand, conf = decode_refdes_multiview_electronics(
            all_probs[i],
            all_probs[n_sub + i],
            all_probs[2 * n_sub + i],
            all_probs[3 * n_sub + i],
            vocab,
            c2i,
            prob_raw=prob_raw,
            allowed_prefixes=allowed_p,
            valid_full_prefixes=valid_fp,
            sub_aspect=sub_aspect,
            strict_exact_prefix_min=strict_exact,
            blank_idx=blank_idx,
        )
        if not cand or conf < 0.60:
            continue
        info = classify_text_token(cand)
        if info.get("role") != "refdes":
            continue
        tok = AnnotatedTextToken(
            text=str(info["text"]),
            raw_text=cand,
            cx=0.5 * (gx0 + gx1),
            cy=0.5 * (gy0 + gy1),
            bbox=(gx0, gy0, gx1 - gx0, gy1 - gy0),
            score=round(float(conf), 3),
            role="refdes",
            comp_hint=info.get("comp_hint"),
            direction=tdir,
            angle_deg=270.0 if tdir == "V_DOWN" else (90.0 if tdir == "V" else 0.0),
        )
        tok.category = classify_token_category(tok)
        new_tokens.append(tok)

    # Decode plain non-subscript candidates via pure electronics_ocr (exact prefix verification!)
    for j, (gx0, gy0, gx1, gy1, tdir, ctype) in enumerate(plain_meta):
        prob_tv = all_probs[plain_offset + j]
        if prob_tv is None:
            continue
        allowed_p = _COMP_ALLOWED_PREFIXES.get(ctype) or []
        valid_fp = _COMP_VALID_FULL_PREFIXES.get(ctype) or set()
        strict_exact = 0.55 if ctype in ("transformer", "ind", "ic", "opamp", "opamp2") else 0.45
        min_plain = 0.84 if ctype in ("transformer", "ind", "ic", "opamp", "opamp2") else 0.74

        cand, conf = _decode_electronics_full_view(
            prob_tv,
            vocab,
            c2i,
            allowed_prefixes=allowed_p,
            valid_full_prefixes=valid_fp,
            strict_exact_prefix_min=strict_exact,
            blank_idx=blank_idx,
        )
        if not cand or conf < min_plain:
            continue
        info = classify_text_token(cand)
        if info.get("role") != "refdes":
            continue
        tok = AnnotatedTextToken(
            text=str(info["text"]),
            raw_text=cand,
            cx=0.5 * (gx0 + gx1),
            cy=0.5 * (gy0 + gy1),
            bbox=(gx0, gy0, gx1 - gx0, gy1 - gy0),
            score=round(float(conf), 3),
            role="refdes",
            comp_hint=info.get("comp_hint"),
            direction=tdir,
            angle_deg=90.0 if tdir == "V" else 0.0,
        )
        tok.category = classify_token_category(tok)
        new_tokens.append(tok)

    return new_tokens


# ---------------------------------------------------------------------------
# 6. Two-Pass Collision-Free RefDes Assignment (No Stealing + Source Tagging)
# ---------------------------------------------------------------------------

_RE_PREFIX_INT = re.compile(r"^([A-Za-z]+)(\d+)")


def assign_collision_free_refdes(
    items: Sequence[Tuple[DetectedElement, str]],
) -> List[Tuple[str, str, Optional[str]]]:
    """
    Preserve exact diagram-printed RefDes without inventing sequential auto-numbers.

    For each `(element, default_prefix)` pair:
      - When `el.refdes` is present (recognized from the circuit diagram), returns
        `(el.refdes.strip(), "ocr", None)` verbatim without mutating or appending
        synthetic suffixes.
      - When `el.refdes` is None or empty, returns `("", "none", None)` — never
        invents fallback sequential numbers like `R1`, `R101`, `R201`, or `C108`.

    SPICE netlist generation (`backend/netlist.py`) and LTspice `.asc` export
    (`backend/ltspice_asc.py`) derive unique SPICE instance names locally without
    mutating `comp.refdes`.

    Returns a list aligned 1-to-1 with `items` of:
      `(final_refdes, refdes_source ['ocr'|'none'], duplicate_orig_refdes_or_None)`.
    """
    out: List[Tuple[str, str, Optional[str]]] = []
    for el, _default_prefix in items:
        raw_ref = el.refdes.strip() if (el.refdes and el.refdes.strip()) else ""
        if raw_ref:
            out.append((raw_ref, "ocr", None))
        else:
            out.append(("", "none", None))
    return out

