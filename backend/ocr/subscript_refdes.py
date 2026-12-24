"""
Vintage Subscript RefDes Normalization, Constrained CTC Decoding, and
Component-Anchored RefDes Rescue.

Vintage Japanese & European service-manual schematics (Pioneer SX-550, Yamaha,
Toshiba, Sony, Kenwood) commonly typeset component reference designators with a
tall uppercase prefix letter followed by lowered smaller subscript digits
(`R₅₇`, `R₆₁`, `C₇₅`, `C₁₀₇`, `C₅₀`, `Q₁₆`, `D₁₄`) and a hooked `7`.

This module provides fast, batched, 100% RapidOCR-free local ONNX passes powered
exclusively by our dedicated vintage `electronics_ocr` CRNN:
  1. `rescue_subscript_refdes_tokens`: verifies lowered-subscript / moderate-conf
     `role="refdes"` tokens and rescues garbled `role="other"` tokens in one
     batched `electronics_ocr` forward pass.
  2. `rescue_missing_component_refdes`: component-anchored RefDes rescue for ALL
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

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from . import electronics_ocr as _electronics_ocr
from .classify import classify_text_token, classify_token_category
from .primitives import (
    REFDES_TWO_LETTER_PREFIXES as _TWO_LETTER_PREFIXES,
    build_component_refdes_prefix_tables,
    direction_to_angle,
    extract_cc_text_boxes,
    is_vertical_element as _is_vertical_element,
    strip_colored_highlights_for_ocr,
    strip_crop_borders_smooth,
    to_gray_uint8,
)
from .vertical_ocr import clean_image_for_vertical_ocr

BBox = Tuple[int, int, int, int]
_CCEntry = Tuple[int, int, int, int, int, int]  # (x, y, w, h, area, cid)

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

_PUNCT_SKIP: Set[str] = set(".,-_'\"`~:;* ")

# Valid RefDes prefixes per component type (single-sourced from backend.common.part_registry)
_COMP_ALLOWED_PREFIXES, _COMP_VALID_FULL_PREFIXES = build_component_refdes_prefix_tables()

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
# 1. Smooth-Grayscale CC + Column-Top Subscript Segmentation
#    (strip_crop_borders_smooth is imported & re-exported from backend.ocr.primitives)
# ---------------------------------------------------------------------------


def _extract_sorted_ink_ccs(clean: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[_CCEntry], int]:
    """Binarize border-stripped crop and return `(bw, lbl, sorted_ccs, paper)`."""
    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    bw = (clean < thr).astype(np.uint8)
    n_l, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)

    ccs: List[_CCEntry] = []
    for cid in range(1, n_l):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        wc = int(st[cid, cv2.CC_STAT_WIDTH])
        hc = int(st[cid, cv2.CC_STAT_HEIGHT])
        area = int(st[cid, cv2.CC_STAT_AREA])
        if area < 5 or max(wc, hc) < 3:
            continue
        ccs.append((x, y, wc, hc, area, cid))
    ccs.sort(key=lambda c: c[0])
    return bw, lbl, ccs, paper


def _split_touching_prefix_cc(
    lbl: np.ndarray,
    pcid0: int,
    px0: int,
    py0: int,
    pw0: int,
    ph0: int,
    prefix_mask: np.ndarray,
    sub_mask: np.ndarray,
) -> Tuple[bool, Optional[int], Optional[int]]:
    """Split a wide leading CC where prefix touches the first lowered subscript digit."""
    if pw0 < 0.78 * ph0:
        return False, None, None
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
    if split_rel == -1:
        return False, None, None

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
    if sy_tmp.size < 8:
        return False, None, None
    y0_sub = int(sy_tmp.min())
    return True, y0_sub, int(sy_tmp.max()) - y0_sub + 1


def _collect_subscript_ccs(
    rest_ccs: Sequence[_CCEntry],
    lbl: np.ndarray,
    sub_mask: np.ndarray,
    *,
    py0: int,
    ph0: int,
    cw_in: int,
    sub_ccs_used: int,
    last_x1: int,
    sub_first_y0: Optional[int],
    sub_first_h: Optional[int],
) -> int:
    """Append lowered subscript CCs to `sub_mask`, stopping at trailing values or border junk."""
    sub_top_min = py0 + max(2, int(round(0.16 * ph0)))
    for cx, cy, cw_c, ch_c, carea, ccid in rest_ccs:
        gap_x = cx - last_x1
        if sub_ccs_used > 0 and gap_x > max(6, int(round(0.28 * ph0))):
            break
        if gap_x > max(12, int(round(0.85 * ph0))):
            break
        if cy < sub_top_min and ch_c >= 0.75 * ph0:
            break
        if sub_ccs_used > 0 and sub_first_y0 is not None and sub_first_h is not None:
            if (cy <= sub_first_y0 - max(4, int(round(0.14 * ph0)))) and (ch_c >= sub_first_h * 1.08):
                break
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
    return sub_ccs_used


def _render_subscript_views(
    clean: np.ndarray,
    prefix_mask: np.ndarray,
    sub_mask: np.ndarray,
    paper: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """Synthesize `(orig_bgr, comb_bgr, pref_bgr, sub_bgr, sub_aspect)` smooth grayscale views."""
    ch_in, cw_in = clean.shape[:2]
    k3 = np.ones((3, 3), dtype=np.uint8)

    def _extract_smooth_patch(mask_u8: np.ndarray, other_u8: np.ndarray) -> Tuple[np.ndarray, int, int]:
        ys, xs = np.nonzero(mask_u8)
        y0_m, y1_m = int(ys.min()), int(ys.max()) + 1
        x0_m, x1_m = int(xs.min()), int(xs.max()) + 1
        keep = (cv2.dilate(mask_u8, k3) > 0) & (other_u8 == 0)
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

    sc_o = 34.0 / float(max(1, orig_patch.shape[0]))
    orig_res = cv2.resize(
        orig_patch, (max(8, int(round(orig_patch.shape[1] * sc_o))), 34), interpolation=cv2.INTER_CUBIC
    )
    orig_im = cv2.copyMakeBorder(orig_res, 7, 7, 14, 14, cv2.BORDER_CONSTANT, value=paper)

    t_ph, t_sh = 34, 31
    t_pw = max(6, int(round(p_patch.shape[1] * (t_ph / float(max(1, p_patch.shape[0]))))))
    t_sw = max(6, int(round(s_patch.shape[1] * (t_sh / float(max(1, s_patch.shape[0]))))))
    p_res = cv2.resize(p_patch, (t_pw, t_ph), interpolation=cv2.INTER_CUBIC)
    s_res = cv2.resize(s_patch, (t_sw, t_sh), interpolation=cv2.INTER_CUBIC)
    gap = max(3, int(round(0.10 * t_ph)))
    comb = np.full((t_ph + 14, t_pw + gap + t_sw + 28), paper, dtype=np.uint8)
    comb[7 : 7 + t_ph, 14 : 14 + t_pw] = p_res
    comb[7 + (t_ph - t_sh) : 7 + t_ph, 14 + t_pw + gap : 14 + t_pw + gap + t_sw] = s_res

    pref_im = cv2.copyMakeBorder(p_res, 7, 7, 16, 16, cv2.BORDER_CONSTANT, value=paper)
    t_sub_only = 30
    t_sw_only = max(8, int(round(s_patch.shape[1] * (t_sub_only / float(max(1, s_patch.shape[0]))))))
    s_only_res = cv2.resize(s_patch, (t_sw_only, t_sub_only), interpolation=cv2.INTER_CUBIC)
    sub_im = cv2.copyMakeBorder(s_only_res, 9, 9, 16, 16, cv2.BORDER_CONSTANT, value=paper)

    return (
        cv2.cvtColor(orig_im, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(comb, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(pref_im, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sub_im, cv2.COLOR_GRAY2BGR),
        float(s_wc) / float(max(1, s_hc)),
    )


def segment_prefix_and_subscript(
    crop_gray: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """
    Detect lowered-subscript RefDes geometry (`R₅₇`, `C₇₅`, `C₁₀₀`, `R₆₁`, `Q₁₆`)
    in an upright horizontal-reading crop and synthesize 4 smooth-grayscale BGR views
    plus `sub_aspect`. Returns `None` if the crop does NOT exhibit lowered subscript geometry.
    """
    clean = strip_crop_borders_smooth(crop_gray)
    if clean is None or clean.size == 0:
        return None
    ch_in, cw_in = clean.shape[:2]
    if ch_in < 10 or cw_in < 10:
        return None

    bw, lbl, ccs, paper = _extract_sorted_ink_ccs(clean)
    if not ccs:
        return None
    y_min = min(c[1] for c in ccs)
    y_max = max(c[1] + c[3] for c in ccs)
    h_line = max(1, y_max - y_min)
    if h_line < 10:
        return None

    tall_top_lim = y_min + max(3, int(round(0.22 * h_line)))
    start_idx = 0
    while start_idx < len(ccs) and ccs[start_idx][3] < 0.42 * h_line and ccs[start_idx][4] < 16:
        start_idx += 1
    if start_idx >= len(ccs):
        return None

    px0, py0, pw0, ph0, _, pcid0 = ccs[start_idx]
    if py0 > tall_top_lim or ph0 < 0.48 * h_line:
        return None

    prefix_mask = np.zeros_like(bw)
    sub_mask = np.zeros_like(bw)
    did_touch_split, sub_first_y0, sub_first_h = _split_touching_prefix_cc(
        lbl, pcid0, px0, py0, pw0, ph0, prefix_mask, sub_mask
    )

    rest_ccs = ccs[start_idx + 1 :]
    if not did_touch_split:
        prefix_mask[lbl == pcid0] = 1
        # Support 2-letter prefixes (`VR`, `TC`, `VC`, `IC`, `ZD`, `TR`, `CR`) before lowered subscripts
        if len(rest_ccs) >= 2:
            c2, c3 = rest_ccs[0], rest_ccs[1]
            if (
                c2[1] <= tall_top_lim
                and c2[3] >= 0.72 * ph0
                and (c2[0] - (px0 + pw0)) <= max(6, int(0.45 * ph0))
                and c3[1] >= py0 + max(2, int(round(0.18 * ph0)))
                and c3[3] <= 0.82 * ph0
            ):
                prefix_mask[lbl == c2[5]] = 1
                rest_ccs = rest_ccs[1:]

    last_x1 = (
        int(np.nonzero(sub_mask)[1].max()) + 1
        if did_touch_split
        else int(np.nonzero(prefix_mask)[1].max()) + 1
    )
    sub_ccs_used = _collect_subscript_ccs(
        rest_ccs,
        lbl,
        sub_mask,
        py0=py0,
        ph0=ph0,
        cw_in=cw_in,
        sub_ccs_used=1 if did_touch_split else 0,
        last_x1=last_x1,
        sub_first_y0=sub_first_y0,
        sub_first_h=sub_first_h,
    )
    if sub_ccs_used == 0 or not np.any(sub_mask):
        return None
    return _render_subscript_views(clean, prefix_mask, sub_mask, paper)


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
# 2. Position-Aware Constrained CTC Decode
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

    cand, sc = _electronics_ocr._validate_and_decode_refdes(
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
    t_len = prob_tv.shape[0]
    out = np.zeros((t_len, len(keys)), dtype=np.float32)
    for ki, k in enumerate(keys):
        acc = np.zeros(t_len, dtype=np.float32)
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
    genuine blank valleys (`1 - P(blank) < nonblank_thr`), never splitting oscillating
    frames of the same physical digit/prefix alias.
    """
    t_len = prob_tv.shape[0]
    p_nonblank = 1.0 - prob_tv[:, 0]
    top_idx = np.argmax(prob_tv, axis=1)
    sym_top = np.argmax(symbol_scores, axis=1) if symbol_scores is not None else None
    sym_max = np.max(symbol_scores, axis=1) if symbol_scores is not None else None

    runs: List[List[int]] = []
    cur: List[int] = []
    for t in range(t_len):
        if p_nonblank[t] >= nonblank_thr:
            should_split = False
            if cur:
                prev_t = cur[-1]
                if sym_top is not None and sym_max is not None:
                    if (
                        int(sym_top[t]) != int(sym_top[prev_t])
                        and float(sym_max[t]) >= 0.72
                        and float(sym_max[prev_t]) >= 0.72
                    ):
                        should_split = True
                elif (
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
        elif cur:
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


# ---------------------------------------------------------------------------
# 3. Pass A: Verify RefDes & Rescue Garbled Non-Subscript `other` Tokens
# ---------------------------------------------------------------------------


def _is_garbled_refdes_candidate(tok: AnnotatedTextToken) -> bool:
    raw = (tok.raw_text or tok.text or "").strip()
    if not raw or len(raw) < 2 or len(raw) > 16:
        return False
    bw, bh = tok.bbox[2], tok.bbox[3]
    if min(bw, bh) < 10 or max(bw, bh) > 260:
        return False
    if tok.role == "refdes":
        if raw.endswith("!"):
            return True
        return bool(_RE_SUSPICIOUS_RAW_REFDES.fullmatch(raw)) and len(re.sub(r"[^0-9]", "", tok.text)) < 2
    if tok.role != "other":
        return False
    if raw[0] not in _CAND_FIRST_CHARS or _RE_NOT_REFDES_CAND.fullmatch(raw):
        return False
    return len(raw.split()) < 3


def _crop_upright_token(
    src_gray: np.ndarray, tok: AnnotatedTextToken
) -> Optional[Tuple[np.ndarray, str, bool]]:
    """Return `(crop_upright, used_dir, is_vert)` for `tok`, or None if out of bounds."""
    h_img, w_img = src_gray.shape[:2]
    x, y, w, h = tok.bbox
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(w_img, int(x + w)), min(h_img, int(y + h))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    rc = src_gray[y0:y1, x0:x1]
    is_v = (tok.direction in ("V", "V_DOWN")) or (h > 1.35 * max(1, w))
    if is_v:
        rot_c = cv2.ROTATE_90_COUNTERCLOCKWISE if tok.direction == "V_DOWN" else cv2.ROTATE_90_CLOCKWISE
        udir = tok.direction if tok.direction in ("V", "V_DOWN") else "V"
        return cv2.rotate(rc, rot_c), udir, True
    return rc, "H", False


def _collect_pass_a_candidates(
    src_gray: np.ndarray,
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[
    List[Tuple[AnnotatedTextToken, str, np.ndarray, bool]],
    List[Tuple[AnnotatedTextToken, str, np.ndarray]],
]:
    """Collect existing `refdes` verification crops and plain garbled `other` rescue crops."""
    elec_ref_verify: List[Tuple[AnnotatedTextToken, str, np.ndarray, bool]] = []
    elec_other_plain: List[Tuple[AnnotatedTextToken, str, np.ndarray]] = []

    for tok in tokens:
        if not _is_garbled_refdes_candidate(tok):
            if tok.role != "refdes":
                continue
            bw_t, bh_t = tok.bbox[2], tok.bbox[3]
            if not (10 <= min(bw_t, bh_t) and max(bw_t, bh_t) <= 220):
                continue
            cropped = _crop_upright_token(src_gray, tok)
            if cropped is None:
                continue
            crop_u, udir, _ = cropped
            seg_r = segment_prefix_and_subscript(crop_u)
            if seg_r is not None:
                elec_ref_verify.append((tok, udir, cv2.cvtColor(seg_r[0], cv2.COLOR_BGR2GRAY), True))
            elif tok.score < 0.86:
                pv_r = prepare_plain_refdes_view(crop_u)
                if pv_r is not None:
                    elec_ref_verify.append((tok, udir, cv2.cvtColor(pv_r, cv2.COLOR_BGR2GRAY), False))
            continue

        if tok.role != "other":
            continue
        cropped = _crop_upright_token(src_gray, tok)
        if cropped is None:
            continue
        crop_up, used_dir, is_vert = cropped
        seg = segment_prefix_and_subscript(crop_up)
        if seg is None and is_vert:
            crop_alt = cv2.rotate(crop_up, cv2.ROTATE_180)
            if segment_prefix_and_subscript(crop_alt) is not None:
                continue
        if seg is None:
            pv_o = prepare_plain_refdes_view(crop_up)
            if pv_o is not None:
                elec_other_plain.append((tok, used_dir, cv2.cvtColor(pv_o, cv2.COLOR_BGR2GRAY)))

    return elec_ref_verify, elec_other_plain


def _apply_refdes_verify_results(
    elec_ref_verify: Sequence[Tuple[AnnotatedTextToken, str, np.ndarray, bool]],
    probs: Sequence[Optional[np.ndarray]],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    blank_idx: int,
    classify_fn: Callable[[str], Dict[str, Any]],
    classify_cat_fn: Callable[[AnnotatedTextToken], str],
) -> int:
    """Apply batched verification results to existing `role='refdes'` tokens in place."""
    rescued = 0
    for k, (tok, _used_dir, _crop_g, has_sub_geom) in enumerate(elec_ref_verify):
        p_tv = probs[k] if k < len(probs) else None
        if p_tv is None:
            continue
        old_m = re.match(r"^([A-Z]+)(\d+)", tok.text.strip().upper())
        if not old_m:
            continue
        old_pref, old_digs = old_m.group(1), old_m.group(2)
        e_cand, e_sc = _electronics_ocr._validate_and_decode_refdes(
            p_tv, vocab, c2i, allowed_prefixes=[old_pref[0]], blank_idx=blank_idx
        )
        if not e_cand or e_cand.upper() == tok.text.strip().upper():
            continue
        info = classify_fn(e_cand)
        if info.get("role") != "refdes":
            continue
        new_text = str(info["text"])
        new_digs = re.sub(r"[^0-9]", "", new_text)
        if len(new_digs) > len(old_digs):
            min_bar = 0.80 if has_sub_geom else 0.88
        elif len(new_digs) == len(old_digs):
            min_bar = 0.85 if (has_sub_geom or tok.score < 0.85) else 0.93
            tex = tok.extra or {}
            if tex.get("native_eocr") or tex.get("source") == "yolo_text":
                min_bar = max(min_bar, float(tok.score) + 0.04)
        else:
            min_bar = 0.95 if tok.score < 0.72 else 1.01
        if e_sc >= min_bar:
            tok.text = new_text
            tok.comp_hint = info.get("comp_hint")
            tok.score = max(float(tok.score), round(float(e_sc), 3))
            tok.category = classify_cat_fn(tok)
            rescued += 1
    return rescued


def _apply_other_plain_results(
    elec_other_plain: Sequence[Tuple[AnnotatedTextToken, str, np.ndarray]],
    probs: Sequence[Optional[np.ndarray]],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    blank_idx: int,
    classify_fn: Callable[[str], Dict[str, Any]],
    classify_cat_fn: Callable[[AnnotatedTextToken], str],
) -> int:
    """Apply batched rescue results to non-subscript garbled `role='other'` tokens in place."""
    rescued = 0
    for k, (tok, used_dir, _crop_g) in enumerate(elec_other_plain):
        p_tv = probs[k] if k < len(probs) else None
        if p_tv is None:
            continue
        raw_s = (tok.raw_text or tok.text or "").strip()
        is_all_digs = bool(re.fullmatch(r"\d+", raw_s))
        ap = ["R", "C", "Q", "D"] if is_all_digs else None
        e_cand, e_sc = _electronics_ocr._validate_and_decode_refdes(
            p_tv, vocab, c2i, allowed_prefixes=ap, blank_idx=blank_idx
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
        tok.angle_deg = direction_to_angle(used_dir)
        tok.category = classify_cat_fn(tok)
        rescued += 1
    return rescued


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
    100% RapidOCR-free in-place batched verification & rescue of RefDes tokens
    powered exclusively by `electronics_ocr`:
      1. Verifies existing lowered-subscript / moderate-conf `role="refdes"` tokens.
      2. Rescues non-subscript garbled `role="other"` tokens.

    Returns the number of tokens rescued / refined.
    """
    del eng, min_conf  # Kept in signature for API backwards compatibility
    if gray is None or gray.size == 0 or not tokens or not _electronics_ocr.is_electronics_ocr_available():
        return 0

    eff_classify = classify_fn or classify_text_token
    eff_classify_cat = classify_cat_fn or classify_token_category
    src_gray = strip_colored_highlights_for_ocr(to_gray_uint8(gray), bgr)

    elec_ref_verify, elec_other_plain = _collect_pass_a_candidates(src_gray, tokens)
    if not elec_ref_verify and not elec_other_plain:
        return 0

    elec_inputs = [item[2] for item in elec_ref_verify] + [item[2] for item in elec_other_plain]
    elec_probs_all, elec_meta = _electronics_ocr._infer_probs_batched(elec_inputs, strip_borders=False)
    if elec_meta is None or len(elec_probs_all) != len(elec_inputs):
        return 0

    vocab: Sequence[str] = elec_meta["vocab"]
    c2i: Dict[str, int] = elec_meta["c2i"]
    blank_idx = int(elec_meta.get("blank_idx", 0))
    n_ref = len(elec_ref_verify)

    rescued = _apply_refdes_verify_results(
        elec_ref_verify, elec_probs_all[:n_ref], vocab, c2i, blank_idx, eff_classify, eff_classify_cat
    )
    rescued += _apply_other_plain_results(
        elec_other_plain, elec_probs_all[n_ref:], vocab, c2i, blank_idx, eff_classify, eff_classify_cat
    )
    return rescued


# ---------------------------------------------------------------------------
# 4. Pass B: Component-Anchored RefDes Rescue (All Missing Components!)
# ---------------------------------------------------------------------------


def _extract_compact_horizontal_boxes(strip_gray: np.ndarray) -> List[BBox]:
    """Segment compact horizontal text-word candidate boxes `(x0, y0, x1, y1)` in a clean strip."""
    return extract_cc_text_boxes(strip_gray, axis="H")


def _extract_compact_vertical_boxes(strip_gray: np.ndarray) -> List[BBox]:
    """Segment compact vertical text-word candidate boxes `(x0, y0, x1, y1)` in a clean strip."""
    sh, sw = strip_gray.shape[:2]
    if sh < 16 or sw < 12:
        return []
    rot = cv2.rotate(strip_gray, cv2.ROTATE_90_CLOCKWISE)
    hboxes = _extract_compact_horizontal_boxes(rot)
    out: List[BBox] = []
    for rx0, ry0, rx1, ry1 in hboxes:
        ox0, ox1 = max(0, ry0), min(sw, ry1)
        oy0, oy1 = max(0, sh - rx1), min(sh, sh - rx0)
        if ox1 - ox0 >= 12 and oy1 - oy0 >= 18:
            out.append((ox0, oy0, ox1, oy1))
    return out


def _element_has_nearby_compatible_refdes(
    el: Element,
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


def _is_strip_box_covered(
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    direction: str,
    near_toks: Sequence[AnnotatedTextToken],
    seen_boxes: Sequence[Tuple[int, int, int, int, str]],
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]],
) -> bool:
    """Return True if candidate strip box is excluded, already covered by a RefDes/PN, or duplicate."""
    if exclude_rects:
        cx_m, cy_m = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
        for rx0, ry0, rx1, ry1 in exclude_rects:
            if rx0 <= cx_m <= rx1 and ry0 <= cy_m <= ry1:
                return True
    ba = float(max(1, (bx1 - bx0) * (by1 - by0)))
    for tk in near_toks:
        if tk.role in ("refdes", "multi_refdes", "part_number") and tk.score >= 0.50:
            tx, ty, tw, th = tk.bbox
            ix0, iy0 = max(bx0, tx), max(by0, ty)
            ix1, iy1 = min(bx1, tx + tw), min(by1, ty + th)
            if ix1 > ix0 and iy1 > iy0:
                if float((ix1 - ix0) * (iy1 - iy0)) / max(1.0, min(ba, float(max(1, tw * th)))) >= 0.65:
                    return True
    for px0, py0, px1, py1, pdir in seen_boxes:
        if pdir != direction:
            continue
        ix0, iy0 = max(bx0, px0), max(by0, py0)
        ix1, iy1 = min(bx1, px1), min(by1, py1)
        if ix1 > ix0 and iy1 > iy0:
            pa = float(max(1, (px1 - px0) * (py1 - py0)))
            if float((ix1 - ix0) * (iy1 - iy0)) / max(1.0, min(ba, pa)) >= 0.68:
                return True
    return False


def _build_component_search_strips(
    el: Element, is_ic: bool, lx0: int, ly0: int, lx1: int, ly1: int, rw: int, rh: int
) -> List[Tuple[int, int, int, int, str]]:
    """Build flanking search strips `(sx0, sy0, sx1, sy1, mode)` around a component."""
    if is_ic:
        return [(max(0, lx0 - 16), max(0, ly0 - 42), min(rw, lx1 + 16), min(rh, ly1 + 42), "H")]
    if _is_vertical_element(el):
        return [
            (0, max(0, ly0 - 38), max(0, lx0 + 2), min(rh, ly1 + 38), "BOTH"),
            (min(rw, lx1 - 2), max(0, ly0 - 38), rw, min(rh, ly1 + 38), "BOTH"),
            (max(0, lx0 - 36), 0, min(rw, lx1 + 36), max(0, ly0 + 2), "BOTH"),
            (max(0, lx0 - 36), min(rh, ly1 - 2), min(rw, lx1 + 36), rh, "BOTH"),
        ]
    return [
        (max(0, lx0 - 36), 0, min(rw, lx1 + 36), max(0, ly0 + 2), "H"),
        (max(0, lx0 - 36), min(rh, ly1 - 2), min(rw, lx1 + 36), rh, "H"),
        (0, max(0, ly0 - 28), max(0, lx0 + 2), min(rh, ly1 + 28), "BOTH"),
        (min(rw, lx1 - 2), max(0, ly0 - 28), rw, min(rh, ly1 + 28), "BOTH"),
    ]


def _collect_missing_refdes_candidates(
    src_gray: np.ndarray,
    bgr: Optional[np.ndarray],
    target_els: Sequence[Element],
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    el_grid: Dict[Tuple[int, int], List[BBox]],
    cell: int,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]],
) -> Tuple[List[Tuple[int, int, int, int, str, str]], List[np.ndarray]]:
    """Scan flanking strips around unlabeled elements and prepare plain RefDes crops."""
    h_img, w_img = src_gray.shape[:2]
    plain_meta: List[Tuple[int, int, int, int, str, str]] = []
    plain_imgs: List[np.ndarray] = []
    seen_boxes: List[Tuple[int, int, int, int, str]] = []

    for el in target_els:
        ex, ey, ew, eh = el.bbox
        gx, gy = int(el.cx // cell), int(el.cy // cell)
        near_toks = [t for dy in (-1, 0, 1) for dx in (-1, 0, 1) for t in tok_grid.get((gx + dx, gy + dy), ())]
        span = max(ew, eh)
        is_ic = el.comp_type in ("ic", "opamp", "opamp2")
        pad_x = max(48, min(95, int(round(0.45 * span)))) if is_ic else max(56, min(115, int(round(1.55 * span))))
        pad_y = max(48, min(95, int(round(0.45 * span)))) if is_ic else max(46, min(95, int(round(1.20 * span))))
        rx0, ry0 = max(0, ex - pad_x), max(0, ey - pad_y)
        rx1, ry1 = min(w_img, ex + ew + pad_x), min(h_img, ey + eh + pad_y)
        if rx1 - rx0 < 24 or ry1 - ry0 < 24:
            continue

        has_bgr = bgr is not None and bgr.shape[:2] == (h_img, w_img)
        roi_bgr = bgr[ry0:ry1, rx0:rx1] if has_bgr else cv2.cvtColor(src_gray[ry0:ry1, rx0:rx1], cv2.COLOR_GRAY2BGR)
        near_boxes: List[BBox] = [
            (bx - rx0, by - ry0, bw_o, bh_o)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            for bx, by, bw_o, bh_o in el_grid.get((gx + dx, gy + dy), ())
            if not (is_ic and (bx, by, bw_o, bh_o) == (ex, ey, ew, eh))
            and (bx + bw_o) >= rx0 and bx <= rx1 and (by + bh_o) >= ry0 and by <= ry1
        ]
        clean_roi_bgr = clean_image_for_vertical_ocr(
            roi_bgr, None, bgr=roi_bgr if has_bgr else None, component_bboxes=near_boxes, min_wire_len=44
        )
        clean_roi_g = cv2.cvtColor(clean_roi_bgr, cv2.COLOR_BGR2GRAY)
        rh, rw = clean_roi_g.shape[:2]
        strips = _build_component_search_strips(el, is_ic, ex - rx0, ey - ry0, ex - rx0 + ew, ey - ry0 + eh, rw, rh)

        for sx0, sy0, sx1, sy1, mode in strips:
            if sx1 - sx0 < 14 or sy1 - sy0 < 14:
                continue
            sub_strip = clean_roi_g[sy0:sy1, sx0:sx1]
            axis_runs: List[Tuple[str, List[BBox]]] = []
            if mode in ("H", "BOTH"):
                axis_runs.append(("H", _extract_compact_horizontal_boxes(sub_strip)))
            if mode in ("V", "BOTH"):
                axis_runs.append(("V", _extract_compact_vertical_boxes(sub_strip)))
            for base_dir, boxes in axis_runs:
                for cx0, cy0, cx1, cy1 in boxes:
                    gx0, gy0 = rx0 + sx0 + cx0, ry0 + sy0 + cy0
                    gx1, gy1 = rx0 + sx0 + cx1, ry0 + sy0 + cy1
                    if _is_strip_box_covered(gx0, gy0, gx1, gy1, base_dir, near_toks, seen_boxes, exclude_rects):
                        continue
                    seen_boxes.append((gx0, gy0, gx1, gy1, base_dir))
                    raw_g = src_gray[gy0:gy1, gx0:gx1]
                    crop_base = cv2.rotate(raw_g, cv2.ROTATE_90_CLOCKWISE) if base_dir == "V" else raw_g
                    pv = prepare_plain_refdes_view(crop_base)
                    if pv is not None:
                        plain_meta.append((gx0, gy0, gx1, gy1, base_dir, el.comp_type))
                        plain_imgs.append(cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY))

    return plain_meta, plain_imgs


def _decode_and_emit_missing_refdes(
    plain_meta: Sequence[Tuple[int, int, int, int, str, str]],
    all_probs: Sequence[Optional[np.ndarray]],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    blank_idx: int,
) -> List[AnnotatedTextToken]:
    """Decode plain component-anchored RefDes candidates with exact prefix verification."""
    new_tokens: List[AnnotatedTextToken] = []
    strict_types = ("transformer", "ind", "ic", "opamp", "opamp2")
    for j, (gx0, gy0, gx1, gy1, tdir, ctype) in enumerate(plain_meta):
        prob_tv = all_probs[j]
        if prob_tv is None:
            continue
        allowed_p = _COMP_ALLOWED_PREFIXES.get(ctype) or []
        valid_fp = _COMP_VALID_FULL_PREFIXES.get(ctype) or set()
        strict_exact = 0.55 if ctype in strict_types else 0.45
        min_plain = 0.84 if ctype in strict_types else 0.74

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
            angle_deg=direction_to_angle(tdir),
        )
        tok.category = classify_token_category(tok)
        new_tokens.append(tok)
    return new_tokens


def rescue_missing_component_refdes(
    gray: np.ndarray,
    binary: Optional[np.ndarray],
    elements: Sequence[Element],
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
      - Runs ONE single batched `electronics_ocr` ONNX forward pass over smooth plain
        crops constrained strictly to each component's valid RefDes prefixes.
    """
    del binary, eng  # Kept in signature for API backwards compatibility
    if not elements or gray is None or gray.size == 0 or not _electronics_ocr.is_electronics_ocr_available():
        return []

    src_gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    cell = 160
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tk in existing_tokens:
        tok_grid[(int(tk.cx // cell), int(tk.cy // cell))].append(tk)

    el_grid: Dict[Tuple[int, int], List[BBox]] = defaultdict(list)
    for e in elements:
        if e.comp_type != "gnd":
            el_grid[(int(e.cx // cell), int(e.cy // cell))].append(e.bbox)

    target_els = [
        el
        for el in elements
        if el.comp_type in _COMP_ALLOWED_PREFIXES
        and not _element_has_nearby_compatible_refdes(
            el,
            [
                t
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                for t in tok_grid.get((int(el.cx // cell) + dx, int(el.cy // cell) + dy), ())
            ],
        )
    ]
    if not target_els:
        return []

    plain_meta, plain_imgs = _collect_missing_refdes_candidates(
        src_gray, bgr, target_els, tok_grid, el_grid, cell, exclude_rects
    )
    if not plain_meta:
        return []

    all_probs, elec_meta = _electronics_ocr._infer_probs_batched(plain_imgs, strip_borders=False)
    if elec_meta is None or len(all_probs) != len(plain_imgs):
        return []

    return _decode_and_emit_missing_refdes(
        plain_meta, all_probs, elec_meta["vocab"], elec_meta["c2i"], int(elec_meta.get("blank_idx", 0))
    )


# ---------------------------------------------------------------------------
# 5. Two-Pass Collision-Free RefDes Assignment (No Stealing + Source Tagging)
# ---------------------------------------------------------------------------


def assign_collision_free_refdes(
    items: Sequence[Tuple[Element, str]],
) -> List[Tuple[str, str, Optional[str]]]:
    """Preserve exact OCR-recognized RefDes without inventing synthetic auto-numbers."""
    return [(r, "ocr", None) if (r := (el.refdes or "").strip()) else ("", "none", None) for el, _ in items]
