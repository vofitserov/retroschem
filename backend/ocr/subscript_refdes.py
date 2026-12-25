"""Vintage subscript RefDes segmentation, constrained CTC decoding, and component-anchored RefDes rescue.

Stage: Stage 2 & Stage 3 (Subscript-Style RefDes Rescue & Component-Anchored Missing-RefDes Recovery).
Provides RapidOCR-free batched `electronics_ocr` ONNX passes:
  - Pass A (Stage 2, `rescue_subscript_refdes_tokens`): verifies lowered-subscript / low-confidence
    `refdes` tokens and rescues garbled `other` tokens in place during tile OCR extraction.
  - Pass B (Stage 3, `prepare_missing_component_refdes_candidates` / `rescue_missing_component_refdes`):
    recovers missing RefDes labels around detected components using component-valid prefix constraints.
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
from .common import PART_FAMILY_PREFIX_PATTERN
from .primitives import (
    build_component_refdes_prefix_tables,
    direction_to_angle,
    extract_cc_text_boxes,
    is_vertical_element as _is_vertical_element,
    strip_colored_highlights_for_ocr,
    strip_crop_borders_smooth,
    to_gray_uint8,
)
from .vertical_ocr import clean_image_for_vertical_ocr, mask_component_bodies

BBox = Tuple[int, int, int, int]
_CCEntry = Tuple[int, int, int, int, int, int]  # (x, y, w, h, area, cid)

# Valid RefDes prefixes per component type (single-sourced from backend.common.part_registry)
_COMP_ALLOWED_PREFIXES, _COMP_VALID_FULL_PREFIXES = build_component_refdes_prefix_tables()

# Raw tokens that are definitely NOT garbled RefDes (pure prose, units, part families, voltages)
_RE_NOT_REFDES_CAND = re.compile(
    r"^(?:"
    r"AC|DC|IN|OUT|GND|COM|VCC|VEE|VDD|VSS|NC|TP|CH|AM|FM|IF|RF|AF|PHONO|AUX|MIC|TAPE|"
    r"[+-]?\d+(?:\.\d+)?[VvKkMmUuPpNnΩ]|"
    r"\d+(?:\.\d+)?/\d+(?:\.\d+)?[Vv]?|"
    rf"{PART_FAMILY_PREFIX_PATTERN}"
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
    """Adaptively binarize a border-stripped grayscale crop and return non-speck 8-connected ink CCs sorted left-to-right.

    Stage: Stage 2 (Offline OCR & Text Removal — Subscript Geometry Segmentation).
    Inputs: `clean` (border-stripped `uint8` grayscale upright crop).
    Outputs: `(bw, lbl, ccs, paper)` where `bw` is 0/1 foreground, `lbl` is the CC label map, `ccs` is `(x, y, w, h, area, cid)` sorted by `x`, and `paper` is estimated background gray level.
    """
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
    """Split a wide leading CC where a tall prefix letter touches the first lowered subscript digit.

    Locates the column-top drop transition, skips thin low bridge columns, and writes separated masks in place.
    Stage: Stage 2 (Offline OCR & Text Removal — Subscript Geometry Segmentation).
    Inputs: `lbl` (CC label map), leading CC ID `pcid0` and bbox `(px0, py0, pw0, ph0)`, mutable `prefix_mask` and `sub_mask` (`uint8` 0/1 arrays).
    Outputs: `(did_split, sub_y0, sub_h)` indicating whether a split succeeded and the vertical bounds of the extracted subscript part.
    """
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
    """Append consecutive lowered subscript digit CCs into `sub_mask`, halting at trailing tokens or border junk.

    Stage: Stage 2 (Offline OCR & Text Removal — Subscript Geometry Segmentation).
    Inputs: `rest_ccs` (left-to-right CCs after prefix), `lbl`, mutable `sub_mask`, prefix bounds `py0`/`ph0`, crop width `cw_in`, running `sub_ccs_used`/`last_x1`/`sub_first_y0`/`sub_first_h`.
    Outputs: Updated count of subscript CCs accumulated into `sub_mask`.
    """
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


def _render_orig_subscript_view(
    clean: np.ndarray,
    prefix_mask: np.ndarray,
    sub_mask: np.ndarray,
    paper: int,
) -> Optional[np.ndarray]:
    """Validate segmented prefix/subscript extents and render a padded 48px-tall smooth grayscale CRNN view.

    Stage: Stage 2 (Offline OCR & Text Removal — Subscript Geometry Segmentation).
    Inputs: `clean` (`uint8` grayscale crop), `prefix_mask` and `sub_mask` (`uint8` 0/1 masks), `paper` (background gray value).
    Outputs: 48px-tall padded `uint8` grayscale view isolating prefix + subscript ink, or `None` if extents are too small.
    """
    p_ys = np.nonzero(prefix_mask)[0]
    s_ys, s_xs = np.nonzero(sub_mask)
    if p_ys.size == 0 or s_ys.size == 0:
        return None
    p_hc = int(p_ys.max()) - int(p_ys.min()) + 1
    s_hc = int(s_ys.max()) - int(s_ys.min()) + 1
    s_wc = int(s_xs.max()) - int(s_xs.min()) + 1
    if p_hc < 8 or s_hc < 4 or s_wc < 3:
        return None

    ch_in, cw_in = clean.shape[:2]
    both_mask = np.clip(prefix_mask + sub_mask, 0, 1).astype(np.uint8)
    ys, xs = np.nonzero(both_mask)
    by0, by1 = max(0, int(ys.min()) - 1), min(ch_in, int(ys.max()) + 2)
    bx0, bx1 = max(0, int(xs.min()) - 1), min(cw_in, int(xs.max()) + 2)
    keep = cv2.dilate(both_mask, np.ones((3, 3), dtype=np.uint8)) > 0
    orig_patch = np.full((by1 - by0, bx1 - bx0), paper, dtype=np.uint8)
    ksub = keep[by0:by1, bx0:bx1]
    orig_patch[ksub] = clean[by0:by1, bx0:bx1][ksub]

    sc_o = 34.0 / float(max(1, orig_patch.shape[0]))
    orig_res = cv2.resize(
        orig_patch, (max(8, int(round(orig_patch.shape[1] * sc_o))), 34), interpolation=cv2.INTER_CUBIC
    )
    return cv2.copyMakeBorder(orig_res, 7, 7, 14, 14, cv2.BORDER_CONSTANT, value=paper)


def segment_prefix_and_subscript(
    crop_gray: np.ndarray,
) -> Optional[np.ndarray]:
    """Detect lowered-subscript RefDes geometry in an upright crop and render a clean 48px grayscale view.

    Handles both touching prefix-subscript CCs and 2-letter prefixes (`VR`, `TC`, `IC`, `ZD`, etc.) before lowered digits.
    Stage: Stage 2 (Offline OCR & Text Removal — Subscript Geometry Segmentation).
    Inputs: `crop_gray` (upright horizontal-reading `uint8` grayscale crop).
    Outputs: 48px-tall smooth `uint8` grayscale view covering prefix and subscript ink, or `None` if no subscript geometry is found.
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
    return _render_orig_subscript_view(clean, prefix_mask, sub_mask, paper)


def prepare_plain_refdes_view(crop_gray: np.ndarray) -> Optional[np.ndarray]:
    """Strip borders, tightly crop foreground ink, and resize/pad an upright RefDes crop to a 48px BGR view.

    Stage: Stage 2 & Stage 3 (RefDes OCR Rescue — Plain Crop Preparation).
    Inputs: `crop_gray` (upright horizontal-reading `uint8` grayscale crop).
    Outputs: 48px-tall padded `uint8` BGR image ready for `electronics_ocr`, or `None` if foreground ink is too small.
    """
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
    """Compute the peak probability of `pref_ch` within the first non-blank CTC time run.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Constrained CTC Decoding).
    Inputs: `prob_tv` (float softmax array of shape `(T, V)`), `pref_ch` (single prefix char), `c2i` (char-to-index map), `blank_idx`.
    Outputs: Peak probability float in `[0.0, 1.0]` (or `0.0` if character/run is absent).
    """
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
    """Decode a grammar-constrained RefDes from `electronics_ocr` CTC probabilities with optional prefix gating.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Constrained CTC Decoding).
    Inputs: `prob_tv` (optional `(T, V)` CTC probability matrix), `vocab`/`c2i`/`blank_idx`, component-allowed prefix constraints, `strict_exact_prefix_min` floor.
    Outputs: `(refdes_text, confidence)` tuple, or `(None, 0.0)` if decoding or exact-prefix verification fails.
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
                return None, 0.0
        return cand, float(sc)
    return None, 0.0


# ---------------------------------------------------------------------------
# 3. Pass A: Verify RefDes & Rescue Garbled Non-Subscript `other` Tokens
# ---------------------------------------------------------------------------


def _is_garbled_refdes_candidate(tok: AnnotatedTextToken) -> bool:
    """Test whether a token is a suspicious `refdes` or a potentially garbled `other` RefDes candidate.

    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A RefDes Candidate Filtering).
    Inputs: `tok` (`AnnotatedTextToken` with `role`, `raw_text`/`text`, and `(x, y, w, h)` bbox in `work_px`).
    Outputs: `True` if text length, bbox size, prefix character, and role rules mark `tok` as a rescue candidate; else `False`.
    """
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
    """Crop `tok.bbox` from `src_gray` and rotate vertical labels into upright horizontal reading order.

    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A RefDes Candidate Filtering).
    Inputs: `src_gray` (`uint8` grayscale `work_px` image), `tok` (`AnnotatedTextToken`).
    Outputs: `(crop_upright, used_dir, is_vert)` tuple, or `None` if the clipped crop is smaller than `10x10` px.
    """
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
    """Gather Pass-A RefDes verification crops and non-subscript garbled `other` rescue crops for batch inference.

    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A RefDes Candidate Collection).
    Inputs: `src_gray` (highlight-stripped `uint8` grayscale `work_px` image), `tokens` (sequence of `AnnotatedTextToken`).
    Outputs: `(elec_ref_verify, elec_other_plain)` lists pairing each candidate token with its upright 48px grayscale crop and metadata.
    """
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
                elec_ref_verify.append((tok, udir, seg_r, True))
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
    """Decode batched CRNN probabilities for existing `refdes` tokens and update verified fixes in place.

    Constrains decoding to each token's original first prefix letter and scales acceptance bars by digit-length change and subscript geometry.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A RefDes Verification).
    Inputs: `elec_ref_verify` metadata, aligned CTC `probs`, `vocab`/`c2i`/`blank_idx`, `classify_fn`, `classify_cat_fn`.
    Outputs: Integer count of `refdes` tokens refined in place.
    """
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
    """Decode batched CRNN probabilities for non-subscript garbled `other` tokens and upgrade valid RefDes in place.

    Constrains purely numeric raw strings to `R/C/Q/D` prefixes with a higher `0.90` confidence bar.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A Garbled-Token Rescue).
    Inputs: `elec_other_plain` metadata, aligned CTC `probs`, `vocab`/`c2i`/`blank_idx`, `classify_fn`, `classify_cat_fn`.
    Outputs: Integer count of `other` tokens upgraded to `role="refdes"` in place.
    """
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
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    classify_cat_fn: Optional[Callable[[AnnotatedTextToken], str]] = None,
) -> int:
    """Verify lowered-subscript/moderate-confidence `refdes` tokens and rescue garbled `other` tokens in one batch.

    Strips colored highlights, segments subscript crops, runs one batched `electronics_ocr` forward pass, and updates `tokens` in place.
    Stage: Stage 2 (Offline OCR & Text Removal — Pass-A Subscript & Garbled RefDes Rescue).
    Inputs: `gray` (grayscale or BGR `work_px` image), mutable `tokens` list, optional `bgr`, `classify_fn`, `classify_cat_fn`.
    Outputs: Total count of tokens verified/rescued in place (`0` if inputs are empty or `electronics_ocr` is unavailable).
    """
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
    """Propose compact horizontal word candidate boxes inside a wire-cleaned flanking strip.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Strip Text Proposal).
    Inputs: `strip_gray` (`uint8` grayscale strip crop in local strip coordinates).
    Outputs: List of `(x0, y0, x1, y1)` horizontal candidate bounding boxes in strip pixels.
    """
    return extract_cc_text_boxes(strip_gray, axis="H")


def _extract_compact_vertical_boxes(strip_gray: np.ndarray) -> List[BBox]:
    """Propose compact vertical word candidate boxes inside a wire-cleaned flanking strip via 90-degree rotation.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Strip Text Proposal).
    Inputs: `strip_gray` (`uint8` grayscale strip crop in local strip coordinates).
    Outputs: List of `(x0, y0, x1, y1)` vertical candidate bounding boxes (`w >= 12`, `h >= 18`) mapped back to strip pixels.
    """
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
    """Check whether a detected component already has a nearby `refdes`/`multi_refdes` token with a compatible prefix.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Unlabeled Component Selection).
    Inputs: `el` (`Element` with `comp_type` and `(x, y, w, h)` bbox in `work_px`), `near_tokens` (spatial-grid neighbor tokens).
    Outputs: `True` if `el.comp_type` needs no RefDes or a valid-prefix RefDes (`score >= 0.42`) lies within `max(76, 1.45 * max(ew, eh))` px; else `False`.
    """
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
    """Check whether a proposed flanking-strip box is excluded, already covered by a RefDes/part token, or already queued.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Candidate Deduplication).
    Inputs: global box coords `bx0/by0/bx1/by1` (`work_px`), `direction` (`"H"`/`"V"`), `near_toks`, `seen_boxes`, optional `exclude_rects`.
    Outputs: `True` if the box center falls in `exclude_rects` or overlaps existing tokens (`>= 0.65`) or same-direction `seen_boxes` (`>= 0.68`); else `False`.
    """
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
    """Build ROI-local flanking search strips around a component bbox tailored to IC vs. discrete orientation.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Search Strip Geometry).
    Inputs: `el` (`Element`), `is_ic` flag, component bounds `lx0/ly0/lx1/ly1` and ROI dimensions `rw`/`rh` in ROI pixels.
    Outputs: List of `(sx0, sy0, sx1, sy1, mode)` strip tuples where `mode` is `"H"` or `"BOTH"`.
    """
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


_IC_TYPES = frozenset({"ic", "opamp", "opamp2"})


def _collect_missing_refdes_candidates(
    src_gray: np.ndarray,
    clean_no_ic_gray: np.ndarray,
    target_els: Sequence[Element],
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    ic_bboxes: Sequence[BBox],
    cell: int,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]],
) -> Tuple[List[Tuple[int, int, int, int, str, str]], List[np.ndarray]]:
    """Scan flanking strips around unlabeled components on one shared wire-cleaned tile to gather CRNN crops.

    Masks neighboring IC bodies per ROI, extracts deduplicated H/V word proposals, and formats upright 48px grayscale crops.
    Stage: Stage 3 (Component-Anchored OCR Rescue — Candidate Crop Collection).
    Inputs: `src_gray` and `clean_no_ic_gray` (`uint8` grayscale `work_px`), `target_els`, `tok_grid` (`cell`-px hash grid), `ic_bboxes`, `cell`, optional `exclude_rects`.
    Outputs: `(plain_meta, plain_imgs)` pairing `(gx0, gy0, gx1, gy1, dir, comp_type)` metadata with 48px grayscale crops.
    """
    h_img, w_img = src_gray.shape[:2]
    plain_meta: List[Tuple[int, int, int, int, str, str]] = []
    plain_imgs: List[np.ndarray] = []
    seen_boxes: List[Tuple[int, int, int, int, str]] = []

    for el in target_els:
        ex, ey, ew, eh = el.bbox
        gx, gy = int(el.cx // cell), int(el.cy // cell)
        near_toks = [t for dy in (-1, 0, 1) for dx in (-1, 0, 1) for t in tok_grid.get((gx + dx, gy + dy), ())]
        span = max(ew, eh)
        is_ic = el.comp_type in _IC_TYPES
        pad_x = max(48, min(95, int(round(0.45 * span)))) if is_ic else max(56, min(115, int(round(1.55 * span))))
        pad_y = max(48, min(95, int(round(0.45 * span)))) if is_ic else max(46, min(95, int(round(1.20 * span))))
        rx0, ry0 = max(0, ex - pad_x), max(0, ey - pad_y)
        rx1, ry1 = min(w_img, ex + ew + pad_x), min(h_img, ey + eh + pad_y)
        if rx1 - rx0 < 24 or ry1 - ry0 < 24:
            continue

        clean_roi_g = clean_no_ic_gray[ry0:ry1, rx0:rx1]
        if ic_bboxes:
            other_ics: List[BBox] = [
                (bx - rx0, by - ry0, bw_o, bh_o)
                for bx, by, bw_o, bh_o in ic_bboxes
                if not (is_ic and (bx, by, bw_o, bh_o) == (ex, ey, ew, eh))
                and (bx + bw_o) >= rx0 and bx <= rx1 and (by + bh_o) >= ry0 and by <= ry1
            ]
            if other_ics:
                clean_roi_g = mask_component_bodies(clean_roi_g, other_ics, inplace=False)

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


def decode_missing_component_refdes_candidates(
    plain_meta: Sequence[Tuple[int, int, int, int, str, str]],
    all_probs: Sequence[Optional[np.ndarray]],
    vocab: Sequence[str],
    c2i: Dict[str, int],
    blank_idx: int,
) -> List[AnnotatedTextToken]:
    """Decode batched CTC probabilities for component-anchored candidates using component-specific prefix constraints.

    Applies stricter prefix-probability and confidence bars (`0.55`/`0.84`) for ICs, op-amps, inductors, and transformers.
    Stage: Stage 3 (Component-Anchored OCR Rescue — Constrained Candidate Decoding).
    Inputs: `plain_meta` (`(gx0, gy0, gx1, gy1, dir, comp_type)` in `work_px`), aligned CTC `all_probs`, `vocab`/`c2i`/`blank_idx`.
    Outputs: List of newly rescued and classified `AnnotatedTextToken` objects with `role="refdes"`.
    """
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


def _find_missing_refdes_targets(
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    cell: int = 160,
) -> Tuple[List[Element], Dict[Tuple[int, int], List[AnnotatedTextToken]]]:
    """Index existing tokens on a spatial grid and select detected components lacking a nearby compatible RefDes.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Unlabeled Component Selection).
    Inputs: `elements` (detected Stage 3 `Element`s), `existing_tokens` (`AnnotatedTextToken` sequence), spatial grid `cell` size in `work_px`.
    Outputs: `(target_els, tok_grid)` containing unlabeled elements and the `(gx, gy)` token lookup grid.
    """
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tk in existing_tokens:
        tok_grid[(int(tk.cx // cell), int(tk.cy // cell))].append(tk)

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
    return target_els, tok_grid


def prepare_missing_component_refdes_candidates(
    gray: np.ndarray,
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    clean_no_ic_gray: Optional[np.ndarray] = None,
    precomputed_targets: Optional[Tuple[Sequence[Element], Dict[Tuple[int, int], List[AnnotatedTextToken]]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str, str]], List[np.ndarray]]:
    """Identify unlabeled components and extract upright grayscale CRNN crops on a wire-cleaned tile.

    Lazily builds `clean_no_ic_gray` via `clean_image_for_vertical_ocr` (masking non-IC bodies) when not supplied by the caller.
    Stage: Stage 3 (Component-Anchored OCR Rescue — Candidate Preparation).
    Inputs: `gray` (grayscale/BGR `work_px`), `elements`, `existing_tokens`, optional `bgr`, `exclude_rects`, `clean_no_ic_gray`, `precomputed_targets`.
    Outputs: `(plain_meta, plain_imgs)` tuple ready for batched `electronics_ocr` inference (empty lists if no targets exist).
    """
    if not elements or gray is None or gray.size == 0:
        return [], []

    cell = 160
    if precomputed_targets is not None:
        target_els, tok_grid = precomputed_targets
    else:
        target_els, tok_grid = _find_missing_refdes_targets(elements, existing_tokens, cell=cell)
    if not target_els:
        return [], []

    src_gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    ic_bboxes = [e.bbox for e in elements if e.comp_type in _IC_TYPES]
    if clean_no_ic_gray is None:
        h_img, w_img = src_gray.shape[:2]
        has_bgr = bgr is not None and bgr.shape[:2] == (h_img, w_img)
        tile_bgr = bgr if has_bgr else cv2.cvtColor(src_gray, cv2.COLOR_GRAY2BGR)
        non_ic_bboxes = [e.bbox for e in elements if e.comp_type != "gnd" and e.comp_type not in _IC_TYPES]
        clean_bgr = clean_image_for_vertical_ocr(
            tile_bgr, None, bgr=tile_bgr if has_bgr else None, component_bboxes=non_ic_bboxes, min_wire_len=38
        )
        clean_no_ic_gray = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2GRAY)

    return _collect_missing_refdes_candidates(
        src_gray, clean_no_ic_gray, target_els, tok_grid, ic_bboxes, cell, exclude_rects
    )


def rescue_missing_component_refdes(
    gray: np.ndarray,
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    clean_no_ic_gray: Optional[np.ndarray] = None,
) -> List[AnnotatedTextToken]:
    """Run end-to-end component-anchored RefDes rescue for all detected components lacking a nearby RefDes.

    Prepares flanking-strip crops, runs one batched `electronics_ocr` ONNX forward pass, and decodes candidates under component-valid prefix constraints.
    Stage: Stage 3 (Component-Anchored OCR Rescue — End-to-End Missing-RefDes Recovery).
    Inputs: `gray` (grayscale/BGR `work_px`), `elements`, `existing_tokens`, optional `bgr`, `exclude_rects`, precomputed `clean_no_ic_gray`.
    Outputs: List of newly rescued `AnnotatedTextToken` objects (`role="refdes"`).
    """
    if not elements or gray is None or gray.size == 0 or not _electronics_ocr.is_electronics_ocr_available():
        return []

    plain_meta, plain_imgs = prepare_missing_component_refdes_candidates(
        gray, elements, existing_tokens, bgr=bgr, exclude_rects=exclude_rects, clean_no_ic_gray=clean_no_ic_gray
    )
    if not plain_meta:
        return []

    all_probs, elec_meta = _electronics_ocr._infer_probs_batched(plain_imgs, strip_borders=False)
    if elec_meta is None or len(all_probs) != len(plain_imgs):
        return []

    return decode_missing_component_refdes_candidates(
        plain_meta, all_probs, elec_meta["vocab"], elec_meta["c2i"], int(elec_meta.get("blank_idx", 0))
    )
