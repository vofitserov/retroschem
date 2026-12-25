"""IC pin-number parsing, isolated crop/strip OCR, candidate matching, and DIP sequence fitting.

Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
Rank-1 module in ``backend.recognition.ic`` (depends only on ``.frame_snap``,
``backend.ocr.{electronics_ocr,engine}``, ``backend.recognition.core.vector_graph``, and
``scipy.optimize.linear_sum_assignment``).
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.ocr.electronics_ocr import (
    is_electronics_ocr_available,
    recognize_general_ocr_crops,
)
from backend.ocr.engine import _get_ocr_engine
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .frame_snap import _median_pin_pitch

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
    """Parse a clean integer pin number from a short OCR token, rejecting voltages and RefDes.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `raw` OCR string and inclusive upper bound `max_pin` (default `40`).
    Outputs: Integer pin number in `[1, max_pin]` (after `_DIGIT_REPAIR_TABLE` repair if needed), or `None`.
    """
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
    """Parse a DC voltage callout token (e.g. `"+12.5V"`, `"-5V"`) from raw OCR text.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `raw` OCR token string.
    Outputs: Normalized uppercase compact voltage string matching `_VOLTAGE_RE`, or `None`.
    """
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", (raw or "").strip())).upper()
    if _VOLTAGE_RE.match(s):
        return s
    return None


def _prepare_isolated_pin_crop(
    gray_crop: np.ndarray,
    *,
    normalize_contrast: bool = False,
) -> Optional[np.ndarray]:
    """Tight-crop dark glyph ink from a small pin-number patch and add clean paper margins.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `gray_crop` grayscale or BGR patch in `work_px` and `normalize_contrast` stretch flag.
    Outputs: Border-padded grayscale `uint8` crop ready for CRNN/OCR, or `None` if ink/dimensions are insufficient.
    """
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
    """Batch-recognize isolated pin-digit image crops via electronics CRNN with OCR engine fallback.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `crops` sequence of grayscale/BGR patches in `work_px`, `max_pin` cap, and `strip_borders` CRNN flag.
    Outputs: List of parsed `Optional[int]` pin numbers aligned with `crops` (retrying low-confidence hits after contrast normalization).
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
            _log.warning("pin_ocr._recognize_isolated_pin_crops: optional step failed", exc_info=True)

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


def _ocr_strip_pin_tokens(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_pin: int = 40,
) -> List[Tuple[int, float, float]]:
    """Run 2x-upscaled native OCR on an interior or exterior IC perimeter strip to read pin digits.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Grayscale image `gray` `(H, W)`, strip crop bounds `(x0, y0, x1, y1)` in `work_px`, and `max_pin` cap.
    Outputs: List of `(pin_int, gx, gy)` tuples in `work_px` (ablation-verified essential for eval20 `ic_net_acc` and `ic_pos_r`).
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
        quad, txt = item[0], str(item[1]).strip()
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


def _collect_pin_and_voltage_cands(
    gray: np.ndarray,
    tokens: Sequence[AnnotatedTextToken],
    frame: Tuple[int, int, int, int],
    n_leads: int,
    max_p_tok: int,
) -> Tuple[List[Tuple[int, float, float]], List[Tuple[str, float, float]]]:
    """Collect pin-integer and DC-voltage OCR candidates around an IC frame.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Grayscale `gray` `(H, W)`, OCR `tokens`, `frame` `(x, y, w, h)` in `work_px`, `n_leads` count, and `max_p_tok` cap.
    Outputs: `(pin_cands, volt_cands)` lists of `(pin_int, cx, cy)` and `(voltage_str, cx, cy)` in `work_px` (re-cropping wall-straddling digits).
    """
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


def _match_rect_ic_pin_cands(
    leads: List[Dict[str, Any]],
    pin_cands: Sequence[Tuple[int, float, float]],
    side_pitches: Dict[str, float],
    frame: Tuple[int, int, int, int],
) -> None:
    """Greedily match nearest pin-digit candidates onto unlabeled rectangular-IC leads.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts, `pin_cands` `(pin_int, x, y)`, per-side `side_pitches`, and `frame` `(x, y, w, h)` all in `work_px`.
    Outputs: Mutates matched leads in-place (`ocr_pin`, `pin`, `source="ocr"`), gating interior digits to their closest populated wall.
    """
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
    """Cluster same-digit pin candidates within 24 px into single centroid observations.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `pin_cands` `(pin_int, x, y)` in `work_px` and `used_vals` set of already-assigned pin integers.
    Outputs: Deduplicated list of `(pin_int, mean_x, mean_y)` centroids in `work_px` excluding `used_vals`.
    """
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
    """Assign unique pin digits to unlabeled triangular op-amp leads via global Hungarian matching.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts, `pin_cands` `(pin_int, x, y)`, and `frame` `(x, y, w, h)` all in `work_px`.
    Outputs: Mutates matched leads in-place (`ocr_pin`, `pin`, `source="ocr"`), penalizing inward candidates and rejecting beyond `max_op_d`.
    """
    _, _, fbw, fbh = frame
    used_vals = {int(ld["ocr_pin"]) for ld in leads if ld.get("ocr_pin") is not None}
    unlabeled_idxs = [li for li, ld in enumerate(leads) if ld.get("ocr_pin") is None]
    dedup_cands = _cluster_pin_cands_by_value(pin_cands, used_vals)
    if not (unlabeled_idxs and dedup_cands):
        return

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
        for c_i, (_, px, py) in enumerate(dedup_cands):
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
    """Attach the nearest exterior DC voltage callout within 48 px to each IC lead.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts and `volt_cands` `(voltage_str, vx, vy)` in `work_px`.
    Outputs: Mutates `leads` in-place, setting `ld["voltage"]` when a valid exterior callout matches.
    """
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


def _best_pin_seq(
    side_leads: List[Dict[str, Any]],
    candidates: List[List[int]],
) -> Tuple[int, Optional[List[int]]]:
    """Select the candidate pin-number sequence maximizing agreement with OCR-read pins.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Ordered `side_leads` dicts on one side and `candidates` list of integer pin sequences.
    Outputs: `(best_hits, best_seq)` tuple with highest `ocr_pin` match count (`(-1, None)` if no candidate matches length).
    """
    best_hits = -1
    best_seq: Optional[List[int]] = None
    for seq in candidates:
        if len(seq) != len(side_leads):
            continue
        hits = sum(1 for ld, p in zip(side_leads, seq) if ld.get("ocr_pin") == p)
        if hits > best_hits:
            best_hits = hits
            best_seq = seq
    return best_hits, best_seq


def _side_has_pitch_gap(side_leads: List[Dict[str, Any]], axis_k: str) -> Tuple[bool, float]:
    """Detect whether sorted leads along one IC side contain a missing-pin pitch gap.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Sorted `side_leads` dicts and axis key `axis_k` (`"x"` or `"y"` in `work_px`).
    Outputs: `(has_gap, median_pitch)` where `has_gap` is `True` if max consecutive spacing `>= 1.65 * median_pitch`.
    """
    if len(side_leads) < 3:
        return False, 0.0
    coords = [float(ld[axis_k]) for ld in side_leads]
    med_p = _median_pin_pitch(coords, min_diff=10.0, min_diffs=2, default=0.0, already_sorted=True)
    if med_p <= 0.0:
        return False, 0.0
    max_diff = max(coords[i + 1] - coords[i] for i in range(len(coords) - 1))
    return (max_diff >= 1.65 * med_p), med_p


def _prune_subpitch_stray_pins(
    side_a: List[Dict[str, Any]],
    side_b: List[Dict[str, Any]],
    axis_k: str,
) -> Set[int]:
    """Identify low-confidence unlabeled sub-pitch stray pins sandwiched between strong neighbors.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Opposite-side sorted lead lists `(side_a, side_b)` and axis key `axis_k` (`"x"` or `"y"` in `work_px`).
    Outputs: Set of Python object `id()`s for stray lead dicts to prune from `leads`.
    """
    drop_ids: Set[int] = set()
    for s_list in (side_a, side_b):
        if len(s_list) < 4:
            continue
        hi_coords = [float(ld[axis_k]) for ld in s_list if float(ld.get("nn_conf") or 0.0) >= 0.55]
        reg_pitch = _median_pin_pitch(hi_coords, min_diff=10.0, min_diffs=2, default=0.0, already_sorted=True)
        if len(hi_coords) < 3 or reg_pitch <= 0.0:
            continue
        for i in range(1, len(s_list) - 1):
            ld = s_list[i]
            nnc = ld.get("nn_conf")
            if nnc is None or ld.get("ocr_pin") is not None:
                continue
            prev_ld, next_ld = s_list[i - 1], s_list[i + 1]
            prev_nnc = float(prev_ld.get("nn_conf") or 0.0)
            next_nnc = float(next_ld.get("nn_conf") or 0.0)
            if prev_nnc < 0.55 or next_nnc < 0.55:
                continue
            if float(next_ld[axis_k]) - float(prev_ld[axis_k]) > 1.35 * reg_pitch:
                continue
            prev_ocr, next_ocr = prev_ld.get("ocr_pin"), next_ld.get("ocr_pin")
            consec_ocr = (
                prev_ocr is not None
                and next_ocr is not None
                and abs(int(next_ocr) - int(prev_ocr)) == 1
            )
            if float(nnc) < 0.40 or (consec_ocr and float(nnc) < min(prev_nnc, next_nnc)):
                drop_ids.add(id(ld))
    return drop_ids


def _find_asymmetric_dip_stray_pin(
    side_a: List[Dict[str, Any]],
    side_b: List[Dict[str, Any]],
    axis_k: str,
) -> Optional[int]:
    """Find a single misaligned low-confidence stray pin when opposing DIP sides differ by one pin.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Opposite-side sorted lead lists `(side_a, side_b)` and axis key `axis_k` (`"x"` or `"y"` in `work_px`).
    Outputs: Object `id()` of the lowest-confidence unaligned sub-pitch stray lead on the longer side, or `None`.
    """
    na, nb = len(side_a), len(side_b)
    if not (abs(na - nb) == 1 and min(na, nb) >= 2):
        return None
    long_side, opp_side = (side_a, side_b) if na > nb else (side_b, side_a)
    if len(long_side) < 4:
        return None
    hi_coords = [float(ld[axis_k]) for ld in long_side if float(ld.get("nn_conf") or 0.0) >= 0.55]
    reg_pitch = _median_pin_pitch(hi_coords, min_diff=10.0, min_diffs=2, default=0.0, already_sorted=True)
    if len(hi_coords) < 3 or reg_pitch <= 0.0:
        return None

    opp_coords = [float(old[axis_k]) for old in opp_side]
    align_tol = 0.30 * reg_pitch
    sym_cands: List[Tuple[float, int]] = []
    for i in range(1, len(long_side) - 1):
        ld = long_side[i]
        nnc = ld.get("nn_conf")
        if nnc is None:
            continue
        nnc_f = float(nnc)
        prev_ld, next_ld = long_side[i - 1], long_side[i + 1]
        prev_nnc = float(prev_ld.get("nn_conf") or 0.0)
        next_nnc = float(next_ld.get("nn_conf") or 0.0)
        if prev_nnc < 0.55 or next_nnc < 0.55:
            continue
        cur_ocr = ld.get("ocr_pin")
        if cur_ocr is not None:
            prev_ocr, next_ocr = prev_ld.get("ocr_pin"), next_ld.get("ocr_pin")
            consec_neighbors = (
                prev_ocr is not None
                and next_ocr is not None
                and abs(int(next_ocr) - int(prev_ocr)) == 1
            )
            dup_stronger_ocr = any(
                other is not ld
                and other.get("ocr_pin") == cur_ocr
                and float(other.get("nn_conf") or 0.0) > nnc_f + 0.15
                for other in long_side
            )
            if not (consec_neighbors or dup_stronger_ocr):
                continue
        if float(next_ld[axis_k]) - float(prev_ld[axis_k]) > 1.35 * reg_pitch:
            continue
        if not (nnc_f < 0.55 and nnc_f < min(prev_nnc, next_nnc) - 0.15):
            continue
        prev_c, cur_c, next_c = float(prev_ld[axis_k]), float(ld[axis_k]), float(next_ld[axis_k])
        if (
            any(abs(prev_c - oc) <= align_tol for oc in opp_coords)
            and any(abs(next_c - oc) <= align_tol for oc in opp_coords)
            and not any(abs(cur_c - oc) <= align_tol for oc in opp_coords)
        ):
            sym_cands.append((nnc_f, id(ld)))
    if not sym_cands:
        return None
    sym_cands.sort(key=lambda item: item[0])
    return sym_cands[0][1]


def _fit_paired_dip_sides(
    side_a: List[Dict[str, Any]],
    side_b: List[Dict[str, Any]],
) -> bool:
    """Fit standard dual-in-line paired pin progressions across gap-free opposing IC sides.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Opposite-side sorted lead lists `(side_a, side_b)` with optional `ocr_pin` reads.
    Outputs: Returns `True` and mutates `pin`/`source` (`"ocr"` or `"dip_seq"`) on both sides when agreement meets threshold, else `False`.
    """
    na, nb = len(side_a), len(side_b)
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
    best_pair: Optional[Tuple[List[int], List[int]]] = None
    for seq_a, seq_b in pair_candidates:
        hits = (
            sum(1 for ld, p in zip(side_a, seq_a) if ld.get("ocr_pin") == p)
            + sum(1 for ld, p in zip(side_b, seq_b) if ld.get("ocr_pin") == p)
        )
        if hits > best_pair_hits:
            best_pair_hits = hits
            best_pair = (seq_a, seq_b)

    min_req = 2 if total >= 10 else 1
    if best_pair is None or best_pair_hits < min_req:
        return False
    seq_a, seq_b = best_pair
    for ld, p in zip(side_a, seq_a):
        ld["pin"] = str(p)
        ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"
    for ld, p in zip(side_b, seq_b):
        ld["pin"] = str(p)
        ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"
    return True


def _fit_single_side_sequence(
    side_leads: List[Dict[str, Any]],
    axis_k: str,
    fallback_pitch: float,
) -> None:
    """Fit a monotonic `±1` pin progression along one IC side using OCR anchors and optional slot rounding.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: Sorted `side_leads` dicts, axis key `axis_k` (`"x"` or `"y"` in `work_px`), and `fallback_pitch` in `work_px`.
    Outputs: Mutates `side_leads` in-place (`pin`, `source`) when `>= 2` OCR'd pins support a valid progression in `1..40`.
    """
    n = len(side_leads)
    if n < 2:
        return
    obs = [(i, ld["ocr_pin"]) for i, ld in enumerate(side_leads) if ld.get("ocr_pin") is not None]
    if len(obs) < 2:
        return
    has_gap, row_p = _side_has_pitch_gap(side_leads, axis_k)
    eff_p = row_p if row_p > 12.0 else fallback_pitch
    cands: List[List[int]] = []
    if has_gap and eff_p > 12.0:
        x0_s = float(side_leads[0][axis_k])
        slots = [int(round((float(ld[axis_k]) - x0_s) / eff_p)) for ld in side_leads]
        for idx, val in obs:
            for step in (1, -1):
                start = val - step * slots[idx]
                seq = [start + step * sl for sl in slots]
                if all(1 <= p <= 40 for p in seq) and len(set(seq)) == len(seq):
                    cands.append(seq)
    else:
        for idx, val in obs:
            for step in (1, -1):
                start = val - step * idx
                seq = [start + step * k for k in range(n)]
                if all(1 <= p <= 40 for p in seq):
                    cands.append(seq)
    hits, seq = _best_pin_seq(side_leads, cands)
    if seq is None or hits < 2:
        return
    for ld, p in zip(side_leads, seq):
        if has_gap and ld.get("ocr_pin") is not None and ld.get("ocr_pin") != p and hits < max(3, len(obs) - 1):
            continue
        ld["pin"] = str(p)
        ld["source"] = "ocr" if ld.get("ocr_pin") == p else "dip_seq"


def _fit_dip_pin_sequence(
    leads: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> None:
    """Prune DIP stray pins and fit arithmetic pin progressions across opposing DIP or single-row SIP sides.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts (`side`, `x`, `y`, `ocr_pin`, `nn_conf` in `work_px`) and `frame` `(x, y, w, h)` (unused).
    Outputs: Mutates `leads` in-place (pruning sub-pitch/asymmetric strays and writing `pin`/`source`; ablation-verified essential).
    """
    _ = frame
    t_leads = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    b_leads = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    l_leads = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: d["y"])
    r_leads = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: d["y"])

    tb_pop = int(bool(t_leads)) + int(bool(b_leads))
    lr_pop = int(bool(l_leads)) + int(bool(r_leads))
    if (tb_pop > 0 and lr_pop > 0) or (tb_pop == 0 and lr_pop == 0):
        return

    axis_k = "x" if tb_pop > 0 else "y"
    side_a, side_b = (t_leads, b_leads) if tb_pop > 0 else (l_leads, r_leads)

    drop_ids = _prune_subpitch_stray_pins(side_a, side_b, axis_k)
    if drop_ids:
        leads[:] = [ld for ld in leads if id(ld) not in drop_ids]
        side_a = [ld for ld in side_a if id(ld) not in drop_ids]
        side_b = [ld for ld in side_b if id(ld) not in drop_ids]

    sym_drop_id = _find_asymmetric_dip_stray_pin(side_a, side_b, axis_k)
    if sym_drop_id is not None:
        leads[:] = [ld for ld in leads if id(ld) != sym_drop_id]
        side_a = [ld for ld in side_a if id(ld) != sym_drop_id]
        side_b = [ld for ld in side_b if id(ld) != sym_drop_id]

    gap_a, pitch_a = _side_has_pitch_gap(side_a, axis_k)
    gap_b, pitch_b = _side_has_pitch_gap(side_b, axis_k)
    if len(side_a) >= 2 and len(side_b) >= 2 and not (gap_a or gap_b):
        if _fit_paired_dip_sides(side_a, side_b):
            return

    shared_pitches = [p for p in (pitch_a, pitch_b) if p > 12.0]
    fallback_pitch = float(np.median(shared_pitches)) if shared_pitches else 0.0
    for side_leads in (side_a, side_b):
        _fit_single_side_sequence(side_leads, axis_k, fallback_pitch)


def _dedup_pin_numbers(
    leads: List[Dict[str, Any]],
    is_wide_dip_box: bool,
) -> List[Dict[str, Any]]:
    """Resolve duplicate pin numbers by keeping the highest-evidence lead per pin label.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts and `is_wide_dip_box` flag prioritizing top/bottom dominant sides.
    Outputs: Filtered `leads` list (dropping phantom end-wall `L`/`R` duplicates on wide DIPs and clearing weaker duplicates for ordinal renumbering).
    """
    pin_groups: Dict[str, List[Dict[str, Any]]] = {}
    for ld in leads:
        p_s = str(ld.get("pin") or "").strip()
        if p_s:
            pin_groups.setdefault(p_s, []).append(ld)
    drop_dup_ids: Set[int] = set()

    def _dup_rank(d: Dict[str, Any]) -> Tuple[int, int, int]:
        """Rank duplicate-pin candidates by dominant side, source priority, and wire connectivity.

        Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
        Inputs: Lead dict `d` (`side`, `source`, `connected`).
        Outputs: Sort-key tuple `(on_dominant_side, source_priority, is_connected)` for descending selection.
        """
        on_dom = int((not is_wide_dip_box) or d.get("side") in ("T", "B"))
        src_prio = 2 if d.get("source") == "dip_seq" else (1 if d.get("source") == "ocr" else 0)
        conn_prio = int(bool(d.get("connected", True)))
        return (on_dom, src_prio, conn_prio)

    for grp in pin_groups.values():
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
    """Assign smallest unused ordinal pin numbers to unlabeled leads and strip transient `ocr_pin` keys.

    Stage: Stage 3 (IC Pins — Pin OCR & DIP Sequence Fitting).
    Inputs: `leads` dicts with partial `"pin"` labels and optional `"ocr_pin"` scratch fields.
    Outputs: Mutates `leads` in-place, filling missing `"pin"` with free positive integers (`source="ordinal"`) and removing `"ocr_pin"`.
    """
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


__all__ = [
    "_DIGIT_REPAIR_TABLE",
    "_VOLTAGE_RE",
    "_assign_ordinal_pins",
    "_attach_voltage_callouts",
    "_cluster_pin_cands_by_value",
    "_collect_pin_and_voltage_cands",
    "_dedup_pin_numbers",
    "_fit_dip_pin_sequence",
    "_match_opamp_pin_cands",
    "_match_rect_ic_pin_cands",
    "_ocr_strip_pin_tokens",
    "_parse_pin_int",
    "_parse_voltage_callout",
    "_prepare_isolated_pin_crop",
    "_recognize_isolated_pin_crops",
]
