"""Ablation-proven legacy pixel external-port detectors and circular ring metrics.

Stage: Stage 3 (Ports — Legacy Pixel External-Port & Ring Metrics).
Rank-2 module in the ``backend/recognition/ports/`` DAG (imports only
``.port_labels``, ``backend.common.scale``, and ``backend.recognition.core.vector_graph``;
zero imports from ``nn_ports``, ``vision_model``, ``ocr``, ``layers``, or ``pipeline``).

Phase-3 Ablation Summary (measured vs baseline ``54a45ab``: ``port_bench``
``42/50 = 84.0% R / 42/61 = 68.9% P / 0.757 F1``; ``eval20`` ``ext_R=1.0000``,
``lbl_acc=0.8824``, ``c_f1=0.9845``, ``n_f1=0.7972``):

- **Circled-number post detector (``_detect_circled_number_posts``) — KEPT**:
  Deleting drops ``eval20 lbl_acc`` ``0.8824 -> 0.8235`` (< 0.87 gate; loses
  ``toshiba_sa304_val_005`` ``PIN_8``) and fails ``test_unified_ext_port``;
  adds 0 FPs across ``port_bench`` and ``eval20``.
- **Hollow-ring contour detector (``_detect_terminal_post_candidates`` circles)
  — KEPT FOR FUSION + BORDER/TP RESCUE + NN-ZERO FALLBACK; UNMATCHED NON-BORDER/
  NON-TP EMISSION PRUNED IN NN-PRIMARY MODE**:
  Unconditional deletion fails ``port_bench`` (``42/50 -> 37/50 = 74.0% < 82%``;
  loses 4 giant high-DPI screw terminals on ``toshiba_ant_j001_300_75_g`` where
  YOLO emits 0 detections + 1 border post on ``pioneer_af_mut_awm101``) and
  fails ``eval20 lbl_acc`` (``0.8824 -> 0.8235``; loses ``yamaha_cr600_val_005_ic``
  ``TP``). Pruning unmatched non-border, non-TP legacy circles whenever NN
  ``vision_ext_ports`` is active preserves 100% of TPs (``42/50 = 84.0%``,
  ``eval20 ext_R=1.0000 / lbl_acc=0.8824``) while cutting 13/14 deterministic
  FPs (``port_bench P: 68.9% -> 87.5%``, ``F1: 0.757 -> 0.857``) and boosting
  ``eval20 n_f1`` (``0.7972 -> 0.7997``, ``pin_net_f1 +0.0129``).
- **Hollow square-pad contour branch (``kind="square_pad"``) — PRUNED FROM
  NN-ACTIVE PATH, KEPT ONLY IN NO-VISION FALLBACK**:
  Contributes 0 TPs on ``port_bench`` and ``eval20`` while causing an interior
  FP on ``yamaha_cr600_val_004`` (``n_f1 +0.0003`` when pruned). Retained strictly
  under ``include_square_pads=True`` when ``vision_ext_ports`` is absent/empty
  for backward-compatible deterministic/unit-test parity.
- **Kissing coil-loop chain filter (``_drop_kissing_coil_chains``) — DELETED**:
  0.0000 delta across ``port_bench`` (``42/50 R / 42/48 P``), ``eval20``
  (``ext_R=1.0000 / lbl_acc=0.8824 / n_f1=0.7997``), Golden Eval, and all port tests.
- **Collinear board-edge column grouping (``board_col_indices``) — DELETED**:
  0.0000 delta across ``port_bench``, ``eval20``, Golden Eval, and all port tests
  (only 1-wire terminal strips ``strip_indices`` remain essential for high-DPI
  antenna strips such as ``toshiba_ant_j001_300_75_g``).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.scale import param
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .port_labels import _BARE_PIN_NUM_RE

ProbeWiresFn = Callable[
    [np.ndarray, float, float, float, float],
    List[Tuple[str, float, float, float]],
]
PointExcludeFn = Callable[[float, float], bool]


# ---------------------------------------------------------------------------
# Circular Ring Coverage & Interior Hollowness Metrics (Shared w/ ic_pin_extractor)
# ---------------------------------------------------------------------------


def sample_circular_ring_coverage(
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    *,
    band: float = 0.0,
    n_ang: Optional[int] = None,
    min_valid: int = 0,
    mean_over_valid: bool = False,
) -> Tuple[float, float, int]:
    """Sample circular rim ink coverage around `(cx, cy)` at radius `r` (with optional radial band).

    Stage: Stage 3 (Ports & IC Pins — Circular Ring Geometry).
    Inputs: `bin_u8` `(H, W)` uint8 ink mask in `work_px`, circle `(cx, cy, r)`, radial half-width `band`, sample count `n_ang`, `min_valid`, and `mean_over_valid`.
    Outputs: Tuple `(ring_cov, min_quadrant_cov, n_valid)` measuring overall rim coverage, worst quadrant coverage, and in-bounds sample count.
    """
    h, w = bin_u8.shape[:2]
    n = int(n_ang) if n_ang is not None else max(32, min(72, int(round(2.0 * math.pi * r))))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    offsets = (-band, -0.5 * band, 0.0, 0.5 * band, band) if band > 0.0 else (0.0,)
    hit = np.zeros(n, dtype=np.bool_)
    any_valid = np.zeros(n, dtype=np.bool_)
    for dr in offsets:
        rr = max(1.0, r + dr) if band > 0.0 else r
        xs = np.round(cx + rr * cos_a).astype(np.int32)
        ys = np.round(cy + rr * sin_a).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        any_valid |= valid
        if np.any(valid):
            vi = np.nonzero(valid)[0]
            hit[vi] |= bin_u8[ys[vi], xs[vi]] > 0
    n_valid = int(any_valid.sum())
    if n_valid < min_valid or (mean_over_valid and n_valid == 0):
        return 0.0, 0.0, n_valid
    ring_cov = float(np.mean(hit[any_valid])) if mean_over_valid else float(np.mean(hit))
    q_step = max(1, n // 4)
    q_min = min(float(np.mean(hit[q * q_step : (q + 1) * q_step])) for q in range(4))
    return ring_cov, q_min, n_valid


def measure_circular_interior_hollowness(
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r_in: float,
    *,
    gray: Optional[np.ndarray] = None,
    min_disk_px: int = 4,
) -> Tuple[bool, float, float]:
    """Measure foreground ink fill fraction and 75th-percentile gray brightness inside disk `r_in`.

    Stage: Stage 3 (Ports & IC Pins — Circular Ring Geometry).
    Inputs: `bin_u8` `(H, W)` ink mask in `work_px`, center `(cx, cy)`, inner radius `r_in`, optional `gray` image, and `min_disk_px`.
    Outputs: Tuple `(valid_disk, interior_fill, p75_gray)` (`valid_disk=False` if fewer than `min_disk_px` fall in bounds).
    """
    h, w = bin_u8.shape[:2]
    ri = int(math.ceil(r_in))
    x0, x1 = max(0, int(round(cx)) - ri), min(w, int(round(cx)) + ri + 1)
    y0, y1 = max(0, int(round(cy)) - ri), min(h, int(round(cy)) + ri + 1)
    if x1 <= x0 or y1 <= y0:
        return False, 1.0, 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_in * r_in)
    dcnt = int(np.sum(disk))
    if dcnt < min_disk_px:
        return False, 1.0, 0.0
    p75 = float(np.percentile(gray[y0:y1, x0:x1][disk], 75)) if gray is not None else 255.0
    fill = float(np.sum((bin_u8[y0:y1, x0:x1] > 0) & disk)) / float(dcnt)
    return True, fill, p75


def _verify_hollow_ring(
    bin_u8: np.ndarray, cx: float, cy: float, r: float, stroke_w: float
) -> Tuple[bool, float, float]:
    """Verify `(cx, cy, r)` is a crisp hollow circular terminal ring with a white core.

    Stage: Stage 3 (Ports — Hollow Ring Verification).
    Inputs: `bin_u8` `(H, W)` binary ink in `work_px`, circle `(cx, cy, r)`, and `stroke_w` in px.
    Outputs: Tuple `(is_valid, ring_cov, interior_fill)`.
    """
    band = max(1.5, min(4.0, stroke_w * 0.75))
    ring_cov, _, _ = sample_circular_ring_coverage(bin_u8, cx, cy, r, band=band)
    if ring_cov < 0.78:
        return False, ring_cov, 1.0

    r_in = max(1.5, r - max(1.5, stroke_w * 0.85))
    ok_disk, interior_fill, _ = measure_circular_interior_hollowness(
        bin_u8, cx, cy, r_in, min_disk_px=4
    )
    if not ok_disk:
        return False, ring_cov, 1.0
    max_fill = 0.20 if ring_cov >= 0.90 else 0.16
    if interior_fill > max_fill:
        return False, ring_cov, interior_fill

    return True, ring_cov, interior_fill


def _verify_circled_number_ring(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    stroke_w: float,
) -> Tuple[bool, float, float]:
    """Verify `(cx, cy, r)` is a circled-number terminal post with balanced rim quadrants and bright interior.

    Stage: Stage 3 (Ports — Circled-Number Post Verification).
    Inputs: `gray` and `bin_u8` `(H, W)` arrays in `work_px`, circle `(cx, cy, r)`, and `stroke_w` in px.
    Outputs: Tuple `(is_valid, ring_cov, interior_fill)`.
    """
    band = max(1.8, min(4.2, stroke_w * 0.85))
    ring_cov, q_min, _ = sample_circular_ring_coverage(bin_u8, cx, cy, r, band=band)
    if ring_cov < 0.80 or q_min < 0.65:
        return False, ring_cov, 1.0

    r_in = max(2.0, r - max(2.0, stroke_w * 0.90))
    ok_disk, interior_fill, p75 = measure_circular_interior_hollowness(
        bin_u8, cx, cy, r_in, gray=gray, min_disk_px=9
    )
    if not ok_disk or p75 < 165.0:
        return False, ring_cov, 1.0
    if interior_fill > 0.56:
        return False, ring_cov, interior_fill
    return True, ring_cov, interior_fill


# ---------------------------------------------------------------------------
# Ablation-Proven Legacy Pixel Detectors
# ---------------------------------------------------------------------------


def _in_boxes(x: float, y: float, boxes: Sequence[Tuple[int, int, int, int]], pad: float = 2.0) -> bool:
    """Test whether point `(x, y)` lies inside any padded `(bx, by, bw, bh)` box.

    Stage: Stage 3 (Ports — Exclusion Geometry).
    Inputs: Point `(x, y)` in `work_px`, `boxes` sequence of `(x, y, w, h)` tuples, and margin `pad` in px.
    Outputs: `True` if `(x, y)` falls inside at least one padded box, else `False`.
    """
    for bx, by, bw, bh in boxes:
        if (bx - pad) <= x <= (bx + bw + pad) and (by - pad) <= y <= (by + bh + pad):
            return True
    return False


def _fit_circled_number_radius(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    span: float,
    max_circled_r: float,
    stroke_w: float,
) -> Optional[Tuple[float, float]]:
    """Sweep candidate ring radii around an OCR number centroid and return the highest-coverage circled post.

    Stage: Stage 3 (Ports — Circled-Number Post Fitting).
    Inputs: `gray`, `bin_u8`, token center `(cx, cy)`, token `span`, `max_circled_r`, and `stroke_w` in `work_px`.
    Outputs: Best `(ring_cov, radius)` tuple with `ring_cov >= 0.85`, or `None` if no valid ring matches.
    """
    r_lo = max(9.5, 0.55 * span)
    r_hi = min(max_circled_r, max(r_lo + 3.0, 1.25 * span))
    if r_hi < r_lo:
        return None
    best_r: Optional[Tuple[float, float]] = None
    for r_try in np.linspace(r_lo, r_hi, 8):
        ok_c, rcov_c, _ = _verify_circled_number_ring(gray, bin_u8, cx, cy, float(r_try), stroke_w)
        if ok_c and rcov_c >= 0.85 and (best_r is None or rcov_c > best_r[0]):
            best_r = (rcov_c, float(r_try))
    return best_r


def _detect_circled_number_posts(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    stroke_w: float,
    ocr_tokens: Sequence[AnnotatedTextToken],
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    existing_cands: Sequence[Dict[str, Any]],
    *,
    symbol_px: float = 67.5,
    probe_wires_fn: Optional[ProbeWiresFn] = None,
    is_excluded_fn: Optional[PointExcludeFn] = None,
) -> List[Dict[str, Any]]:
    """Detect circled-number external terminal posts anchored on unassigned 1–99 OCR tokens.

    Stage: Stage 3 (Ports — Circled-Number Post Detector).
    Inputs:
        gray, bin_u8, wire_bin: `(H, W)` arrays in `work_px` with `stroke_w` and `symbol_px`.
        ocr_tokens, comp_boxes, mag_boxes, ic_boxes, ic_badges, gnd_boxes, existing_cands: Scene annotations for filtering/dedup.
        probe_wires_fn, is_excluded_fn: Callbacks to probe attached wires and check exclusion zones.
    Outputs:
        List of deterministic terminal-post candidate dicts carrying `cx`, `cy`, `r`, `wires`, and `circled_num`.
    """
    _ = (ic_boxes, ic_badges, gnd_boxes)
    if probe_wires_fn is None:
        return []
    added: List[Dict[str, Any]] = []
    max_tok_dim = max(32.0, 0.56 * symbol_px)
    max_num_r = max(18.0, 0.35 * symbol_px)
    max_letter_r = max(22.0, 0.44 * symbol_px)
    mag_pad = max(12.0, 0.24 * symbol_px)

    for tok in ocr_tokens:
        if tok.assigned_element_id is not None or float(tok.score) < 0.50:
            continue
        raw_t = (tok.text or "").strip()
        is_circled_letter = raw_t.upper() in ("L", "R", "E", "G")
        if not is_circled_letter:
            if not _BARE_PIN_NUM_RE.match(raw_t) or (len(raw_t) > 1 and raw_t.startswith("0")):
                continue
            if not (1 <= int(raw_t) <= 99):
                continue
        tbx, tby, tbw, tbh = tok.bbox
        if max(tbw, tbh) > max_tok_dim or min(tbw, tbh) < 5:
            continue
        cx, cy = float(tok.cx), float(tok.cy)
        if is_excluded_fn is not None:
            if is_excluded_fn(cx, cy):
                continue
        elif _in_boxes(cx, cy, comp_boxes, pad=4.0) or _in_boxes(cx, cy, mag_boxes, pad=mag_pad):
            continue
        if any(
            math.hypot(cx - float(ec["cx"]), cy - float(ec["cy"])) <= max(14.0, float(ec["r"]) * 1.4)
            for ec in added
        ):
            continue

        max_r_tok = max_letter_r if is_circled_letter else max_num_r
        best_r = _fit_circled_number_radius(gray, bin_u8, cx, cy, max(float(tbw), float(tbh)), max_r_tok, stroke_w)
        if best_r is None:
            continue
        rcov_f, r_f = best_r
        if is_circled_letter and (rcov_f < 0.88 or r_f < max(12.0, 0.19 * symbol_px)):
            continue
        # Only skip against existing_cands that are comparable-size posts (or NN-confirmed),
        # never against tiny interior holes of the printed character itself (e.g. top bowl of 'R', '8', '9').
        if any(
            math.hypot(cx - float(ec["cx"]), cy - float(ec["cy"])) <= max(14.0, float(ec["r"]) * 1.4)
            and (float(ec["r"]) >= 0.65 * r_f or str(ec.get("source") or "") in ("vision", "fused"))
            for ec in existing_cands
        ):
            continue
        wires = probe_wires_fn(wire_bin, cx, cy, r_f, stroke_w) or probe_wires_fn(bin_u8, cx, cy, r_f, stroke_w)
        if not (1 <= len(wires) <= 4):
            continue
        added.append(
            {
                "cx": cx,
                "cy": cy,
                "r": r_f,
                "kind": "terminal_post",
                "geom_score": min(0.95, 0.72 + 0.25 * rcov_f),
                "wires": wires,
                "source": "deterministic",
                "circled_num": raw_t,
            }
        )
    return added


def _collect_hollow_post_contours(
    bin_u8: np.ndarray,
    stroke_w: float,
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    text_boxes: Sequence[Tuple[int, int, int, int, int]],
    *,
    min_r: float,
    max_r: float,
    max_sq_r: float,
    include_square_pads: bool,
) -> List[Tuple[float, float, float, str, float]]:
    """Scan interior white contour holes to find circular and optional square-pad external post candidates.

    Stage: Stage 3 (Ports — Hollow Contour Post Detection).
    Inputs: `bin_u8` `(H, W)` in `work_px`, `stroke_w`, exclusion `comp_boxes`/`mag_boxes`/`text_boxes`, radius bounds, and `include_square_pads`.
    Outputs: List of `(cx, cy, r_outer, kind, geom_score)` tuples in `work_px`.
    """
    raw_cands: List[Tuple[float, float, float, str, float]] = []
    contours, hierarchy = cv2.findContours(bin_u8, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return raw_cands

    hier = hierarchy[0]
    max_area = math.pi * (max_r + 2.0) ** 2
    max_dim = int(round(2.0 * max_r + 6))
    for idx, cnt in enumerate(contours):
        if hier[idx][3] < 0:
            continue
        area = float(cv2.contourArea(cnt))
        if area < 14.0 or area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 4 or max(bw, bh) > max_dim:
            continue
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        if aspect > 1.42:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim < 12.0:
            continue

        cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        r_outer = 0.25 * (bw + bh) + max(1.0, stroke_w * 0.55)
        if not (min_r <= r_outer <= max_r):
            continue
        if _in_boxes(cx, cy, comp_boxes, pad=3.0) or _in_boxes(cx, cy, mag_boxes, pad=max(16.0, r_outer * 1.6)):
            continue
        if any(
            tlen >= 2
            and tbx <= cx <= tbx + tbw
            and tby <= cy <= tby + tbh
            and (2.0 * r_outer) <= 0.92 * min(tbw, tbh)
            and max(tbw, tbh) >= 2.0 * r_outer
            for tbx, tby, tbw, tbh, tlen in text_boxes
        ):
            continue

        rect_fill = area / float(max(1, bw * bh))
        if rect_fill >= 0.85:
            if include_square_pads:
                approx = cv2.approxPolyDP(cnt, 0.06 * perim, True)
                if len(approx) == 4 and aspect <= 1.25 and min(bw, bh) >= 7 and r_outer <= max_sq_r:
                    raw_cands.append((cx, cy, r_outer, "square_pad", rect_fill))
        elif (4.0 * math.pi * area / (perim * perim)) >= 0.58:
            ok_ring, ring_cov, int_fill = _verify_hollow_ring(bin_u8, cx, cy, r_outer, stroke_w)
            if ok_ring:
                raw_cands.append((cx, cy, r_outer, "terminal_post", ring_cov - 0.5 * int_fill))
    return raw_cands


def _detect_terminal_post_candidates(
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    stroke_w: float,
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    symbol_px: float = 67.5,
    include_square_pads: bool = True,
    probe_wires_fn: Optional[ProbeWiresFn] = None,
) -> List[Dict[str, Any]]:
    """Detect deduplicated legacy hollow circular and optional square-pad external terminal posts with attached wires.

    Stage: Stage 3 (Ports — Legacy Terminal-Post Detector).
    Inputs:
        bin_u8, wire_bin: `(H, W)` uint8 masks in `work_px` with `stroke_w` and `symbol_px`.
        comp_boxes, mag_boxes, ocr_tokens: Scene boxes used to exclude component interiors and text loops.
        include_square_pads, probe_wires_fn: No-vision square-pad toggle and wire-probing callback.
    Outputs:
        Deduplicated list of terminal-post candidate dicts with 1–4 attached wires.
    """
    if probe_wires_fn is None:
        return []
    ref_sym = float(param("ref_symbol_px"))
    sym_scale = max(0.75, symbol_px / max(1.0, ref_sym))
    min_r = 4.0
    max_r = min(36.0 * sym_scale, max(20.0 * sym_scale, stroke_w * 9.0))
    max_sq_r = min(20.0 * sym_scale, max(14.0 * sym_scale, stroke_w * 5.0))

    text_boxes = [
        (tok.bbox[0], tok.bbox[1], tok.bbox[2], tok.bbox[3], len(tok.text.strip()))
        for tok in ocr_tokens
        if tok.bbox[2] >= 4 and tok.bbox[3] >= 4 and tok.score >= 0.40
    ]
    raw_cands = _collect_hollow_post_contours(
        bin_u8,
        stroke_w,
        comp_boxes,
        mag_boxes,
        text_boxes,
        min_r=min_r,
        max_r=max_r,
        max_sq_r=max_sq_r,
        include_square_pads=include_square_pads,
    )
    raw_cands.sort(key=lambda t: t[4], reverse=True)

    dedup: List[Dict[str, Any]] = []
    for cx, cy, r, kind, gscore in raw_cands:
        if any(math.hypot(cx - d["cx"], cy - d["cy"]) <= max(8.0, 1.15 * max(r, d["r"])) for d in dedup):
            continue
        wires = probe_wires_fn(wire_bin, cx, cy, r, stroke_w)
        if not (1 <= len(wires) <= 4):
            wires_fb = probe_wires_fn(bin_u8, cx, cy, r, stroke_w)
            if not (1 <= len(wires_fb) <= 4):
                continue
            wires = wires_fb
        dedup.append(
            {
                "cx": cx,
                "cy": cy,
                "r": r,
                "kind": kind,
                "geom_score": gscore,
                "wires": wires,
                "source": "deterministic",
            }
        )
    return dedup
