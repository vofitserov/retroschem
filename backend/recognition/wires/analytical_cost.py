"""Analytical wire cost-field builder at lattice resolution (zero-ML baseline).

Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
Layer 1b of ``backend.recognition.wires``: converts ``work_px`` binary/grayscale ink,
body/blocked masks, OCR boxes, and H/V crossing/junction detections into a
``wire_lattice`` ``WireCostField`` without ML or ONNX dependencies.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.color import non_neutral_ink_mask
from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .body_masks import (
    _build_diag_zone_mask,
    _build_text_box_mask,
    _compute_bezel_mask,
    _fill_small_pinholes,
)
from .hv_graph import _detect_hv_crossings_and_junctions, _normalize_xyc_list
from .schema import (
    WireCostField,
    _BODY_COST,
    _HALO_COST,
    _INF_COST,
    _OCR_BRIDGE_COST,
    compute_lattice_stride,
    px_to_lat,
)


# ---------------------------------------------------------------------------
# Lattice Pooling & Seam Continuity Helpers
# ---------------------------------------------------------------------------


def _pad_to_stride(arr: np.ndarray, stride: int, pad_val: Any = 0) -> np.ndarray:
    """Pad a 2D array on the bottom and right so its dimensions are multiples of ``stride``.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `arr` (2D ``(H, W)`` array in ``work_px``), `stride` (integer lattice stride),
        `pad_val` (constant fill value for added border pixels).
    Outputs: Padded 2D array (or the original `arr` view if already divisible by `stride`).
    """
    h, w = arr.shape[:2]
    ph = (stride - (h % stride)) % stride
    pw = (stride - (w % stride)) % stride
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, ph), (0, pw)), mode="constant", constant_values=pad_val)


def _block_max_2d(arr: np.ndarray, stride: int) -> np.ndarray:
    """Downsample a 2D ``work_px`` array to ``wire_lattice`` resolution via block-wise maximum.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `arr` (2D ``(H, W)`` numeric/bool array in ``work_px``), `stride` (integer lattice stride).
    Outputs: Downsampled 2D array of shape ``(ceil(H/stride), ceil(W/stride))`` in ``wire_lattice``.
    """
    padded = _pad_to_stride(arr, stride, pad_val=0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    return padded.reshape(lh, stride, lw, stride).max(axis=(1, 3))


def _ink_to_cost_and_support(
    ink: np.ndarray,
    *,
    strong_thr: float = 0.72,
    faint_thr: float = 0.24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert normalized neutral ink darkness in ``[0, 1]`` into traversal cost and ink support arrays.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `ink` (2D float array in ``[0, 1]`` on ``wire_lattice`` or seam grid),
        `strong_thr` (full-ink threshold -> cost 1.0, support 1.0), `faint_thr` (min faint threshold).
    Outputs: ``(cost, support)`` pair of ``float32`` arrays matching `ink.shape`, ramping cost
        from 8.0 to 1.0 across faint ink and assigning ``_INF_COST`` below `faint_thr`.
    """
    cost = np.full(ink.shape, _INF_COST, dtype=np.float32)
    support = np.zeros(ink.shape, dtype=np.float32)

    strong = ink >= strong_thr
    cost[strong] = 1.0
    support[strong] = 1.0

    faint = (ink >= faint_thr) & (~strong)
    if np.any(faint):
        t = (ink[faint] - faint_thr) / max(1e-4, strong_thr - faint_thr)
        cost[faint] = (8.0 - 7.0 * t).astype(np.float32)
        support[faint] = (0.25 + 0.70 * t).astype(np.float32)
    return cost, support


def _compute_seam_costs(
    ink_px: np.ndarray,
    text_mask_lat: np.ndarray,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute pixel-level continuity costs across horizontal and vertical lattice cell seams.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `ink_px` (2D ``float32`` neutral ink map in ``work_px``), `text_mask_lat`
        (2D bool OCR box mask in ``wire_lattice``), `stride` (integer lattice stride).
    Outputs: ``(seam_h_cost, seam_v_cost)`` ``float32`` arrays of shapes ``(lh, lw-1)`` and
        ``(lh-1, lw)`` preventing closely spaced parallel wires from leaking across cell boundaries.
    """
    padded = _pad_to_stride(ink_px, stride, pad_val=0.0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    ph, pw = padded.shape

    if lw >= 2:
        col_l_idx = np.arange(1, lw) * stride - 1
        col_r_idx = np.arange(1, lw) * stride
        strip_l = padded[:, col_l_idx]
        strip_r = padded[:, col_r_idx]
        strip_r_dil = strip_r.copy()
        if ph >= 2:
            strip_r_dil[1:, :] = np.maximum(strip_r_dil[1:, :], strip_r[:-1, :])
            strip_r_dil[:-1, :] = np.maximum(strip_r_dil[:-1, :], strip_r[1:, :])
        seam_h_ink = np.minimum(strip_l, strip_r_dil).reshape(lh, stride, lw - 1).max(axis=1)
        seam_h_cost, _ = _ink_to_cost_and_support(seam_h_ink)
        seam_h_cost = np.minimum(seam_h_cost, _HALO_COST)
        in_ocr_h = text_mask_lat[:, :-1] | text_mask_lat[:, 1:]
        seam_h_cost[in_ocr_h] = np.minimum(seam_h_cost[in_ocr_h], _OCR_BRIDGE_COST)
    else:
        seam_h_cost = np.empty((lh, 0), dtype=np.float32)

    if lh >= 2:
        row_t_idx = np.arange(1, lh) * stride - 1
        row_b_idx = np.arange(1, lh) * stride
        strip_t = padded[row_t_idx, :]
        strip_b = padded[row_b_idx, :]
        strip_b_dil = strip_b.copy()
        if pw >= 2:
            strip_b_dil[:, 1:] = np.maximum(strip_b_dil[:, 1:], strip_b[:, :-1])
            strip_b_dil[:, :-1] = np.maximum(strip_b_dil[:, :-1], strip_b[:, 1:])
        seam_v_ink = np.minimum(strip_t, strip_b_dil).reshape(lh - 1, lw, stride).max(axis=2)
        seam_v_cost, _ = _ink_to_cost_and_support(seam_v_ink)
        seam_v_cost = np.minimum(seam_v_cost, _HALO_COST)
        in_ocr_v = text_mask_lat[:-1, :] | text_mask_lat[1:, :]
        seam_v_cost[in_ocr_v] = np.minimum(seam_v_cost[in_ocr_v], _OCR_BRIDGE_COST)
    else:
        seam_v_cost = np.empty((0, lw), dtype=np.float32)

    return seam_h_cost, seam_v_cost


# ---------------------------------------------------------------------------
# Analytical Cost-Field Sub-Steps
# ---------------------------------------------------------------------------


def _despeckle_wire_mask(
    solid_wire: np.ndarray,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> np.ndarray:
    """Remove small isolated floating specks not touching the dilated component body guard.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `solid_wire` (2D bool wire mask in ``work_px``), `comp_body_mask` (2D ``uint8``
        component body mask in ``work_px``), `stroke_w` (wire stroke width in ``work_px``).
    Outputs: Filtered 2D bool mask in ``work_px`` with isolated small specks cleared.
    """
    if not np.any(solid_wire):
        return solid_wire
    max_speck_dim = max(14, int(round(stroke_w * 5.0)))
    comp_guard = cv2.dilate(comp_body_mask, np.ones((9, 9), dtype=np.uint8)) > 0
    n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(solid_wire.astype(np.uint8), connectivity=8)
    drop_sp: List[int] = []
    for cid in range(1, n_sp):
        sw_c = int(sp_st[cid, cv2.CC_STAT_WIDTH])
        sh_c = int(sp_st[cid, cv2.CC_STAT_HEIGHT])
        if max(sw_c, sh_c) >= max_speck_dim:
            continue
        sx_c = int(sp_st[cid, cv2.CC_STAT_LEFT])
        sy_c = int(sp_st[cid, cv2.CC_STAT_TOP])
        roi_l = sp_lbl[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] == cid
        if not np.any(comp_guard[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] & roi_l):
            drop_sp.append(cid)
    if not drop_sp:
        return solid_wire
    lut = np.zeros(n_sp, dtype=np.bool_)
    lut[drop_sp] = True
    return solid_wire & (~lut[sp_lbl])


def _thin_ocr_glyph_remnants(
    solid_wire: np.ndarray,
    comp_body_mask: np.ndarray,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    stroke_w: float,
) -> np.ndarray:
    """Suppress short un-erased glyph fragments inside RefDes/Value/PN OCR boxes while keeping straight wires.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `solid_wire` (2D bool wire mask in ``work_px``), `comp_body_mask` (2D ``uint8``
        component body mask in ``work_px``), `ocr_tokens` (optional Stage 2 OCR tokens in ``work_px``),
        `stroke_w` (wire stroke width in ``work_px``).
    Outputs: Filtered 2D bool mask in ``work_px`` preserving straight wire runs >= ``prot_k`` px.
    """
    if not (ocr_tokens and np.any(solid_wire)):
        return solid_wire
    h, w = solid_wire.shape[:2]
    ocr_glyph_remnant_px = np.zeros((h, w), dtype=np.bool_)
    comp_guard_ocr = cv2.dilate(comp_body_mask, np.ones((13, 13), dtype=np.uint8)) > 0
    prot_k = max(16, min(28, int(round(stroke_w * 6.2))))
    for tok in ocr_tokens:
        if tok.role not in ("refdes", "value", "part_number"):
            continue
        tx, ty, tw, th = (int(v) for v in tok.bbox)
        if tw < 12 or th < 12 or tw > 220 or th > 120:
            continue
        ix0, iy0 = max(0, tx + 1), max(0, ty + 1)
        ix1, iy1 = min(w, tx + tw - 1), min(h, ty + th - 1)
        if ix1 <= ix0 + 4 or iy1 <= iy0 + 4 or not np.any(solid_wire[iy0:iy1, ix0:ix1]):
            continue
        pad_r = prot_k + 4
        rx0, ry0 = max(0, ix0 - pad_r), max(0, iy0 - pad_r)
        rx1, ry1 = min(w, ix1 + pad_r), min(h, iy1 + pad_r)
        roi = solid_wire[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
        rh, rw = roi.shape
        prot_l = np.zeros_like(roi)
        if rw >= prot_k:
            prot_l = cv2.bitwise_or(
                prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((1, prot_k), dtype=np.uint8))
            )
        if rh >= prot_k:
            prot_l = cv2.bitwise_or(
                prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((prot_k, 1), dtype=np.uint8))
            )
        prot_l = cv2.dilate(prot_l, np.ones((3, 3), dtype=np.uint8))
        sub_prot = prot_l[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] > 0
        rem_here = solid_wire[iy0:iy1, ix0:ix1] & (~sub_prot) & (~comp_guard_ocr[iy0:iy1, ix0:ix1])
        if np.any(rem_here):
            ocr_glyph_remnant_px[iy0:iy1, ix0:ix1] |= rem_here
    return solid_wire & (~ocr_glyph_remnant_px) if np.any(ocr_glyph_remnant_px) else solid_wire


def _recover_grayscale_wire_ink(
    solid_bin: np.ndarray,
    solid_wire: np.ndarray,
    blocked_px: np.ndarray,
    text_box_px: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build a continuous neutral grayscale wire-ink map recovering faint anti-aliased strokes.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `solid_bin` (2D ``uint8`` pinhole-filled binary ink), `solid_wire` (2D bool cleaned wire
        mask), `blocked_px` (2D bool blocked-ink mask), `text_box_px` (2D bool OCR mask),
        optional `gray` ``(H, W)`` and `bgr` ``(H, W, 3)`` images — all in ``work_px``.
    Outputs: ``(ink_px, raw_dark_px)`` where `ink_px` is ``float32`` in ``[0, 1]`` and `raw_dark_px`
        is the normalized neutral darkness image (or ``None`` if `gray` is unavailable).
    """
    h, w = solid_bin.shape[:2]
    ink_px = solid_wire.astype(np.float32)
    if gray is None or gray.shape[:2] != (h, w):
        return ink_px, None

    g_sub = gray[:: max(1, h // 256), :: max(1, w // 256)]
    bg_lum = float(np.clip(np.percentile(g_sub, 85), 180.0, 255.0))
    ink_lum = float(np.clip(np.percentile(g_sub, 2), 0.0, min(110.0, bg_lum - 60.0)))
    denom = max(40.0, bg_lum - ink_lum)
    raw_dark_px = np.clip((bg_lum - gray.astype(np.float32)) / denom, 0.0, 1.0)
    if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w):
        is_colored = non_neutral_ink_mask(bgr, sensitivity="default", gray=gray)
        if np.any(is_colored):
            raw_dark_px[is_colored] = 0.0
    raw_dark_px[blocked_px] = 0.0

    text_erased_guard = (
        cv2.dilate(text_box_px.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        if np.any(text_box_px)
        else text_box_px
    )

    faint_cand = (
        (solid_bin == 0)
        & (~blocked_px)
        & (~text_erased_guard)
        & (raw_dark_px >= 0.42)
        & (raw_dark_px < 0.72)
    )
    if np.any(faint_cand):
        supp_cnt = cv2.boxFilter(
            ((raw_dark_px >= 0.42) & (~blocked_px)).astype(np.uint8),
            ddepth=cv2.CV_16S,
            ksize=(3, 3),
            normalize=False,
        )
        faint_keep = faint_cand & (supp_cnt >= 2)
        ink_px[faint_keep] = np.maximum(ink_px[faint_keep], (raw_dark_px[faint_keep] * 0.75).astype(np.float32))

    return ink_px, raw_dark_px


def _suppress_crossing_armpit_halos(
    cost_h: np.ndarray,
    cost_v: np.ndarray,
    ink_support: np.ndarray,
    text_mask_lat: np.ndarray,
    crossing_zones: Sequence[Tuple[int, int, int, int]],
    stroke_w: float,
    stride: int,
) -> None:
    """Clear low-ink white halo cells around bare crossing armpits to prevent diagonal corner-cutting.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `cost_h`, `cost_v`, `ink_support`, `text_mask_lat` (``(lh, lw)`` ``wire_lattice`` arrays),
        `crossing_zones` (sequence of ``(cx, cy, rx, ry)`` boxes in ``work_px``), `stroke_w` (``work_px``),
        `stride` (px per lattice cell).
    Outputs: None; mutates `cost_h` and `cost_v` in-place to ``_INF_COST`` on crossing armpit halos.
    """
    if not crossing_zones:
        return
    lh, lw = cost_h.shape[:2]
    armpit_pad = max(8, int(round(4.0 * stroke_w)))
    for cx_z, cy_z, rx_z, ry_z in crossing_zones:
        r0, c0 = px_to_lat(cx_z - rx_z - armpit_pad, cy_z - ry_z - armpit_pad, stride, lh, lw)
        r1, c1 = px_to_lat(cx_z + rx_z + armpit_pad, cy_z + ry_z + armpit_pad, stride, lh, lw)
        sub_halo = (ink_support[r0 : r1 + 1, c0 : c1 + 1] < 0.20) & (~text_mask_lat[r0 : r1 + 1, c0 : c1 + 1])
        cost_h[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST
        cost_v[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST


def _build_blocked_pixel_mask(
    h: int,
    w: int,
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    core_bar_mask: Optional[np.ndarray],
    stroke_w: float,
) -> np.ndarray:
    """Combine non-wire outline masks, magnetic core bars, and thick mechanical bezels into one mask.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `h`, `w` (image size in ``work_px``), `solid_bin`, `comp_body_mask`, optional `dotted_mask`
        and `core_bar_mask` (2D ``work_px`` masks), and `stroke_w` (stroke width in ``work_px``).
    Outputs: 2D bool ``(h, w)`` blocked-pixel mask in ``work_px``.
    """
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    bezel_px = _compute_bezel_mask(solid_bin, comp_body_mask, stroke_w)
    if np.any(bezel_px):
        blocked_px |= bezel_px
    return blocked_px


def _apply_ocr_and_halo_costs(
    cost_h: np.ndarray,
    cost_v: np.ndarray,
    ink_lat: np.ndarray,
    text_mask_lat: np.ndarray,
    comp_body_lat: np.ndarray,
    blocked_lat: np.ndarray,
    stroke_w: float,
    stride: int,
) -> None:
    """Assign soft bridge costs across OCR-erased regions and narrow white scan-gap halos around ink.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `cost_h`, `cost_v`, `ink_lat`, `text_mask_lat`, `comp_body_lat`, `blocked_lat`
        (``(lh, lw)`` ``wire_lattice`` arrays), `stroke_w` (``work_px``), `stride` (px per cell).
    Outputs: None; lowers `cost_h` and `cost_v` in-place to ``_OCR_BRIDGE_COST`` or ``_HALO_COST``.
    """
    ocr_erased = text_mask_lat & (ink_lat < 0.40) & (~comp_body_lat) & (~blocked_lat)
    cost_h[ocr_erased] = np.minimum(cost_h[ocr_erased], _OCR_BRIDGE_COST)
    cost_v[ocr_erased] = np.minimum(cost_v[ocr_erased], _OCR_BRIDGE_COST)

    halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(stride)))))
    has_ink_lat = (ink_lat >= 0.25).astype(np.uint8)
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
    halo_lat = (
        (cv2.dilate(has_ink_lat, k_halo) > 0)
        & (ink_lat < 0.24)
        & (~text_mask_lat)
        & (~comp_body_lat)
        & (~blocked_lat)
    )
    cost_h[halo_lat] = np.minimum(cost_h[halo_lat], _HALO_COST)
    cost_v[halo_lat] = np.minimum(cost_v[halo_lat], _HALO_COST)


def _apply_hard_barriers(
    cost_h: np.ndarray,
    cost_v: np.ndarray,
    cost_d: np.ndarray,
    ink_support: np.ndarray,
    blocked_lat: np.ndarray,
    comp_body_lat: np.ndarray,
) -> None:
    """Stamp impassable traversal costs and zero ink support onto blocked and component-body cells.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `cost_h`, `cost_v`, `cost_d`, `ink_support` (``float32`` ``wire_lattice`` arrays) and
        `blocked_lat`, `comp_body_lat` (bool ``wire_lattice`` masks).
    Outputs: None; mutates cost arrays in-place (``_INF_COST`` / ``_BODY_COST``) and zeroes `ink_support`.
    """
    for mask, val in ((blocked_lat, _INF_COST), (comp_body_lat, _BODY_COST)):
        cost_h[mask] = val
        cost_v[mask] = val
        cost_d[mask] = val
        ink_support[mask] = 0.0


# ---------------------------------------------------------------------------
# Public Stage-1 Analytical Builder
# ---------------------------------------------------------------------------


def build_analytical_wire_cost_field(
    no_text_bin: np.ndarray,
    *,
    stroke_w: float,
    comp_elements: Sequence[Element],
    comp_body_mask: np.ndarray,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    solid_bin: Optional[np.ndarray] = None,
) -> WireCostField:
    """Build the zero-ML analytical ``WireCostField`` at downsampled ``wire_lattice`` resolution.

    Algorithm stage: Stage 5 (Wire Tracing — Analytical Cost).
    Inputs: `no_text_bin` (2D ``uint8`` text-removed ink in ``work_px``), `stroke_w` (``work_px``),
        `comp_elements` (Stage 3 elements), `comp_body_mask` (2D ``uint8`` in ``work_px``), plus
        optional `gray`/`bgr`, `ocr_tokens`, `yolo_junctions`/`yolo_crossings`, `core_bar_mask`,
        `dotted_mask`, and precomputed `solid_bin` (all in ``work_px``).
    Outputs: Populated ``WireCostField`` with ``wire_lattice`` directional costs, crossing/junction
        priors, seam costs, diagonal zones, and cached ``work_px`` auxiliary masks.
    """
    h, w = no_text_bin.shape[:2]
    stride = compute_lattice_stride(stroke_w)
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride

    if solid_bin is None:
        solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)

    blocked_px = _build_blocked_pixel_mask(h, w, solid_bin, comp_body_mask, dotted_mask, core_bar_mask, stroke_w)
    text_box_px = _build_text_box_mask(h, w, ocr_tokens)
    text_mask_lat = _block_max_2d(text_box_px, stride)

    solid_wire = _despeckle_wire_mask((solid_bin > 0) & (~blocked_px), comp_body_mask, stroke_w)
    solid_despeckled_u8 = np.where(solid_wire | ((solid_bin > 0) & (comp_body_mask > 0)), 255, 0).astype(np.uint8)
    solid_wire = _thin_ocr_glyph_remnants(solid_wire, comp_body_mask, ocr_tokens, stroke_w)
    ink_px, raw_dark_px = _recover_grayscale_wire_ink(solid_bin, solid_wire, blocked_px, text_box_px, gray, bgr)

    comp_body_px = comp_body_mask > 0
    ink_px_outside_body = ink_px.copy()
    ink_px_outside_body[comp_body_px] = 0.0

    comp_body_lat = _block_max_2d(comp_body_px, stride)
    blocked_lat = _block_max_2d(blocked_px, stride) & (~_block_max_2d(solid_wire, stride))
    ink_lat = _block_max_2d(ink_px_outside_body, stride)
    base_cost, ink_support = _ink_to_cost_and_support(ink_lat)
    cost_h = base_cost.copy()
    cost_v = base_cost.copy()
    cost_d = np.full((lh, lw), _INF_COST, dtype=np.float32)

    _apply_ocr_and_halo_costs(cost_h, cost_v, ink_lat, text_mask_lat, comp_body_lat, blocked_lat, stroke_w, stride)

    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    dt_wire = cv2.distanceTransform(solid_despeckled_u8, cv2.DIST_L2, 5)
    p_junc, p_cross, crossing_zones, junction_priors, crossing_priors = _detect_hv_crossings_and_junctions(
        solid_bin=solid_despeckled_u8, dt=dt_wire,
        comp_body_mask=comp_body_mask, blocked_px=blocked_px, stroke_w=stroke_w, stride=stride,
        y_juncs=y_juncs, y_cross=y_cross,
    )
    _suppress_crossing_armpit_halos(cost_h, cost_v, ink_support, text_mask_lat, crossing_zones, stroke_w, stride)

    diag_zone_lat = _build_diag_zone_mask(h, w, comp_elements, stride, lh, lw)
    diag_ok = (~comp_body_lat) & (~blocked_lat) & (~text_mask_lat) & (p_cross <= 0.5)
    in_rim_ink = diag_zone_lat & diag_ok & (ink_lat >= 0.70)
    cost_d[in_rim_ink] = base_cost[in_rim_ink]

    seam_h_cost, seam_v_cost = _compute_seam_costs(ink_px_outside_body, text_mask_lat, stride)
    _apply_hard_barriers(cost_h, cost_v, cost_d, ink_support, blocked_lat, comp_body_lat)

    return WireCostField(
        cost_h=cost_h, cost_v=cost_v, cost_d=cost_d, p_junc=p_junc, p_cross=p_cross,
        ink_support=ink_support, text_mask_lat=text_mask_lat, comp_body_lat=comp_body_lat,
        origin_hw=(h, w), stride=stride, blocked_lat=blocked_lat, seam_h_cost=seam_h_cost,
        seam_v_cost=seam_v_cost, diag_zone_lat=diag_zone_lat, crossing_zones=crossing_zones,
        junction_priors=junction_priors, crossing_priors=crossing_priors, solid_bin=solid_bin,
        ink_px=ink_px, raw_dark_px=raw_dark_px, text_box_px=text_box_px, blocked_px=blocked_px,
    )


__all__ = [
    "_block_max_2d",
    "_compute_seam_costs",
    "_ink_to_cost_and_support",
    "_pad_to_stride",
    "build_analytical_wire_cost_field",
]
