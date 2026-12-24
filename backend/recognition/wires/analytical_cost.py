"""Stage-1 analytical wire cost-field builder at lattice resolution.

Layer 1b of ``backend.recognition.wires``: depends strictly on ``schema``,
``body_masks``, and ``hv_graph`` (zero ML / ONNX dependencies).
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
    _build_dot_ink_mask,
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
    h, w = arr.shape[:2]
    ph = (stride - (h % stride)) % stride
    pw = (stride - (w % stride)) % stride
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, ph), (0, pw)), mode="constant", constant_values=pad_val)


def _block_max_2d(arr: np.ndarray, stride: int) -> np.ndarray:
    """Fast vectorized ``(lh, lw)`` block-max downsampling by ``stride``."""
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
    """Map neutral ink darkness in ``[0, 1]`` -> ``(cost, support)`` arrays.

    - Strong dark ink (``>= strong_thr``): ``cost = 1.0``, ``support = 1.0``
    - Faint / anti-aliased ink (``faint_thr .. strong_thr``): smooth ramp
      ``cost = 8.0 .. 1.0``, ``support = 0.25 .. 0.95``
    - Background (``< faint_thr``): ``cost = _INF_COST``, ``support = 0.0``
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
    """Pixel-level seam continuity across adjacent lattice cell boundaries.

    Prevents closely spaced parallel wires (separated by >= 1 white pixel right
    on a lattice boundary) from leaking across the seam at ``cost = 1.0``.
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


def _block_edge_frame_bars(solid_bin: np.ndarray, blocked_px: np.ndarray, stroke_w: float) -> None:
    """In place: mark clipped border-hugging frame bars along tile crop edges while
    protecting perpendicular solid wires arriving at the border.
    """
    h, w = solid_bin.shape[:2]
    if not (stroke_w >= 2.0 and h >= 64 and w >= 64 and np.any(solid_bin)):
        return
    edge_band = max(6, min(16, int(round(stroke_w * 3.8))))
    min_bar_w = max(80, int(0.18 * w))
    min_bar_h = max(80, int(0.18 * h))
    perp_k = max(12, int(round(stroke_w * 4.0)))
    for is_top, y0_e, y1_e in ((True, 0, edge_band), (False, h - edge_band, h)):
        outer_strip = solid_bin[0:3, :] if is_top else solid_bin[h - 3 : h, :]
        if float(np.mean(np.any(outer_strip > 0, axis=0))) >= 0.18:
            sub_e = solid_bin[y0_e:y1_e, :]
            h_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((1, min_bar_w), dtype=np.uint8))
            if np.any(h_bar):
                v_prot_roi = (
                    solid_bin[0 : min(h, edge_band + perp_k + 4), :]
                    if is_top
                    else solid_bin[max(0, h - edge_band - perp_k - 4) : h, :]
                )
                v_prot = cv2.morphologyEx(v_prot_roi, cv2.MORPH_OPEN, np.ones((perp_k, 1), dtype=np.uint8))
                v_prot_sub = v_prot[:edge_band, :] if is_top else v_prot[-edge_band:, :]
                bar_dil = cv2.dilate(h_bar, np.ones((edge_band * 2 + 1, 1), dtype=np.uint8))
                blocked_px[y0_e:y1_e, :] |= (bar_dil > 0) & (sub_e > 0) & (v_prot_sub == 0)
    for is_left, x0_e, x1_e in ((True, 0, edge_band), (False, w - edge_band, w)):
        outer_strip = solid_bin[:, 0:3] if is_left else solid_bin[:, w - 3 : w]
        if float(np.mean(np.any(outer_strip > 0, axis=1))) >= 0.18:
            sub_e = solid_bin[:, x0_e:x1_e]
            v_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((min_bar_h, 1), dtype=np.uint8))
            if np.any(v_bar):
                h_prot_roi = (
                    solid_bin[:, 0 : min(w, edge_band + perp_k + 4)]
                    if is_left
                    else solid_bin[:, max(0, w - edge_band - perp_k - 4) : w]
                )
                h_prot = cv2.morphologyEx(h_prot_roi, cv2.MORPH_OPEN, np.ones((1, perp_k), dtype=np.uint8))
                h_prot_sub = h_prot[:, :edge_band] if is_left else h_prot[:, -edge_band:]
                bar_dil = cv2.dilate(v_bar, np.ones((1, edge_band * 2 + 1), dtype=np.uint8))
                blocked_px[:, x0_e:x1_e] |= (bar_dil > 0) & (sub_e > 0) & (h_prot_sub == 0)


def _despeckle_wire_mask(
    solid_wire: np.ndarray,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> np.ndarray:
    """Remove isolated floating text/polarity/halftone specks not touching any component body."""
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
    """Deprioritize short un-erased glyph fragments inside RefDes/Value/PN OCR boxes
    while preserving genuine straight wire runs (>= prot_k).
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
        if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
            continue
        if not np.any(solid_wire[iy0:iy1, ix0:ix1]):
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
        sub_guard = comp_guard_ocr[iy0:iy1, ix0:ix1]
        rem_here = solid_wire[iy0:iy1, ix0:ix1] & (~sub_prot) & (~sub_guard)
        if np.any(rem_here):
            ocr_glyph_remnant_px[iy0:iy1, ix0:ix1] |= rem_here
    if np.any(ocr_glyph_remnant_px):
        return solid_wire & (~ocr_glyph_remnant_px)
    return solid_wire


def _recover_grayscale_wire_ink(
    solid_bin: np.ndarray,
    solid_wire: np.ndarray,
    comp_body_mask: np.ndarray,
    blocked_px: np.ndarray,
    text_box_px: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build continuous neutral grayscale ink map ``ink_px`` and optional ``raw_dark_px``."""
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

    dark_erased = (
        (solid_bin == 0)
        & (~blocked_px)
        & (~text_erased_guard)
        & (comp_body_mask == 0)
        & (raw_dark_px >= 0.72)
    )
    if np.any(dark_erased):
        n_de, de_lbl, de_st, _ = cv2.connectedComponentsWithStats(dark_erased.astype(np.uint8), connectivity=8)
        if n_de > 1:
            sw_dil = cv2.dilate(solid_wire.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
            cb_dil = cv2.dilate((comp_body_mask > 0).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
            keep_de = np.zeros(n_de, dtype=np.bool_)
            for cid in range(1, n_de):
                dw = int(de_st[cid, cv2.CC_STAT_WIDTH])
                dh = int(de_st[cid, cv2.CC_STAT_HEIGHT])
                area_d = int(de_st[cid, cv2.CC_STAT_AREA])
                if area_d < 8 or max(dw, dh) > 220:
                    continue
                dx_c = int(de_st[cid, cv2.CC_STAT_LEFT])
                dy_c = int(de_st[cid, cv2.CC_STAT_TOP])
                roi_d = de_lbl[dy_c : dy_c + dh, dx_c : dx_c + dw] == cid
                touches_sw = bool(np.any(sw_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                touches_cb = bool(np.any(cb_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                if touches_sw and touches_cb:
                    keep_de[cid] = True
            if np.any(keep_de):
                rec_mask = keep_de[de_lbl]
                ink_px[rec_mask] = np.maximum(ink_px[rec_mask], 0.85)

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
    """Suppress white halo in the 4 armpits of every bare crossing to block halo corner-cutting."""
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
    dt: Optional[np.ndarray] = None,
    dot_bin: Optional[np.ndarray] = None,
    dt_dot: Optional[np.ndarray] = None,
) -> WireCostField:
    """Build Stage 1's zero-ML analytical ``WireCostField`` at lattice resolution ``(lh, lw)``.

    Key properties:
    - Uses continuous neutral grayscale ink (``gray`` chroma-stripped via ``color.py``)
      alongside ``no_text_bin`` — zero destructive ``MORPH_OPEN(min_run)`` or ``<42px``
      OCR-box wire chopping!
    - Strong dark neutral ink: ``cost = 1.0``, ``ink_support = 1.0``.
    - Faint / anti-aliased gray ink: smooth ramp ``cost = 1.0..8.0``, ``ink_support = 0.25..0.95``.
    - Inside OCR boxes where text was erased: axis-aligned straight traversal cost ``3.5``
      (turn penalty raised in the 2-layer graph) while real un-erased wire ink inside
      OCR boxes keeps ``cost = 1.0`` and normal corner turns!
    - Narrow white halo (``<= 3.5 * stroke_w`` gap): ``cost = 25.0``, suppressed in the
      4 armpits of bare crossings to prevent halo corner-cutting.
    - Dotted outlines, magnetic core bars, heavy bezel frames: blocked (``1e4``).
    - Component interior body mask: impassable (``1e5``).
    """
    h, w = no_text_bin.shape[:2]
    stride = compute_lattice_stride(stroke_w)
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride

    _ = dt  # retained in signature for backward compatibility; crossing DT uses solid_despeckled_u8
    if solid_bin is None:
        solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    if dot_bin is None and bgr is not None:
        dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    # 1. Blocked pixel mask: dotted outlines + core bars + heavy bezels + crop-edge bars
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    bezel_px = _compute_bezel_mask(solid_bin, comp_body_mask, stroke_w)
    if np.any(bezel_px):
        blocked_px |= bezel_px
    _block_edge_frame_bars(solid_bin, blocked_px, stroke_w)

    # 2. OCR box pixel & lattice masks
    text_box_px = _build_text_box_mask(h, w, ocr_tokens)
    text_mask_lat = _block_max_2d(text_box_px, stride)

    # 3. Continuous neutral grayscale ink map in [0, 1]
    solid_wire = _despeckle_wire_mask((solid_bin > 0) & (~blocked_px), comp_body_mask, stroke_w)
    solid_despeckled_u8 = np.where(solid_wire | ((solid_bin > 0) & (comp_body_mask > 0)), 255, 0).astype(
        np.uint8
    )
    solid_wire = _thin_ocr_glyph_remnants(solid_wire, comp_body_mask, ocr_tokens, stroke_w)
    ink_px, raw_dark_px = _recover_grayscale_wire_ink(
        solid_bin, solid_wire, comp_body_mask, blocked_px, text_box_px, gray, bgr
    )

    comp_body_px = comp_body_mask > 0
    ink_px_outside_body = ink_px.copy()
    ink_px_outside_body[comp_body_px] = 0.0

    # 4. Pool masks & ink to lattice resolution (lh, lw)
    comp_body_lat = _block_max_2d(comp_body_px, stride)
    blocked_lat = _block_max_2d(blocked_px, stride) & (~_block_max_2d(solid_wire, stride))
    ink_lat = _block_max_2d(ink_px_outside_body, stride)
    base_cost, ink_support = _ink_to_cost_and_support(ink_lat)

    cost_h = base_cost.copy()
    cost_v = base_cost.copy()
    cost_d = np.full((lh, lw), _INF_COST, dtype=np.float32)

    # 5. OCR text-box axis-aligned straight bridge cost (3.5) where text was erased
    ocr_erased = text_mask_lat & (ink_lat < 0.40) & (~comp_body_lat) & (~blocked_lat)
    cost_h[ocr_erased] = np.minimum(cost_h[ocr_erased], _OCR_BRIDGE_COST)
    cost_v[ocr_erased] = np.minimum(cost_v[ocr_erased], _OCR_BRIDGE_COST)

    # 6. Narrow white halo (bridges tiny sub-stroke scan gaps <= 3.5 * stroke_w)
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

    # 7. Crossing & junction priors (YOLO + local 4-arm DT/armpit analysis)
    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    dt_wire = cv2.distanceTransform(solid_despeckled_u8, cv2.DIST_L2, 5)
    p_junc, p_cross, crossing_zones, junction_priors, crossing_priors = _detect_hv_crossings_and_junctions(
        solid_bin=solid_despeckled_u8,
        dt=dt_wire,
        dot_bin=dot_bin,
        dt_dot=dt_dot,
        comp_body_mask=comp_body_mask,
        blocked_px=blocked_px,
        stroke_w=stroke_w,
        stride=stride,
        y_juncs=y_juncs,
        y_cross=y_cross,
    )
    _suppress_crossing_armpit_halos(cost_h, cost_v, ink_support, text_mask_lat, crossing_zones, stroke_w, stride)

    # 8. Diagonal traversal costs STRICTLY inside tight BJT/FET & tilted-diode rim zones
    diag_zone_lat = _build_diag_zone_mask(h, w, comp_elements, stride, lh, lw)
    diag_ok = (~comp_body_lat) & (~blocked_lat) & (~text_mask_lat) & (p_cross <= 0.5)
    in_rim_ink = diag_zone_lat & diag_ok & (ink_lat >= 0.70)
    cost_d[in_rim_ink] = base_cost[in_rim_ink]

    # 9. Pixel-level seam continuity costs across lattice cell boundaries
    seam_h_cost, seam_v_cost = _compute_seam_costs(ink_px_outside_body, text_mask_lat, stride)

    # 10. Enforce hard barriers for blocked cells & component interiors
    cost_h[blocked_lat] = _INF_COST
    cost_v[blocked_lat] = _INF_COST
    cost_d[blocked_lat] = _INF_COST
    ink_support[blocked_lat] = 0.0

    cost_h[comp_body_lat] = _BODY_COST
    cost_v[comp_body_lat] = _BODY_COST
    cost_d[comp_body_lat] = _BODY_COST
    ink_support[comp_body_lat] = 0.0

    return WireCostField(
        cost_h=cost_h,
        cost_v=cost_v,
        cost_d=cost_d,
        p_junc=p_junc,
        p_cross=p_cross,
        ink_support=ink_support,
        text_mask_lat=text_mask_lat,
        comp_body_lat=comp_body_lat,
        origin_hw=(h, w),
        stride=stride,
        blocked_lat=blocked_lat,
        seam_h_cost=seam_h_cost,
        seam_v_cost=seam_v_cost,
        diag_zone_lat=diag_zone_lat,
        crossing_zones=crossing_zones,
        junction_priors=junction_priors,
        crossing_priors=crossing_priors,
        solid_bin=solid_bin,
        ink_px=ink_px,
        raw_dark_px=raw_dark_px,
        text_box_px=text_box_px,
        blocked_px=blocked_px,
    )


__all__ = [
    "_block_max_2d",
    "_compute_seam_costs",
    "_ink_to_cost_and_support",
    "_pad_to_stride",
    "build_analytical_wire_cost_field",
]
