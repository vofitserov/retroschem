"""Stage 5 — Hybrid neural + analytical ``WireCostField`` builder fusing 5- or 6-channel ``wire_field.onnx``
predictions with sub-pixel analytical wire costs.

Layer 2 of ``backend.recognition.wires``: imports top-level from sibling
``schema``, ``profiles``, ``analytical_cost`` and from pure ONNX inference
module ``backend.vision_model.wire_field_infer`` (0 deferred imports).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model import wire_field_infer as _wfi
from backend.vision_model.wire_field_infer import (
    SUPPORTED_WIRE_FIELD_CHANNELS,
    WireFieldPredictor,
    _resize_probs,
)

from .analytical_cost import _block_max_2d, build_analytical_wire_cost_field
from .profiles import get_component_wire_profile
from .schema import (
    WireCostField,
    _HALO_COST,
    _INF_COST,
    compute_lattice_stride,
    px_to_lat,
)


# ---------------------------------------------------------------------------
# Public Configuration & Internal Pipeline Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeuralWireCostOptions:
    """Optional masks, cached predictions, and fusion hyperparameters for :func:`build_neural_wire_cost_field`.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural Cost Field).
    Inputs: Optional element/body/core/dotted masks (``work_px``), precomputed ``probs_u8``, ``predictor``, lattice ``stride``, OCR/YOLO priors, and tiling/cost thresholds.
    Outputs: Frozen options bundle consumed by :func:`build_neural_wire_cost_field` and its internal stages.
    """

    el_masks: Optional[Sequence[Any]] = None
    predictor: Optional[WireFieldPredictor] = None
    probs_u8: Optional[np.ndarray] = None
    stride: Optional[int] = None
    comp_body_mask: Optional[np.ndarray] = None
    ocr_tokens: Optional[Sequence[Any]] = None
    yolo_junctions: Optional[Sequence[Any]] = None
    yolo_crossings: Optional[Sequence[Any]] = None
    core_bar_mask: Optional[np.ndarray] = None
    dotted_mask: Optional[np.ndarray] = None
    solid_bin: Optional[np.ndarray] = None
    tile_size: int = 640
    overlap: int = 96
    batch_size: int = 1
    nll_scale: float = 2.0
    bg_prob_thr: float = 0.06
    diag_prob_thr: float = 0.35


@dataclass
class _BodyMaskBundle:
    """Resolved lattice geometry and component-body masks in pixel and lattice frames."""

    h: int
    w: int
    lat_stride: int
    lh: int
    lw: int
    comp_elements: List[Any]
    cb_u8: np.ndarray
    comp_body_px: np.ndarray
    comp_body_lat: np.ndarray


@dataclass
class _NeuralProbBundle:
    """Lattice-aligned 5- or 6-channel neural wire/junction/crossing/outline probability views."""

    probs_f32: np.ndarray
    probs_lat: np.ndarray
    p_h: np.ndarray
    p_v: np.ndarray
    p_d: np.ndarray
    p_junc_nn: np.ndarray
    p_cross_nn: np.ndarray
    p_outline: Optional[np.ndarray]
    p_wire_max: np.ndarray
    neural_outlines_active: bool


@dataclass
class _CostFieldDraft:
    """Mutable working arrays accumulated before materializing the final ``WireCostField``."""

    cost_h: np.ndarray
    cost_v: np.ndarray
    cost_d: np.ndarray
    p_junc: np.ndarray
    p_cross: np.ndarray
    ink_support: np.ndarray
    text_mask_lat: np.ndarray
    comp_body_lat: np.ndarray
    free_lat: np.ndarray
    blocked_lat: np.ndarray
    lat_stride: int
    seam_h: Optional[np.ndarray]
    seam_v: Optional[np.ndarray]
    diag_zone_lat: Optional[np.ndarray]
    crossing_zones: List[Tuple[int, int, int, int]]
    junction_priors: List[Tuple[float, float, int, str]]
    crossing_priors: List[Tuple[float, float, str]]
    solid_bin: Optional[np.ndarray]
    ink_px: Optional[np.ndarray]
    raw_dark_px: Optional[np.ndarray]
    text_box_px: Optional[np.ndarray]
    blocked_px: Optional[np.ndarray]


def _build_comp_body_mask_fallback(
    h: int,
    w: int,
    elements: Optional[Sequence[Any]],
    el_masks: Optional[Sequence[Any]],
) -> np.ndarray:
    """Construct a ``(H, W)`` uint8 component interior mask from per-element masks or fallback profile bboxes.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural Cost Body Mask).
    Inputs: Canvas ``h``, ``w`` (``work_px``), optional ``elements`` sequence, and optional ``el_masks`` bitmasks/crops.
    Outputs: ``(H, W)`` uint8 mask with ``255`` inside component bodies and ``0`` outside.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    if el_masks:
        for m in el_masks:
            if m is None:
                continue
            if hasattr(m, "stamp_value"):
                m.stamp_value(mask, 255)
            elif hasattr(m, "to_dense"):
                mask[m.to_dense() > 0] = 255
            else:
                arr = np.asarray(m)
                if arr.shape[:2] == (h, w):
                    mask[arr > 0] = 255
        return mask

    if elements:
        for el in elements:
            prof = get_component_wire_profile(getattr(el, "comp_type", ""))
            bbox = getattr(el, "bbox", None)
            if not bbox or len(bbox) != 4:
                continue
            bx, by, bw, bh = (int(round(float(v))) for v in bbox)
            rect = prof.compute_fallback_body_rect(bx, by, bw, bh, w, h)
            if rect is not None:
                x0, y0, x1, y1 = rect
                cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    return mask


def _extract_blob_priors(
    prob_map: np.ndarray,
    *,
    thr: float,
    stride: int,
    h: int,
    w: int,
    min_radius_px: int,
) -> List[Tuple[float, float, int, int]]:
    """Extract connected-component centroids and pixel radii from a thresholded lattice probability map.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural Crossing Prior Extraction).
    Inputs: Lattice probability map ``prob_map`` (``wire_lattice``), threshold ``thr``, lattice ``stride``, image ``h``/``w`` (``work_px``), and ``min_radius_px``.
    Outputs: List of ``(cx_px, cy_px, rx_px, ry_px)`` tuples in ``work_px`` coordinates.
    """
    bin_m = (prob_map > thr).astype(np.uint8)
    if not np.any(bin_m):
        return []
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    out: List[Tuple[float, float, int, int]] = []
    off = 0.5 * (stride - 1)
    for cid in range(1, n_cc):
        cx_l = float(cents[cid][0])
        cy_l = float(cents[cid][1])
        cw_l = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch_l = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx_px = min(float(w - 1), cx_l * stride + off)
        cy_px = min(float(h - 1), cy_l * stride + off)
        rx_px = max(min_radius_px, int(math.ceil(0.5 * cw_l * stride)) + stride)
        ry_px = max(min_radius_px, int(math.ceil(0.5 * ch_l * stride)) + stride)
        out.append((cx_px, cy_px, rx_px, ry_px))
    return out


def _prob_to_cost(p: np.ndarray, thr: float, nll_scale: float, inf_cost: float) -> np.ndarray:
    """Convert ``[0, 1]`` lattice wire probabilities into Dijkstra traversal costs via ``1 + nll_scale * -log(P)``.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural NLL Cost Mapping).
    Inputs: Lattice probability array ``p`` (``wire_lattice``), activation threshold ``thr``, ``nll_scale``, and ``inf_cost`` ceiling.
    Outputs: ``float32`` cost array of identical shape with inactive cells set to ``inf_cost``.
    """
    c = np.full(p.shape, inf_cost, dtype=np.float32)
    active = p >= thr
    if np.any(active):
        nll = -np.log(np.clip(p[active], 1e-3, 1.0))
        c[active] = (1.0 + float(nll_scale) * nll).astype(np.float32)
    return c


def _slice_prob_channels(
    probs_f32: np.ndarray,
    lh: int,
    lw: int,
    neural_outlines_active: bool,
) -> _NeuralProbBundle:
    """Resize ``(C, H, W)`` float32 wire-field probabilities onto ``(lh, lw)`` and unpack per-channel views.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Probability Lattice Alignment).
    Inputs: Float32 probabilities ``probs_f32`` (5 or 6 channels), target lattice ``lh``/``lw`` (``wire_lattice``), and ``neural_outlines_active`` flag.
    Outputs: :class:`_NeuralProbBundle` with clipped H/V/D/junction/crossing/optional-outline maps and ``p_wire_max``.
    """
    probs_lat = _resize_probs(probs_f32, lh, lw)
    p_h = np.clip(probs_lat[0], 0.0, 1.0)
    p_v = np.clip(probs_lat[1], 0.0, 1.0)
    p_d = np.clip(probs_lat[2], 0.0, 1.0)
    p_junc_nn = np.clip(probs_lat[3].copy(), 0.0, 1.0)
    p_cross_nn = np.clip(probs_lat[4].copy(), 0.0, 1.0)
    p_outline: Optional[np.ndarray] = np.clip(probs_lat[5], 0.0, 1.0) if neural_outlines_active else None
    p_wire_max = np.maximum(np.maximum(p_h, p_v), p_d)
    return _NeuralProbBundle(
        probs_f32=probs_f32,
        probs_lat=probs_lat,
        p_h=p_h,
        p_v=p_v,
        p_d=p_d,
        p_junc_nn=p_junc_nn,
        p_cross_nn=p_cross_nn,
        p_outline=p_outline,
        p_wire_max=p_wire_max,
        neural_outlines_active=neural_outlines_active,
    )


# ---------------------------------------------------------------------------
# Stage 3 Cost-Field Pipeline Helpers
# ---------------------------------------------------------------------------


def _prune_outline_priors(
    clear_cross: np.ndarray,
    clear_junc: np.ndarray,
    p_cross: np.ndarray,
    p_junc: np.ndarray,
    crossing_zones: List[Tuple[int, int, int, int]],
    crossing_priors: List[Tuple[float, float, str]],
    junction_priors: List[Tuple[float, float, int, str]],
    *,
    lat_stride: int,
) -> Tuple[
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, str]],
    List[Tuple[float, float, int, str]],
]:
    """Prune analytical crossing and junction priors anchored inside cleared non-wire outline cells.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — 6-Ch Outline Prior Pruning).
    Inputs: Boolean clear masks ``clear_cross``/``clear_junc`` and probabilities ``p_cross``/``p_junc`` (``wire_lattice``), prior lists (``work_px``), and ``lat_stride``.
    Outputs: Filtered 3-tuple ``(crossing_zones, crossing_priors, junction_priors)``.
    """
    lh, lw = p_cross.shape
    if crossing_priors and np.any(clear_cross):
        new_cz: List[Tuple[int, int, int, int]] = []
        new_cp: List[Tuple[float, float, str]] = []
        for idx_c, (cx_p, cy_p, src_p) in enumerate(crossing_priors):
            r_c, c_c = px_to_lat(cx_p, cy_p, lat_stride, lh, lw)
            if clear_cross[r_c, c_c] and p_cross[r_c, c_c] <= 0.5:
                continue
            new_cp.append((cx_p, cy_p, src_p))
            if idx_c < len(crossing_zones):
                new_cz.append(crossing_zones[idx_c])
        crossing_zones = new_cz
        crossing_priors = new_cp

    if junction_priors and np.any(clear_junc):
        new_jp: List[Tuple[float, float, int, str]] = []
        for jx_p, jy_p, deg_p, src_p in junction_priors:
            r_j, c_j = px_to_lat(jx_p, jy_p, lat_stride, lh, lw)
            if clear_junc[r_j, c_j] and p_junc[r_j, c_j] <= 0.35:
                continue
            new_jp.append((jx_p, jy_p, deg_p, src_p))
        junction_priors = new_jp

    return crossing_zones, crossing_priors, junction_priors


def _compute_directional_blocking(
    draft: _CostFieldDraft,
    probs: _NeuralProbBundle,
    *,
    h: int,
    w: int,
    stroke_w: float,
    bg_prob_thr: float,
) -> None:
    """Apply non-destructive 6-channel directional soft blocking from ``p_outline`` while preserving perpendicular wires.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Directional Outline Soft Blocking).
    Inputs: Mutable :class:`_CostFieldDraft`, :class:`_NeuralProbBundle` (``wire_lattice``), canvas ``h``/``w`` (``work_px``), ``stroke_w``, and ``bg_prob_thr``.
    Outputs: Mutates ``draft`` directional costs, seams, ``ink_support``/``ink_px``, junction/crossing maps, and pruned prior lists in place.
    """
    if probs.p_outline is None:
        return

    p_outline = probs.p_outline
    lh, lw = p_outline.shape
    block_cost = np.float32(120.0)
    free_lat = draft.free_lat

    outline_block_h = free_lat & (p_outline >= 0.55) & (probs.p_h < 0.35)
    outline_block_v = free_lat & (p_outline >= 0.55) & (probs.p_v < 0.35)
    outline_pure = free_lat & (p_outline >= 0.65) & (probs.p_wire_max < 0.30)

    if np.any(outline_block_h):
        draft.cost_h[outline_block_h] = np.maximum(draft.cost_h[outline_block_h], block_cost)
        if lw >= 2:
            if draft.seam_h is None:
                draft.seam_h = np.zeros((lh, lw - 1), dtype=np.float32)
            if draft.seam_h.shape == (lh, lw - 1):
                sh_blk = outline_block_h[:, :-1] | outline_block_h[:, 1:]
                if np.any(sh_blk):
                    draft.seam_h[sh_blk] = np.maximum(draft.seam_h[sh_blk], block_cost)

    if np.any(outline_block_v):
        draft.cost_v[outline_block_v] = np.maximum(draft.cost_v[outline_block_v], block_cost)
        if lh >= 2:
            if draft.seam_v is None:
                draft.seam_v = np.zeros((lh - 1, lw), dtype=np.float32)
            if draft.seam_v.shape == (lh - 1, lw):
                sv_blk = outline_block_v[:-1, :] | outline_block_v[1:, :]
                if np.any(sv_blk):
                    draft.seam_v[sv_blk] = np.maximum(draft.seam_v[sv_blk], block_cost)

    outline_any_block = outline_block_h | outline_block_v
    clear_cross = outline_pure | (outline_any_block & (probs.p_cross_nn < 0.40))
    clear_junc = outline_pure | (outline_any_block & (probs.p_junc_nn < 0.40))

    if np.any(clear_cross):
        draft.p_cross[clear_cross] = 0.0
    if np.any(clear_junc):
        draft.p_junc[clear_junc] = 0.0

    if np.any(outline_pure):
        draft.cost_d[outline_pure] = np.maximum(draft.cost_d[outline_pure], block_cost)
        draft.ink_support[outline_pure] = 0.0

        lat_s = draft.lat_stride
        outline_pure_px = np.repeat(np.repeat(outline_pure, lat_s, axis=0), lat_s, axis=1)[:h, :w]
        if draft.ink_px is not None and draft.ink_px.shape[:2] == (h, w):
            draft.ink_px[outline_pure_px] = 0.0
        if draft.solid_bin is not None and draft.solid_bin.shape[:2] == (h, w):
            draft.solid_bin = draft.solid_bin.copy()
            draft.solid_bin[outline_pure_px] = 0
        if draft.raw_dark_px is not None and draft.raw_dark_px.shape[:2] == (h, w):
            draft.raw_dark_px = draft.raw_dark_px.copy()
            draft.raw_dark_px[outline_pure_px] = 0.0

        halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(lat_s)))))
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
        no_real_ink_nb = cv2.dilate((draft.ink_support >= 0.25).astype(np.uint8), k_halo) == 0
        orphan_halo = free_lat & no_real_ink_nb & (~draft.text_mask_lat) & (probs.p_wire_max < bg_prob_thr)
        if np.any(orphan_halo):
            oh_h = orphan_halo & (draft.cost_h >= _HALO_COST - 0.5) & (draft.cost_h < _INF_COST)
            oh_v = orphan_halo & (draft.cost_v >= _HALO_COST - 0.5) & (draft.cost_v < _INF_COST)
            draft.cost_h[oh_h] = np.float32(_INF_COST)
            draft.cost_v[oh_v] = np.float32(_INF_COST)

    draft.crossing_zones, draft.crossing_priors, draft.junction_priors = _prune_outline_priors(
        clear_cross,
        clear_junc,
        draft.p_cross,
        draft.p_junc,
        draft.crossing_zones,
        draft.crossing_priors,
        draft.junction_priors,
        lat_stride=draft.lat_stride,
    )


def _build_body_and_pin_masks(
    bgr: np.ndarray,
    elements: Optional[Sequence[Any]],
    el_masks: Optional[Sequence[Any]],
    *,
    stroke_w: float,
    stride: Optional[int],
    comp_body_mask: Optional[np.ndarray],
) -> _BodyMaskBundle:
    """Resolve lattice dimensions and build pixel- and lattice-resolution component interior masks.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Body Mask & Lattice Setup).
    Inputs: ``bgr`` image (``work_px``), optional ``elements``/``el_masks``/``comp_body_mask``, ``stroke_w``, and optional ``stride``.
    Outputs: :class:`_BodyMaskBundle` holding ``(h, w)``, ``(lh, lw)``, ``lat_stride``, non-ground elements, and body masks.
    """
    h, w = bgr.shape[:2]
    lat_stride = int(stride) if (stride is not None and int(stride) >= 2) else compute_lattice_stride(stroke_w)
    lh = (h + lat_stride - 1) // lat_stride
    lw = (w + lat_stride - 1) // lat_stride

    comp_elements = [
        el for el in (elements or ()) if not get_component_wire_profile(getattr(el, "comp_type", "")).is_ground
    ]
    if comp_body_mask is not None and comp_body_mask.shape[:2] == (h, w):
        cb_u8 = np.where(comp_body_mask > 0, 255, 0).astype(np.uint8)
    else:
        cb_u8 = _build_comp_body_mask_fallback(h, w, comp_elements, el_masks)
    comp_body_px = cb_u8 > 0
    comp_body_lat = _block_max_2d(comp_body_px, lat_stride)
    return _BodyMaskBundle(
        h=h,
        w=w,
        lat_stride=lat_stride,
        lh=lh,
        lw=lw,
        comp_elements=comp_elements,
        cb_u8=cb_u8,
        comp_body_px=comp_body_px,
        comp_body_lat=comp_body_lat,
    )


def _prepare_probabilities_and_outlines(
    bgr: np.ndarray,
    body: _BodyMaskBundle,
    *,
    options: NeuralWireCostOptions,
) -> _NeuralProbBundle:
    """Run ONNX ``wire_field`` inference when uncached and align 5/6-channel probabilities to the lattice.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural Probability Inference/Normalization).
    Inputs: ``bgr`` image (``work_px``), :class:`_BodyMaskBundle`, and :class:`NeuralWireCostOptions` (cached ``probs_u8``, ``predictor``, tiling params).
    Outputs: :class:`_NeuralProbBundle` resized to ``(body.lh, body.lw)`` with active 6-channel outline state resolved.
    """
    probs_u8 = options.probs_u8
    if probs_u8 is None:
        pred = options.predictor if options.predictor is not None else _wfi.get_wire_field_predictor()
        probs_u8 = pred.predict_full_image(
            bgr,
            body.cb_u8,
            tile_size=options.tile_size,
            overlap=options.overlap,
            batch_size=options.batch_size,
            out_stride=body.lat_stride,
        )

    probs_arr = np.asarray(probs_u8)
    if probs_arr.ndim != 3 or probs_arr.shape[0] not in SUPPORTED_WIRE_FIELD_CHANNELS:
        raise ValueError(
            f"Expected probs_u8 shape (C, H, W) with C in {SUPPORTED_WIRE_FIELD_CHANNELS}, got {probs_arr.shape}"
        )
    if probs_arr.dtype == np.uint8:
        probs_f32 = probs_arr.astype(np.float32) * (1.0 / 255.0)
    else:
        probs_f32 = np.clip(probs_arr.astype(np.float32, copy=False), 0.0, 1.0)

    has_outline_ch = probs_f32.shape[0] >= 6
    neural_outlines_active = has_outline_ch and (_wfi.get_neural_outlines_mode() != "off")
    return _slice_prob_channels(probs_f32, body.lh, body.lw, neural_outlines_active)


def _fuse_hybrid_crossings_and_junctions(
    probs: _NeuralProbBundle,
    p_junc: np.ndarray,
    p_cross: np.ndarray,
    free_lat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fuse neural dot-junction and bare-crossing probabilities into analytical lattice priors.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Topology Prior Fusion).
    Inputs: :class:`_NeuralProbBundle`, mutable analytical ``p_junc``/``p_cross``, and ``free_lat`` mask (``wire_lattice``).
    Outputs: Tuple ``(nn_strong_cross, is_cross_lat)`` boolean lattice masks; updates ``p_junc`` and ``p_cross`` in place.
    """
    lh, lw = p_junc.shape
    outline_pure_pre = (
        (free_lat & (probs.p_outline >= 0.65) & (probs.p_wire_max < 0.30))
        if probs.p_outline is not None
        else np.zeros((lh, lw), dtype=np.bool_)
    )
    nn_strong_junc = (probs.p_junc_nn >= 0.72) & free_lat & (~outline_pure_pre)
    nn_strong_cross = (
        (probs.p_cross_nn >= 0.65)
        & (probs.p_junc_nn <= 0.30)
        & (p_junc < 0.85)
        & free_lat
        & (~outline_pure_pre)
    )
    j_mask = nn_strong_junc & (p_cross <= 0.5)
    p_junc[j_mask] = np.maximum(p_junc[j_mask], probs.p_junc_nn[j_mask])

    override_cross = (
        (probs.p_junc_nn >= 0.88)
        & (probs.p_cross_nn <= 0.15)
        & (p_cross > 0.5)
        & (~outline_pure_pre)
    )
    if np.any(override_cross):
        p_cross[override_cross] = 0.0
        p_junc[override_cross] = np.maximum(p_junc[override_cross], probs.p_junc_nn[override_cross])
    if np.any(nn_strong_cross):
        p_cross[nn_strong_cross] = np.maximum(p_cross[nn_strong_cross], probs.p_cross_nn[nn_strong_cross])
        p_junc[nn_strong_cross & (p_junc < 0.90)] = 0.0

    is_cross_lat = (p_cross > 0.5) & (p_junc <= 0.5)
    return nn_strong_cross, is_cross_lat


def _fuse_hybrid_directional_costs(
    draft: _CostFieldDraft,
    probs: _NeuralProbBundle,
    *,
    base_ink_support: np.ndarray,
    is_cross_lat: np.ndarray,
    options: NeuralWireCostOptions,
) -> None:
    """Blend neural H/V/D probabilities into analytical lattice costs, open confirmed seams, and suppress false text bridges.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Directional Cost Fusion).
    Inputs: Mutable :class:`_CostFieldDraft`, :class:`_NeuralProbBundle`, analytical ``base_ink_support``, ``is_cross_lat`` (``wire_lattice``), and :class:`NeuralWireCostOptions`.
    Outputs: Mutates ``draft.cost_h``, ``draft.cost_v``, ``draft.cost_d``, ``draft.seam_h``, ``draft.seam_v``, and ``draft.ink_support`` in place.
    """
    cost_h, cost_v, cost_d = draft.cost_h, draft.cost_v, draft.cost_d
    seam_h, seam_v = draft.seam_h, draft.seam_v
    ink_support = draft.ink_support
    free_lat, text_mask_lat = draft.free_lat, draft.text_mask_lat
    nll_scale, diag_prob_thr = options.nll_scale, options.diag_prob_thr
    inf_cost = _INF_COST

    lh, lw = cost_h.shape
    nn_cost_h = _prob_to_cost(probs.p_h, 0.35, nll_scale, inf_cost)
    nn_cost_v = _prob_to_cost(probs.p_v, 0.35, nll_scale, inf_cost)
    nn_h_conf = free_lat & (probs.p_h >= 0.45)
    nn_v_conf = free_lat & (probs.p_v >= 0.45)
    if np.any(nn_h_conf):
        cost_h[nn_h_conf] = np.minimum(cost_h[nn_h_conf], nn_cost_h[nn_h_conf])
        ink_support[nn_h_conf] = np.maximum(ink_support[nn_h_conf], np.clip(probs.p_h[nn_h_conf] / 0.60, 0.0, 1.0))
    if np.any(nn_v_conf):
        cost_v[nn_v_conf] = np.minimum(cost_v[nn_v_conf], nn_cost_v[nn_v_conf])
        ink_support[nn_v_conf] = np.maximum(ink_support[nn_v_conf], np.clip(probs.p_v[nn_v_conf] / 0.60, 0.0, 1.0))

    if seam_h is not None and seam_h.shape == (lh, lw - 1):
        both_h = (
            nn_h_conf[:, :-1]
            & nn_h_conf[:, 1:]
            & (~is_cross_lat[:, :-1])
            & (~is_cross_lat[:, 1:])
            & (probs.p_h[:, :-1] >= 0.52)
            & (probs.p_h[:, 1:] >= 0.52)
        )
        if np.any(both_h):
            sh_nn = 0.5 * (nn_cost_h[:, :-1][both_h] + nn_cost_h[:, 1:][both_h])
            seam_h[both_h] = np.minimum(seam_h[both_h], sh_nn)
    if seam_v is not None and seam_v.shape == (lh - 1, lw):
        both_v = (
            nn_v_conf[:-1, :]
            & nn_v_conf[1:, :]
            & (~is_cross_lat[:-1, :])
            & (~is_cross_lat[1:, :])
            & (probs.p_v[:-1, :] >= 0.52)
            & (probs.p_v[1:, :] >= 0.52)
        )
        if np.any(both_v):
            sv_nn = 0.5 * (nn_cost_v[:-1, :][both_v] + nn_cost_v[1:, :][both_v])
            seam_v[both_v] = np.minimum(seam_v[both_v], sv_nn)

    nn_d_conf = free_lat & (~is_cross_lat) & (~text_mask_lat) & (probs.p_d >= diag_prob_thr)
    if np.any(nn_d_conf):
        nn_cost_d = _prob_to_cost(probs.p_d, diag_prob_thr, nll_scale, inf_cost)
        cost_d[nn_d_conf] = np.minimum(cost_d[nn_d_conf], nn_cost_d[nn_d_conf])
        ink_support[nn_d_conf] = np.maximum(ink_support[nn_d_conf], np.clip(probs.p_d[nn_d_conf] / 0.60, 0.0, 1.0))

    no_wire_txt = free_lat & text_mask_lat & (probs.p_wire_max < 0.03) & (base_ink_support < 0.25)
    if np.any(no_wire_txt):
        cost_h[no_wire_txt] = np.maximum(cost_h[no_wire_txt], np.float32(22.0))
        cost_v[no_wire_txt] = np.maximum(cost_v[no_wire_txt], np.float32(22.0))


def _merge_hybrid_ink_and_crossings(
    cf_base: WireCostField,
    body: _BodyMaskBundle,
    probs: _NeuralProbBundle,
    free_lat: np.ndarray,
    nn_strong_cross: np.ndarray,
    lat_stride: int,
    stroke_w: float,
) -> Tuple[
    np.ndarray,
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, str]],
    List[Tuple[float, float, int, str]],
]:
    """Blend high-confidence neural wire support into pixel ``ink_px`` and append deduplicated neural crossing priors.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Ink & Crossing Prior Merge).
    Inputs: Analytical ``cf_base``, :class:`_BodyMaskBundle`, :class:`_NeuralProbBundle`, ``free_lat``/``nn_strong_cross`` masks, ``lat_stride``, and ``stroke_w``.
    Outputs: 4-tuple ``(ink_px, crossing_zones, crossing_priors, junction_priors)`` in ``work_px`` coordinates.
    """
    ink_px = cf_base.ink_px.copy() if cf_base.ink_px is not None else np.zeros((body.h, body.w), dtype=np.float32)
    nn_hi_lat = np.where(
        free_lat & (probs.p_wire_max >= 0.50), np.clip(probs.p_wire_max / 0.65, 0.0, 1.0), 0.0
    ).astype(np.float32)
    if np.any(nn_hi_lat > 0.0):
        nn_hi_px = cv2.resize(nn_hi_lat, (body.w, body.h), interpolation=cv2.INTER_LINEAR)
        if cf_base.blocked_px is not None:
            nn_hi_px[cf_base.blocked_px] = 0.0
        nn_hi_px[body.comp_body_px] = 0.0
        ink_px = np.maximum(ink_px, nn_hi_px)

    crossing_zones = list(cf_base.crossing_zones)
    crossing_priors = list(cf_base.crossing_priors)
    junction_priors = list(cf_base.junction_priors)
    if np.any(nn_strong_cross):
        nn_c_blobs = _extract_blob_priors(
            np.where(nn_strong_cross, probs.p_cross_nn, 0.0),
            thr=0.65,
            stride=lat_stride,
            h=body.h,
            w=body.w,
            min_radius_px=max(4, lat_stride + 2),
        )
        for cx, cy, rx, ry in nn_c_blobs:
            if not any(math.hypot(cx - ox, cy - oy) <= max(10.0, stroke_w * 3.5) for ox, oy, _ in crossing_priors):
                crossing_zones.append((int(round(cx)), int(round(cy)), int(rx), int(ry)))
                crossing_priors.append((float(cx), float(cy), "neural_crossing"))
    return ink_px, crossing_zones, crossing_priors, junction_priors


def _build_hybrid_cost_draft(
    bgr: np.ndarray,
    gray: Optional[np.ndarray],
    no_text_bin: np.ndarray,
    body: _BodyMaskBundle,
    probs: _NeuralProbBundle,
    *,
    stroke_w: float,
    options: NeuralWireCostOptions,
) -> Tuple[_CostFieldDraft, _NeuralProbBundle]:
    """Build the analytical base cost field and fuse neural directional, junction, crossing, and ink signals.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Hybrid Draft Assembly).
    Inputs: ``bgr``, optional ``gray``, ``no_text_bin`` (``work_px``), :class:`_BodyMaskBundle`, :class:`_NeuralProbBundle`, ``stroke_w``, and :class:`NeuralWireCostOptions`.
    Outputs: Tuple ``(draft, aligned_probs)`` ready for directional outline soft blocking.
    """
    cf_base = build_analytical_wire_cost_field(
        no_text_bin,
        stroke_w=stroke_w,
        comp_elements=body.comp_elements,
        comp_body_mask=body.cb_u8,
        gray=gray,
        bgr=bgr,
        ocr_tokens=options.ocr_tokens,
        yolo_junctions=options.yolo_junctions,
        yolo_crossings=options.yolo_crossings,
        core_bar_mask=options.core_bar_mask,
        dotted_mask=(None if probs.neural_outlines_active else options.dotted_mask),
        solid_bin=options.solid_bin,
    )
    lat_stride = cf_base.stride
    lh, lw = cf_base.shape
    if probs.probs_lat.shape[1:] != (lh, lw):
        probs = _slice_prob_channels(probs.probs_f32, lh, lw, probs.neural_outlines_active)

    blocked_lat = cf_base.blocked_lat if cf_base.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
    cb_lat = cf_base.comp_body_lat
    free_lat = (~cb_lat) & (~blocked_lat)
    draft = _CostFieldDraft(
        cost_h=cf_base.cost_h.copy(),
        cost_v=cf_base.cost_v.copy(),
        cost_d=cf_base.cost_d.copy(),
        p_junc=cf_base.p_junc.copy(),
        p_cross=cf_base.p_cross.copy(),
        ink_support=cf_base.ink_support.copy(),
        text_mask_lat=cf_base.text_mask_lat,
        comp_body_lat=cb_lat,
        free_lat=free_lat,
        blocked_lat=blocked_lat,
        lat_stride=lat_stride,
        seam_h=cf_base.seam_h_cost.copy() if cf_base.seam_h_cost is not None else None,
        seam_v=cf_base.seam_v_cost.copy() if cf_base.seam_v_cost is not None else None,
        diag_zone_lat=cf_base.diag_zone_lat,
        crossing_zones=[],
        junction_priors=[],
        crossing_priors=[],
        solid_bin=cf_base.solid_bin,
        ink_px=None,
        raw_dark_px=cf_base.raw_dark_px,
        text_box_px=cf_base.text_box_px,
        blocked_px=cf_base.blocked_px,
    )

    nn_strong_cross, is_cross_lat = _fuse_hybrid_crossings_and_junctions(
        probs, draft.p_junc, draft.p_cross, free_lat
    )
    _fuse_hybrid_directional_costs(
        draft,
        probs,
        base_ink_support=cf_base.ink_support,
        is_cross_lat=is_cross_lat,
        options=options,
    )
    (
        draft.ink_px,
        draft.crossing_zones,
        draft.crossing_priors,
        draft.junction_priors,
    ) = _merge_hybrid_ink_and_crossings(
        cf_base, body, probs, free_lat, nn_strong_cross, lat_stride, stroke_w
    )
    return draft, probs


def _assemble_cost_field(
    draft: _CostFieldDraft,
    probs: _NeuralProbBundle,
    *,
    h: int,
    w: int,
) -> WireCostField:
    """Materialize the final ``WireCostField`` dataclass from fused draft arrays and neural outline channel.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Cost Field Materialization).
    Inputs: Finalized :class:`_CostFieldDraft`, :class:`_NeuralProbBundle`, and work-image height ``h`` / width ``w``.
    Outputs: Completed ``WireCostField`` consumed by the 2-layer Dijkstra/Kruskal tracer.
    """
    return WireCostField(
        cost_h=draft.cost_h,
        cost_v=draft.cost_v,
        cost_d=draft.cost_d,
        p_junc=draft.p_junc,
        p_cross=draft.p_cross,
        ink_support=draft.ink_support,
        text_mask_lat=draft.text_mask_lat,
        comp_body_lat=draft.comp_body_lat,
        origin_hw=(h, w),
        stride=draft.lat_stride,
        p_outline=probs.p_outline,
        blocked_lat=draft.blocked_lat,
        seam_h_cost=draft.seam_h,
        seam_v_cost=draft.seam_v,
        diag_zone_lat=draft.diag_zone_lat,
        crossing_zones=draft.crossing_zones,
        junction_priors=draft.junction_priors,
        crossing_priors=draft.crossing_priors,
        solid_bin=draft.solid_bin,
        ink_px=draft.ink_px,
        raw_dark_px=draft.raw_dark_px,
        text_box_px=draft.text_box_px,
        blocked_px=draft.blocked_px,
    )


def build_neural_wire_cost_field(
    bgr: np.ndarray,
    gray: Optional[np.ndarray] = None,
    no_text_bin: Optional[np.ndarray] = None,
    elements: Optional[Sequence[Any]] = None,
    stroke_w: float = 2.0,
    options: Optional[NeuralWireCostOptions] = None,
) -> WireCostField:
    """Build a hybrid neural + analytical ``WireCostField`` supporting both 5-ch legacy and 6-ch neural-outline models.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Neural Cost Field Entrypoint).
    Inputs: Core rasters ``bgr``, optional ``gray``, ``no_text_bin`` (``work_px``), ``elements``, ``stroke_w``, and optional :class:`NeuralWireCostOptions`.
    Outputs: Lattice-aligned ``WireCostField`` fusing ONNX wire/outline probabilities with analytical sub-pixel costs.
    """
    opts = options if options is not None else NeuralWireCostOptions()
    body = _build_body_and_pin_masks(
        bgr,
        elements,
        opts.el_masks,
        stroke_w=stroke_w,
        stride=opts.stride,
        comp_body_mask=opts.comp_body_mask,
    )
    if no_text_bin is None or no_text_bin.shape[:2] != (body.h, body.w):
        raise ValueError(
            f"build_neural_wire_cost_field requires no_text_bin matching {(body.h, body.w)}, "
            f"got {None if no_text_bin is None else no_text_bin.shape}"
        )

    probs = _prepare_probabilities_and_outlines(bgr, body, options=opts)
    draft, probs = _build_hybrid_cost_draft(
        bgr,
        gray,
        no_text_bin,
        body,
        probs,
        stroke_w=stroke_w,
        options=opts,
    )
    _compute_directional_blocking(
        draft, probs, h=body.h, w=body.w, stroke_w=stroke_w, bg_prob_thr=opts.bg_prob_thr
    )
    return _assemble_cost_field(draft, probs, h=body.h, w=body.w)


def is_wire_field_available() -> bool:
    """Return ``True`` iff the pure-ONNX ``wire_field`` predictor model is available for inference.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Capability Probe).
    Inputs: None.
    Outputs: Boolean availability flag delegated to ``wire_field_infer``.
    """
    return _wfi.is_wire_field_available()


def is_neural_outlines_enabled() -> bool:
    """Return ``True`` iff 6-channel neural non-wire outline runtime mode is currently active.

    Algorithm stage: Stage 4 / Stage 5 (Neural Non-Wire Outlines & Wire Tracing — Capability Probe).
    Inputs: None.
    Outputs: Boolean flag indicating whether channel-5 outline soft blocking is enabled.
    """
    return _wfi.is_neural_outlines_enabled()


__all__ = [
    "NeuralWireCostOptions",
    "build_neural_wire_cost_field",
    "is_neural_outlines_enabled",
    "is_wire_field_available",
]
