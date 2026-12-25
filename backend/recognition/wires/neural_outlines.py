"""Neural non-wire outline mask, axis track, and border-segment extraction.

Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
Layer 2 of ``backend.recognition.wires``: converts 6-channel ``wire_field.onnx``
lattice probability maps (``wire_lattice``) into wire-preserving ``work_px`` outline
masks, merged H/V tracks, and ``VecSegment`` borders via ``wire_field_infer``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core.vector_graph import VecSegment
from backend.vision_model import wire_field_infer as _wfi

from .repair import (
    DottedDashedResult,
    empty_dotted_dashed_result,
    estimate_wire_stroke_width,
)
from .schema import compute_lattice_stride


def _norm_prob_f32_2d(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D probability map from ``uint8`` or float into clamped ``float32`` in ``[0, 1]``.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `arr` (2D array of ``uint8`` ``[0, 255]`` or floating probabilities on ``wire_lattice``).
    Outputs: 2D ``float32`` probability array in ``[0.0, 1.0]`` (raises ``ValueError`` if not 2D).
    """
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a.astype(np.float32) * (1.0 / 255.0)
    return np.clip(a.astype(np.float32, copy=False), 0.0, 1.0)


def _extract_raw_axis_tracks(
    work: np.ndarray,
    opened: np.ndarray,
    *,
    k_open: int,
    max_band_lat: int,
    min_track_px: float,
    axis_scale: float,
    perp_scale: float,
    axis_px_total: float,
    perp_px_total: float,
) -> List[Tuple[float, float, float, float]]:
    """Extract raw 1D outline track spans from morphologically opened lattice connected components.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `work`, `opened` (2D ``uint8`` lattice masks oriented with target axis along columns),
        `k_open`/`max_band_lat` (lattice thresholds), `min_track_px` (``work_px`` minimum length),
        and `axis_scale`/`perp_scale`/`axis_px_total`/`perp_px_total` (lattice-to-``work_px`` scale).
    Outputs: List of ``(coord_px, s0_px, s1_px, thick_px)`` tuples in ``work_px``.
    """
    raw_tracks: List[Tuple[float, float, float, float]] = []
    n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    for cid in range(1, n_cc):
        x0_l = int(stats[cid, cv2.CC_STAT_LEFT])
        y0_l = int(stats[cid, cv2.CC_STAT_TOP])
        cw_l = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch_l = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if cw_l < k_open:
            continue

        if ch_l <= max_band_lat:
            sub_orig = work[y0_l : y0_l + ch_l, x0_l : x0_l + cw_l] > 0
            cols_on = np.nonzero(np.any(sub_orig, axis=0))[0]
            if cols_on.size == 0:
                continue
            c_lo = x0_l + int(cols_on[0])
            c_hi = x0_l + int(cols_on[-1]) + 1
            rows_on = np.nonzero(np.any(sub_orig, axis=1))[0]
            r_mid = y0_l + float(np.mean(rows_on)) if rows_on.size else float(cents[cid][1])
            thick_l = max(1.0, float(rows_on[-1] - rows_on[0] + 1) if rows_on.size else float(ch_l))

            coord_px = min(perp_px_total - 1.0, (r_mid + 0.5) * perp_scale)
            s0_px = max(0.0, float(c_lo) * axis_scale)
            s1_px = min(axis_px_total - 1.0, float(c_hi) * axis_scale)
            if (s1_px - s0_px) >= min_track_px:
                raw_tracks.append((coord_px, s0_px, s1_px, thick_l * perp_scale))
        else:
            roi_mask = labels[y0_l : y0_l + ch_l, x0_l : x0_l + cw_l] == cid
            active_rows = np.sum(roi_mask, axis=1) >= k_open
            r_idx = 0
            while r_idx < ch_l:
                if not active_rows[r_idx]:
                    r_idx += 1
                    continue
                r_start = r_idx
                while r_idx < ch_l and active_rows[r_idx] and (r_idx - r_start) < max_band_lat:
                    r_idx += 1
                r_end = r_idx
                band = roi_mask[r_start:r_end, :] & (work[y0_l + r_start : y0_l + r_end, x0_l : x0_l + cw_l] > 0)
                cols_on = np.nonzero(np.any(band, axis=0))[0]
                if cols_on.size == 0:
                    continue
                c_lo = x0_l + int(cols_on[0])
                c_hi = x0_l + int(cols_on[-1]) + 1
                coord_px = min(perp_px_total - 1.0, (y0_l + 0.5 * (r_start + r_end - 1) + 0.5) * perp_scale)
                s0_px = max(0.0, float(c_lo) * axis_scale)
                s1_px = min(axis_px_total - 1.0, float(c_hi) * axis_scale)
                if (s1_px - s0_px) >= min_track_px:
                    raw_tracks.append((coord_px, s0_px, s1_px, float(r_end - r_start) * perp_scale))
    return raw_tracks


def _track_gap_within_limit(
    a_s0: float,
    a_s1: float,
    b_s0: float,
    b_s1: float,
    short_merge_gap: float,
    long_merge_gap: float,
) -> bool:
    """Check whether two collinear 1D track intervals lie within the stroke-scaled merge gap.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `a_s0`, `a_s1`, `b_s0`, `b_s1` (1D span endpoints in ``work_px``),
        `short_merge_gap` and `long_merge_gap` (gap limits in ``work_px``).
    Outputs: ``True`` if the separation between intervals is at most the applicable gap limit.
    """
    gap = max(b_s0 - a_s1, a_s0 - b_s1)
    comb_span = max(a_s1, b_s1) - min(a_s0, b_s0)
    gap_lim = (
        long_merge_gap
        if (comb_span >= 180.0 and ((a_s1 - a_s0) >= 75.0 or (b_s1 - b_s0) >= 75.0))
        else short_merge_gap
    )
    return gap <= gap_lim


def _absorb_track(
    dst: List[float],
    coord_w: float,
    weight: float,
    s0: float,
    s1: float,
    thick: float,
) -> None:
    """Fold a collinear track span into a mutable weighted-average track accumulator.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `dst` (5-element list ``[coord_sum, weight_sum, s0, s1, max_thick]`` in ``work_px``),
        `coord_w`, `weight`, `s0`, `s1`, `thick` (incoming track statistics in ``work_px``).
    Outputs: None; updates `dst` in-place with combined weighted coordinate, union span, and max thickness.
    """
    dst[0] += coord_w
    dst[1] += weight
    dst[2] = min(dst[2], s0)
    dst[3] = max(dst[3], s1)
    dst[4] = max(dst[4], thick)


def _merge_collinear_tracks(
    raw_tracks: List[Tuple[float, float, float, float]],
    *,
    sw: float,
) -> List[List[float]]:
    """Iteratively merge collinear outline track fragments across crossing wires and terminal posts.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `raw_tracks` (list of ``(coord_px, s0_px, s1_px, thick_px)`` in ``work_px``; sorted in-place),
        `sw` (clamped wire stroke width in ``work_px``).
    Outputs: List of merged ``[coord_weighted_sum, weight_sum, s0, s1, max_thick]`` accumulators in ``work_px``.
    """
    coord_tol = max(6.0, sw * 2.5)
    short_merge_gap = max(32.0, min(44.0, sw * 12.0))
    long_merge_gap = max(56.0, min(80.0, sw * 22.0))

    raw_tracks.sort(key=lambda t: (t[0], t[1]))
    merged: List[List[float]] = []  # [coord_weighted_sum, weight_sum, s0, s1, max_thick]
    for coord_px, s0_px, s1_px, thick_px in raw_tracks:
        span = max(1.0, s1_px - s0_px)
        best_idx = -1
        best_dc = coord_tol + 1.0
        for m_i, m in enumerate(merged):
            dc = abs(coord_px - (m[0] / m[1]))
            if dc <= coord_tol and dc < best_dc and _track_gap_within_limit(
                m[2], m[3], s0_px, s1_px, short_merge_gap, long_merge_gap
            ):
                best_dc = dc
                best_idx = m_i
        if best_idx >= 0:
            _absorb_track(merged[best_idx], coord_px * span, span, s0_px, s1_px, thick_px)
        else:
            merged.append([coord_px * span, span, s0_px, s1_px, thick_px])

    changed = True
    while changed and len(merged) > 1:
        changed = False
        merged.sort(key=lambda m: (m[0] / m[1], m[2]))
        nxt: List[List[float]] = []
        for m in merged:
            if nxt:
                prev = nxt[-1]
                if abs((m[0] / m[1]) - (prev[0] / prev[1])) <= coord_tol and _track_gap_within_limit(
                    prev[2], prev[3], m[2], m[3], short_merge_gap, long_merge_gap
                ):
                    _absorb_track(prev, m[0], m[1], m[2], m[3], m[4])
                    changed = True
                    continue
            nxt.append(m)
        merged = nxt
    return merged


def _extract_axis_tracks_from_lattice(
    om_bin: np.ndarray,
    orient: str,
    *,
    h: int,
    w: int,
    stroke_w: float,
) -> List[Tuple[str, float, float, float, float]]:
    """Extract support-verified, merged H or V outline tracks from a binary lattice outline mask.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `om_bin` (2D ``uint8`` binary mask on ``wire_lattice``), `orient` (``"H"`` or ``"V"``),
        `h`, `w` (full image size in ``work_px``), `stroke_w` (wire stroke width in ``work_px``).
    Outputs: List of ``(orient, coord_px, s0_px, s1_px, thick_px)`` tracks in ``work_px``.
    """
    lh, lw = om_bin.shape[:2]
    if lh == 0 or lw == 0 or not np.any(om_bin):
        return []

    work = om_bin if orient == "H" else om_bin.T
    wh, ww = work.shape
    axis_px_total = float(w if orient == "H" else h)
    perp_px_total = float(h if orient == "H" else w)
    axis_scale = axis_px_total / float(max(1, ww))
    perp_scale = perp_px_total / float(max(1, wh))
    sw = max(1.2, float(stroke_w))

    k_close_px = max(20.0, min(32.0, sw * 10.0))
    k_open_px = max(18.0, min(30.0, sw * 7.5))
    k_close = max(3, min(max(3, ww // 2), int(round(k_close_px / max(1e-3, axis_scale))) | 1))
    k_open = max(3, min(max(3, ww // 2), int(round(k_open_px / max(1e-3, axis_scale)))))

    close_h = 3 if wh >= 5 else 1
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((close_h, k_close), dtype=np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((1, k_open), dtype=np.uint8))
    if not np.any(opened):
        return []

    max_band_px = max(18.0, sw * 5.0)
    max_band_lat = max(3, int(math.ceil(max_band_px / max(1e-3, perp_scale))))
    min_track_px = max(28.0, sw * 9.0)

    raw_tracks = _extract_raw_axis_tracks(
        work,
        opened,
        k_open=k_open,
        max_band_lat=max_band_lat,
        min_track_px=min_track_px,
        axis_scale=axis_scale,
        perp_scale=perp_scale,
        axis_px_total=axis_px_total,
        perp_px_total=perp_px_total,
    )
    if not raw_tracks:
        return []

    merged = _merge_collinear_tracks(raw_tracks, sw=sw)

    out: List[Tuple[str, float, float, float, float]] = []
    for m in merged:
        coord_f = round(m[0] / m[1], 2)
        s0_f = round(m[2], 2)
        s1_f = round(m[3], 2)
        if (s1_f - s0_f) < min_track_px:
            continue
        c_l = max(0, min(wh - 1, int(round(coord_f / max(1e-3, perp_scale) - 0.5))))
        r0_chk = max(0, c_l - 2)
        r1_chk = min(wh, c_l + 3)
        x0_chk = max(0, min(ww - 1, int(math.floor(s0_f / max(1e-3, axis_scale)))))
        x1_chk = max(x0_chk + 1, min(ww, int(math.ceil(s1_f / max(1e-3, axis_scale)))))
        supp = float(np.mean(np.any(work[r0_chk:r1_chk, x0_chk:x1_chk] > 0, axis=0)))
        if supp < 0.12:
            continue
        out.append((orient, coord_f, s0_f, s1_f, round(max(1.0, m[4]), 2)))
    return out


def _build_wire_protected_outline_px(
    p_out_f32: np.ndarray,
    bin_bool: np.ndarray,
    *,
    thr: float,
    p_wire_max_lat: Optional[np.ndarray],
    p_h_lat: Optional[np.ndarray],
    p_v_lat: Optional[np.ndarray],
) -> Tuple[np.ndarray, bool]:
    """Upsample outline probabilities to ``work_px``, intersect with ink, and preserve neural wire pixels.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `p_out_f32` (2D ``float32`` outline probabilities in ``wire_lattice``), `bin_bool`
        (2D bool ink mask in ``work_px``), `thr` (threshold), optional `p_wire_max_lat`/`p_h_lat`/`p_v_lat`
        (2D ``wire_lattice`` wire probability maps).
    Outputs: ``(outline_px, has_wire_priors)`` where `outline_px` is a 2D bool mask in ``work_px``
        with protected wire pixels (and 1-px high-prob fringe) cleared.
    """
    h, w = bin_bool.shape
    p_out_px = cv2.resize(p_out_f32, (w, h), interpolation=cv2.INTER_LINEAR)
    outline_px = bin_bool & (p_out_px >= thr)

    wire_prot = np.zeros((h, w), dtype=np.bool_)
    p_wmax_px: Optional[np.ndarray] = None
    has_wire_priors = (p_h_lat is not None) or (p_v_lat is not None) or (p_wire_max_lat is not None)
    for lat_map in (p_h_lat, p_v_lat, p_wire_max_lat):
        if lat_map is None:
            continue
        px_map = cv2.resize(_norm_prob_f32_2d(lat_map), (w, h), interpolation=cv2.INTER_LINEAR)
        wire_prot |= px_map >= 0.55
        p_wmax_px = px_map if p_wmax_px is None else np.maximum(p_wmax_px, px_map)

    if np.any(wire_prot):
        k3 = np.ones((3, 3), dtype=np.uint8)
        fringe = (cv2.dilate(wire_prot.astype(np.uint8), k3) > 0) & bin_bool
        if p_wmax_px is not None:
            fringe &= p_wmax_px >= 0.35
        wire_prot |= fringe
        outline_px &= ~wire_prot
    return outline_px, has_wire_priors


def _apply_geometric_crossing_protection(
    outline_px: np.ndarray,
    bin_bool: np.ndarray,
    h_tracks_full: Sequence[Tuple[str, float, float, float, float]],
    v_tracks_full: Sequence[Tuple[str, float, float, float, float]],
    *,
    stroke_w: float,
) -> None:
    """Protect long perpendicular solid wires crossing outline tracks when neural wire priors are absent.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `outline_px` (2D bool mask in ``work_px``), `bin_bool` (2D bool original ink in ``work_px``),
        `h_tracks_full`, `v_tracks_full` (5-tuple track lists in ``work_px``), `stroke_w` (``work_px``).
    Outputs: None; clears pixels in `outline_px` in-place where perpendicular long strokes cross tracks.
    """
    h, w = bin_bool.shape
    bin_u8 = np.where(bin_bool, 255, 0).astype(np.uint8)
    sw = max(1.2, float(stroke_w))
    k_perp = max(14, int(round(sw * 6.5)))
    band = max(4, int(round(sw * 2.2)))
    if h_tracks_full and h > k_perp:
        long_v = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, np.ones((k_perp, 1), dtype=np.uint8))
        for _, y_t, x0_t, x1_t, _ in h_tracks_full:
            ya = max(0, int(round(y_t)) - band)
            yb = min(h, int(round(y_t)) + band + 1)
            xa = max(0, int(math.floor(x0_t)) - 2)
            xb = min(w, int(math.ceil(x1_t)) + 3)
            if yb > ya and xb > xa:
                outline_px[ya:yb, xa:xb] &= long_v[ya:yb, xa:xb] == 0
    if v_tracks_full and w > k_perp:
        long_h = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, np.ones((1, k_perp), dtype=np.uint8))
        for _, x_t, y0_t, y1_t, _ in v_tracks_full:
            xa = max(0, int(round(x_t)) - band)
            xb = min(w, int(round(x_t)) + band + 1)
            ya = max(0, int(math.floor(y0_t)) - 2)
            yb = min(h, int(math.ceil(y1_t)) + 3)
            if yb > ya and xb > xa:
                outline_px[ya:yb, xa:xb] &= long_h[ya:yb, xa:xb] == 0


def extract_neural_outline_tracks_and_mask(
    p_outline_lat: np.ndarray,
    orig_binary: np.ndarray,
    *,
    stride: int = 2,
    stroke_w: float = 2.0,
    p_wire_max_lat: Optional[np.ndarray] = None,
    p_h_lat: Optional[np.ndarray] = None,
    p_v_lat: Optional[np.ndarray] = None,
    prob_thr: float = 0.50,
) -> Tuple[np.ndarray, List[Tuple[str, float, float, float]], List[VecSegment]]:
    """Convert lattice outline probabilities into a wire-preserving pixel mask, H/V tracks, and border segments.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `p_outline_lat` (2D outline probabilities on ``wire_lattice``), `orig_binary` (2D ``uint8``
        ink mask in ``work_px``), `stride` (unused, derived from shapes), `stroke_w` (``work_px``),
        optional wire probability maps (`p_wire_max_lat`, `p_h_lat`, `p_v_lat`), and `prob_thr`.
    Outputs: ``(neural_dotted_mask, dotted_tracks, border_segments)`` in ``work_px`` (``uint8`` mask,
        4-tuple tracks, and ``VecSegment`` list with ``role="border"``).
    """
    if orig_binary is None or orig_binary.size == 0 or p_outline_lat is None or np.asarray(p_outline_lat).size == 0:
        empty = (
            np.zeros((0, 0), dtype=np.uint8)
            if (orig_binary is None or orig_binary.size == 0)
            else np.zeros(orig_binary.shape[:2], dtype=np.uint8)
        )
        return empty, [], []

    h, w = orig_binary.shape[:2]
    bin_bool = orig_binary > 0
    p_out_f32 = _norm_prob_f32_2d(p_outline_lat)
    thr = float(prob_thr)

    om_bin = np.where(p_out_f32 >= thr, 255, 0).astype(np.uint8)
    if not np.any(om_bin):
        return np.zeros((h, w), dtype=np.uint8), [], []

    outline_px, has_wire_priors = _build_wire_protected_outline_px(
        p_out_f32,
        bin_bool,
        thr=thr,
        p_wire_max_lat=p_wire_max_lat,
        p_h_lat=p_h_lat,
        p_v_lat=p_v_lat,
    )

    _ = stride  # lattice pixel scale derived directly from ``(h, w) / om_bin.shape``
    h_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "H", h=h, w=w, stroke_w=stroke_w)
    v_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "V", h=h, w=w, stroke_w=stroke_w)
    all_tracks_full = h_tracks_full + v_tracks_full

    if (not has_wire_priors) and all_tracks_full and np.any(outline_px):
        _apply_geometric_crossing_protection(
            outline_px, bin_bool, h_tracks_full, v_tracks_full, stroke_w=stroke_w
        )

    neural_dotted_mask = np.where(outline_px, 255, 0).astype(np.uint8)
    dotted_tracks: List[Tuple[str, float, float, float]] = [
        (orient, coord, s0, s1) for orient, coord, s0, s1, _ in all_tracks_full
    ]
    border_segments: List[VecSegment] = []
    for idx_s, (orient, coord, s0, s1, thick_px) in enumerate(all_tracks_full):
        if orient == "H":
            x1, y1, x2, y2, ang = s0, coord, s1, coord, 0.0
        else:
            x1, y1, x2, y2, ang = coord, s0, coord, s1, 90.0
        border_segments.append(
            VecSegment(
                id=idx_s,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                length=round(float(max(0.0, s1 - s0)), 2),
                angle_deg=ang,
                width=round(max(1.0, float(thick_px)), 2),
                orient=orient,
                role="border",
            )
        )

    return neural_dotted_mask, dotted_tracks, border_segments


def detect_neural_outlines(
    orig_binary: np.ndarray,
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
    comp_body_mask: Optional[np.ndarray] = None,
    prob_thr: float = 0.50,
) -> Optional[DottedDashedResult]:
    """Run the 6-channel ``wire_field.onnx`` model to segment non-wire outlines and shield borders.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `orig_binary` (2D ink mask in ``work_px``), optional `gray`/`bgr` images in ``work_px``,
        optional `stroke_w` (``work_px``), optional `comp_body_mask` (``work_px``), and `prob_thr`.
    Outputs: ``DottedDashedResult`` in ``work_px`` with mask, tracks, borders, and ``neural_outline``
        count, or ``None`` if the ONNX predictor is disabled, lacks image inputs, or has < 6 channels.
    """
    if orig_binary is None or orig_binary.size == 0:
        return empty_dotted_dashed_result((0, 0))
    if bgr is None and gray is None:
        return None
    pred = _wfi.get_wire_field_predictor()
    if not _wfi.is_neural_outlines_enabled(pred):
        return None
    bin_u8 = np.where(orig_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)
    if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w):
        bgr_in = bgr
    elif gray is not None and gray.shape[:2] == (h, w):
        bgr_in = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        return None
    lat_stride = compute_lattice_stride(sw)
    probs_u8 = pred.predict_full_image(bgr_in, comp_body_mask, out_stride=lat_stride)
    if probs_u8 is None or probs_u8.shape[0] < 6:
        return None
    p_h_lat = probs_u8[0].astype(np.float32) * (1.0 / 255.0)
    p_v_lat = probs_u8[1].astype(np.float32) * (1.0 / 255.0)
    p_d_lat = probs_u8[2].astype(np.float32) * (1.0 / 255.0)
    p_wmax_lat = np.maximum(np.maximum(p_h_lat, p_v_lat), p_d_lat)
    p_out_lat = probs_u8[5].astype(np.float32) * (1.0 / 255.0)
    neural_mask, neural_tracks, neural_borders = extract_neural_outline_tracks_and_mask(
        p_out_lat,
        bin_u8,
        stride=lat_stride,
        stroke_w=sw,
        p_wire_max_lat=p_wmax_lat,
        p_h_lat=p_h_lat,
        p_v_lat=p_v_lat,
        prob_thr=prob_thr,
    )
    return DottedDashedResult(
        mask=neural_mask,
        border_segments=list(neural_borders),
        tracks=list(neural_tracks),
        counts_by_kind={
            "dotted": 0,
            "dashed": 0,
            "dash_dot": 0,
            "neural_outline": len(neural_tracks),
        },
    )


__all__ = [
    "_extract_axis_tracks_from_lattice",
    "_extract_raw_axis_tracks",
    "_merge_collinear_tracks",
    "_norm_prob_f32_2d",
    "detect_neural_outlines",
    "extract_neural_outline_tracks_and_mask",
]
