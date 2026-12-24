"""NN-primary (class-24 ``ic_pin``) IC & op-amp pin extraction orchestrator.

Rank-3 module in ``backend.recognition.ic`` (depends on ``.frame_snap``,
``.pin_ocr``, and ``.legacy_pins``). Drives pin localization, circular-badge &
exit-wire verification, frame snapping, pin-number OCR, port construction, and
traced-net binding directly from 26-class YOLOv11n-Pose ``ic_pin`` detections,
invoking ablation-proven helpers in ``legacy_pins`` only where NN coverage is
incomplete.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.scale import px as _spx
from backend.recognition.core.types import Element, Pin
from backend.vector_decomp.schema import AnnotatedTextToken

from .frame_snap import (
    _SnapCache,
    _TriInfo,
    _canonical_opamp_triangle_for_bbox,
    _estimate_side_pitches,
    _expand_frame_to_leads,
    _fit_opamp_triangle_geom,
    _median_pin_pitch,
    _point_to_bbox_edge_dist,
    _point_to_segment_dist,
    _point_to_triangle_edge_dist,
    _sample_circular_ring_coverage,
    _snap_ic_frame_cached,
    _strip_chromatic_red_pink,
    has_valid_ic_frame,
)
from .legacy_pins import (
    _annotate_opamp_triangle,
    _complete_nn_opamp_leads,
    _complete_nn_rect_ic_leads,
    _complete_nn_triangle_ic_leads,
    _discover_opamp_exterior_digit_cands,
    _extract_legacy_opamp_leads,
    _extrapolate_tri_edge_sequence,
    _maybe_reclassify_boxed_opamp_as_ic,
    _promote_triangular_multi_pin_ic,
)
from .pin_ocr import (
    _assign_ordinal_pins,
    _attach_voltage_callouts,
    _collect_pin_and_voltage_cands,
    _dedup_pin_numbers,
    _fit_dip_pin_sequence,
    _match_opamp_pin_cands,
    _match_rect_ic_pin_cands,
    _ocr_strip_pin_tokens,
    _recognize_isolated_pin_crops,
)


def _probe_circled_badge_exit_wire(
    ink_u8: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    preferred_sides: Sequence[str],
) -> Tuple[str, bool, float, float]:
    """
    Probe outward past a circled IC pin badge rim (`radius + 4 .. radius + 30 px`)
    along cardinal directions on a clean black-ink mask (`ink_u8` in `{0, 1}`) to
    find the genuine exiting electrical wire.

    Returns `(exit_side, connected, port_x, port_y)`.
    """
    ih, iw = ink_u8.shape[:2]
    r_start = max(4, int(round(radius + 3.0)))
    r_end = max(r_start + 14, int(round(radius + 30.0)))
    lat = max(5, min(11, int(round(radius * 0.24))))
    icx, icy = int(round(cx)), int(round(cy))

    scores: Dict[str, Tuple[float, float, float]] = {}
    for side in ("L", "R", "T", "B"):
        if side == "L":
            xa, xb = max(0, icx - r_end), max(0, icx - r_start)
            ya, yb = max(0, icy - lat), min(ih, icy + lat + 1)
            if xb - xa < 8 or yb <= ya:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=1)
            up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(up, dn)).mean(axis=1)
            near = strip[:, max(0, strip.shape[1] - 6) :].max(axis=1) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            scores[side] = (float(blend[best_i]), float(max(0, icx - int(round(radius + 4.5)))), float(ya + best_i))
        elif side == "R":
            xa, xb = min(iw, icx + r_start), min(iw, icx + r_end)
            ya, yb = max(0, icy - lat), min(ih, icy + lat + 1)
            if xb - xa < 8 or yb <= ya:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=1)
            up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
            dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(up, dn)).mean(axis=1)
            near = strip[:, : min(6, strip.shape[1])].max(axis=1) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            scores[side] = (float(blend[best_i]), float(min(iw - 1, icx + int(round(radius + 4.5)))), float(ya + best_i))
        elif side == "T":
            ya, yb = max(0, icy - r_end), max(0, icy - r_start)
            xa, xb = max(0, icx - lat), min(iw, icx + lat + 1)
            if yb - ya < 8 or xb <= xa:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=0)
            lf = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            rt = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(lf, rt)).mean(axis=0)
            near = strip[max(0, strip.shape[0] - 6) :, :].max(axis=0) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            scores[side] = (float(blend[best_i]), float(xa + best_i), float(max(0, icy - int(round(radius + 4.5)))))
        else:
            ya, yb = min(ih, icy + r_start), min(ih, icy + r_end)
            xa, xb = max(0, icx - lat), min(iw, icx + lat + 1)
            if yb - ya < 8 or xb <= xa:
                continue
            strip = ink_u8[ya:yb, xa:xb]
            raw = strip.mean(axis=0)
            lf = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            rt = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(lf, rt)).mean(axis=0)
            near = strip[: min(6, strip.shape[0]), :].max(axis=0) > 0
            blend = np.where(near, blend, 0.0)
            best_i = int(np.argmax(blend))
            scores[side] = (float(blend[best_i]), float(xa + best_i), float(min(ih - 1, icy + int(round(radius + 4.5)))))

    for pref in preferred_sides:
        if pref in scores and scores[pref][0] >= 0.72:
            _, px, py = scores[pref]
            return pref, True, px, py

    best_side = preferred_sides[0] if preferred_sides else "T"
    best_hit: Optional[Tuple[float, str, float, float]] = None
    for sd in preferred_sides:
        if sd in scores and scores[sd][0] >= 0.58:
            if best_hit is None or scores[sd][0] > best_hit[0]:
                best_hit = (scores[sd][0], sd, scores[sd][1], scores[sd][2])
    if best_hit is not None:
        return best_hit[1], True, best_hit[2], best_hit[3]

    off = radius + 7.0
    px_nc = cx + (-off if best_side == "L" else (off if best_side == "R" else 0.0))
    py_nc = cy + (-off if best_side == "T" else (off if best_side == "B" else 0.0))
    return (
        best_side,
        False,
        float(max(0.0, min(float(iw - 1), px_nc))),
        float(max(0.0, min(float(ih - 1), py_nc))),
    )


def _extract_nn_pin_keypoints(
    det: Any,
) -> Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], float]:
    """Return `(pin_x, pin_y, exit_x, exit_y, bbox, conf)` from a VisionDetection (`ic_pin`)."""
    if isinstance(det, dict):
        bbox_raw = det.get("bbox", (0, 0, 1, 1))
        bx, by, bw, bh = int(bbox_raw[0]), int(bbox_raw[1]), int(bbox_raw[2]), int(bbox_raw[3])
        cx = float(det.get("cx", bx + 0.5 * bw))
        cy = float(det.get("cy", by + 0.5 * bh))
        conf = float(det.get("confidence", det.get("conf", 0.5)))
        kpts = det.get("keypoints") or ()
    else:
        bx, by, bw, bh = [int(v) for v in det.bbox]
        cx, cy = float(det.cx), float(det.cy)
        conf = float(getattr(det, "confidence", 0.5))
        kpts = getattr(det, "keypoints", None) or ()

    pin_kp = None
    exit_kp = None
    for kp in kpts:
        kname = kp.get("name") if isinstance(kp, dict) else getattr(kp, "name", "")
        kx = float(kp.get("x") if isinstance(kp, dict) else getattr(kp, "x", 0.0))
        ky = float(kp.get("y") if isinstance(kp, dict) else getattr(kp, "y", 0.0))
        kc = float(kp.get("conf", 1.0) if isinstance(kp, dict) else getattr(kp, "conf", 1.0))
        if kname == "pin" and kc >= 0.20:
            pin_kp = (kx, ky)
        elif kname == "exit" and kc >= 0.20:
            exit_kp = (kx, ky)

    px, py = pin_kp if pin_kp is not None else (cx, cy)
    ex, ey = (
        (exit_kp[0], exit_kp[1])
        if (exit_kp is not None and math.hypot(exit_kp[0] - px, exit_kp[1] - py) >= 2.0)
        else (None, None)
    )
    return px, py, ex, ey, (bx, by, bw, bh), conf


def _associate_vision_ic_pins(
    element: Element,
    frame: Tuple[int, int, int, int],
    vision_ic_pins: Optional[Sequence[Any]],
    all_ic_elements: Optional[Sequence[Element]] = None,
    *,
    clean_bin: Optional[np.ndarray] = None,
    _snap_cache: Optional[_SnapCache] = None,
) -> List[Any]:
    """
    Spatially associate NN `ic_pin` (class 24) detections to a single `ic`/`opamp`
    element's snapped rectangular frame or fitted op-amp triangle edges, with
    iterative collinear wing expansion for un-snapped badge DIPs (required for
    Toshiba Q103 HA11211), Voronoi ownership across multiple ICs, and deduplication.
    """
    if not vision_ic_pins:
        return []
    work_frame = tuple(int(v) for v in frame)
    ctype = element.comp_type

    valid_rect_frame = False
    if ctype == "ic" and clean_bin is not None:
        cand_snap, cand_valid = _snap_ic_frame_cached(clean_bin, work_frame, _snap_cache)
        if cand_valid:
            work_frame = cand_snap
            valid_rect_frame = True

    tri_verts: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None
    is_tri_el = ctype in ("opamp", "opamp2") or (element.ic is not None and element.ic.ic_shape == "triangle")
    if is_tri_el:
        if clean_bin is not None:
            fitted = _fit_opamp_triangle_geom(clean_bin, work_frame)
            if fitted is not None and len(fitted) >= 5 and float(fitted[4]) >= 0.40:
                tri_verts = (fitted[0], fitted[1], fitted[2])
        if tri_verts is None:
            va_c, vb_c, vap_c, _ = _canonical_opamp_triangle_for_bbox(
                work_frame,
                apex_dir=(element.ic.apex_dir if element.ic is not None else None),
                rotation=element.rotation,
            )
            tri_verts = (va_c, vb_c, vap_c)

    fx, fy, fw, fh = work_frame
    max_dim = float(max(fw, fh))
    min_dim = float(min(fw, fh))
    if valid_rect_frame:
        pad = max(24.0, min(42.0, 0.14 * min_dim + 12.0))
        max_perim_dist = max(24.0, min(38.0, 0.18 * min_dim + 10.0))
    else:
        pad = max(32.0, min(220.0, 0.24 * max_dim))
        max_perim_dist = max(36.0, min(155.0, max(0.30 * min_dim + 18.0, 0.16 * max_dim)))

    other_bboxes = [
        o.bbox
        for o in (all_ic_elements or ())
        if o is not element and o.comp_type in ("ic", "opamp", "opamp2")
    ]

    def _dist_to_self(px: float, py: float, cur_frame: Tuple[int, int, int, int]) -> float:
        d_rect = _point_to_bbox_edge_dist(px, py, cur_frame)
        if tri_verts is not None:
            d_tri = _point_to_triangle_edge_dist(px, py, tri_verts[0], tri_verts[1], tri_verts[2])
            return min(d_rect, d_tri)
        return d_rect

    def _owned_by_other(px: float, py: float, d_self: float) -> bool:
        if not other_bboxes:
            return False
        d_other = min(_point_to_bbox_edge_dist(px, py, ob) for ob in other_bboxes)
        return (d_other + 2.0) < d_self

    cands: List[Tuple[float, float, float, Any]] = []
    chosen_ids: Set[int] = set()
    for det in vision_ic_pins:
        px, py, _, _, _, conf = _extract_nn_pin_keypoints(det)
        if not (fx - pad <= px <= fx + fw + pad and fy - pad <= py <= fy + fh + pad):
            continue
        d_self = _dist_to_self(px, py, work_frame)
        if d_self > max_perim_dist:
            continue
        if _owned_by_other(px, py, d_self):
            continue
        cands.append((conf, px, py, det))
        chosen_ids.add(id(det))

    if ctype == "ic" and (not valid_rect_frame) and len(cands) >= 2:
        for _ in range(2):
            cur_xs = [p[1] for p in cands]
            cur_ys = [p[2] for p in cands]
            ex0 = min(float(fx), min(cur_xs))
            ex1 = max(float(fx + fw), max(cur_xs))
            ey0 = min(float(fy), min(cur_ys))
            ey1 = max(float(fy + fh), max(cur_ys))
            exp_frame = (int(round(ex0)), int(round(ey0)), max(1, int(round(ex1 - ex0))), max(1, int(round(ey1 - ey0))))
            pitch_x = _median_pin_pitch(cur_xs, min_diff=12.0 - 1e-9, default=max(28.0, fw * 0.14))
            pitch_y = _median_pin_pitch(cur_ys, min_diff=12.0 - 1e-9, default=max(28.0, fh * 0.14))
            wing_x = min(220.0, max(48.0, 1.55 * pitch_x))
            wing_y = min(220.0, max(48.0, 1.55 * pitch_y))
            added_any = False
            for det in vision_ic_pins:
                if id(det) in chosen_ids:
                    continue
                px, py, _, _, _, conf = _extract_nn_pin_keypoints(det)
                if not (ex0 - wing_x <= px <= ex1 + wing_x and ey0 - wing_y <= py <= ey1 + wing_y):
                    continue
                on_tb_wing = (
                    (abs(py - ey0) <= max(24.0, 0.12 * fh) or abs(py - ey1) <= max(24.0, 0.12 * fh))
                    and (ex0 - wing_x <= px <= ex1 + wing_x)
                )
                on_lr_wing = (
                    (abs(px - ex0) <= max(24.0, 0.12 * fw) or abs(px - ex1) <= max(24.0, 0.12 * fw))
                    and (ey0 - wing_y <= py <= ey1 + wing_y)
                )
                on_side_col = False
                if ey0 + 10.0 <= py <= ey1 - 10.0 and (
                    (ex0 - wing_x <= px <= ex0 + 24.0) or (ex1 - 24.0 <= px <= ex1 + wing_x)
                ):
                    if ex0 - 24.0 <= px <= ex1 + 24.0:
                        on_side_col = True
                    else:
                        col_peers = sum(
                            1
                            for od in vision_ic_pins
                            for opx, opy, _, _, _, _ in (_extract_nn_pin_keypoints(od),)
                            if abs(opx - px) <= 32.0 and (ey0 - 24.0 <= opy <= ey1 + 24.0)
                        )
                        on_side_col = col_peers >= 2
                if not (on_tb_wing or on_lr_wing or on_side_col):
                    continue
                d_self = _point_to_bbox_edge_dist(px, py, exp_frame)
                if _owned_by_other(px, py, d_self):
                    continue
                cands.append((conf, px, py, det))
                chosen_ids.add(id(det))
                added_any = True
            if not added_any:
                break

    cands.sort(key=lambda it: it[0], reverse=True)
    kept: List[Any] = []
    kept_pts: List[Tuple[float, float]] = []
    dedupe_r = _spx("ic_pin_dedupe_r")
    dedupe_r2 = dedupe_r * dedupe_r
    for _, px, py, det in cands:
        if any((px - ax) ** 2 + (py - ay) ** 2 < dedupe_r2 for ax, ay in kept_pts):
            continue
        kept_pts.append((px, py))
        kept.append(det)
    return kept


def _detect_nn_pin_circular_badge(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    px: float,
    py: float,
    ibbox: Tuple[int, int, int, int],
    *,
    forced_radius: Optional[float] = None,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """
    Inspect an NN `ic_pin` bbox to detect whether it encloses a circled pin badge.
    Requires full-ring coverage across all 4 quadrants and an un-filled bright interior.

    Returns `(is_badge, badge_radius, masked_interior_crop)`.
    """
    ih, iw = gray.shape[:2]
    _, _, ibw, ibh = ibbox
    d_min = float(min(ibw, ibh))
    d_max = float(max(ibw, ibh))
    if forced_radius is None:
        if d_min < 16.0 or d_max / max(1.0, d_min) > 1.65:
            return False, 0.0, None
        cand_radii = [max(7.5, float(frac) * d_min) for frac in np.linspace(0.37, 0.55, 10)]
        pad = int(math.ceil(0.65 * d_max)) + 4
    else:
        cand_radii = [max(7.5, float(forced_radius) * f) for f in (0.90, 0.95, 1.0, 1.05, 1.10)]
        pad = int(math.ceil(1.35 * float(forced_radius))) + 4

    rx0, ry0 = max(0, int(round(px)) - pad), max(0, int(round(py)) - pad)
    rx1, ry1 = min(iw, int(round(px)) + pad + 1), min(ih, int(round(py)) + pad + 1)
    if rx1 - rx0 < 12 or ry1 - ry0 < 12:
        return False, 0.0, None

    roi_b = (clean_bin[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    ref_d = float(forced_radius) if forced_radius is not None else d_min
    dil_k = max(3, min(7, int(round(0.08 * ref_d)) | 1))
    roi_dil = cv2.dilate(roi_b, np.ones((dil_k, dil_k), dtype=np.uint8))
    lcx, lcy = px - rx0, py - ry0

    best_cov = 0.0
    best_qmin = 0.0
    best_r = float(forced_radius) if forced_radius is not None else (0.5 * d_min)
    for r_c in cand_radii:
        cov, q_min, n_valid = _sample_circular_ring_coverage(
            roi_dil, lcx, lcy, r_c, band=0.0, n_ang=24, min_valid=20, mean_over_valid=True
        )
        if n_valid < 20:
            continue
        if cov > best_cov:
            best_cov = cov
            best_qmin = q_min
            best_r = r_c

    r_t = max(0.0, min(1.0, (best_r - 12.0) / 14.0))
    if forced_radius is not None:
        min_cov_req, min_quad_req = 0.54, 0.30
    else:
        min_cov_req = 0.78 - 0.10 * r_t
        min_quad_req = 0.50 - 0.17 * r_t
    if best_cov < min_cov_req or best_qmin < min_quad_req:
        return False, 0.0, None

    r_in = max(4, int(round(best_r * 0.72)))
    iy0, iy1 = max(0, int(round(py)) - r_in), min(ih, int(round(py)) + r_in + 1)
    ix0, ix1 = max(0, int(round(px)) - r_in), min(iw, int(round(px)) + r_in + 1)
    patch = gray[iy0:iy1, ix0:ix1]
    if patch.size == 0 or float(np.percentile(patch, 75)) < 165.0:
        return False, 0.0, None
    if forced_radius is None and r_t < 0.85:
        ann_ink, _, n_av = _sample_circular_ring_coverage(
            roi_b, lcx, lcy, 0.70 * best_r, band=0.0, n_ang=24, min_valid=16, mean_over_valid=True
        )
        if n_av >= 16 and ann_ink > (0.34 + 0.14 * r_t):
            return False, 0.0, None

    r_crop = int(math.ceil(best_r)) + 2
    cy0, cy1 = max(0, int(round(py)) - r_crop), min(ih, int(round(py)) + r_crop + 1)
    cx0, cx1 = max(0, int(round(px)) - r_crop), min(iw, int(round(px)) + r_crop + 1)
    raw_c = gray[cy0:cy1, cx0:cx1].copy()
    outer_r = round(float(max(7.0, best_r + 1.5 + 1.0 * r_t)), 1)
    if raw_c.size == 0:
        return True, outer_r, None
    yy, xx = np.ogrid[cy0:cy1, cx0:cx1]
    r_mask = max(4.0, best_r * (0.80 + 0.05 * r_t))
    outside = ((xx - px) ** 2 + (yy - py) ** 2) > (r_mask * r_mask)
    raw_c[outside] = 255
    return True, outer_r, raw_c


def _verify_nn_pin_exit_wire(
    ink_u8: np.ndarray,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
    side: str,
    badge_radius: float,
) -> Tuple[bool, float, float]:
    """
    Verify exiting wire ink at/beyond an NN `ic_pin` `exit` keypoint along `side`.
    Returns `(connected, port_x, port_y)` clamped within image bounds.
    """
    ih, iw = ink_u8.shape[:2]
    dx_out = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
    dy_out = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)

    if badge_radius > 0.0:
        if ex is not None and ey is not None:
            ix_e = max(0, min(iw - 1, int(round(ex))))
            iy_e = max(0, min(ih - 1, int(round(ey))))
            win = ink_u8[max(0, iy_e - 3) : min(ih, iy_e + 4), max(0, ix_e - 3) : min(iw, ix_e + 4)]
            if win.size > 0 and int(win.sum()) >= 2:
                if side in ("L", "R"):
                    xa = max(0, ix_e - 14) if side == "L" else min(iw, ix_e)
                    xb = max(0, ix_e + 1) if side == "L" else min(iw, ix_e + 15)
                    ya, yb = max(0, iy_e - 5), min(ih, iy_e + 6)
                    if xb - xa >= 5 and yb > ya:
                        row_r = ink_u8[ya:yb, xa:xb].mean(axis=1)
                        bi = int(np.argmax(row_r))
                        if float(row_r[bi]) >= 0.45:
                            return True, float(ix_e), float(ya + bi)
                else:
                    ya = max(0, iy_e - 14) if side == "T" else min(ih, iy_e)
                    yb = max(0, iy_e + 1) if side == "T" else min(ih, iy_e + 15)
                    xa, xb = max(0, ix_e - 5), min(iw, ix_e + 6)
                    if yb - ya >= 5 and xb > xa:
                        col_r = ink_u8[ya:yb, xa:xb].mean(axis=0)
                        bi = int(np.argmax(col_r))
                        if float(col_r[bi]) >= 0.45:
                            return True, float(xa + bi), float(iy_e)
        _, conn, wpx, wpy = _probe_circled_badge_exit_wire(ink_u8, px, py, badge_radius, [side])
        if conn:
            return True, wpx, wpy
        nom_off = badge_radius + 5.0
        fx = float(ex) if ex is not None else (px + dx_out * nom_off)
        fy = float(ey) if ey is not None else (py + dy_out * nom_off)
        return False, max(0.0, min(float(iw - 1), fx)), max(0.0, min(float(ih - 1), fy))

    base_x = float(ex) if ex is not None else (px + dx_out * 6.0)
    base_y = float(ey) if ey is not None else (py + dy_out * 6.0)
    start_x = int(round(px + dx_out * 3.0))
    start_y = int(round(py + dy_out * 3.0))
    end_x = int(round(px + dx_out * 18.0))
    end_y = int(round(py + dy_out * 18.0))

    if side in ("L", "R"):
        xa, xb = max(0, min(start_x, end_x)), min(iw, max(start_x, end_x) + 1)
        cy_ref = int(round(base_y))
        ya, yb = max(0, cy_ref - 6), min(ih, cy_ref + 7)
        if xb - xa >= 5 and yb > ya:
            strip = ink_u8[ya:yb, xa:xb]
            row_r = strip.mean(axis=1)
            bi = int(np.argmax(row_r))
            if float(row_r[bi]) >= 0.45:
                port_x = max(0.0, min(float(iw - 1), base_x if abs(base_x - px) >= 4.0 else (px + dx_out * 8.0)))
                return True, port_x, float(ya + bi)
    else:
        ya, yb = max(0, min(start_y, end_y)), min(ih, max(start_y, end_y) + 1)
        cx_ref = int(round(base_x))
        xa, xb = max(0, cx_ref - 6), min(iw, cx_ref + 7)
        if yb - ya >= 5 and xb > xa:
            strip = ink_u8[ya:yb, xa:xb]
            col_r = strip.mean(axis=0)
            bi = int(np.argmax(col_r))
            if float(col_r[bi]) >= 0.45:
                port_y = max(0.0, min(float(ih - 1), base_y if abs(base_y - py) >= 4.0 else (py + dy_out * 8.0)))
                return True, float(xa + bi), port_y

    return (
        False,
        max(0.0, min(float(iw - 1), base_x)),
        max(0.0, min(float(ih - 1), base_y)),
    )


@dataclass
class _NNPinCtx:
    """Shared inputs for NN `ic_pin` lead extraction on one IC/op-amp."""

    gray: np.ndarray
    clean_bin: np.ndarray
    element: Element
    ink_u8: np.ndarray
    max_p: int
    ih: int
    iw: int
    work_frame: Tuple[int, int, int, int]
    valid_rect_frame: bool
    fx0: int
    fy0: int
    fw: int
    fh: int

    @property
    def fx1(self) -> int:
        return self.fx0 + self.fw

    @property
    def fy1(self) -> int:
        return self.fy0 + self.fh

    @property
    def fcx(self) -> float:
        return self.fx0 + 0.5 * self.fw

    @property
    def fcy(self) -> float:
        return self.fy0 + 0.5 * self.fh


def _is_triangle_like(element: Element) -> bool:
    """True for op-amps and ICs annotated with a triangular outline."""
    return element.comp_type in ("opamp", "opamp2") or (
        element.ic is not None and element.ic.ic_shape == "triangle"
    )


def _make_nn_pin_ctx(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    frame: Tuple[int, int, int, int],
    snap_bbox: bool,
    snap_cache: Optional[_SnapCache] = None,
) -> _NNPinCtx:
    """Build the NN extraction context, adopting snapped DIP frames only when ink walls confirm."""
    ih, iw = gray.shape[:2]
    ctype = element.comp_type
    valid_rect_frame = False
    if ctype == "ic" and snap_bbox and not _is_triangle_like(element):
        cand_snap, cand_valid = _snap_ic_frame_cached(clean_bin, frame, snap_cache)
        if cand_valid:
            work_frame = cand_snap
            valid_rect_frame = True
        else:
            work_frame = frame
            valid_rect_frame = has_valid_ic_frame(clean_bin, frame)
    else:
        work_frame = frame
    fx0, fy0, fw, fh = [int(v) for v in work_frame]
    return _NNPinCtx(
        gray=gray,
        clean_bin=clean_bin,
        element=element,
        ink_u8=(clean_bin > 0).astype(np.uint8),
        max_p=14 if ctype in ("opamp", "opamp2") else 40,
        ih=ih,
        iw=iw,
        work_frame=work_frame,
        valid_rect_frame=valid_rect_frame,
        fx0=fx0,
        fy0=fy0,
        fw=fw,
        fh=fh,
    )


def _nn_pin_side(
    ctx: _NNPinCtx,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
) -> str:
    """Pin side from the NN (pin -> exit) keypoint vector, else from position relative to frame center."""
    if ex is not None and ey is not None:
        edx, edy = ex - px, ey - py
        if abs(edx) >= abs(edy):
            return "R" if edx > 0.0 else "L"
        return "B" if edy > 0.0 else "T"
    ndx = (px - ctx.fcx) / max(1.0, 0.5 * ctx.fw)
    ndy = (py - ctx.fcy) / max(1.0, 0.5 * ctx.fh)
    if abs(ndx) >= abs(ndy):
        return "L" if ndx < 0.0 else "R"
    return "T" if ndy < 0.0 else "B"


def _parse_nn_pin_leads(
    ctx: _NNPinCtx,
    assoc_pins: Sequence[Any],
) -> Tuple[
    List[Dict[str, Any]],
    List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]],
]:
    """Convert NN detections into lead dicts (side, exit-wire check, badge radius) plus raw metadata."""
    fx0, fy0, fx1, fy1, fw, fh = ctx.fx0, ctx.fy0, ctx.fx1, ctx.fy1, ctx.fw, ctx.fh
    ink_u8 = ctx.ink_u8
    is_tri_el_init = _is_triangle_like(ctx.element)
    parsed: List[Dict[str, Any]] = []
    raw_meta: List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]] = []

    for det in assoc_pins:
        px, py, ex, ey, ibbox, conf = _extract_nn_pin_keypoints(det)
        side = _nn_pin_side(ctx, px, py, ex, ey)

        is_badge, badge_r, badge_crop = _detect_nn_pin_circular_badge(ctx.gray, ctx.clean_bin, px, py, ibbox)
        connected, port_x, port_y = _verify_nn_pin_exit_wire(
            ink_u8, px, py, ex, ey, side, badge_r if is_badge else 0.0
        )

        if ctx.valid_rect_frame and not is_badge and not is_tri_el_init:
            wall_inward = {
                "T": py - float(fy0),
                "B": float(fy1) - py,
                "L": px - float(fx0),
                "R": float(fx1) - px,
            }[side]
            max_inward = max(18.0, min(26.0, 0.20 * float(min(fw, fh))))
            if wall_inward > max_inward:
                continue
            if (not connected) and 2.5 <= wall_inward <= max_inward:
                px_w = float(fx0) if side == "L" else (float(fx1) if side == "R" else px)
                py_w = float(fy0) if side == "T" else (float(fy1) if side == "B" else py)
                conn_w, wpx, wpy = _verify_nn_pin_exit_wire(ink_u8, px_w, py_w, None, None, side, 0.0)
                if conn_w:
                    px, py = px_w, py_w
                    connected, port_x, port_y = True, wpx, wpy

        lead: Dict[str, Any] = {
            "side": side,
            "x": round(float(px), 1),
            "y": round(float(py), 1),
            "port_x": round(float(port_x), 1),
            "port_y": round(float(port_y), 1),
            "connected": bool(connected),
            "pin": "",
            "ocr_pin": None,
            "source": "nn",
            "nn_conf": round(float(conf), 4),
        }
        if is_badge and badge_r > 0.0:
            lead["badge_radius"] = float(badge_r)
        parsed.append(lead)
        raw_meta.append((px, py, ex, ey, ibbox, badge_crop))
    return parsed, raw_meta


def _dedup_nn_badges(parsed: List[Dict[str, Any]], med_r: float) -> List[Dict[str, Any]]:
    """Drop overlapping badge hits within `1.28 * med_r`, preferring connected, OCR'd, confident ones."""
    min_badge_sep = max(12.0, 1.28 * med_r)
    order_b = sorted(
        range(len(parsed)),
        key=lambda i: (
            int(bool(parsed[i].get("connected"))),
            int(parsed[i].get("ocr_pin") is not None),
            float(parsed[i].get("nn_conf", 0.0)),
        ),
        reverse=True,
    )
    kept_b: List[Dict[str, Any]] = []
    for i in order_b:
        ld = parsed[i]
        if any(
            math.hypot(float(ld["x"]) - float(k["x"]), float(ld["y"]) - float(k["y"])) < min_badge_sep
            for k in kept_b
        ):
            continue
        kept_b.append(ld)
    return kept_b


def _finalize_nn_badge_leads(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]],
    med_r: float,
) -> List[Dict[str, Any]]:
    """Batch-OCR circular-masked badge interiors (`strip_borders=False`) and deduplicate hits."""
    badge_crop_indices: List[int] = []
    badge_crops: List[np.ndarray] = []
    for idx_ld, (_, (_, _, _, _, _, b_crop)) in enumerate(zip(parsed, raw_meta)):
        if b_crop is not None:
            badge_crop_indices.append(idx_ld)
            badge_crops.append(b_crop)

    if badge_crops:
        b_preds = _recognize_isolated_pin_crops(badge_crops, max_pin=ctx.max_p, strip_borders=False)
        for idx_ld, pval in zip(badge_crop_indices, b_preds):
            if pval is not None:
                parsed[idx_ld]["ocr_pin"] = int(pval)
                parsed[idx_ld]["pin"] = str(int(pval))
                parsed[idx_ld]["source"] = "nn_ocr"

    return _dedup_nn_badges(parsed, med_r)


def _finalize_nn_plain_leads(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    raw_meta: Sequence[Tuple[Any, ...]],
) -> List[Dict[str, Any]]:
    """Clear lone spurious badge radii and drop near-duplicate NN hits on the same wall."""
    ink_u8 = ctx.ink_u8
    for ld, (px, py, ex, ey, _, _) in zip(parsed, raw_meta):
        if ld.pop("badge_radius", None) is not None:
            conn_p, px_p, py_p = _verify_nn_pin_exit_wire(ink_u8, px, py, ex, ey, ld["side"], 0.0)
            ld["connected"] = bool(conn_p)
            ld["port_x"] = round(float(px_p), 1)
            ld["port_y"] = round(float(py_p), 1)

    min_nn_sep = max(14.0, min(22.0, 0.16 * float(min(ctx.fw, ctx.fh))))
    order_nn = sorted(
        range(len(parsed)),
        key=lambda i: (int(bool(parsed[i].get("connected"))), float(parsed[i].get("nn_conf", 0.0))),
        reverse=True,
    )
    kept_nn: List[Dict[str, Any]] = []
    for i in order_nn:
        ld = parsed[i]
        sd_i = ld["side"]
        lx_i, ly_i = float(ld["x"]), float(ld["y"])
        is_dup = False
        for k in kept_nn:
            if k["side"] == sd_i:
                d_along = abs((lx_i - float(k["x"])) if sd_i in ("T", "B") else (ly_i - float(k["y"])))
                if d_along < min_nn_sep and math.hypot(lx_i - float(k["x"]), ly_i - float(k["y"])) < max(26.0, 1.8 * min_nn_sep):
                    is_dup = True
                    break
            elif math.hypot(lx_i - float(k["x"]), ly_i - float(k["y"])) < 12.0:
                is_dup = True
                break
        if not is_dup:
            kept_nn.append(ld)
    return kept_nn


def _nn_fallback_apex_dir(
    element: Element,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> str:
    """Infer apex direction from YOLO op-amp pose keypoints, annotation, pin sides, or rotation."""
    ffw, ffh = final_frame[2], final_frame[3]
    ap_d: Optional[str] = None
    el_pins = element.pins or []
    p_out = next(
        (
            p
            for p in el_pins
            if str(p.name or "").lower() == "out"
            and (1.0 if p.conf is None else float(p.conf)) >= 0.65
            and p.x is not None
            and p.y is not None
        ),
        None,
    )
    p_ins = [
        p
        for p in el_pins
        if str(p.name or "").lower() in ("in_pos", "in_neg")
        and (1.0 if p.conf is None else float(p.conf)) >= 0.65
        and p.x is not None
        and p.y is not None
    ]
    if p_out is not None and p_ins:
        in_mx = float(np.mean([float(p.x) for p in p_ins]))
        in_my = float(np.mean([float(p.y) for p in p_ins]))
        dx_k = float(p_out.x) - in_mx
        dy_k = float(p_out.y) - in_my
        if max(abs(dx_k), abs(dy_k)) >= 0.15 * float(min(ffw, ffh)):
            if abs(dx_k) >= abs(dy_k):
                ap_d = "R" if dx_k > 0.0 else "L"
            else:
                ap_d = "D" if dy_k > 0.0 else "U"
    if ap_d is None:
        ann_ap = str((element.ic.apex_dir if element.ic is not None else None) or "").upper()
        if ann_ap in ("R", "L", "U", "D"):
            ap_d = ann_ap
    if ap_d is None:
        s_cnt = {"L": 0, "R": 0, "T": 0, "B": 0}
        for ld in parsed:
            s_cnt[ld["side"]] += 1
        if s_cnt["R"] == 1 and s_cnt["L"] >= 1:
            ap_d = "R"
        elif s_cnt["L"] == 1 and s_cnt["R"] >= 1:
            ap_d = "L"
        elif s_cnt["B"] == 1 and s_cnt["T"] >= 1:
            ap_d = "D"
        elif s_cnt["T"] == 1 and s_cnt["B"] >= 1:
            ap_d = "U"
        else:
            ap_d = {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get((element.rotation or "R0").upper(), "R")
    return ap_d


def _nn_triangle_info(
    ctx: _NNPinCtx,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> _TriInfo:
    """Fitted triangle geometry for the final frame, else a canonical triangle for the inferred apex."""
    fitted = _fit_opamp_triangle_geom(ctx.clean_bin, final_frame)
    if fitted is not None and len(fitted) >= 4 and (len(fitted) < 5 or float(fitted[4]) >= 0.40):
        return (fitted[0], fitted[1], fitted[2], fitted[3])
    ap_d = _nn_fallback_apex_dir(ctx.element, parsed, final_frame)
    return _canonical_opamp_triangle_for_bbox(final_frame, apex_dir=ap_d)


def _apex_has_outward_wire(
    ctx: _NNPinCtx,
    vapex_g: Tuple[float, float],
    ap_g: str,
    tri_span_max: float,
) -> bool:
    """True when a genuine wire exits outward directly beyond the triangle apex."""
    ink_u8, ih, iw = ctx.ink_u8, ctx.ih, ctx.iw
    ax_g, ay_g = vapex_g
    probe_ap = max(10, min(20, int(round(tri_span_max * 0.16))))
    if ap_g in ("R", "L"):
        aya = max(0, int(round(ay_g)) - 12)
        ayb = min(ih, int(round(ay_g)) + 13)
        axa = min(iw, int(round(ax_g)) + 2) if ap_g == "R" else max(0, int(round(ax_g)) - probe_ap)
        axb = min(iw, int(round(ax_g)) + probe_ap) if ap_g == "R" else max(0, int(round(ax_g)) - 2)
        if ayb > aya + 2 and axb - axa >= 5:
            st_a = ink_u8[aya:ayb, axa:axb]
            if float(st_a.mean(axis=1).max()) >= 0.65:
                return True
    else:
        axa = max(0, int(round(ax_g)) - 12)
        axb = min(iw, int(round(ax_g)) + 13)
        aya = min(ih, int(round(ay_g)) + 2) if ap_g == "D" else max(0, int(round(ay_g)) - probe_ap)
        ayb = min(ih, int(round(ay_g)) + probe_ap) if ap_g == "D" else max(0, int(round(ay_g)) - 2)
        if axb > axa + 2 and ayb - aya >= 5:
            st_a = ink_u8[aya:ayb, axa:axb]
            if float(st_a.mean(axis=0).max()) >= 0.65:
                return True
    return False


def _reject_off_triangle_nn_pins(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    tri_info: _TriInfo,
    final_frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """
    On plain triangular ICs, drop deep-interior stroke phantoms and apex-side pins that are
    not near the apex or lack an outward wire (ablation-proven essential: disabling drops
    eval20 `ic_pos_r -0.0406` and `ic_net_acc -0.0102`).
    """
    ffw, ffh = final_frame[2], final_frame[3]
    va_g, vb_g, vapex_g, ap_g = tri_info
    ax_g, ay_g = vapex_g
    apex_sd_g = ap_g if ap_g in ("R", "L") else ("B" if ap_g == "D" else "T")
    tri_span_min = max(24.0, float(min(ffw, ffh)))
    tri_span_max = max(24.0, float(max(ffw, ffh)))
    max_edge_d = max(22.0, 0.19 * tri_span_min)
    max_apex_d = max(28.0, 0.25 * tri_span_max)
    apex_has_out_wire = _apex_has_outward_wire(ctx, vapex_g, ap_g, tri_span_max)

    cleaned_tri: List[Dict[str, Any]] = []
    for ld in parsed:
        lx_t, ly_t = float(ld["x"]), float(ld["y"])
        d_edge = _point_to_triangle_edge_dist(lx_t, ly_t, va_g, vb_g, vapex_g)
        if d_edge > max_edge_d:
            continue
        if ld["side"] == apex_sd_g:
            d_ap = math.hypot(lx_t - ax_g, ly_t - ay_g)
            if d_ap > max_apex_d or (not apex_has_out_wire):
                continue
        cleaned_tri.append(ld)
    if len(cleaned_tri) >= 2:
        return cleaned_tri
    return parsed


def _extract_leads_from_vision_ic_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    frame: Tuple[int, int, int, int],
    assoc_pins: Sequence[Any],
    *,
    snap_bbox: bool = True,
    snap_cache: Optional[_SnapCache] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], Optional[_TriInfo], bool]]:
    """NN-native IC/op-amp pin extraction powered by class-24 (`ic_pin`) detections."""
    if len(assoc_pins) < 2:
        return None

    ctx = _make_nn_pin_ctx(gray, clean_bin, element, frame, snap_bbox, snap_cache=snap_cache)
    parsed, raw_meta = _parse_nn_pin_leads(ctx, assoc_pins)

    badge_radii = [float(ld["badge_radius"]) for ld in parsed if float(ld.get("badge_radius", 0.0) or 0.0) > 0.0]
    min_badges_req = 2 if len(parsed) <= 4 else max(3, int(math.ceil(0.35 * len(parsed))))
    has_badges = len(badge_radii) >= min_badges_req

    if has_badges:
        med_r = float(np.median(badge_radii))
        parsed = _finalize_nn_badge_leads(ctx, parsed, raw_meta, med_r)
    else:
        parsed = _finalize_nn_plain_leads(ctx, parsed, raw_meta)

    if not parsed:
        return None

    final_frame = _expand_frame_to_leads(parsed, (ctx.fx0, ctx.fy0, ctx.fw, ctx.fh), ctx.iw, ctx.ih)
    ffx, ffy, ffw, ffh = final_frame
    for ld in parsed:
        sd = ld["side"]
        if sd in ("T", "B"):
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["x"]) - ffx) / max(1.0, float(ffw)))), 4)
        else:
            ld["rel_pos"] = round(max(0.0, min(1.0, (float(ld["y"]) - ffy) / max(1.0, float(ffh)))), 4)

    tri_info: Optional[_TriInfo] = None
    if _is_triangle_like(element):
        tri_info = _nn_triangle_info(ctx, parsed, final_frame)
        if tri_info is not None and not has_badges:
            parsed = _reject_off_triangle_nn_pins(ctx, parsed, tri_info, final_frame)

    return final_frame, parsed, tri_info, has_badges


def _extract_primary_nn_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    bbox: Tuple[int, int, int, int],
    vision_ic_pins: Sequence[Any],
    snap_bbox: bool,
    *,
    pins_preassociated: bool = False,
    snap_cache: Optional[_SnapCache] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], Optional[_TriInfo], bool]]:
    """Use associated NN `ic_pin` detections as the primary pin source (None if < 2 usable)."""
    ctype = element.comp_type
    if pins_preassociated:
        assoc_nn = list(vision_ic_pins)
    else:
        assoc_nn = _associate_vision_ic_pins(
            element, bbox, vision_ic_pins, clean_bin=clean_bin, _snap_cache=snap_cache
        )
    if len(assoc_nn) < 2:
        return None
    nn_res = _extract_leads_from_vision_ic_pins(
        gray,
        clean_bin,
        element,
        bbox,
        assoc_nn,
        snap_bbox=(snap_bbox and ctype == "ic"),
        snap_cache=snap_cache,
    )
    if nn_res is None:
        return None
    frame, leads, tri_info, used_circled_badges = nn_res
    ic = element.ensure_ic()
    ic.ic_pin_source = "nn"
    if used_circled_badges:
        ic.has_circled_badges = True
    is_tri_now = ctype in ("opamp", "opamp2") or ic.ic_shape == "triangle"
    if is_tri_now and tri_info is not None:
        _annotate_opamp_triangle(element, clean_bin, tri_info, leads)
    return frame, leads, tri_info, used_circled_badges


def _complete_nn_pins(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: Optional[_TriInfo],
    used_circled_badges: bool,
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """Keep NN pins authoritative; dispatch only ablation-proven hybrid completions per IC kind."""
    ctype = element.comp_type
    is_triangle_shape = element.ic is not None and element.ic.ic_shape == "triangle"
    is_tri_ic_nn = ctype == "ic" and is_triangle_shape
    if is_tri_ic_nn and not used_circled_badges and tri_info is not None:
        leads = _complete_nn_triangle_ic_leads(clean_bin, frame, leads, tri_info)
    elif ctype == "ic" and not used_circled_badges:
        _complete_nn_rect_ic_leads(gray, clean_bin, frame, leads, tokens)
    elif ctype in ("opamp", "opamp2") and not used_circled_badges:
        leads = _complete_nn_opamp_leads(clean_bin, frame, leads, tri_info)
    return frame, leads


def _ocr_missing_pin_cands(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    leads: List[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
    tri_info: Optional[_TriInfo],
    max_p_tok: int,
) -> List[Tuple[int, float, float]]:
    """Targeted strip / exterior-glyph OCR for leads still missing a pin number."""
    ctype = element.comp_type
    fx0, fy0, fbw, fbh = frame
    fx1, fy1 = fx0 + fbw, fy0 + fbh
    cands: List[Tuple[int, float, float]] = []
    if ctype == "ic" and element.ic is not None and element.ic.ic_shape == "triangle" and tri_info is not None:
        cands.extend(
            _discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads, max_pin=max_p_tok)
        )
    elif ctype == "ic":
        strip_depth_in = max(24, min(52, int(fbh * 0.34)))
        strip_depth_out = 30
        if any(ld["side"] == "T" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 + 3, fx1 - 4, fy0 + strip_depth_in))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy0 - strip_depth_out, fx1 - 4, fy0 - 3))
        if any(ld["side"] == "B" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 - strip_depth_in, fx1 - 4, fy1 - 3))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 4, fy1 + 3, fx1 - 4, fy1 + strip_depth_out))
        if any(ld["side"] == "L" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 + 3, fy0 + 4, fx0 + max(28, int(fbw * 0.30)), fy1 - 4))
            cands.extend(_ocr_strip_pin_tokens(gray, fx0 - strip_depth_out, fy0 + 4, fx0 - 3, fy1 - 4))
        if any(ld["side"] == "R" and ld.get("ocr_pin") is None for ld in leads):
            cands.extend(_ocr_strip_pin_tokens(gray, fx1 - max(28, int(fbw * 0.30)), fy0 + 4, fx1 - 3, fy1 - 4))
            cands.extend(_ocr_strip_pin_tokens(gray, fx1 + 3, fy0 + 4, fx1 + strip_depth_out, fy1 - 4))
    elif ctype in ("opamp", "opamp2") and tri_info is not None:
        cands.extend(_discover_opamp_exterior_digit_cands(gray, clean_bin, tri_info, leads))
    return cands


def _number_ic_leads(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    element: Element,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tokens: Sequence[AnnotatedTextToken],
    tri_info: Optional[_TriInfo],
    used_nn_pins: bool,
    used_circled_badges: bool,
) -> List[Dict[str, Any]]:
    """Assign pin numbers (OCR, sequence fitting, ordinals) and voltages to `leads`."""
    ctype = element.comp_type
    fbw, fbh = frame[2], frame[3]
    is_tri_ic = (
        ctype in ("opamp", "opamp2")
        or (element.ic is not None and element.ic.ic_shape == "triangle")
        or tri_info is not None
    )
    max_p_tok = 16 if is_tri_ic else 40
    pin_cands, volt_cands = _collect_pin_and_voltage_cands(gray, tokens, frame, len(leads), max_p_tok)

    missing_ocr = any(ld.get("ocr_pin") is None for ld in leads)
    if missing_ocr and not used_circled_badges:
        extra_pin_cands = _ocr_missing_pin_cands(gray, clean_bin, element, leads, frame, tri_info, max_p_tok)
        multi_tok_pts = [(tx, ty) for pv, tx, ty in pin_cands if pv >= 10]
        if is_tri_ic and multi_tok_pts:
            extra_pin_cands = [
                (pv, cx_e, cy_e)
                for pv, cx_e, cy_e in extra_pin_cands
                if pv >= 10 or not any(math.hypot(cx_e - tx, cy_e - ty) <= 24.0 for tx, ty in multi_tok_pts)
            ]
        pin_cands.extend(extra_pin_cands)

    side_pitches = _estimate_side_pitches(leads)
    if is_tri_ic:
        if not used_circled_badges:
            _match_opamp_pin_cands(leads, pin_cands, frame)
    elif ctype == "ic":
        _match_rect_ic_pin_cands(leads, pin_cands, side_pitches, frame)

    _attach_voltage_callouts(leads, volt_cands)

    if used_nn_pins and ctype == "ic" and not is_tri_ic and not used_circled_badges:
        real_ic_pins = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None or bool(ld.get("pin"))]
        if len(real_ic_pins) >= 3 and len(real_ic_pins) < len(leads):
            leads = real_ic_pins

    if ctype == "ic" and not is_tri_ic and not used_circled_badges:
        _fit_dip_pin_sequence(leads, frame)
    elif is_tri_ic and not used_circled_badges:
        _extrapolate_tri_edge_sequence(leads)

    is_wide_dip_box = (ctype == "ic" and not is_tri_ic and fbw > 2.2 * max(1, fbh) and not used_circled_badges)
    leads = _dedup_pin_numbers(leads, is_wide_dip_box)
    _assign_ordinal_pins(leads)

    leads.sort(key=lambda d: (int(d["pin"]) if str(d["pin"]).isdigit() else 999, d["side"], d["x"], d["y"]))
    return leads


def extract_ic_pins_and_numbers(
    gray: np.ndarray,
    binary: np.ndarray,
    element: Element,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    snap_bbox: bool = True,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
    _pins_preassociated: bool = False,
    _clean_bin: Optional[np.ndarray] = None,
    _snap_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], List[Pin]]:
    """
    Extract exact perimeter pins & pin numbers (`1..16`, `1..14`, `1..7`, etc.)
    for a single `ic` or multi-pin `opamp`/`opamp2` element.

    NN-primary: uses class-24 `ic_pin` detections whenever `>= 2` pins associate
    (`element.ic.ic_pin_source = "nn"`). Zero-NN rectangular DIP fallback
    was deleted after ablation (0.0 Δ across Golden, eval20, and wire_audit).

    Returns: `(snapped_bbox, ic_pins_list)`.
    """
    ctype = element.comp_type
    bx, by, bw, bh = [int(v) for v in element.bbox]
    bbox = (bx, by, bw, bh)
    tokens = list(ocr_tokens or [])
    clean_bin = _clean_bin if _clean_bin is not None else _strip_chromatic_red_pink(binary, bgr)

    tri_info: Optional[_TriInfo] = None
    used_circled_badges = False
    nn_res = None
    if ctype in ("ic", "opamp", "opamp2") and vision_ic_pins:
        nn_res = _extract_primary_nn_pins(
            gray,
            clean_bin,
            element,
            bbox,
            vision_ic_pins,
            snap_bbox,
            pins_preassociated=_pins_preassociated,
            snap_cache=_snap_cache,
        )
    used_nn_pins = nn_res is not None

    if nn_res is not None:
        frame, leads, tri_info, used_circled_badges = nn_res
        frame, leads = _complete_nn_pins(
            gray, clean_bin, element, frame, leads, tri_info, used_circled_badges, tokens
        )
    elif ctype == "ic":
        frame = _snap_ic_frame_cached(clean_bin, bbox, _snap_cache)[0] if snap_bbox else bbox
        return frame, []
    elif ctype in ("opamp", "opamp2"):
        frame, leads, tri_info = _extract_legacy_opamp_leads(clean_bin, element, bbox)
    else:
        return bbox, []

    if not leads:
        return frame, []

    leads = _number_ic_leads(
        gray, clean_bin, element, frame, leads, tokens, tri_info, used_nn_pins, used_circled_badges
    )
    return frame, [Pin.from_dict(ld) for ld in leads]


def _count_enclosed_components(
    elements: Sequence[Element],
    idx: int,
    x: Any,
    y: Any,
    w: Any,
    h: Any,
) -> int:
    """Count non-IC/non-GND elements (other than `idx`) centered inside the inset box."""
    return sum(
        1
        for j, other in enumerate(elements)
        if j != idx
        and other.comp_type not in ("ic", "gnd")
        and (x + 6) <= other.cx <= (x + w - 6)
        and (y + 6) <= other.cy <= (y + h - 6)
    )


def _resolve_ic_without_valid_frame(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    el: Element,
    bw: Any,
    bh: Any,
    sbw: int,
    sbh: int,
    has_nn_ic_pins: Any,
    has_interior_ic_tok: bool,
) -> str:
    """Decide what to do with an `ic` whose snapped frame is not a valid drawn box."""
    _ = gray
    if _promote_triangular_multi_pin_ic(clean_bin, el, bw, bh, has_nn_ic_pins):
        return "keep"
    has_nn = has_nn_ic_pins() if callable(has_nn_ic_pins) else bool(has_nn_ic_pins)
    if has_nn:
        return "keep"
    if (
        (not el.part_number and not has_interior_ic_tok)
        or min(sbw, sbh) < 16
        or max(sbw, sbh) / max(1.0, float(min(sbw, sbh))) > 9.5
    ):
        return "drop"
    return "snap"


def _screen_ic_element(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    elements: List[Element],
    idx: int,
    el: Element,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    vision_ic_pins: Optional[Sequence[Any]],
    ic_pool_all: List[Element],
    *,
    snap_cache: Optional[_SnapCache] = None,
    assoc_cache: Optional[Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]]] = None,
) -> bool:
    """Validate / snap one `ic` element in-place. Returns True when it should be dropped."""
    cache = assoc_cache if assoc_cache is not None else {}

    def _has_nn_ic_pins() -> bool:
        if not vision_ic_pins:
            return False
        key = (id(el), el.comp_type, tuple(int(v) for v in el.bbox), len(ic_pool_all))
        if key not in cache:
            cache[key] = _associate_vision_ic_pins(
                el, el.bbox, vision_ic_pins, ic_pool_all, clean_bin=clean_bin, _snap_cache=snap_cache
            )
        return len(cache[key]) >= 2

    bx, by, bw, bh = el.bbox
    enclosed_other = _count_enclosed_components(elements, idx, bx, by, bw, bh)
    if enclosed_other >= 2 and not el.part_number and not _has_nn_ic_pins():
        return True
    snapped, valid_frame = _snap_ic_frame_cached(clean_bin, el.bbox, snap_cache)
    sx, sy, sbw, sbh = snapped
    has_interior_ic_tok = any(
        tok.role == "part_number"
        and tok.comp_hint in ("ic", "opamp", "opamp2", None)
        and (sx - 12) <= tok.cx <= (sx + sbw + 12)
        and (sy - 12) <= tok.cy <= (sy + sbh + 12)
        for tok in (ocr_tokens or ())
    )
    if (
        max(sbw, sbh) < 56
        and max(bw, bh) < 56
        and not el.part_number
        and not has_interior_ic_tok
        and not _has_nn_ic_pins()
    ):
        return True
    enclosed_after = _count_enclosed_components(elements, idx, sx, sy, sbw, sbh)
    if enclosed_after >= 2 and not el.part_number and not _has_nn_ic_pins():
        return True
    if not valid_frame:
        action = _resolve_ic_without_valid_frame(
            gray, clean_bin, el, bw, bh, sbw, sbh, _has_nn_ic_pins, has_interior_ic_tok
        )
        if action == "keep":
            return False
        if action == "drop":
            return True
    el.bbox = snapped
    el.cx = snapped[0] + 0.5 * snapped[2]
    el.cy = snapped[1] + 0.5 * snapped[3]
    return False


def _prefilter_and_snap_ic_elements(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    elements: List[Element],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    vision_ic_pins: Optional[Sequence[Any]],
    *,
    snap_cache: Optional[_SnapCache] = None,
    assoc_cache: Optional[Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]]] = None,
) -> None:
    """Reclassify boxed op-amps, drop false-positive ICs and snap IC frames."""
    drop_indices: List[int] = []
    ic_pool_all = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
    for idx, el in enumerate(elements):
        if el.comp_type in ("opamp", "opamp2"):
            _maybe_reclassify_boxed_opamp_as_ic(gray, clean_bin, el, snap_cache=snap_cache)
            continue
        if el.comp_type != "ic":
            continue
        if _screen_ic_element(
            gray,
            clean_bin,
            elements,
            idx,
            el,
            ocr_tokens,
            vision_ic_pins,
            ic_pool_all,
            snap_cache=snap_cache,
            assoc_cache=assoc_cache,
        ):
            drop_indices.append(idx)
    for idx in reversed(drop_indices):
        elements.pop(idx)


def _build_ic_pin_ports(
    el: Element,
    pins: Sequence[Pin],
    image_shape: Tuple[int, ...],
) -> List[Pin]:
    """Build graph-tracer ports for every connected numbered IC pin."""
    ih_img, iw_img = image_shape[:2]
    out_off = 8.0 if el.comp_type == "ic" else 0.0
    ic_src = el.ic.ic_pin_source if el.ic is not None else None
    port_src = "nn_ic_pin" if ic_src == "nn" else "ic_pin_extractor"
    pin_ports: List[Pin] = []
    for p in pins:
        if p.connected is False:
            continue
        sd = str(p.side or "")
        if p.port_x is not None and p.port_y is not None:
            px_p = float(p.port_x)
            py_p = float(p.port_y)
        else:
            px_p = float(p.x if p.x is not None else 0.0) + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))
            py_p = float(p.y if p.y is not None else 0.0) + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))
        px_p = max(0.0, min(float(iw_img - 1), px_p))
        py_p = max(0.0, min(float(ih_img - 1), py_p))
        pnum = "" if p.pin is None else str(p.pin)
        pin_ports.append(
            Pin(
                name=f"pin{pnum}",
                pin=pnum,
                side=sd,
                x=px_p,
                y=py_p,
                source=port_src,
            )
        )
    return pin_ports


def enrich_ic_elements_with_pins(
    gray: np.ndarray,
    binary: np.ndarray,
    elements: List[Element],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
) -> int:
    """
    Enrich every `ic` and multi-pin `opamp`/`opamp2` element in-place with snapped
    ink frames, `el.ic.ic_pins`, `el.ic.ic_pin_source`, `el.ic.pin_count`,
    and exact perimeter wire ports on `el.pins`.

    Returns total number of IC/opamp elements enriched with pin numbers.
    """
    clean_bin = _strip_chromatic_red_pink(binary, bgr)
    snap_cache: _SnapCache = {}
    assoc_cache: Dict[Tuple[int, str, Tuple[int, int, int, int], int], List[Any]] = {}
    if isinstance(elements, list):
        _prefilter_and_snap_ic_elements(
            gray,
            clean_bin,
            elements,
            ocr_tokens,
            vision_ic_pins,
            snap_cache=snap_cache,
            assoc_cache=assoc_cache,
        )

    enriched = 0
    ic_pool_post = [e for e in elements if e.comp_type in ("ic", "opamp", "opamp2")]
    post_drop_ids: Set[int] = set()
    for el in elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        if vision_ic_pins:
            el_key = (id(el), el.comp_type, tuple(int(v) for v in el.bbox), len(ic_pool_post))
            if el_key in assoc_cache:
                el_nn_pins = assoc_cache[el_key]
            else:
                el_nn_pins = _associate_vision_ic_pins(
                    el, el.bbox, vision_ic_pins, ic_pool_post, clean_bin=clean_bin, _snap_cache=snap_cache
                )
                assoc_cache[el_key] = el_nn_pins
        else:
            el_nn_pins = None
        frame, pins = extract_ic_pins_and_numbers(
            gray,
            binary,
            el,
            ocr_tokens=ocr_tokens,
            snap_bbox=(el.comp_type == "ic"),
            bgr=bgr,
            vision_ic_pins=el_nn_pins,
            _pins_preassociated=True,
            _clean_bin=clean_bin,
            _snap_cache=snap_cache,
        )
        if not pins:
            continue
        ic = el.ensure_ic()
        if (
            el.comp_type == "ic"
            and not el.part_number
            and ic.ic_pin_source != "nn"
            and not ic.has_circled_badges
            and len(pins) <= 2
        ):
            post_drop_ids.add(id(el))
            continue

        if (
            el.comp_type == "ic"
            or ic.has_circled_badges
            or ic.ic_pin_source == "nn"
        ):
            fx, fy, fw, fh = frame
            el.bbox = (fx, fy, fw, fh)
            el.cx = fx + 0.5 * fw
            el.cy = fy + 0.5 * fh

        ic.ic_pins = pins
        ic.pin_count = len(pins)
        el.vector_evidence["pin_count"] = len(pins)

        if el.comp_type == "ic" or len(pins) >= 4 or ic.ic_pin_source == "nn":
            pin_ports = _build_ic_pin_ports(el, pins, gray.shape)
            if pin_ports:
                el.pins = pin_ports
        enriched += 1

    if post_drop_ids:
        elements[:] = [el for el in elements if id(el) not in post_drop_ids]

    return enriched


def bind_traced_nets_to_ic_pins(
    elements: Sequence[Element],
    components: Sequence[Any],
    trace_result: Any,
) -> None:
    """
    Attach traced electrical net names (`"net"`) from `GraphTraceResult` onto each
    numbered pin entry in `comp.annotations["ic_pins"]` (dicts) and `el.ic.ic_pins` (`Pin`).
    """
    if trace_result is None:
        return
    elem_pin_nets = getattr(trace_result, "element_pin_nets", None) or {}
    comp_touches = getattr(trace_result, "comp_touches", None) or {}
    traced_segs = getattr(trace_result, "traced_segments", None) or []

    for comp_idx, (el, comp) in enumerate(zip(elements, components)):
        ic_pins = comp.annotations.get("ic_pins")
        if not ic_pins:
            continue
        net_map = elem_pin_nets.get(el.id) or {}
        touches = comp_touches.get(comp_idx) or []

        for pin_obj in ic_pins:
            pnum = str(pin_obj.get("pin", ""))
            if not pin_obj.get("connected", True):
                pin_obj["net"] = "NC"
                continue
            net = net_map.get(f"pin{pnum}") or net_map.get(pnum)
            px = float(pin_obj.get("port_x", pin_obj.get("x", 0.0)))
            py = float(pin_obj.get("port_y", pin_obj.get("y", 0.0)))
            if not net and touches:
                best_t = min(
                    touches,
                    key=lambda t: math.hypot(float(getattr(t, "x", 0.0)) - px, float(getattr(t, "y", 0.0)) - py),
                )
                if math.hypot(float(getattr(best_t, "x", 0.0)) - px, float(getattr(best_t, "y", 0.0)) - py) <= 28.0:
                    net = getattr(best_t, "net_name", None)
            if not net and traced_segs:
                best_s = None
                best_d = 22.0
                for seg in traced_segs:
                    if not getattr(seg, "net_name", None):
                        continue
                    d = _point_to_segment_dist(px, py, float(seg.x1), float(seg.y1), float(seg.x2), float(seg.y2))
                    if d < best_d:
                        best_d = d
                        best_s = seg
                if best_s is not None:
                    net = best_s.net_name
            if net:
                pin_obj["net"] = str(net)

        ic = el.ensure_ic()
        if ic.ic_pins is not None and len(ic.ic_pins) == len(ic_pins):
            for el_pin, pin_obj in zip(ic.ic_pins, ic_pins):
                if "net" in pin_obj:
                    el_pin.net = pin_obj["net"]
        else:
            ic.ic_pins = [Pin.from_dict(p) for p in ic_pins]


__all__ = [
    "_NNPinCtx",
    "_apex_has_outward_wire",
    "_associate_vision_ic_pins",
    "_build_ic_pin_ports",
    "_complete_nn_pins",
    "_count_enclosed_components",
    "_dedup_nn_badges",
    "_detect_nn_pin_circular_badge",
    "_extract_leads_from_vision_ic_pins",
    "_extract_nn_pin_keypoints",
    "_extract_primary_nn_pins",
    "_finalize_nn_badge_leads",
    "_finalize_nn_plain_leads",
    "_is_triangle_like",
    "_make_nn_pin_ctx",
    "_nn_fallback_apex_dir",
    "_nn_pin_side",
    "_nn_triangle_info",
    "_number_ic_leads",
    "_ocr_missing_pin_cands",
    "_parse_nn_pin_leads",
    "_prefilter_and_snap_ic_elements",
    "_probe_circled_badge_exit_wire",
    "_reject_off_triangle_nn_pins",
    "_resolve_ic_without_valid_frame",
    "_screen_ic_element",
    "_verify_nn_pin_exit_wire",
    "bind_traced_nets_to_ic_pins",
    "enrich_ic_elements_with_pins",
    "extract_ic_pins_and_numbers",
]
