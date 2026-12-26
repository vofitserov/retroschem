"""NN-primary (class-24 ``ic_pin``) IC & op-amp pin extraction orchestrator.

Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
Rank-3 module in ``backend.recognition.ic`` (depends on ``.frame_snap``,
``.pin_binding``, ``.pin_ocr``, and ``.hybrid_pins``). Drives pin localization,
circular-badge & exit-wire verification, frame snapping, pin-number OCR, and
``enrich_ic_elements_with_pins`` directly from 26-class YOLOv11n-Pose ``ic_pin``
detections, invoking ablation-proven helpers in ``hybrid_pins`` only where NN
coverage is incomplete, and re-exporting port synthesis & traced-net binding
from ``.pin_binding``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.geometry import point_to_segment_dist as _point_to_segment_dist
from backend.common.scale import px as _spx
from backend.recognition.core.types import Element, Pin
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .frame_snap import (
    _IcGeomCache,
    _SnapCache,
    _TriInfo,
    _canonical_opamp_triangle_for_bbox,
    _estimate_side_pitches,
    _expand_frame_to_leads,
    _fit_opamp_triangle_geom_cached,
    _median_pin_pitch,
    _point_to_bbox_edge_dist,
    _point_to_triangle_edge_dist,
    _round_tri_vertices,
    _sample_circular_ring_coverage,
    _snap_ic_frame_cached,
    _strip_chromatic_red_pink,
    has_valid_ic_frame,
    resolve_opamp_apex_dir,
)
from .hybrid_pins import (
    _complete_nn_opamp_leads,
    _complete_nn_rect_ic_leads,
    _discover_opamp_exterior_digit_cands,
    _maybe_reclassify_boxed_opamp_as_ic,
)
from .pin_binding import (
    _apply_enriched_ic_pins_and_ports,
    _build_ic_pin_ports,
    bind_traced_nets_to_ic_pins,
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


def _score_badge_exit_strip(
    strip: np.ndarray,
    *,
    horizontal: bool,
    near_end: bool,
) -> Tuple[float, int]:
    """Score exiting-wire ink continuity along a 1-D strip outside a circled pin badge.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Binary ink `strip` `(h, w)` in `work_px`, `horizontal` orientation flag, and `near_end` rim-side flag.
    Outputs: `(best_score, best_index)` for the peak track with near-rim ink contact.
    """
    if horizontal:
        raw = strip.mean(axis=1)
        up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(up, dn)).mean(axis=1)
        near_slice = strip[:, max(0, strip.shape[1] - 6) :] if near_end else strip[:, : min(6, strip.shape[1])]
        near = near_slice.max(axis=1) > 0
    else:
        raw = strip.mean(axis=0)
        lf = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
        rt = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
        blend = 0.65 * raw + 0.35 * np.maximum(strip, np.maximum(lf, rt)).mean(axis=0)
        near_slice = strip[max(0, strip.shape[0] - 6) :, :] if near_end else strip[: min(6, strip.shape[0]), :]
        near = near_slice.max(axis=0) > 0
    blend = np.where(near, blend, 0.0)
    best_i = int(np.argmax(blend))
    return float(blend[best_i]), best_i


def _probe_circled_badge_exit_wire(
    ink_u8: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    preferred_sides: Sequence[str],
) -> Tuple[str, bool, float, float]:
    """Probe outward past a circled IC pin badge rim to locate a genuine exiting electrical wire.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Binary `ink_u8` `(H, W)` (`{0, 1}`), badge center `(cx, cy)` and `radius` in `work_px`, and `preferred_sides` priority list.
    Outputs: `(exit_side, connected, port_x, port_y)` clamped to `work_px` image bounds.
    """
    ih, iw = ink_u8.shape[:2]
    r_start = max(4, int(round(radius + 3.0)))
    r_end = max(r_start + 14, int(round(radius + 30.0)))
    r_port = int(round(radius + 4.5))
    lat = max(5, min(11, int(round(radius * 0.24))))
    icx, icy = int(round(cx)), int(round(cy))

    scores: Dict[str, Tuple[float, float, float]] = {}
    for side in ("L", "R", "T", "B"):
        if side in ("L", "R"):
            xa = max(0, icx - r_end) if side == "L" else min(iw, icx + r_start)
            xb = max(0, icx - r_start) if side == "L" else min(iw, icx + r_end)
            ya, yb = max(0, icy - lat), min(ih, icy + lat + 1)
            if xb - xa < 8 or yb <= ya:
                continue
            sc, best_i = _score_badge_exit_strip(ink_u8[ya:yb, xa:xb], horizontal=True, near_end=(side == "L"))
            px_s = float(max(0, icx - r_port)) if side == "L" else float(min(iw - 1, icx + r_port))
            scores[side] = (sc, px_s, float(ya + best_i))
        else:
            ya = max(0, icy - r_end) if side == "T" else min(ih, icy + r_start)
            yb = max(0, icy - r_start) if side == "T" else min(ih, icy + r_end)
            xa, xb = max(0, icx - lat), min(iw, icx + lat + 1)
            if yb - ya < 8 or xb <= xa:
                continue
            sc, best_i = _score_badge_exit_strip(ink_u8[ya:yb, xa:xb], horizontal=False, near_end=(side == "T"))
            py_s = float(max(0, icy - r_port)) if side == "T" else float(min(ih - 1, icy + r_port))
            scores[side] = (sc, float(xa + best_i), py_s)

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
    """Extract pin center, optional exit keypoint, bbox, and confidence from an NN `ic_pin` detection.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `det` dict or `VisionDetection` (`ic_pin`, class 24) in `work_px`.
    Outputs: `(pin_x, pin_y, exit_x, exit_y, bbox, conf)` in `work_px` (`exit_x`/`exit_y` are `None` if absent or `< 2` px from pin).
    """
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


def _resolve_association_geometry(
    element: Element,
    frame: Tuple[int, int, int, int],
    clean_bin: Optional[np.ndarray],
    snap_cache: Optional[_SnapCache],
) -> Tuple[
    Tuple[int, int, int, int],
    bool,
    Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
]:
    """Resolve snapped rectangular frame and optional triangle vertices for NN pin association.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `element` (`Element`), initial `frame` `(x, y, w, h)` in `work_px`, optional `clean_bin` `(H, W)`, and optional `snap_cache`.
    Outputs: `(work_frame, valid_rect_frame, tri_verts)` in `work_px` (`tri_verts` is 3 vertices for triangular op-amps/ICs, else `None`).
    """
    work_frame = tuple(int(v) for v in frame)
    ctype = element.comp_type
    valid_rect_frame = False
    if ctype == "ic" and clean_bin is not None:
        cand_snap, cand_valid = _snap_ic_frame_cached(clean_bin, work_frame, snap_cache)
        if cand_valid:
            work_frame = cand_snap
            valid_rect_frame = True

    tri_verts: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None
    is_tri_el = ctype in ("opamp", "opamp2") or (element.ic is not None and element.ic.ic_shape == "triangle")
    if is_tri_el:
        if clean_bin is not None:
            fitted = _fit_opamp_triangle_geom_cached(clean_bin, work_frame, snap_cache)
            if fitted is not None and len(fitted) >= 5 and float(fitted[4]) >= 0.40:
                tri_verts = (fitted[0], fitted[1], fitted[2])
        if tri_verts is None:
            va_c, vb_c, vap_c, _ = _canonical_opamp_triangle_for_bbox(
                work_frame,
                apex_dir=(element.ic.apex_dir if element.ic is not None else None),
                rotation=element.rotation,
            )
            tri_verts = (va_c, vb_c, vap_c)
    return work_frame, valid_rect_frame, tri_verts


def _expand_unsnapped_dip_wings(
    cands: List[Tuple[float, float, float, Any]],
    chosen_ids: Set[int],
    work_frame: Tuple[int, int, int, int],
    vision_ic_pins: Sequence[Any],
    owned_by_other: Callable[[float, float, float], bool],
) -> None:
    """Iteratively expand un-snapped badge DIP pin rows and columns along collinear wings.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Mutable `cands` list and `chosen_ids` set, `work_frame` `(x, y, w, h)` in `work_px`, `vision_ic_pins`, and `owned_by_other` predicate.
    Outputs: Mutates `cands` and `chosen_ids` in-place (up to 2 passes) to capture outer collinear DIP pins.
    """
    fx, fy, fw, fh = work_frame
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
            if owned_by_other(px, py, d_self):
                continue
            cands.append((conf, px, py, det))
            chosen_ids.add(id(det))
            added_any = True
        if not added_any:
            break


def _associate_vision_ic_pins(
    element: Element,
    frame: Tuple[int, int, int, int],
    vision_ic_pins: Optional[Sequence[Any]],
    all_ic_elements: Optional[Sequence[Element]] = None,
    *,
    clean_bin: Optional[np.ndarray] = None,
    _snap_cache: Optional[_SnapCache] = None,
) -> List[Any]:
    """Spatially associate class-24 NN `ic_pin` detections to one IC or op-amp element.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `element`, `frame` `(x, y, w, h)` in `work_px`, `vision_ic_pins`, optional sibling `all_ic_elements`, `clean_bin`, and `_snap_cache`.
    Outputs: Deduplicated list of associated `ic_pin` detections with Voronoi sibling ownership and un-snapped badge DIP wing expansion.
    """
    if not vision_ic_pins:
        return []
    work_frame, valid_rect_frame, tri_verts = _resolve_association_geometry(
        element, frame, clean_bin, _snap_cache
    )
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
        """Compute minimum distance from a candidate pin to this element's perimeter.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: Pin coordinates `(px, py)` and `cur_frame` `(x, y, w, h)` in `work_px` (plus enclosing `tri_verts`).
        Outputs: Non-negative distance in `work_px` to the nearest box or triangle edge.
        """
        d_rect = _point_to_bbox_edge_dist(px, py, cur_frame)
        if tri_verts is not None:
            d_tri = _point_to_triangle_edge_dist(px, py, tri_verts[0], tri_verts[1], tri_verts[2])
            return min(d_rect, d_tri)
        return d_rect

    def _owned_by_other(px: float, py: float, d_self: float) -> bool:
        """Check whether a candidate pin lies strictly closer to a sibling IC/op-amp bbox.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: Pin coordinates `(px, py)` and `d_self` perimeter distance in `work_px` (using enclosing `other_bboxes`).
        Outputs: `True` if any sibling bbox edge is closer than `d_self - 2.0` px, else `False`.
        """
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
        if d_self > max_perim_dist or _owned_by_other(px, py, d_self):
            continue
        cands.append((conf, px, py, det))
        chosen_ids.add(id(det))

    if element.comp_type == "ic" and (not valid_rect_frame) and len(cands) >= 2:
        _expand_unsnapped_dip_wings(cands, chosen_ids, work_frame, vision_ic_pins, _owned_by_other)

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
    """Detect whether an NN `ic_pin` detection encloses a circled pin-number badge.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Grayscale `gray` and `clean_bin` `(H, W)`, pin `(px, py)`, detection `ibbox` `(x, y, w, h)` in `work_px`, and optional `forced_radius`.
    Outputs: `(is_badge, outer_radius, masked_interior_crop)` confirming 4-quadrant rim coverage and a bright un-filled interior.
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


def _best_exit_line(
    ink_u8: np.ndarray,
    is_horiz: bool,
    par_lo: int,
    par_hi: int,
    perp_center: int,
    perp_half: int,
    min_ratio: float = 0.45,
) -> Optional[int]:
    """Find the peak perpendicular wire coordinate along an outward binary ink strip.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Binary `ink_u8` `(H, W)`, `is_horiz` axis flag, parallel span `[par_lo, par_hi)`, `perp_center`, `perp_half` in `work_px`, and `min_ratio`.
    Outputs: Integer perpendicular coordinate in `work_px` if peak mean coverage `>= min_ratio`, otherwise `None`.
    """
    work = ink_u8 if is_horiz else ink_u8.T
    h_w, w_w = work.shape[:2]
    xa, xb = max(0, par_lo), min(w_w, par_hi)
    ya, yb = max(0, perp_center - perp_half), min(h_w, perp_center + perp_half + 1)
    if xb - xa < 5 or yb <= ya:
        return None
    ratios = work[ya:yb, xa:xb].mean(axis=1)
    bi = int(np.argmax(ratios))
    return (ya + bi) if float(ratios[bi]) >= min_ratio else None


def _verify_nn_pin_exit_wire(
    ink_u8: np.ndarray,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
    side: str,
    badge_radius: float,
) -> Tuple[bool, float, float]:
    """Verify exiting wire ink beyond an NN `ic_pin` location or `exit` keypoint along `side`.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Binary `ink_u8` `(H, W)`, pin `(px, py)`, optional exit `(ex, ey)`, `side` (`"L"|"R"|"T"|"B"`), and `badge_radius` in `work_px`.
    Outputs: `(connected, port_x, port_y)` clamped to `work_px` image bounds.
    """
    ih, iw = ink_u8.shape[:2]
    is_horiz = side in ("L", "R")
    dx_out = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
    dy_out = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)

    if badge_radius > 0.0:
        if ex is not None and ey is not None:
            ix_e = max(0, min(iw - 1, int(round(ex))))
            iy_e = max(0, min(ih - 1, int(round(ey))))
            win = ink_u8[max(0, iy_e - 3) : min(ih, iy_e + 4), max(0, ix_e - 3) : min(iw, ix_e + 4)]
            if win.size > 0 and int(win.sum()) >= 2:
                par_e, perp_e = (ix_e, iy_e) if is_horiz else (iy_e, ix_e)
                par_lo, par_hi = (par_e - 14, par_e + 1) if side in ("L", "T") else (par_e, par_e + 15)
                hit = _best_exit_line(ink_u8, is_horiz, par_lo, par_hi, perp_e, 5)
                if hit is not None:
                    return (True, float(ix_e), float(hit)) if is_horiz else (True, float(hit), float(iy_e))
        _, conn, wpx, wpy = _probe_circled_badge_exit_wire(ink_u8, px, py, badge_radius, [side])
        if conn:
            return True, wpx, wpy
        nom_off = badge_radius + 5.0
        fx = float(ex) if ex is not None else (px + dx_out * nom_off)
        fy = float(ey) if ey is not None else (py + dy_out * nom_off)
        return False, max(0.0, min(float(iw - 1), fx)), max(0.0, min(float(ih - 1), fy))

    base_x = float(ex) if ex is not None else (px + dx_out * 6.0)
    base_y = float(ey) if ey is not None else (py + dy_out * 6.0)
    p_par, b_par, b_perp, d_par, limit = (
        (px, base_x, base_y, dx_out, float(iw - 1))
        if is_horiz
        else (py, base_y, base_x, dy_out, float(ih - 1))
    )
    s_par = int(round(p_par + d_par * 3.0))
    e_par = int(round(p_par + d_par * 18.0))
    hit = _best_exit_line(ink_u8, is_horiz, min(s_par, e_par), max(s_par, e_par) + 1, int(round(b_perp)), 6)
    if hit is not None:
        port_par = max(0.0, min(limit, b_par if abs(b_par - p_par) >= 4.0 else (p_par + d_par * 8.0)))
        return (True, port_par, float(hit)) if is_horiz else (True, float(hit), port_par)

    return (
        False,
        max(0.0, min(float(iw - 1), base_x)),
        max(0.0, min(float(ih - 1), base_y)),
    )


@dataclass
class _NNPinCtx:
    """Shared per-element context for NN `ic_pin` lead extraction in `work_px`.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Attributes: Holds `gray`, `clean_bin`, `ink_u8`, target `element`, `max_p`, image dims
    `(ih, iw)`, `work_frame` (`fx0, fy0, fw, fh`), `valid_rect_frame`, and optional `geom_cache`.
    """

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
    geom_cache: Optional[_SnapCache] = None
    tri_info: Optional[_TriInfo] = None

    @property
    def fx1(self) -> int:
        """Return right-edge x coordinate (`fx0 + fw`) of `work_frame`.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: `self` (`_NNPinCtx`).
        Outputs: Right edge x coordinate in `work_px`.
        """
        return self.fx0 + self.fw

    @property
    def fy1(self) -> int:
        """Return bottom-edge y coordinate (`fy0 + fh`) of `work_frame`.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: `self` (`_NNPinCtx`).
        Outputs: Bottom edge y coordinate in `work_px`.
        """
        return self.fy0 + self.fh

    @property
    def fcx(self) -> float:
        """Return horizontal center (`fx0 + 0.5 * fw`) of `work_frame`.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: `self` (`_NNPinCtx`).
        Outputs: Horizontal center x coordinate in `work_px`.
        """
        return self.fx0 + 0.5 * self.fw

    @property
    def fcy(self) -> float:
        """Return vertical center (`fy0 + 0.5 * fh`) of `work_frame`.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: `self` (`_NNPinCtx`).
        Outputs: Vertical center y coordinate in `work_px`.
        """
        return self.fy0 + 0.5 * self.fh


def _is_triangle_like(element: Element) -> bool:
    """Return `True` when an element is an op-amp or a triangular-shape IC.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `element` (`Element`).
    Outputs: `True` if `comp_type` is `"opamp"`/`"opamp2"` or `ic.ic_shape == "triangle"`, else `False`.
    """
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
    """Build `_NNPinCtx` for one IC/op-amp, adopting snapped DIP frames only when walls validate.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Grayscale `gray`, `clean_bin` `(H, W)`, `element`, `frame` `(x, y, w, h)` in `work_px`, `snap_bbox` flag, and optional `snap_cache`.
    Outputs: Initialized `_NNPinCtx` instance with resolved `work_frame` and `valid_rect_frame`.
    """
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
    tri_info: Optional[_TriInfo] = None
    if _is_triangle_like(element):
        fitted = _fit_opamp_triangle_geom_cached(clean_bin, work_frame, snap_cache)
        if fitted is not None and len(fitted) >= 4 and (len(fitted) < 5 or float(fitted[4]) >= 0.40):
            tri_info = (fitted[0], fitted[1], fitted[2], fitted[3])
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
        geom_cache=snap_cache,
        tri_info=tri_info,
    )


def _reconcile_triangle_pin_side(
    px: float,
    py: float,
    cur_side: str,
    tri_info: _TriInfo,
    badge_r: float = 0.0,
) -> str:
    """Reconcile a triangular op-amp pin's cardinal side against the fitted triangle edges.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Pin `(px, py)` in `work_px`, initial `cur_side` (`"L"|"R"|"T"|"B"`), fitted `tri_info`, and optional `badge_r` in `work_px`.
    Outputs: Reconciled side character (`"L"`, `"R"`, `"T"`, or `"B"`), guarding genuine apex pins while correcting slanted-edge exit-vector drift.
    """
    va, vb, vapex, apex_dir = tri_info
    if apex_dir in ("R", "L"):
        v_lo, v_hi = (va, vb) if va[1] <= vb[1] else (vb, va)
        base_sd = "L" if apex_dir == "R" else "R"
        apex_sd = apex_dir
        edges: Tuple[Tuple[str, Tuple[float, float], Tuple[float, float]], ...] = (
            (base_sd, v_lo, v_hi),
            ("T", v_lo, vapex),
            ("B", v_hi, vapex),
        )
        tri_base = max(1.0, abs(v_hi[1] - v_lo[1]))
        tri_alt = max(1.0, abs(vapex[0] - 0.5 * (v_lo[0] + v_hi[0])))
    else:
        v_lo, v_hi = (va, vb) if va[0] <= vb[0] else (vb, va)
        base_sd = "T" if apex_dir == "D" else "B"
        apex_sd = "B" if apex_dir == "D" else "T"
        edges = (
            (base_sd, v_lo, v_hi),
            ("L", v_lo, vapex),
            ("R", v_hi, vapex),
        )
        tri_base = max(1.0, abs(v_hi[0] - v_lo[0]))
        tri_alt = max(1.0, abs(vapex[1] - 0.5 * (v_lo[1] + v_hi[1])))

    d_apex = math.hypot(px - vapex[0], py - vapex[1])
    apex_guard = max(20.0, min(40.0, 0.16 * tri_alt)) + badge_r
    if cur_side == apex_sd and d_apex <= apex_guard:
        return cur_side

    edge_dists = sorted(
        (
            (_point_to_segment_dist(px, py, a[0], a[1], b[0], b[1]), sd)
            for sd, a, b in edges
        ),
        key=lambda it: it[0],
    )
    d_best, best_sd = edge_dists[0]
    d_second = edge_dists[1][0]
    if best_sd == cur_side:
        return cur_side

    dist_by_sd = {sd: d for d, sd in edge_dists}
    d_cur = d_apex if cur_side == apex_sd else dist_by_sd.get(cur_side, d_apex)
    tri_min = max(24.0, min(tri_base, tri_alt))
    max_edge_d = max(18.0, min(36.0, 0.16 * tri_min)) + badge_r
    min_margin = min(20.0, max(10.0, 0.08 * tri_min))
    if d_best <= max_edge_d and (d_cur - d_best) >= min_margin and (d_second - d_best) >= 6.0:
        return best_sd
    return cur_side


def _reconcile_triangle_pin_sides(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    tri_info: _TriInfo,
    final_frame: Tuple[int, int, int, int],
) -> None:
    """Reconcile any remaining mismatched lead sides against `tri_info` and refresh exit ports and `rel_pos`.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), mutable `parsed` lead dicts, resolved `tri_info`, and `final_frame` `(x, y, w, h)` in `work_px`.
    Outputs: Mutates `parsed` in-place whenever a lead's side changes (e.g. canonical-triangle fallback).
    """
    ffx, ffy, ffw, ffh = final_frame
    for ld in parsed:
        lx, ly = float(ld["x"]), float(ld["y"])
        old_sd = str(ld["side"])
        badge_r = float(ld.get("badge_radius", 0.0) or 0.0)
        new_sd = _reconcile_triangle_pin_side(lx, ly, old_sd, tri_info, badge_r)
        if new_sd == old_sd:
            continue
        ld["side"] = new_sd
        conn, port_x, port_y = _verify_nn_pin_exit_wire(ctx.ink_u8, lx, ly, None, None, new_sd, badge_r)
        ld["connected"] = bool(conn)
        ld["port_x"] = round(float(port_x), 1)
        ld["port_y"] = round(float(port_y), 1)
        if new_sd in ("T", "B"):
            ld["rel_pos"] = round(max(0.0, min(1.0, (lx - ffx) / max(1.0, float(ffw)))), 4)
        else:
            ld["rel_pos"] = round(max(0.0, min(1.0, (ly - ffy) / max(1.0, float(ffh)))), 4)


def _nn_pin_side(
    ctx: _NNPinCtx,
    px: float,
    py: float,
    ex: Optional[float],
    ey: Optional[float],
) -> str:
    """Infer cardinal pin side (`"L"|"R"|"T"|"B"`) from the NN exit vector or frame center offset.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), pin `(px, py)`, and optional exit keypoint `(ex, ey)` in `work_px`.
    Outputs: Side character `"L"`, `"R"`, `"T"`, or `"B"`.
    """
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
    """Convert associated NN `ic_pin` detections into parsed lead dicts and raw crop metadata.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`) and associated `ic_pin` detections `assoc_pins` in `work_px`.
    Outputs: `(parsed_leads, raw_meta)` with side assignment, badge detection, exit-wire verification, and inward wall snapping on valid rect frames.
    """
    fx0, fy0, fx1, fy1, fw, fh = ctx.fx0, ctx.fy0, ctx.fx1, ctx.fy1, ctx.fw, ctx.fh
    ink_u8 = ctx.ink_u8
    is_tri_el_init = _is_triangle_like(ctx.element)
    parsed: List[Dict[str, Any]] = []
    raw_meta: List[Tuple[float, float, Optional[float], Optional[float], Tuple[int, int, int, int], Optional[np.ndarray]]] = []

    for det in assoc_pins:
        px, py, ex, ey, ibbox, conf = _extract_nn_pin_keypoints(det)
        raw_side = _nn_pin_side(ctx, px, py, ex, ey)

        is_badge, badge_r, badge_crop = _detect_nn_pin_circular_badge(ctx.gray, ctx.clean_bin, px, py, ibbox)
        side = raw_side
        ex_eff, ey_eff = ex, ey
        if ctx.tri_info is not None:
            side = _reconcile_triangle_pin_side(
                px, py, raw_side, ctx.tri_info, badge_r if is_badge else 0.0
            )
            if side != raw_side:
                ex_eff, ey_eff = None, None
        connected, port_x, port_y = _verify_nn_pin_exit_wire(
            ink_u8, px, py, ex_eff, ey_eff, side, badge_r if is_badge else 0.0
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
        raw_meta.append((px, py, ex_eff, ey_eff, ibbox, badge_crop))
    return parsed, raw_meta


def _dedup_nn_badges(parsed: List[Dict[str, Any]], med_r: float) -> List[Dict[str, Any]]:
    """Deduplicate overlapping circular badge leads within `1.28 * med_r`, keeping strongest evidence.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `parsed` lead dicts (`x, y` in `work_px`) and median badge radius `med_r` in `work_px`.
    Outputs: Deduplicated list of badge lead dicts prioritized by `(connected, ocr_pin, nn_conf)`.
    """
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
    """Batch-OCR circular-masked badge interiors and deduplicate overlapping badge leads.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), mutable `parsed` lead dicts, `raw_meta` tuples with badge crops, and `med_r` radius in `work_px`.
    Outputs: Deduplicated badge lead list with OCR-recognized `ocr_pin`/`pin`/`source="nn_ocr"` populated.
    """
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
    """Clear isolated spurious badge radii and suppress near-duplicate plain NN leads.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), mutable `parsed` lead dicts, and parallel `raw_meta` tuples in `work_px`.
    Outputs: Deduplicated plain lead list with plain exit wires re-verified wherever `badge_radius` was stripped.
    """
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


def _annotate_opamp_triangle(element: Element, tri_info: _TriInfo) -> None:
    """Record fitted op-amp triangle shape, apex direction, and vertices on `element`.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `element` (`Element`) and `tri_info` `(va, vb, vapex, apex_dir)` in `work_px`.
    Outputs: Mutates `element.ic` (`ic_shape`, `apex_dir`, `tri_vertices`) and `element.vector_evidence` in-place.
    """
    va_t, vb_t, vapex_t, apex_dir_t = tri_info
    ic = element.ensure_ic()
    ic.ic_shape = "triangle"
    ic.apex_dir = apex_dir_t
    ic.tri_vertices = _round_tri_vertices(va_t, vb_t, vapex_t)
    element.vector_evidence["ic_shape"] = "triangle"
    element.vector_evidence["apex_dir"] = apex_dir_t


def _nn_fallback_apex_dir(
    element: Element,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> str:
    """Infer fallback op-amp apex direction from metadata, pose keypoints, lead sides, or rotation.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `element` (`Element`), `parsed` lead dicts, and `final_frame` `(x, y, w, h)` in `work_px`.
    Outputs: Canonical apex direction string `"R"`, `"L"`, `"U"`, or `"D"`.
    """
    s_cnt = {"L": 0, "R": 0, "T": 0, "B": 0}
    for ld in parsed:
        s_cnt[ld["side"]] += 1
    return resolve_opamp_apex_dir(
        explicit=(element.ic.apex_dir if element.ic is not None else None),
        keypoints=element.pins or (),
        frame_size=(final_frame[2], final_frame[3]),
        side_counts=s_cnt,
        rotation=element.rotation or "R0",
    )


def _nn_triangle_info(
    ctx: _NNPinCtx,
    parsed: Sequence[Dict[str, Any]],
    final_frame: Tuple[int, int, int, int],
) -> _TriInfo:
    """Resolve fitted triangle geometry for `final_frame`, falling back to a canonical triangle.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), `parsed` lead dicts, and `final_frame` `(x, y, w, h)` in `work_px`.
    Outputs: `_TriInfo` tuple `(va, vb, vapex, apex_dir)` in `work_px`.
    """
    fitted = _fit_opamp_triangle_geom_cached(ctx.clean_bin, final_frame, ctx.geom_cache)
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
    """Check whether a genuine wire exits outward directly beyond a triangle apex.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), apex vertex `vapex_g` `(x, y)` in `work_px`, `ap_g` (`"R"|"L"|"U"|"D"`), and `tri_span_max` in `work_px`.
    Outputs: `True` if an outward wire strip meets `min_ratio=0.65`, else `False`.
    """
    is_horiz = ap_g in ("R", "L")
    par_c, perp_c = (vapex_g[0], vapex_g[1]) if is_horiz else (vapex_g[1], vapex_g[0])
    probe_ap = max(10, min(20, int(round(tri_span_max * 0.16))))
    par_i = int(round(par_c))
    par_lo, par_hi = (par_i + 2, par_i + probe_ap) if ap_g in ("R", "D") else (par_i - probe_ap, par_i - 2)
    return _best_exit_line(ctx.ink_u8, is_horiz, par_lo, par_hi, int(round(perp_c)), 12, min_ratio=0.65) is not None


def _reject_off_triangle_nn_pins(
    ctx: _NNPinCtx,
    parsed: List[Dict[str, Any]],
    tri_info: _TriInfo,
    final_frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """Drop deep-interior stroke phantoms and un-wired/far apex-side pins on plain triangular ICs.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `ctx` (`_NNPinCtx`), `parsed` lead dicts, `tri_info`, and `final_frame` `(x, y, w, h)` in `work_px`.
    Outputs: Filtered lead list (or original `parsed` if `< 2` remain; ablation-proven essential for eval20 `ic_pos_r` and `ic_net_acc`).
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
    """Extract and finalize NN-native IC/op-amp leads from associated class-24 `ic_pin` detections.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Grayscale `gray`, `clean_bin` `(H, W)`, `element`, `frame` `(x, y, w, h)`, `assoc_pins` in `work_px`, `snap_bbox`, and optional `snap_cache`.
    Outputs: `(final_frame, parsed_leads, tri_info, has_badges)` in `work_px`, or `None` if `< 2` usable leads exist.
    """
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
        if tri_info is not None:
            _reconcile_triangle_pin_sides(ctx, parsed, tri_info, final_frame)
            if not has_badges:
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
    """Run primary NN `ic_pin` association, lead extraction, and IC metadata tagging for one element.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, `element`, `bbox` `(x, y, w, h)` in `work_px`, `vision_ic_pins`, `snap_bbox`, `pins_preassociated`, and `snap_cache`.
    Outputs: `(frame, leads, tri_info, used_circled_badges)` in `work_px` (mutating `element.ic` metadata), or `None` if `< 2` usable pins.
    """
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
        _annotate_opamp_triangle(element, tri_info)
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
    *,
    geom_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]]]:
    """Dispatch ablation-proven hybrid perimeter completion per IC kind while keeping NN pins authoritative.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, `element`, `frame`, `leads`, `tri_info`, `used_circled_badges`, OCR `tokens` in `work_px`, and `geom_cache`.
    Outputs: `(frame, leads)` tuple (mutating `leads` in-place for plain rectangular DIPs or returning updated list for plain op-amps).
    """
    ctype = element.comp_type
    is_triangle_shape = element.ic is not None and element.ic.ic_shape == "triangle"
    if ctype == "ic" and not used_circled_badges and not is_triangle_shape:
        _complete_nn_rect_ic_leads(gray, clean_bin, frame, leads, tokens)
    elif ctype in ("opamp", "opamp2") and not used_circled_badges:
        leads = _complete_nn_opamp_leads(clean_bin, frame, leads, tri_info, geom_cache=geom_cache)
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
    """Run targeted strip OCR or exterior-glyph CRNN for IC/op-amp sides still missing pin numbers.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, `element`, `leads`, `frame` `(x, y, w, h)`, optional `tri_info` in `work_px`, and `max_p_tok` cap.
    Outputs: List of `(pin_int, gx, gy)` pin-digit candidates in `work_px`.
    """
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
    """Assign pin numbers and DC voltages to extracted IC/op-amp leads and sort by pin order.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, `element`, `frame`, `leads`, OCR `tokens`, `tri_info` in `work_px`, `used_nn_pins`, and `used_circled_badges`.
    Outputs: Numbered, deduplicated, and sorted `leads` list (matching OCR/CRNN digits, fitting DIP sequences, and assigning fallback ordinals).
    """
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
    """Extract snapped frame and numbered perimeter `Pin` entries for one IC or multi-pin op-amp.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Grayscale `gray`, `binary` `(H, W)`, `element`, optional `ocr_tokens`, `snap_bbox`, `bgr`, `vision_ic_pins` in `work_px`, and internal caches.
    Outputs: `(snapped_bbox, ic_pins_list)` in `work_px` using class-24 NN detections as primary source (returns empty pins when `< 2` NN pins associate).
    """
    ctype = element.comp_type
    bx, by, bw, bh = [int(v) for v in element.bbox]
    bbox = (bx, by, bw, bh)
    tokens = list(ocr_tokens or [])
    clean_bin = _clean_bin if _clean_bin is not None else _strip_chromatic_red_pink(binary, bgr)

    geom_cache: _SnapCache = _snap_cache if _snap_cache is not None else _IcGeomCache()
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
            snap_cache=geom_cache,
        )
    used_nn_pins = nn_res is not None

    if nn_res is not None:
        frame, leads, tri_info, used_circled_badges = nn_res
        frame, leads = _complete_nn_pins(
            gray, clean_bin, element, frame, leads, tri_info, used_circled_badges, tokens, geom_cache=geom_cache
        )
    elif ctype == "ic":
        frame = _snap_ic_frame_cached(clean_bin, bbox, geom_cache)[0] if snap_bbox else bbox
        return frame, []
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
    """Count non-IC, non-GND elements centered strictly inside a 6 px-inset bounding box.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `elements` sequence, excluded `idx`, and box `(x, y, w, h)` in `work_px`.
    Outputs: Integer count of enclosed non-IC, non-GND elements.
    """
    return sum(
        1
        for j, other in enumerate(elements)
        if j != idx
        and other.comp_type not in ("ic", "gnd")
        and (x + 6) <= other.cx <= (x + w - 6)
        and (y + 6) <= other.cy <= (y + h - 6)
    )


def _resolve_ic_without_valid_frame(
    el: Element,
    sbw: int,
    sbh: int,
    has_nn_ic_pins: Any,
    has_interior_ic_tok: bool,
) -> str:
    """Choose whether to keep, drop, or snap an `ic` element whose snapped frame lacks valid ink walls.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `el` (`Element`), snapped dims `(sbw, sbh)` in `work_px`, `has_nn_ic_pins` flag/callable, and `has_interior_ic_tok` flag.
    Outputs: Action string `"keep"`, `"drop"`, or `"snap"`.
    """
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
    """Validate one `ic` element against false-positive gates and snap its bbox onto ink walls.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, `elements`, index `idx`, `el`, `ocr_tokens`, `vision_ic_pins`, `ic_pool_all` in `work_px`, and caches.
    Outputs: Returns `True` if `el` should be dropped as a false positive, else updates `el.bbox`/`cx`/`cy` in-place and returns `False`.
    """
    cache = assoc_cache if assoc_cache is not None else {}

    def _has_nn_ic_pins() -> bool:
        """Lazily associate and cache NN `ic_pin` detections for `el` and check count `>= 2`.

        Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
        Inputs: Closure over `el`, `vision_ic_pins`, `ic_pool_all`, `clean_bin`, `snap_cache`, and `cache`.
        Outputs: `True` when at least 2 class-24 `ic_pin` detections associate to `el`, else `False`.
        """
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
        action = _resolve_ic_without_valid_frame(el, sbw, sbh, _has_nn_ic_pins, has_interior_ic_tok)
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
    """Reclassify boxed op-amps, screen false-positive ICs, and snap valid IC frames in-place.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: `gray`, `clean_bin` `(H, W)`, mutable `elements` list, `ocr_tokens`, `vision_ic_pins` in `work_px`, and optional caches.
    Outputs: Mutates `elements` in-place (reclassifying boxed op-amps, snapping IC bboxes, and popping dropped false-positive ICs).
    """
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


def enrich_ic_elements_with_pins(
    gray: np.ndarray,
    binary: np.ndarray,
    elements: List[Element],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    *,
    bgr: Optional[np.ndarray] = None,
    vision_ic_pins: Optional[Sequence[Any]] = None,
) -> int:
    """Enrich every `ic` and multi-pin `opamp`/`opamp2` element in-place with frames, pins, and wire ports.

    Stage: Stage 3 (IC Pins — NN-Primary Pin Extraction).
    Inputs: Grayscale `gray`, `binary` `(H, W)`, mutable `elements`, optional `ocr_tokens`, `bgr`, and `vision_ic_pins` in `work_px`.
    Outputs: Mutates `elements` in-place (`bbox`, `ic.ic_pins`, `ic.ic_pin_source`, `ic.pin_count`, `pins`, dropping weak 2-pin false ICs); returns enriched element count.
    """
    clean_bin = _strip_chromatic_red_pink(binary, bgr)
    snap_cache: _IcGeomCache = _IcGeomCache()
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

        _apply_enriched_ic_pins_and_ports(el, frame, pins, gray.shape)
        enriched += 1

    if post_drop_ids:
        elements[:] = [el for el in elements if id(el) not in post_drop_ids]

    return enriched


__all__ = [
    "_NNPinCtx",
    "_annotate_opamp_triangle",
    "_apex_has_outward_wire",
    "_associate_vision_ic_pins",
    "_best_exit_line",
    "_build_ic_pin_ports",
    "_complete_nn_pins",
    "_count_enclosed_components",
    "_dedup_nn_badges",
    "_detect_nn_pin_circular_badge",
    "_expand_unsnapped_dip_wings",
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
    "_reconcile_triangle_pin_side",
    "_reconcile_triangle_pin_sides",
    "_reject_off_triangle_nn_pins",
    "_resolve_association_geometry",
    "_resolve_ic_without_valid_frame",
    "_score_badge_exit_strip",
    "_screen_ic_element",
    "_verify_nn_pin_exit_wire",
    "bind_traced_nets_to_ic_pins",
    "enrich_ic_elements_with_pins",
    "extract_ic_pins_and_numbers",
]
