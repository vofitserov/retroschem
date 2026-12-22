"""
Hybrid Vision + Vector + OCR fusion module for RetroSchem.

Fuses offline YOLOv11n-pose detections (symbols, pixel-accurate pin keypoints,
wire junctions, and insulated 4-way wire crossings) with VectorGraph geometry and
pixel-level verifiers into a single unified set of `DetectedElement`s +
high-precision junctions & crossings for deterministic wire graph tracing
(`backend/vector_decomp/graph_tracer.py`). Post-OCR borderline class
reconciliation (`_reconcile_borderline_classes_with_ocr`) is used by the
large-sheet pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.vector_decomp.diode_verifier import (
    detect_diagonal_bridge_diodes,
    reconcile_diodes_and_polcaps_pixel,
    sync_diode_zener_rotation,
)
from backend.vector_decomp.ocr_annotator import classify_text_token
from backend.vector_decomp.schema import (
    DetectedElement,
    VectorGraph,
)
from backend.vision_model.polarity_tta import part_number_overrides_polarity
from backend.vision_model.schema import VisionDetection, VisionResult
import logging

_log = logging.getLogger(__name__)

BBox = Tuple[int, int, int, int]

TYPE_FAMILY: Dict[str, str] = {
    "res": "res",
    "varres": "res",
    "cap": "cap",
    "polcap": "cap",
    "varcap": "cap",
    "ind": "mag",
    "crystal": "crystal",
    "antenna": "antenna",
    "diode": "diode",
    "zener": "diode",
    "npn": "transistor",
    "pnp": "transistor",
    "njf": "transistor",
    "pjf": "transistor",
    "nmos": "transistor",
    "pmos": "transistor",
    "opamp": "ic",
    "opamp2": "ic",
    "ic": "ic",
    "voltage": "source",
    "current": "source",
    "gnd": "gnd",
}


_DIODE_TYPES: Set[str] = {"diode", "zener"}


@dataclass
class GeometryFusionResult:
    """Geometry-only output of Layer 3 (Components + Dot/T Junctions + Plain Crossings)."""

    elements: List[DetectedElement]
    junctions: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    dot_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    t_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    crossings: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    vision_active: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Geometry & Matching Helpers
# ---------------------------------------------------------------------------

def _family_of(comp_type: str) -> str:
    return TYPE_FAMILY.get(comp_type, comp_type)


def _bbox_metrics(b1: BBox, b2: BBox) -> Tuple[float, float, float]:
    """Return (iou, min_area_containment, center_distance) between two (x, y, w, h) bboxes."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    inter = float(max(0, ix1 - ix0) * max(0, iy1 - iy0))
    a1 = float(max(1, w1 * h1))
    a2 = float(max(1, w2 * h2))
    iou = inter / max(1.0, a1 + a2 - inter)
    contain = inter / max(1.0, min(a1, a2))
    c1x, c1y = x1 + 0.5 * w1, y1 + 0.5 * h1
    c2x, c2y = x2 + 0.5 * w2, y2 + 0.5 * h2
    cdist = math.hypot(c1x - c2x, c1y - c2y)
    return iou, contain, cdist


# ---------------------------------------------------------------------------
# Vision Detection Filtering, Cross-Class NMS & Conversion
# ---------------------------------------------------------------------------

def _filter_and_dedup_vision_detections(
    detections: Sequence[VisionDetection],
    vg: VectorGraph,
    vision_conf_thresh: float,
) -> List[Tuple[VisionDetection, Optional[Tuple[str, float]]]]:
    """
    Filter low-confidence vision detections and resolve overlapping
    multi-class predictions on the same symbol (recording runner-up alt class for OCR).
    """
    filtered: List[VisionDetection] = []
    ext_port_dets: List[VisionDetection] = [d for d in detections if d.comp_type == "ext_port"]
    for det in detections:
        # External ports (class 23) are fused separately with deterministic terminal-post
        # & boundary-wire detection + pin-number OCR in `detect_external_edge_ports()`.
        if det.comp_type == "ext_port":
            continue
        thr = vision_conf_thresh
        if det.comp_type in ("gnd", "antenna"):
            thr = max(vision_conf_thresh + 0.08, 0.36)
        elif det.comp_type == "ic":
            # Real DIP/SIP ICs score >= 0.75 on hi-res scans (and 0.41..0.48 on low-DPI dense overviews);
            # rejecting weak <0.45 compact boxes prevents 3D-package/wire-loop FPs, while elongated
            # DIP strips (>=3:1 aspect) or dense sheets allow >=0.40.
            bw_i, bh_i = int(det.bbox[2]), int(det.bbox[3])
            is_elongated_dip = max(bw_i, bh_i) >= 120 and max(bw_i, bh_i) >= 3.0 * max(1, min(bw_i, bh_i))
            thr = max(vision_conf_thresh + 0.12, 0.40) if (vg.is_dense_sheet or is_elongated_dip) else max(vision_conf_thresh + 0.17, 0.45)
            if max(bw_i, bh_i) < 56 and abs(bw_i - bh_i) <= 14 and det.confidence < 0.85:
                continue
        if det.confidence < thr:
            continue
        # Reject low-conf circular voltage/transistor FPs directly overlapped by a stronger YOLO ext_port
        if det.comp_type in ("voltage", "npn", "pnp", "njf", "pjf") and det.confidence < 0.55:
            if any(
                ep.confidence >= max(0.45, det.confidence + 0.10)
                and math.hypot(det.cx - ep.cx, det.cy - ep.cy) <= max(14.0, 0.65 * max(ep.bbox[2], ep.bbox[3]))
                for ep in ext_port_dets
            ):
                continue
        filtered.append(det)

    # Unify any co-linear wide DIP IC box fragments (e.g. left/right halves of a 16-pin DIP)
    from backend.vision_model.tiler import merge_collinear_ic_detections

    filtered = merge_collinear_ic_detections(filtered, 0, 0)

    # Sort descending by confidence; prioritize wide ICs (NOT low-conf crystals!)
    filtered.sort(
        key=lambda d: (
            1 if (d.comp_type == "ic" and d.confidence >= 0.35) else 0,
            d.confidence,
        ),
        reverse=True,
    )

    kept: List[VisionDetection] = []
    alt_class: List[Optional[Tuple[str, float]]] = []
    _xtal_sub_types = frozenset({"cap", "polcap", "opamp", "opamp2", "ind"})

    for det in filtered:
        suppressed = False
        evict_indices: List[int] = []
        dfam = _family_of(det.comp_type)
        d_area = float(max(1, det.bbox[2] * det.bbox[3]))
        for idx, prev in enumerate(kept):
            iou, contain, cdist = _bbox_metrics(det.bbox, prev.bbox)
            pfam = _family_of(prev.comp_type)
            p_area = float(max(1, prev.bbox[2] * prev.bbox[3]))

            # Confident IC absorbs overlapping lower-conf false-positive crystal
            if (
                prev.comp_type == "ic"
                and prev.confidence >= 0.35
                and det.comp_type == "crystal"
                and det.confidence < prev.confidence
                and (contain >= 0.45 or iou >= 0.25)
            ):
                suppressed = True
                break

            # Higher-conf crystal (2-pin/3-pin ceramic filter) suppresses overlapping cap/polcap/opamp/ind
            if (
                prev.comp_type == "crystal"
                and prev.confidence >= 0.28
                and det.comp_type in _xtal_sub_types
                and (iou >= 0.22 or contain >= 0.55)
            ):
                suppressed = True
                break

            # Confident crystal that strictly encloses a much smaller plate-cap sub-box (e.g. Z101 10.7MM
            # enclosing `c2`!) evicts the sub-box; same-size higher-conf cap/polcap suppresses false crystal!
            if (
                det.comp_type == "crystal"
                and det.confidence >= 0.28
                and prev.comp_type in _xtal_sub_types
            ):
                if p_area <= 0.55 * d_area and contain >= 0.65 and det.confidence >= prev.confidence - 0.35:
                    evict_indices.append(idx)
                    continue
                if prev.comp_type in ("cap", "polcap") and p_area > 0.55 * d_area and (iou >= 0.45 or contain >= 0.68):
                    suppressed = True
                    break

            same_fam = dfam == pfam
            max_dim = float(max(det.bbox[2], det.bbox[3], prev.bbox[2], prev.bbox[3], 1))
            if same_fam:
                is_cap_pair = det.comp_type in ("cap", "polcap") and prev.comp_type in ("cap", "polcap")
                dup_same = (
                    (iou >= 0.32 or contain >= 0.58 or cdist <= 0.38 * max_dim)
                    if is_cap_pair
                    else (iou >= 0.45 or contain >= 0.68 or cdist <= 0.32 * max_dim)
                )
                if dup_same:
                    if det.comp_type != prev.comp_type and alt_class[idx] is None:
                        alt_class[idx] = (det.comp_type, float(det.confidence))
                    suppressed = True
                    break

            if (not same_fam):
                # Preserve genuine parallel components of distinct families (e.g. parallel RC `R53 || C100`)
                # when both detections have strong confidence; only suppress near-identical duplicate boxes.
                if det.confidence >= 0.58:
                    dup_cross = (iou >= 0.80 and cdist <= 0.18 * max_dim)
                else:
                    dup_cross = (iou >= 0.58 or (contain >= 0.78 and cdist <= 0.30 * max_dim))
                if dup_cross:
                    if alt_class[idx] is None:
                        alt_class[idx] = (det.comp_type, float(det.confidence))
                    suppressed = True
                    break

        if not suppressed:
            if evict_indices:
                for e_idx in reversed(evict_indices):
                    kept.pop(e_idx)
                    alt_class.pop(e_idx)
            kept.append(det)
            alt_class.append(None)

    return list(zip(kept, alt_class))


_IND_TAP_MIN_CONF: float = 0.30


def compute_ind_tap_geometry(
    rotation: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    tap_xy: Tuple[float, float],
) -> Dict[str, Any]:
    """
    Compute fractional axial position `t` along `p0 -> p1`, signed lateral offset
    along the canonical right-hand-rule bulge normal `b = (u_y, -u_x)`, local R0
    exit side (`"R"` = bulge side `dx=48`, `"L"` = spine side `dx=-16`), and
    world exit side (`"L"|"R"|"T"|"B"`) across all 4 rigid rotations (`R0/R90/R180/R270`).
    """
    from backend.vintage_library import transform_point, transform_side

    rot = str(rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        rot = "R0"
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    span = math.hypot(dx, dy)
    if span >= 2.0:
        ux, uy = dx / span, dy / span
    else:
        tx_u, ty_u = transform_point(0, 1, rot)
        ux, uy = float(tx_u), float(ty_u)
        span = 1.0
    # Canonical bulge normal matches `transform_point(1, 0, rot)` for all 4 rotations:
    #   R0: (+1, 0), R90: (0, +1), R180: (-1, 0), R270: (0, -1).
    bx, by = uy, -ux
    rx = float(tap_xy[0]) - float(p0[0])
    ry = float(tap_xy[1]) - float(p0[1])
    t_raw = (rx * ux + ry * uy) / span
    lat_px = rx * bx + ry * by
    local_side = "R" if lat_px > 0.0 else "L"
    world_side = transform_side(local_side, rot)
    return {
        "t_raw": t_raw,
        "t": max(0.10, min(0.90, t_raw)),
        "lat_px": lat_px,
        "local_side": local_side,
        "world_side": world_side,
        "span": span,
        "ux": ux,
        "uy": uy,
        "bx": bx,
        "by": by,
    }


def _build_ind_ports_and_taps(
    det: VisionDetection,
    *,
    end_min_conf: float = 0.20,
    tap_min_conf: float = _IND_TAP_MIN_CONF,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Convert an `ind` VisionDetection's `(p0, p1, tap1, tap2)` keypoints into
    normalized ports and `coil_taps` metadata (with local R0 `"L"`/`"R"` exit sides).
    """
    from backend.vision_model.schema import infer_port_side
    from backend.vintage_library import transform_point

    rot = str(det.rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        rot = "R90" if det.bbox[2] > det.bbox[3] * 1.15 else "R0"
    axis = "H" if rot in ("R90", "R270") else "V"

    kp_by_name = {kp.name: kp for kp in (det.keypoints or ())}
    kp0 = kp_by_name.get("p0")
    kp1 = kp_by_name.get("p1")

    ports: List[Dict[str, Any]] = []
    for pname, kp in (("p0", kp0), ("p1", kp1)):
        if kp is not None and float(kp.conf) >= end_min_conf:
            ports.append({
                "name": pname,
                "x": float(kp.x),
                "y": float(kp.y),
                "conf": float(kp.conf),
                "side": infer_port_side(kp.x, kp.y, det.bbox),
                "source": "vision",
            })

    # Reference p0 -> p1 endpoints for tap axial fraction & bulge-normal side projection
    if (
        kp0 is not None
        and kp1 is not None
        and float(kp0.conf) >= end_min_conf
        and float(kp1.conf) >= end_min_conf
        and math.hypot(float(kp1.x) - float(kp0.x), float(kp1.y) - float(kp0.y)) >= 4.0
    ):
        ref_p0 = (float(kp0.x), float(kp0.y))
        ref_p1 = (float(kp1.x), float(kp1.y))
    else:
        bx, by, bw, bh = det.bbox
        ux_r, uy_r = transform_point(0, 1, rot)
        half_span = 0.5 * float(bh if axis == "V" else bw)
        ref_p0 = (det.cx - ux_r * half_span, det.cy - uy_r * half_span)
        ref_p1 = (det.cx + ux_r * half_span, det.cy + uy_r * half_span)

    raw_taps: List[Dict[str, Any]] = []
    for tk_name in ("tap1", "tap2"):
        tk = kp_by_name.get(tk_name)
        if tk is None or float(tk.conf) < tap_min_conf:
            continue
        geom = compute_ind_tap_geometry(rot, ref_p0, ref_p1, (float(tk.x), float(tk.y)))
        t_raw = float(geom["t_raw"])
        span = float(geom["span"])
        # Reject degenerate taps collapsed onto either end lead
        if not (0.08 <= t_raw <= 0.92):
            continue
        min_end_d = max(4.0, 0.08 * span)
        if (
            math.hypot(float(tk.x) - ref_p0[0], float(tk.y) - ref_p0[1]) < min_end_d
            or math.hypot(float(tk.x) - ref_p1[0], float(tk.y) - ref_p1[1]) < min_end_d
        ):
            continue
        raw_taps.append({
            "x": float(tk.x),
            "y": float(tk.y),
            "conf": float(tk.conf),
            "t_raw": t_raw,
            "t": float(geom["t"]),
            "side": str(geom["local_side"]),
            "world_side": str(geom["world_side"]),
            "lat_px": float(geom["lat_px"]),
        })

    # Order axially from p0 -> p1 and deduplicate near-identical same-side taps
    raw_taps.sort(key=lambda item: (item["t_raw"], -item["conf"]))
    dedup_taps: List[Dict[str, Any]] = []
    for cand in raw_taps:
        dup_idx: Optional[int] = None
        for idx_e, ex in enumerate(dedup_taps):
            if ex["side"] == cand["side"] and abs(ex["t_raw"] - cand["t_raw"]) < 0.06:
                dup_idx = idx_e
                break
        if dup_idx is not None:
            if cand["conf"] > dedup_taps[dup_idx]["conf"]:
                dedup_taps[dup_idx] = cand
        else:
            dedup_taps.append(cand)

    coil_taps_meta: List[Dict[str, Any]] = []
    for idx_t, tap in enumerate(dedup_taps):
        t_name = "tap" if len(dedup_taps) == 1 else f"tap{idx_t + 1}"
        ports.append({
            "name": t_name,
            "x": round(tap["x"], 1),
            "y": round(tap["y"], 1),
            "conf": round(tap["conf"], 4),
            "side": tap["world_side"],
            "lead_exit_dir": tap["world_side"],
            "local_side": tap["side"],
            "tap_fraction": round(tap["t"], 3),
            "lat_px": round(tap["lat_px"], 2),
            "is_middle_tap": True,
            "source": "vision",
        })
        coil_taps_meta.append({
            "name": t_name,
            "t": round(tap["t"], 3),
            "side": tap["side"],
            "world_side": tap["world_side"],
            "x": round(tap["x"], 1),
            "y": round(tap["y"], 1),
            "conf": round(tap["conf"], 4),
            "lat_px": round(tap["lat_px"], 2),
        })

    return ports, coil_taps_meta, axis


def _refine_ind_tap_sides_pixel(
    binary: np.ndarray,
    elements: Sequence[DetectedElement],
    stroke_w: float,
) -> None:
    """
    For NN-detected `ind` middle taps whose keypoint sits nearly on the `p0 -> p1`
    spine chord (`|lat_px| <= 3.5px`), probe perpendicular exiting wire ink just
    outside the coil body along `+b` (local `"R"`) vs `-b` (local `"L"`) so the
    local exit side matches the physical tap wire direction cleanly.
    """
    if binary is None or binary.size == 0:
        return
    from backend.vintage_library import transform_point, transform_side

    bin_u8 = (binary > 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = max(1.5, float(stroke_w))
    half_band = max(3, int(round(1.8 * sw)))

    def _probe_dir_ink(px: float, py: float, dx_u: int, dy_u: int, bx: int, by: int, bw: int, bh: int) -> float:
        # Start just outside the bbox edge along `(dx_u, dy_u)` and measure straight ink continuity
        reach = max(14, min(36, int(round(0.70 * min(bw, bh) + 12))))
        if dx_u != 0:
            x_edge = (bx + bw) if dx_u > 0 else bx
            x0 = x_edge + 1 if dx_u > 0 else max(0, x_edge - reach)
            x1 = min(w, x_edge + 1 + reach) if dx_u > 0 else x_edge
            y0, y1 = max(0, int(round(py)) - half_band), min(h, int(round(py)) + half_band + 1)
            if x1 - x0 < 5 or y1 <= y0:
                return 0.0
            strip = bin_u8[y0:y1, x0:x1]
            # Check continuity of the strongest horizontal row inside the narrow corridor
            row_means = strip.mean(axis=1)
            return float(row_means.max()) if row_means.size else 0.0
        y_edge = (by + bh) if dy_u > 0 else by
        y0 = y_edge + 1 if dy_u > 0 else max(0, y_edge - reach)
        y1 = min(h, y_edge + 1 + reach) if dy_u > 0 else y_edge
        x0, x1 = max(0, int(round(px)) - half_band), min(w, int(round(px)) + half_band + 1)
        if y1 - y0 < 5 or x1 <= x0:
            return 0.0
        strip = bin_u8[y0:y1, x0:x1]
        col_means = strip.mean(axis=0)
        return float(col_means.max()) if col_means.size else 0.0

    for el in elements:
        if el.comp_type != "ind":
            continue
        taps = (el.annotations or {}).get("coil_taps")
        if not taps:
            continue
        rot = str(el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        bx, by, bw, bh = el.bbox
        rx_u, ry_u = transform_point(1, 0, rot)   # local "R" (bulge) world dir
        lx_u, ly_u = -rx_u, -ry_u                 # local "L" (spine) world dir

        for tap in taps:
            lat_px = abs(float(tap.get("lat_px", 99.0)))
            if lat_px > 3.5:
                continue
            tx = float(tap.get("x", el.cx))
            ty = float(tap.get("y", el.cy))
            sc_r = _probe_dir_ink(tx, ty, rx_u, ry_u, bx, by, bw, bh)
            sc_l = _probe_dir_ink(tx, ty, lx_u, ly_u, bx, by, bw, bh)
            new_local: Optional[str] = None
            if sc_r >= 0.42 and sc_r >= sc_l + 0.20:
                new_local = "R"
            elif sc_l >= 0.42 and sc_l >= sc_r + 0.20:
                new_local = "L"
            if new_local is not None and new_local != tap.get("side"):
                new_world = transform_side(new_local, rot)
                tap["side"] = new_local
                tap["world_side"] = new_world
                tname = str(tap.get("name", ""))
                for p in el.ports or ():
                    if p.get("is_middle_tap") and str(p.get("name", "")) == tname:
                        p["side"] = new_world
                        p["lead_exit_dir"] = new_world
                        p["local_side"] = new_local
        if el.vector_evidence is not None and "coil_taps" in el.annotations:
            el.vector_evidence["coil_taps"] = [dict(t) for t in el.annotations["coil_taps"]]


def _vision_det_to_element(
    det: VisionDetection,
    alt: Optional[Tuple[str, float]],
) -> DetectedElement:
    """Convert a VisionDetection (with exact YOLO pose pin keypoints) into a DetectedElement."""
    ind_taps: List[Dict[str, Any]] = []
    ind_axis: Optional[str] = None
    if det.comp_type == "ind":
        ports, ind_taps, ind_axis = _build_ind_ports_and_taps(det, end_min_conf=0.20, tap_min_conf=_IND_TAP_MIN_CONF)
    else:
        ports = det.to_ports(min_conf=0.20)

    ev: Dict[str, Any] = {
        "source": "vision",
        "vision_class": det.comp_type,
        "vision_conf": round(float(det.confidence), 4),
        "keypoint_count": len(det.keypoints),
        "vision_port_count": sum(1 for p in ports if p.get("source") == "vision"),
    }
    ann: Dict[str, Any] = {
        "source": "vision",
        "vision_conf": round(float(det.confidence), 4),
    }
    if alt is not None:
        ann["vision_alt_class"] = alt[0]
        ann["vision_alt_conf"] = round(float(alt[1]), 4)

    if det.comp_type == "ind":
        if ind_axis:
            ann["winding_axis"] = ind_axis
            ev["winding_axis"] = ind_axis
        if ind_taps:
            ann["is_tapped_coil"] = True
            ann["has_center_tap"] = True
            ann["coil_taps"] = [dict(t) for t in ind_taps]
            ev["is_tapped_coil"] = True
            ev["has_center_tap"] = True
            ev["coil_taps"] = [dict(t) for t in ind_taps]
    elif det.comp_type == "varres":
        w_port = next((p for p in ports if str(p.get("name", "")).upper() == "W"), None)
        var_info: Dict[str, Any] = {
            "kind": "wiper_pot" if w_port is not None else "diag_arrow",
            "source": "vision",
            "confidence": round(float(det.confidence), 4),
        }
        if w_port is not None:
            var_info["wiper_side"] = str(w_port.get("side", "R"))
            var_info["wiper_x"] = round(float(w_port["x"]), 1)
            var_info["wiper_y"] = round(float(w_port["y"]), 1)
        ann["variable_symbol"] = dict(var_info)
        ev["variable_symbol"] = dict(var_info)
    elif det.comp_type == "varcap":
        var_info = {
            "kind": "vision_varcap",
            "source": "vision",
            "confidence": round(float(det.confidence), 4),
        }
        ann["variable_symbol"] = dict(var_info)
        ev["variable_symbol"] = dict(var_info)
    elif det.comp_type == "crystal":
        has_gnd_kp = any(
            str(p.get("name", "")).strip().lower() == "gnd"
            and float(p.get("conf", 1.0)) >= 0.25
            for p in ports
        )
        raw_gnd = next(
            (
                kp
                for kp in (det.keypoints or ())
                if str(kp.name).strip().lower() == "gnd" and float(kp.conf) >= 0.04
            ),
            None,
        )
        if raw_gnd is not None:
            ann["crystal_raw_gnd_kp"] = {
                "x": round(float(raw_gnd.x), 1),
                "y": round(float(raw_gnd.y), 1),
                "conf": round(float(raw_gnd.conf), 4),
            }
        n_terms = 3 if has_gnd_kp else 2
        ann["crystal_terminals"] = n_terms
        ev["crystal_terminals"] = n_terms

    return DetectedElement(
        id="",
        comp_type=det.comp_type,
        bbox=det.bbox,
        cx=float(det.cx),
        cy=float(det.cy),
        rotation=det.rotation or "R0",
        confidence=float(det.confidence),
        ports=ports,
        vector_evidence=ev,
        annotations=ann,
    )


# ---------------------------------------------------------------------------
# Post-OCR Borderline Visual Class Reconciliation
# ---------------------------------------------------------------------------

def _reconcile_borderline_classes_with_ocr(elements: List[DetectedElement]) -> None:
    """
    Reconcile borderline visual classes using attached OCR part numbers, SPICE values,
    and vintage ratings (e.g. Pioneer 10/25, 47/6, 0.1/35 -> polcap; 2SA* -> pnp;
    2SC* -> npn; 2SK* -> njf; 1S2473 -> diode; WZ-140 -> zener; TA7136P -> opamp).
    """
    for el in elements:
        if el.comp_type in ("gnd", "varres", "varcap", "crystal"):
            continue

        ann = el.annotations
        vis_conf = float(ann.get("vision_conf", el.confidence))
        alt_cls = ann.get("vision_alt_class")

        # 1. Explicit vintage part number reconciliation (unambiguous semiconductor/IC identity)
        if el.part_number:
            pn_info = classify_text_token(el.part_number)
            pn_hint = pn_info.get("comp_hint")
            if pn_hint and pn_hint != el.comp_type:
                same_fam = _family_of(pn_hint) == _family_of(el.comp_type)
                blocked = {pn_hint, el.comp_type} == {"npn", "pnp"} and not part_number_overrides_polarity(
                    ann, el.comp_type, pn_hint
                )
                if not blocked and (same_fam or (alt_cls == pn_hint) or vis_conf < 0.62):
                    ann.setdefault("type_refined_from", el.comp_type)
                    if el.comp_type in _DIODE_TYPES and pn_hint in _DIODE_TYPES:
                        sync_diode_zener_rotation(el, pn_hint)
                    else:
                        el.comp_type = pn_hint

        # 2. Capacitor <-> Electrolytic (polcap) reconciliation from OCR ratings/values
        if el.comp_type == "cap":
            has_elec_rating = bool(ann.get("voltage_rating")) or bool(ann.get("recovered_micro_unit"))
            parsed_v = ann.get("parsed_value")
            if has_elec_rating:
                ann.setdefault("type_refined_from", "cap")
                el.comp_type = "polcap"
            elif (
                isinstance(parsed_v, (int, float))
                and parsed_v >= 1e-6
                and (alt_cls == "polcap" or vis_conf < 0.72)
            ):
                ann.setdefault("type_refined_from", "cap")
                el.comp_type = "polcap"
        elif el.comp_type == "polcap":
            # Non-polarized small values (pF / nF <= 220n) WITHOUT a Pioneer voltage rating (like 0.1/35)
            # and WITHOUT an explicit '+' mark are standard caps when visual class was borderline!
            # NEVER demote a polcap that carries a verified pixel '+' mark (`ann.get("plus_mark")`).
            has_elec_rating = bool(ann.get("voltage_rating")) or bool(ann.get("recovered_micro_unit"))
            has_plus = bool(ann.get("plus_mark")) or bool((el.vector_evidence or {}).get("has_plus_mark"))
            parsed_v = ann.get("parsed_value")
            if (
                not has_elec_rating
                and not has_plus
                and isinstance(parsed_v, (int, float))
                and 0.0 < parsed_v <= 2.2e-7
                and (alt_cls == "cap" or vis_conf < 0.78)
            ):
                ann.setdefault("type_refined_from", "polcap")
                el.comp_type = "cap"

        # 3. Borderline cross-class tie-breaker via runner-up vision_alt_class + RefDes hint
        #    (Never flip an IC/op-amp to a discrete transistor just because vintage Japanese ICs use Q* RefDes,
        #     and never demote a pixel-verified `polcap` with `+` mark or `varres`/`varcap`!)
        if alt_cls and vis_conf < 0.62 and el.refdes:
            if el.comp_type == "polcap" and (ann.get("plus_mark") or (el.vector_evidence or {}).get("has_plus_mark")):
                continue
            if not (el.comp_type in ("ic", "opamp", "opamp2") and el.refdes.upper().startswith("Q")):
                ref_info = classify_text_token(el.refdes)
                ref_hint = ref_info.get("comp_hint")
                if ref_hint and _family_of(ref_hint) == _family_of(alt_cls) and _family_of(ref_hint) != _family_of(el.comp_type):
                    ann.setdefault("type_refined_from", el.comp_type)
                    if el.comp_type in _DIODE_TYPES and alt_cls in _DIODE_TYPES:
                        sync_diode_zener_rotation(el, alt_cls)
                    else:
                        el.comp_type = alt_cls


# ---------------------------------------------------------------------------
# Junction & Crossing Fusion
# ---------------------------------------------------------------------------

def _classify_junction_dot_vs_tee(
    x: float,
    y: float,
    *,
    binary: Optional[np.ndarray],
    stroke_w: float,
) -> str:
    """Classify a fused electrical junction point as `'dot'` (filled solder dot) vs `'tee'` (3-way T-junction)."""
    if binary is None or binary.size == 0:
        return "dot"

    h, w = binary.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    if not (0 <= ix < w and 0 <= iy < h):
        return "dot"

    sw = max(1.2, float(stroke_w))
    r_dot = max(2, int(round(1.35 * sw)))
    y0, y1 = max(0, iy - r_dot), min(h, iy + r_dot + 1)
    x0, x1 = max(0, ix - r_dot), min(w, ix + r_dot + 1)
    patch = binary[y0:y1, x0:x1] > 0
    if patch.size == 0:
        return "dot"

    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - ix) ** 2 + (yy - iy) ** 2) <= (r_dot * r_dot)
    disk_fill = float(np.mean(patch[disk])) if np.any(disk) else 0.0

    # Check 4 diagonal corners around the junction center: a filled dot occupies >=3 diagonals
    d_diag = max(2, int(round(1.05 * sw)))
    diag_hits = 0
    for dx_s, dy_s in ((-d_diag, -d_diag), (d_diag, -d_diag), (-d_diag, d_diag), (d_diag, d_diag)):
        qx, qy = ix + dx_s, iy + dy_s
        if 0 <= qx < w and 0 <= qy < h and binary[qy, qx] > 0:
            diag_hits += 1

    # Count orthogonal wire arms (L, R, T, B) leaving the junction
    arm_d = max(5, int(round(2.8 * sw)))
    band = max(2, int(round(sw)))
    arms = 0
    if ix - arm_d >= 0 and np.any(binary[max(0, iy - band):min(h, iy + band + 1), max(0, ix - arm_d - 2):max(1, ix - arm_d + 2)] > 0):
        arms += 1
    if ix + arm_d < w and np.any(binary[max(0, iy - band):min(h, iy + band + 1), min(w - 1, ix + arm_d - 2):min(w, ix + arm_d + 3)] > 0):
        arms += 1
    if iy - arm_d >= 0 and np.any(binary[max(0, iy - arm_d - 2):max(1, iy - arm_d + 2), max(0, ix - band):min(w, ix + band + 1)] > 0):
        arms += 1
    if iy + arm_d < h and np.any(binary[min(h - 1, iy + arm_d - 2):min(h, iy + arm_d + 3), max(0, ix - band):min(w, ix + band + 1)] > 0):
        arms += 1

    if diag_hits >= 3 and disk_fill >= 0.72:
        return "dot"
    if arms == 3:
        return "tee"
    return "dot" if arms >= 4 or disk_fill >= 0.80 else "tee"


# Canonical LTspice `polcap` rotation mapping (verified against `vintage_library.py`):
# `polcap` has PinDef("+", 16, 0, 1) and PinDef("-", 16, 64, 2).
#   R0:   +(16, 0),  -(16, 64)  => '+' at TOP    ("T")
#   R90:  +(0, 16),  -(-64, 16) => '+' at RIGHT  ("R")
#   R180: +(-16, 0), -(-16,-64) => '+' at BOTTOM ("B")
#   R270: +(0, -16), -(64, -16) => '+' at LEFT   ("L")
PLUS_SIDE_TO_POLCAP_ROT: Dict[str, str] = {
    "T": "R0",
    "R": "R90",
    "B": "R180",
    "L": "R270",
}

_POLCAP_OPP_SIDE: Dict[str, str] = {"T": "B", "B": "T", "L": "R", "R": "L"}


def _order_and_set_polcap_ports(el: DetectedElement, plus_side: str) -> None:
    """
    Order `el.ports` so `ports[0]` is `+` (`name="+"`, `polarity="+"`, `side=plus_side`)
    and `ports[1]` is `-` (`name="-"`, `polarity="-"`, `side=opp_side`).

    Guards against missing axial keypoints (e.g. a vertical `polcap` arriving with
    only `[T, L]` ports): only pairs two existing ports if they sit on opposite ends
    separated along the capacitor axis by `>= 0.35 * axis_span`. When only one valid
    axial port exists, preserves it and synthesizes the missing opposite port cleanly
    on the opposite bbox edge along the axial lead line.
    """
    opp_side = _POLCAP_OPP_SIDE[plus_side]
    bx, by, bw, bh = el.bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    is_vert = plus_side in ("T", "B")
    axis_span = float(bh if is_vert else bw)
    min_sep = 0.35 * max(1.0, axis_span)

    def _axial_sep(pa: Dict[str, Any], pb: Dict[str, Any]) -> float:
        return abs(float(pa["y"]) - float(pb["y"])) if is_vert else abs(float(pa["x"]) - float(pb["x"]))

    def _edge_point(side: str, axis_coord: float) -> Tuple[float, float]:
        if side == "T":
            ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
            return round(ax, 1), round(float(by), 1)
        if side == "B":
            ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
            return round(ax, 1), round(float(by + bh), 1)
        if side == "L":
            ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
            return round(float(bx), 1), round(ay, 1)
        ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
        return round(float(bx + bw), 1), round(ay, 1)

    existing = [dict(p) for p in (el.ports or ())]
    by_side: Dict[str, Dict[str, Any]] = {}
    for p in existing:
        sd = str(p.get("side", "")).upper()
        if sd in ("T", "B", "L", "R") and sd not in by_side:
            by_side[sd] = p

    pos_port: Optional[Dict[str, Any]] = None
    neg_port: Optional[Dict[str, Any]] = None

    # 1. Both explicit axial sides present and cleanly separated along capacitor axis
    if plus_side in by_side and opp_side in by_side:
        cand_p = dict(by_side[plus_side])
        cand_n = dict(by_side[opp_side])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_port = cand_p
            neg_port = cand_n

    # 2. Only ONE explicit axial side present (keep it, synthesize opposite port along its axial lead!)
    if pos_port is None and neg_port is None:
        if plus_side in by_side and opp_side not in by_side:
            pos_port = dict(by_side[plus_side])
            axis_c = float(pos_port["x"]) if is_vert else float(pos_port["y"])
            nx, ny = _edge_point(opp_side, axis_c)
            neg_port = {"x": nx, "y": ny, "source": "cap_polarity_detector"}
        elif opp_side in by_side and plus_side not in by_side:
            neg_port = dict(by_side[opp_side])
            axis_c = float(neg_port["x"]) if is_vert else float(neg_port["y"])
            px, py = _edge_point(plus_side, axis_c)
            pos_port = {"x": px, "y": py, "source": "cap_polarity_detector"}

    # 3. Unlabeled-side ports fallback: accept extreme pair ONLY if separated >= 0.35 * axis_span
    if (pos_port is None or neg_port is None) and len(existing) >= 2:
        if plus_side == "T":
            ordered = sorted(existing, key=lambda p: float(p["y"]))
        elif plus_side == "B":
            ordered = sorted(existing, key=lambda p: -float(p["y"]))
        elif plus_side == "L":
            ordered = sorted(existing, key=lambda p: float(p["x"]))
        else:
            ordered = sorted(existing, key=lambda p: -float(p["x"]))
        cand_p, cand_n = dict(ordered[0]), dict(ordered[-1])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_port = cand_p
            neg_port = cand_n

    # 4. Final fallback: synthesize both ports cleanly on opposite bbox edges
    if pos_port is None or neg_port is None:
        axis_c = cx if is_vert else cy
        px, py = _edge_point(plus_side, axis_c)
        nx, ny = _edge_point(opp_side, axis_c)
        pos_port = {"x": px, "y": py, "source": "cap_polarity_detector"}
        neg_port = {"x": nx, "y": ny, "source": "cap_polarity_detector"}

    pos_port["name"] = "+"
    pos_port["polarity"] = "+"
    pos_port["side"] = plus_side

    neg_port["name"] = "-"
    neg_port["polarity"] = "-"
    neg_port["side"] = opp_side

    el.ports = [pos_port, neg_port]


def _attach_vision_cap_plus_marks(
    vision_res: Optional[VisionResult],
    elements: List[DetectedElement],
    *,
    binary: Optional[np.ndarray] = None,
    min_conf: float = 0.35,
) -> Dict[str, int]:
    """
    Attach confident native YOLO `cap_plus` detections (`conf >= min_conf`) to adjacent
    `cap` / `polcap` elements, promoting `cap -> polcap` when corroborated and setting
    canonical polarity rotation & ordered `[+, -]` ports.
    """
    if vision_res is None or not elements:
        return {"attached": 0, "promoted": 0}
    raw_marks = getattr(vision_res, "cap_plus_marks", None) or ()
    if not raw_marks:
        return {"attached": 0, "promoted": 0}

    def _pm_conf(pm: Any) -> float:
        c = getattr(pm, "confidence", None)
        if c is None:
            c = getattr(pm, "conf", 0.0)
        return float(c)

    marks = sorted(
        (pm for pm in raw_marks if _pm_conf(pm) >= min_conf),
        key=_pm_conf,
        reverse=True,
    )
    if not marks:
        return {"attached": 0, "promoted": 0}

    cap_els = [el for el in elements if el.comp_type in ("cap", "polcap")]
    if not cap_els:
        return {"attached": 0, "promoted": 0}

    claimed_el_ids: Set[int] = {
        id(el) for el in cap_els if el.annotations.get("plus_mark")
    }
    attached = 0
    promoted = 0

    for pm in marks:
        px = float(pm.x)
        py = float(pm.y)
        pconf = _pm_conf(pm)
        pm_bbox = tuple(int(v) for v in getattr(pm, "bbox", (0, 0, 0, 0)))

        # Reject marks sitting strictly inside any non-ground component body
        inside_any = False
        for el in elements:
            if el.comp_type == "gnd":
                continue
            bx, by, bw, bh = el.bbox
            if (bx + 2) <= px <= (bx + bw - 2) and (by + 2) <= py <= (by + bh - 2):
                inside_any = True
                break
        if inside_any:
            continue

        # Optional pixel ink corroboration check if binary image is available
        has_ink_corrob = False
        if binary is not None and binary.size > 0 and len(pm_bbox) == 4 and pm_bbox[2] >= 3 and pm_bbox[3] >= 3:
            bh_img, bw_img = binary.shape[:2]
            x0 = max(0, pm_bbox[0] - 1)
            y0 = max(0, pm_bbox[1] - 1)
            x1 = min(bw_img, pm_bbox[0] + pm_bbox[2] + 1)
            y1 = min(bh_img, pm_bbox[1] + pm_bbox[3] + 1)
            if x1 > x0 and y1 > y0:
                fill = float(np.mean(binary[y0:y1, x0:x1] > 0))
                has_ink_corrob = 0.08 <= fill <= 0.72

        best_el: Optional[DetectedElement] = None
        best_side: Optional[str] = None
        best_dist = 1e9

        for el in cap_els:
            if id(el) in claimed_el_ids:
                continue
            bx, by, bw, bh = el.bbox
            cap_span = float(max(bw, bh, 20))
            dx_box = max(float(bx) - px, 0.0, px - float(bx + bw))
            dy_box = max(float(by) - py, 0.0, py - float(by + bh))
            edge_dist = math.hypot(dx_box, dy_box)
            max_edge = max(28.0, 0.72 * cap_span)
            if edge_dist > max_edge or edge_dist >= best_dist:
                continue

            # Determine capacitor orientation
            tb = sum(1 for p in (el.ports or ()) if str(p.get("side", "")).upper() in ("T", "B"))
            lr = sum(1 for p in (el.ports or ()) if str(p.get("side", "")).upper() in ("L", "R"))
            if tb >= 2 and lr == 0:
                is_vert = True
            elif lr >= 2 and tb == 0:
                is_vert = False
            else:
                rot = str(el.rotation or "R0").upper()
                if rot in ("R0", "R180", "M0", "M180"):
                    is_vert = True
                elif rot in ("R90", "R270", "M90", "M270"):
                    is_vert = False
                else:
                    is_vert = bh >= bw

            cap_cx = float(bx) + 0.5 * float(bw)
            cap_cy = float(by) + 0.5 * float(bh)
            if is_vert:
                axial_off = py - cap_cy
                if abs(axial_off) < max(4.0, 0.20 * float(bh)):
                    continue
                side = "T" if axial_off < 0.0 else "B"
            else:
                axial_off = px - cap_cx
                if abs(axial_off) < max(4.0, 0.20 * float(bw)):
                    continue
                side = "L" if axial_off < 0.0 else "R"

            best_dist = edge_dist
            best_el = el
            best_side = side

        if best_el is None or best_side is None:
            continue

        # Require corroboration to promote plain `cap -> polcap`
        if best_el.comp_type == "cap":
            corroborated = (
                pconf >= 0.50
                or best_el.annotations.get("vision_alt_class") == "polcap"
                or bool(best_el.annotations.get("voltage_rating"))
                or bool(best_el.annotations.get("recovered_micro_unit"))
                or (has_ink_corrob and pconf >= 0.35)
                or (binary is None and pconf >= 0.42)
            )
            if not corroborated:
                continue
            best_el.annotations.setdefault("type_refined_from", "cap")
            best_el.comp_type = "polcap"
            promoted += 1

        best_el.rotation = PLUS_SIDE_TO_POLCAP_ROT[best_side]
        _order_and_set_polcap_ports(best_el, best_side)
        best_el.annotations["plus_mark"] = {
            "x": round(px, 1),
            "y": round(py, 1),
            "bbox": list(pm_bbox),
            "side": best_side,
            "confidence": round(pconf, 4),
            "source": "vision_cap_plus",
        }
        best_el.annotations["positive_terminal_side"] = best_side
        best_el.vector_evidence["has_plus_mark"] = True
        best_el.vector_evidence["positive_terminal_side"] = best_side
        claimed_el_ids.add(id(best_el))
        attached += 1

    return {"attached": attached, "promoted": promoted}


def _fuse_junctions_and_crossings_typed(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
    cap_plus_suppress_conf: float = 0.35,
    cap_plus_suppress_radius_px: float = 14.0,
    binary: Optional[np.ndarray] = None,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
]:
    """
    Deduplicate YOLO-predicted junctions & insulated crossings into conflict-free
    `(all_junctions, dot_junctions, t_junctions, plain_crossings)`.

    Suppresses any YOLO `junction` or `crossing` within `14px` of a confident YOLO
    `cap_plus` detection (`conf >= 0.35`).
    """
    sw = max(1.0, float(vg.avg_stroke_width or 2.0))
    merge_r = max(9.0, 2.8 * sw)
    merge_r2 = merge_r * merge_r

    # Confident native YOLO `cap_plus` marks suppress overlapping false junctions/crossings
    cp_r2 = float(cap_plus_suppress_radius_px) * float(cap_plus_suppress_radius_px)
    cap_plus_pts: List[Tuple[float, float]] = []
    if vision_res is not None:
        for pm in getattr(vision_res, "cap_plus_marks", None) or ():
            pm_conf = float(getattr(pm, "confidence", getattr(pm, "conf", 0.0)))
            if pm_conf >= cap_plus_suppress_conf:
                cap_plus_pts.append((float(pm.x), float(pm.y)))

    def _near_cap_plus(x: float, y: float) -> bool:
        return any((x - px) ** 2 + (y - py) ** 2 <= cp_r2 for px, py in cap_plus_pts)

    juncs: List[List[float]] = []
    crosses: List[List[float]] = []

    if vision_res is not None:
        for vj in sorted(vision_res.junctions, key=lambda item: item.confidence, reverse=True):
            if vj.confidence < junc_conf_thresh:
                continue
            if _near_cap_plus(float(vj.x), float(vj.y)):
                continue
            if all((vj.x - j[0]) ** 2 + (vj.y - j[1]) ** 2 > merge_r2 for j in juncs):
                juncs.append([float(vj.x), float(vj.y), float(vj.confidence)])

        for vc in sorted(vision_res.crossings, key=lambda item: item.confidence, reverse=True):
            if vc.confidence < cross_conf_thresh:
                continue
            if _near_cap_plus(float(vc.x), float(vc.y)):
                continue
            if all((vc.x - c[0]) ** 2 + (vc.y - c[1]) ** 2 > merge_r2 for c in crosses):
                crosses.append([float(vc.x), float(vc.y), float(vc.confidence)])

    final_juncs: List[Tuple[float, float, float]] = []
    dot_juncs: List[Tuple[float, float, float]] = []
    tee_juncs: List[Tuple[float, float, float]] = []
    final_crosses: List[Tuple[float, float, float]] = []

    suppressed_cross: Set[int] = set()
    for j in juncs:
        jx, jy, jconf = j[0], j[1], j[2]
        keep_j = True
        for ci, c in enumerate(crosses):
            if ci in suppressed_cross:
                continue
            if (jx - c[0]) ** 2 + (jy - c[1]) ** 2 <= merge_r2:
                if jconf >= c[2]:
                    suppressed_cross.add(ci)
                else:
                    keep_j = False
                    break
        if keep_j:
            pt = (round(jx, 2), round(jy, 2), round(float(jconf), 4))
            final_juncs.append(pt)
            jkind = _classify_junction_dot_vs_tee(jx, jy, binary=binary, stroke_w=sw)
            if jkind == "dot":
                dot_juncs.append(pt)
            else:
                tee_juncs.append(pt)

    for ci, c in enumerate(crosses):
        if ci not in suppressed_cross:
            final_crosses.append((round(c[0], 2), round(c[1], 2), round(float(c[2]), 4)))

    return final_juncs, dot_juncs, tee_juncs, final_crosses


# ---------------------------------------------------------------------------
# Pixel-Verified Crystal 2-Pin vs 3-Pin Lead Check & 3-Pin Piezo Filter Rescue
# ---------------------------------------------------------------------------

_XTAL_GND_SIDE_TO_ROT: Dict[str, str] = {"B": "R0", "L": "R90", "T": "R180", "R": "R270"}


def _probe_crystal_side_stem(
    bin_u8: np.ndarray,
    bbox: Tuple[int, int, int, int],
    side: str,
    stroke_w: float,
) -> Tuple[bool, Optional[Tuple[float, float]], float]:
    """
    Probe just outside `side` ('T'|'B'|'L'|'R') of `bbox` for a narrow exiting wire stem
    attached to the crystal body. Returns `(has_stem, exit_xy, max_continuity)`.
    """
    h, w = bin_u8.shape[:2]
    bx, by, bw, bh = bbox
    sw = max(1.5, float(stroke_w))
    pad = max(2, int(round(sw * 1.0)))
    depth = max(8, int(round(sw * 3.5)))
    max_stem_w = max(14, int(round(sw * 4.2)))

    if side in ("T", "B"):
        inset = int(round(0.14 * bw))
        a0, a1 = max(0, bx + inset), min(w, bx + bw - inset)
        if a1 - a0 < 6:
            return False, None, 0.0
        if side == "T":
            d0, d1 = max(0, by - pad - depth), max(0, by - pad)
            att0, att1 = max(0, by - pad - 2), min(h, by + max(4, int(round(0.22 * bh))))
            exit_y = float(by)
        else:
            d0, d1 = min(h, by + bh + pad), min(h, by + bh + pad + depth)
            att0, att1 = max(0, by + bh - max(4, int(round(0.22 * bh)))), min(h, by + bh + pad + 2)
            exit_y = float(by + bh)
        if d1 - d0 < max(4, depth // 2):
            return False, None, 0.0
        patch = bin_u8[d0:d1, a0:a1] > 0
        cont = patch.mean(axis=0)
        max_cont = float(cont.max()) if cont.size else 0.0
        inked = cont >= 0.58
        if not np.any(inked) or float(inked.mean()) > 0.48:
            return False, None, max_cont
        # Find best narrow contiguous run closest to edge center with body attachment
        edges = np.diff(np.concatenate([[0], inked.astype(np.uint8), [0]]))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        center_rel = 0.5 * (a1 - a0)
        best = None
        for s_i, e_i in zip(starts, ends):
            rw = int(e_i - s_i)
            if rw > max_stem_w:
                continue
            rc = 0.5 * (s_i + e_i)
            gx = int(round(a0 + rc))
            # Must attach to crystal body or electrode at the boundary
            x_chk0, x_chk1 = max(0, gx - max(3, int(round(sw)))), min(w, gx + max(4, int(round(sw)) + 1))
            if att1 > att0 and not np.any(bin_u8[att0:att1, x_chk0:x_chk1] > 0):
                continue
            dist_c = abs(rc - center_rel)
            if best is None or dist_c < best[0]:
                best = (dist_c, (float(a0 + rc), exit_y))
        if best is not None:
            return True, best[1], max_cont
        return False, None, max_cont

    # 'L' or 'R'
    inset = int(round(0.14 * bh))
    a0, a1 = max(0, by + inset), min(h, by + bh - inset)
    if a1 - a0 < 6:
        return False, None, 0.0
    if side == "L":
        d0, d1 = max(0, bx - pad - depth), max(0, bx - pad)
        att0, att1 = max(0, bx - pad - 2), min(w, bx + max(4, int(round(0.22 * bw))))
        exit_x = float(bx)
    else:
        d0, d1 = min(w, bx + bw + pad), min(w, bx + bw + pad + depth)
        att0, att1 = max(0, bx + bw - max(4, int(round(0.22 * bw)))), min(w, bx + bw + pad + 2)
        exit_x = float(bx + bw)
    if d1 - d0 < max(4, depth // 2):
        return False, None, 0.0
    patch = bin_u8[a0:a1, d0:d1] > 0
    cont = patch.mean(axis=1)
    max_cont = float(cont.max()) if cont.size else 0.0
    inked = cont >= 0.58
    if not np.any(inked) or float(inked.mean()) > 0.48:
        return False, None, max_cont
    edges = np.diff(np.concatenate([[0], inked.astype(np.uint8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    center_rel = 0.5 * (a1 - a0)
    best = None
    for s_i, e_i in zip(starts, ends):
        rw = int(e_i - s_i)
        if rw > max_stem_w:
            continue
        rc = 0.5 * (s_i + e_i)
        gy = int(round(a0 + rc))
        y_chk0, y_chk1 = max(0, gy - max(3, int(round(sw)))), min(h, gy + max(4, int(round(sw)) + 1))
        if att1 > att0 and not np.any(bin_u8[y_chk0:y_chk1, att0:att1] > 0):
            continue
        dist_c = abs(rc - center_rel)
        if best is None or dist_c < best[0]:
            best = (dist_c, (exit_x, float(a0 + rc)))
    if best is not None:
        return True, best[1], max_cont
    return False, None, max_cont


def _verify_crystal_terminals_pixel(
    binary: np.ndarray,
    elements: List[DetectedElement],
    stroke_w: float,
) -> None:
    """
    Pixel-verify 2-pin vs 3-pin crystal terminal counts & orientations:
      - Demotes false 3-pin quartz crystals (e.g. horizontal 2-pin `T103` where YOLO
        hallucinated a `gnd` keypoint despite zero perpendicular exiting lead ink).
      - Promotes true 3-pin ceramic filters whose `gnd` keypoint fell below 0.25
        (e.g. Pioneer `F1/F2/F3`, Yamaha `CF103/CF104`) when pixels confirm a centered
        exiting perpendicular GND lead.
    """
    if binary is None or binary.size == 0:
        return
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    gnd_els = [g for g in elements if g.comp_type == "gnd"]

    def _adjacent_gnd_on_side(bbox: Tuple[int, int, int, int], side: str) -> Optional[Tuple[float, float]]:
        bx0, by0, bww, bhh = bbox
        max_gap = max(24.0, 0.55 * float(max(bww, bhh)))
        for g in gnd_els:
            gx, gy = float(g.cx), float(g.cy)
            if side == "B" and (bx0 + 0.15 * bww) <= gx <= (bx0 + 0.85 * bww) and (by0 + 0.65 * bhh) <= gy <= (by0 + bhh + max_gap):
                return (gx, float(by0 + bhh))
            if side == "T" and (bx0 + 0.15 * bww) <= gx <= (bx0 + 0.85 * bww) and (by0 - max_gap) <= gy <= (by0 + 0.35 * bhh):
                return (gx, float(by0))
            if side == "R" and (by0 + 0.15 * bhh) <= gy <= (by0 + 0.85 * bhh) and (bx0 + 0.65 * bww) <= gx <= (bx0 + bww + max_gap):
                return (float(bx0 + bww), gy)
            if side == "L" and (by0 + 0.15 * bhh) <= gy <= (by0 + 0.85 * bhh) and (bx0 - max_gap) <= gx <= (bx0 + 0.35 * bww):
                return (float(bx0), gy)
        return None

    for el in elements:
        if el.comp_type != "crystal":
            continue
        ann = el.annotations
        ev = el.vector_evidence
        bx, by, bw, bh = el.bbox
        if bw < 14 or bh < 14:
            continue

        p0 = next((p for p in (el.ports or ()) if str(p.get("name", "")).lower() in ("p0", "1")), None)
        p1 = next((p for p in (el.ports or ()) if str(p.get("name", "")).lower() in ("p1", "2")), None)
        if p0 is not None and p1 is not None and math.hypot(float(p1["x"]) - float(p0["x"]), float(p1["y"]) - float(p0["y"])) >= 4.0:
            is_horiz = abs(float(p1["x"]) - float(p0["x"])) >= abs(float(p1["y"]) - float(p0["y"]))
        else:
            is_horiz = bw >= bh

        perp_sides = ("B", "T") if is_horiz else ("L", "R")
        axial_sides = ("L", "R") if is_horiz else ("T", "B")

        profs = {s: _probe_crystal_side_stem(bin_u8, el.bbox, s, stroke_w) for s in ("T", "B", "L", "R")}
        adj_gnds = {s: _adjacent_gnd_on_side(el.bbox, s) for s in perp_sides}
        cur_terms = int(ann.get("crystal_terminals", 2) or 2)

        if cur_terms == 3:
            # Demote to 2-pin ONLY when BOTH perpendicular sides have virtually zero exiting ink,
            # NO adjacent GND symbol sits on either perpendicular side, AND BOTH axial sides show
            # clear exiting leads (classic 2-pin quartz like T103).
            perp_max = max(profs[perp_sides[0]][2], profs[perp_sides[1]][2])
            axial_min = min(profs[axial_sides[0]][2], profs[axial_sides[1]][2])
            has_adj_gnd = any(adj_gnds[s] is not None for s in perp_sides)
            if (
                not has_adj_gnd
                and perp_max < 0.22
                and axial_min >= 0.45
                and not profs[perp_sides[0]][0]
                and not profs[perp_sides[1]][0]
            ):
                ann["crystal_terminals"] = 2
                ev["crystal_terminals"] = 2
                ann["crystal_terminals_verified"] = "pixel_demoted_2pin"
                el.ports = [
                    p for p in (el.ports or ()) if str(p.get("name", "")).strip().lower() not in ("gnd", "3")
                ]
                el.rotation = "R270" if is_horiz else "R0"
        else:
            # Promote to 3-pin when pixels (or a centered adjacent GND symbol) show a perpendicular GND lead
            s_a, s_b = perp_sides
            has_a, pt_a, max_a = profs[s_a]
            has_b, pt_b, max_b = profs[s_b]

            chosen_side: Optional[str] = None
            chosen_pt: Optional[Tuple[float, float]] = None

            # 1. Strongest signal: low-conf YOLO `gnd` keypoint (>= 0.04) confirmed by pixel stem or adjacent GND
            raw_gnd = ann.get("crystal_raw_gnd_kp")
            if isinstance(raw_gnd, dict):
                gx_k, gy_k = float(raw_gnd.get("x", el.cx)), float(raw_gnd.get("y", el.cy))
                mx = 0.5 * (float(p0["x"]) + float(p1["x"])) if (p0 and p1) else el.cx
                my = 0.5 * (float(p0["y"]) + float(p1["y"])) if (p0 and p1) else el.cy
                if is_horiz:
                    kp_side = "B" if gy_k >= my else "T"
                else:
                    kp_side = "R" if gx_k >= mx else "L"
                if profs[kp_side][0] and profs[kp_side][1] is not None:
                    chosen_side = kp_side
                    chosen_pt = profs[kp_side][1]
                elif adj_gnds[kp_side] is not None:
                    chosen_side = kp_side
                    chosen_pt = adj_gnds[kp_side]

            # 2. Pure pixel signal: exactly one perpendicular side has a centered exiting stem
            if chosen_side is None and (has_a ^ has_b):
                cand_s, cand_pt, opp_max = (s_a, pt_a, max_b) if has_a else (s_b, pt_b, max_a)
                if cand_pt is not None and opp_max < 0.35:
                    if cand_s in ("T", "B"):
                        rel = (cand_pt[0] - bx) / max(1.0, float(bw))
                    else:
                        rel = (cand_pt[1] - by) / max(1.0, float(bh))
                    if 0.22 <= rel <= 0.78:
                        chosen_side = cand_s
                        chosen_pt = cand_pt

            # 3. Adjacent centered GND symbol on exactly one perpendicular side (e.g. Z101 bbox reaching GND bar)
            if chosen_side is None and ((adj_gnds[s_a] is not None) ^ (adj_gnds[s_b] is not None)):
                cand_s = s_a if adj_gnds[s_a] is not None else s_b
                chosen_side = cand_s
                chosen_pt = adj_gnds[cand_s]

            if chosen_side is not None and chosen_pt is not None:
                ann["crystal_terminals"] = 3
                ev["crystal_terminals"] = 3
                ann["crystal_terminals_verified"] = "pixel_promoted_3pin"
                el.ports = [
                    p for p in (el.ports or ()) if str(p.get("name", "")).strip().lower() not in ("gnd", "3")
                ]
                el.ports.append(
                    {
                        "name": "gnd",
                        "x": round(float(chosen_pt[0]), 1),
                        "y": round(float(chosen_pt[1]), 1),
                        "conf": 0.85,
                        "side": chosen_side,
                        "source": "pixel_verified",
                    }
                )
                el.rotation = _XTAL_GND_SIDE_TO_ROT[chosen_side]


def _rescue_3pin_piezo_crystals_pixel(
    binary: np.ndarray,
    elements: List[DetectedElement],
    stroke_w: float,
) -> int:
    """
    Rescue 3-pin piezo ceramic crystal filters (`Z101 10.7MM` / `Z102` / `┴ ┴ / [ ] / ┬` style)
    when YOLO misses the crystal (e.g. zoomed crops or text-intact tiles), whether YOLO
    misdetected an electrode plate as `cap` or emitted no detection at all!

    Strictly requires ALL FOUR unique geometric invariants:
      1. A floating, isolated hollow rectangular piezo slab CC (disconnected from all wires,
         aspect 1.45..4.6, 4 solid walls >= 0.72, hollow interior core <= 0.14).
      2. Clear white separation gap on BOTH broad sides of the slab.
      3. TWO distinct electrode bars separated by a center white gap on the split side.
      4. ONE centered T-electrode bar + perpendicular stem on the opposite side.
    """
    if binary is None or binary.size == 0:
        return 0
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = max(1.5, float(stroke_w))

    existing_non_cap = [
        e for e in elements if e.comp_type not in ("cap", "polcap", "ext_port", "gnd")
    ]
    rescued: List[DetectedElement] = []
    evict_ids: Set[str] = set()
    claimed_slabs: List[Tuple[int, int, int, int]] = []

    def _scan_horizontal_slabs(
        img_bin: np.ndarray,
    ) -> List[Tuple[Tuple[int, int, int, int], str, List[Dict[str, Any]], Tuple[int, int, int, int]]]:
        """Scan `img_bin` for floating horizontal hollow piezo slabs flanked by 2+1 T-electrodes."""
        ih, iw = img_bin.shape[:2]
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(img_bin, connectivity=8)
        min_sh = max(10, int(round(2.8 * sw)))
        max_sh = max(90, int(round(min(ih, iw) * 0.14)))
        max_sw = max(240, int(round(min(ih, iw) * 0.34)))
        found_list: List[Tuple[Tuple[int, int, int, int], str, List[Dict[str, Any]], Tuple[int, int, int, int]]] = []

        for cid in range(1, n_cc):
            sx, sy, sw_s, sh_s, area = [int(v) for v in stats[cid]]
            # Must be truly floating inside the image (away from image edges)
            if sx <= 4 or sy <= 12 or (sx + sw_s) >= (iw - 4) or (sy + sh_s) >= (ih - 12):
                continue
            if sh_s < min_sh or sh_s > max_sh or sw_s < max(24, int(round(1.5 * sh_s))) or sw_s > max_sw:
                continue
            aspect = float(sw_s) / float(max(1, sh_s))
            if not (1.45 <= aspect <= 4.6):
                continue
            fill = float(area) / float(max(1, sw_s * sh_s))
            if not (0.12 <= fill <= 0.62):
                continue

            # Verify 4 solid rectangular walls + hollow empty interior core
            wall_t = max(2, int(round(sw * 1.4)), int(round(0.14 * sh_s)))
            core_in = max(3, int(round(sw * 1.7)), int(round(0.22 * sh_s)))
            cc_mask = (labels[sy : sy + sh_s, sx : sx + sw_s] == cid)
            top_cov = float(cc_mask[:wall_t, :].any(axis=0).mean())
            bot_cov = float(cc_mask[max(0, sh_s - wall_t) :, :].any(axis=0).mean())
            left_cov = float(cc_mask[:, :wall_t].any(axis=1).mean())
            right_cov = float(cc_mask[:, max(0, sw_s - wall_t) :].any(axis=1).mean())
            if min(top_cov, bot_cov, left_cov, right_cov) < 0.72:
                continue
            if sh_s > 2 * core_in + 2 and sw_s > 2 * core_in + 2:
                core_fill = float(cc_mask[core_in : sh_s - core_in, core_in : sw_s - core_in].mean())
                if core_fill > 0.14:
                    continue

            # Check white separation row on BOTH top and bottom of slab
            gap_search = max(8, int(round(0.55 * sh_s)))
            plate_band = max(14, int(round(0.85 * sh_s)))
            top_sep_y0, top_sep_y1 = max(0, sy - gap_search), sy
            bot_sep_y0, bot_sep_y1 = sy + sh_s, min(ih, sy + sh_s + gap_search)
            if top_sep_y1 <= top_sep_y0 + 1 or bot_sep_y1 <= bot_sep_y0 + 1:
                continue
            top_row_covs = (img_bin[top_sep_y0:top_sep_y1, sx : sx + sw_s] > 0).mean(axis=1)
            bot_row_covs = (img_bin[bot_sep_y0:bot_sep_y1, sx : sx + sw_s] > 0).mean(axis=1)
            if float(top_row_covs.min()) > 0.08 or float(bot_row_covs.min()) > 0.08:
                continue

            top_clear_idx = int(np.flatnonzero(top_row_covs <= 0.08)[-1])
            bot_clear_idx = int(np.flatnonzero(bot_row_covs <= 0.08)[0])
            top_gap_y = top_sep_y0 + top_clear_idx
            bot_gap_y = bot_sep_y0 + bot_clear_idx

            # Test BOTH orientations: split electrodes on top (R0) or split electrodes on bottom (R180)
            for split_on_top in (True, False):
                if split_on_top:
                    sp_y0, sp_y1 = max(0, top_gap_y - plate_band), top_gap_y
                    gn_y0, gn_y1 = bot_gap_y + 1, min(ih, bot_gap_y + 1 + max(plate_band, int(round(1.6 * sh_s))))
                else:
                    sp_y0, sp_y1 = bot_gap_y + 1, min(ih, bot_gap_y + 1 + plate_band)
                    gn_y0, gn_y1 = max(0, top_gap_y - max(plate_band, int(round(1.6 * sh_s)))), top_gap_y

                if sp_y1 - sp_y0 < 4 or gn_y1 - gn_y0 < 6:
                    continue

                # Split side: TWO separate electrode bars + clean center white gap
                pad_x = int(round(0.18 * sw_s))
                el_x0, el_x1 = max(0, sx - pad_x), min(iw, sx + sw_s + pad_x)
                sp_band = img_bin[sp_y0:sp_y1, el_x0:el_x1] > 0
                pzone_h = max(4, min(sp_band.shape[0], max(int(round(2.5 * sw)), int(round(0.38 * sh_s)))))
                pzone = sp_band[-pzone_h:, :] if split_on_top else sp_band[:pzone_h, :]
                col_any = pzone.any(axis=0)
                mid_c = (sx + sw_s // 2) - el_x0
                mid_hw = max(2, int(round(0.08 * sw_s)))
                mid_gap_cov = float(col_any[max(0, mid_c - mid_hw) : min(len(col_any), mid_c + mid_hw + 1)].mean())
                left_cols = col_any[: max(1, mid_c - mid_hw)]
                right_cols = col_any[min(len(col_any) - 1, mid_c + mid_hw + 1) :]
                if mid_gap_cov > 0.15 or int(left_cols.sum()) < max(8, int(0.18 * sw_s)) or int(right_cols.sum()) < max(8, int(0.18 * sw_s)):
                    continue

                # Single-GND side: centered horizontal plate bar + vertical stem going outward
                gn_band = img_bin[gn_y0:gn_y1, sx : sx + sw_s] > 0
                gzone_h = max(4, min(gn_band.shape[0], max(int(round(2.5 * sw)), int(round(0.38 * sh_s)))))
                gzone = gn_band[:gzone_h, :] if split_on_top else gn_band[-gzone_h:, :]
                g_col_any = gzone.any(axis=0)
                g_mid = sw_s // 2
                g_mid_hw = max(4, int(round(0.22 * sw_s)))
                if float(g_col_any[max(0, g_mid - g_mid_hw) : min(sw_s, g_mid + g_mid_hw + 1)].mean()) < 0.65:
                    continue
                stem_band = (
                    gn_band[gzone_h:, max(0, g_mid - g_mid_hw) : min(sw_s, g_mid + g_mid_hw + 1)]
                    if split_on_top
                    else gn_band[:-gzone_h, max(0, g_mid - g_mid_hw) : min(sw_s, g_mid + g_mid_hw + 1)]
                )
                if stem_band.shape[0] < max(5, int(round(2.2 * sw))):
                    continue
                stem_col_cov = stem_band.mean(axis=0)
                if float(stem_col_cov.max()) < 0.65:
                    continue

                left_xs = np.flatnonzero(left_cols) + el_x0
                right_xs = np.flatnonzero(right_cols) + el_x0 + min(len(col_any) - 1, mid_c + mid_hw + 1)
                p0_x = float(np.median(left_xs))
                p1_x = float(np.median(right_xs))
                gnd_x = float(sx + max(0, g_mid - g_mid_hw) + int(np.argmax(stem_col_cov)))

                lead_ext = max(14, int(round(0.65 * sh_s)))
                if split_on_top:
                    p_y = float(max(0, top_gap_y - lead_ext))
                    g_y = float(min(ih - 1, bot_gap_y + max(lead_ext, int(round(1.1 * sh_s)))))
                    bx_new = max(0, int(round(min(sx - pad_x * 0.5, left_xs[0] - 4))))
                    bx_end = min(iw, int(round(max(sx + sw_s + pad_x * 0.5, right_xs[-1] + 4))))
                    by_new = max(0, int(round(p_y - max(6, int(round(0.35 * sh_s))))))
                    by_end = min(ih, int(round(g_y + max(6, int(round(0.35 * sh_s))))))
                    rot = "R0"
                    ports = [
                        {"name": "p0", "x": round(p0_x, 1), "y": round(p_y, 1), "conf": 0.90, "side": "T", "source": "pixel_rescue"},
                        {"name": "p1", "x": round(p1_x, 1), "y": round(p_y, 1), "conf": 0.90, "side": "T", "source": "pixel_rescue"},
                        {"name": "gnd", "x": round(gnd_x, 1), "y": round(g_y, 1), "conf": 0.90, "side": "B", "source": "pixel_rescue"},
                    ]
                else:
                    p_y = float(min(ih - 1, bot_gap_y + lead_ext))
                    g_y = float(max(0, top_gap_y - max(lead_ext, int(round(1.1 * sh_s)))))
                    bx_new = max(0, int(round(min(sx - pad_x * 0.5, left_xs[0] - 4))))
                    bx_end = min(iw, int(round(max(sx + sw_s + pad_x * 0.5, right_xs[-1] + 4))))
                    by_new = max(0, int(round(g_y - max(6, int(round(0.35 * sh_s))))))
                    by_end = min(ih, int(round(p_y + max(6, int(round(0.35 * sh_s))))))
                    rot = "R180"
                    ports = [
                        {"name": "p0", "x": round(p0_x, 1), "y": round(p_y, 1), "conf": 0.90, "side": "B", "source": "pixel_rescue"},
                        {"name": "p1", "x": round(p1_x, 1), "y": round(p_y, 1), "conf": 0.90, "side": "B", "source": "pixel_rescue"},
                        {"name": "gnd", "x": round(gnd_x, 1), "y": round(g_y, 1), "conf": 0.90, "side": "T", "source": "pixel_rescue"},
                    ]
                found_list.append(((bx_new, by_new, max(1, bx_end - bx_new), max(1, by_end - by_new)), rot, ports, (sx, sy, sw_s, sh_s)))
                break
        return found_list

    candidates = _scan_horizontal_slabs(bin_u8)
    _SIDE_T = {"T": "L", "B": "R", "L": "T", "R": "B"}
    _ROT_T = {"R0": "R270", "R180": "R90"}
    for tbx, trot, tports, tslab in _scan_horizontal_slabs(np.ascontiguousarray(bin_u8.T)):
        candidates.append(
            (
                (tbx[1], tbx[0], tbx[3], tbx[2]),
                _ROT_T.get(trot, "R270"),
                [
                    {**p, "x": p["y"], "y": p["x"], "side": _SIDE_T.get(str(p.get("side", "")), "L")}
                    for p in tports
                ],
                (tslab[1], tslab[0], tslab[3], tslab[2]),
            )
        )

    for x_bbox, x_rot, x_ports, slab_bb in candidates:
        if any(_bbox_metrics(slab_bb, cs)[0] >= 0.35 for cs in claimed_slabs):
            continue
        # Never duplicate an existing crystal or overwrite a non-cap symbol (IC, inductor, etc.)
        if any(
            _bbox_metrics(slab_bb, ex.bbox)[1] >= 0.45 or _bbox_metrics(x_bbox, ex.bbox)[0] >= 0.25
            for ex in existing_non_cap
        ):
            continue
        claimed_slabs.append(slab_bb)
        for other in elements:
            if other.comp_type in ("cap", "polcap"):
                iou_o, cont_o, _ = _bbox_metrics(other.bbox, x_bbox)
                if iou_o >= 0.15 or cont_o >= 0.55:
                    evict_ids.add(other.id)
        bx_n, by_n, bw_n, bh_n = x_bbox
        rescued.append(
            DetectedElement(
                id=f"piezo_xtal_{len(rescued) + 1}",
                comp_type="crystal",
                bbox=x_bbox,
                cx=bx_n + 0.5 * bw_n,
                cy=by_n + 0.5 * bh_n,
                rotation=x_rot,
                confidence=0.72,
                ports=x_ports,
                vector_evidence={
                    "source": "pixel_piezo_crystal_rescue",
                    "crystal_terminals": 3,
                    "slab_bbox": list(slab_bb),
                },
                annotations={
                    "source": "pixel_piezo_crystal_rescue",
                    "crystal_terminals": 3,
                    "crystal_terminals_verified": "pixel_piezo_3pin",
                },
            )
        )

    if rescued:
        elements[:] = [e for e in elements if e.id not in evict_ids] + rescued
    return len(rescued)


def _is_switch_hole_ind_fp(el: DetectedElement, binary: np.ndarray) -> bool:
    """Reject narrow vision-only `ind` FPs fired on multi-contact slide/toggle switches
    (e.g. `te_BuckRegulator.gif` 3-contact `on/off` switch): these enclose >= 3 small
    collinear circular contact holes along the long axis, whereas real coil loops are
    open semi-circular humps without 3 collinear closed terminal rings."""
    if el.comp_type != "ind" or binary is None or binary.size == 0:
        return False
    ex, ey, ew, eh = (int(v) for v in el.bbox)
    short_side = min(ew, eh)
    long_side = max(ew, eh)
    if short_side < 8 or short_side > 28 or long_side < 2.0 * short_side:
        return False
    img_h, img_w = binary.shape[:2]
    pad = 4
    x0, y0 = max(0, ex - pad), max(0, ey - pad)
    x1, y1 = min(img_w, ex + ew + pad), min(img_h, ey + eh + pad)
    crop = binary[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    inv = (crop == 0).astype(np.uint8) * 255
    n_cc, _labels, stats, cents = cv2.connectedComponentsWithStats(inv, connectivity=4)
    ch, cw = crop.shape[:2]
    is_vert = eh >= ew
    holes: List[Tuple[float, float]] = []
    for i in range(1, n_cc):
        bx, by, bw, bh, area = (int(v) for v in stats[i])
        if bx == 0 or by == 0 or bx + bw >= cw or by + bh >= ch:
            continue
        if not (4 <= area <= 140):
            continue
        if max(bw, bh) > 0.60 * short_side:
            continue
        if (min(bw, bh) / max(1, max(bw, bh))) < 0.45:
            continue
        if (area / max(1, bw * bh)) < 0.55:
            continue
        holes.append((float(cents[i][0]), float(cents[i][1])))
    if len(holes) < 3:
        return False
    cross_coords = [h[0] if is_vert else h[1] for h in holes]
    along_coords = sorted(h[1] if is_vert else h[0] for h in holes)
    if (max(cross_coords) - min(cross_coords)) > 3.5:
        return False
    return (along_coords[-1] - along_coords[0]) >= 0.45 * long_side


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def fuse_vision_and_vector_geometry(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    vision_conf_thresh: float = 0.28,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
    binary: Optional[np.ndarray] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> GeometryFusionResult:
    """
    Layer 3 Geometry-Only Fusion: fuse YOLOv11n-pose detections + VectorGraph structural
    metadata + pixel-verified diode/polcap & 45° bridge diodes +
    separated dot junctions, T-junctions, and plain crossings — WITHOUT performing
    OCR label assignment (which runs strictly in Stage 5 after LineLayer tracing).
    """
    has_vision = (
        vision_res is not None
        and (
            bool(getattr(vision_res, "model_name", ""))
            or bool(vision_res.detections)
            or bool(vision_res.junctions)
            or bool(vision_res.crossings)
            or bool(getattr(vision_res, "cap_plus_marks", None))
        )
    )

    if not has_vision:
        raw_elements: List[DetectedElement] = []
        if binary is not None and not vg.is_dense_sheet:
            diag_diodes = detect_diagonal_bridge_diodes(
                binary,
                existing_elements=raw_elements,
                bgr=bgr,
            )
            for idx_d, bd in enumerate(diag_diodes, start=1):
                bd.id = f"diag_{idx_d}"
                raw_elements.append(bd)
        if binary is not None:
            reconcile_diodes_and_polcaps_pixel(
                binary, raw_elements, gray=gray, bgr=bgr, ocr_tokens=None
            )
        all_j, dot_j, tee_j, all_c = _fuse_junctions_and_crossings_typed(
            None,
            vg,
            junc_conf_thresh=junc_conf_thresh,
            cross_conf_thresh=cross_conf_thresh,
            binary=binary,
        )
        return GeometryFusionResult(
            elements=raw_elements,
            junctions=all_j,
            dot_junctions=dot_j,
            t_junctions=tee_j,
            crossings=all_c,
            vision_active=False,
            stats={
                "vision_active": False,
                "vision_accepted": 0,
                "junctions_fused": len(all_j),
                "dot_junctions_fused": len(dot_j),
                "t_junctions_fused": len(tee_j),
                "crossings_fused": len(all_c),
            },
        )

    assert vision_res is not None

    # 1. Convert filtered & cross-class-NMS'd VisionDetections -> DetectedElements
    kept_vis = _filter_and_dedup_vision_detections(vision_res.detections, vg, vision_conf_thresh)
    vis_elements: List[DetectedElement] = [
        _vision_det_to_element(det, alt) for det, alt in kept_vis
    ]
    if binary is not None:
        vis_elements = [el for el in vis_elements if not _is_switch_hole_ind_fp(el, binary)]
    from ..vector_decomp.transistor_arrow import annotate_transistor_pixels
    from .detector import get_detector
    from .polarity_tta import refine_bjt_polarity

    annotate_transistor_pixels(vis_elements, gray)
    if gray is not None:
        refine_bjt_polarity(gray, vis_elements, get_detector())

    # 2. Assign deterministic unique element IDs
    fused_elements: List[DetectedElement] = []
    for idx, el in enumerate(vis_elements, start=1):
        el.id = f"vis_{idx}"
        fused_elements.append(el)

    # 4b. Recover 45-degree diagonal diamond bridge rectifier diodes (e.g. Toshiba D901 M4C-41)
    #     and propagate `diagonal_bridge_diode` metadata onto any native YOLO diode that
    #     already covers a confirmed 45° bridge arm!
    if binary is not None and not vg.is_dense_sheet:
        non_diode_existing = [el for el in fused_elements if el.comp_type not in _DIODE_TYPES]
        diag_diodes = detect_diagonal_bridge_diodes(
            binary,
            existing_elements=non_diode_existing,
            bgr=bgr,
        )
        if diag_diodes:
            new_diag_diodes: List[DetectedElement] = []
            for bd in diag_diodes:
                matched_diode: Optional[DetectedElement] = None
                for el in fused_elements:
                    if el.comp_type not in _DIODE_TYPES:
                        continue
                    iou_d, contain_d, _ = _bbox_metrics(bd.bbox, el.bbox)
                    if iou_d >= 0.20 or contain_d >= 0.25:
                        matched_diode = el
                        break
                if matched_diode is not None:
                    matched_diode.annotations["diagonal_bridge_diode"] = True
                    matched_diode.vector_evidence["diagonal_bridge_diode"] = True
                    if bd.annotations.get("diagonal_rot_dir"):
                        matched_diode.annotations.setdefault(
                            "diagonal_rot_dir", bd.annotations["diagonal_rot_dir"]
                        )
                    if bd.ports:
                        matched_diode.ports = [dict(p) for p in bd.ports]
                        matched_diode.annotations["ports"] = [dict(p) for p in bd.ports]
                    matched_diode.rotation = bd.rotation
                else:
                    new_diag_diodes.append(bd)

            for idx_d, bd in enumerate(new_diag_diodes, start=1):
                bd.id = f"diag_{idx_d}"
                fused_elements.append(bd)

    # 4c. Pure pixel-level diode/zener/polcap verification & crystal 2/3-pin verification + piezo rescue
    if binary is not None:
        reconcile_diodes_and_polcaps_pixel(
            binary,
            fused_elements,
            gray=gray,
            bgr=bgr,
            ocr_tokens=None,
        )
        _xtal_sw = float(getattr(vg, "avg_stroke_width", 2.4) or 2.4)
        _rescue_3pin_piezo_crystals_pixel(binary, fused_elements, _xtal_sw)
        _verify_crystal_terminals_pixel(binary, fused_elements, _xtal_sw)
        _refine_ind_tap_sides_pixel(binary, fused_elements, _xtal_sw)

    # 4d. Attach confident native YOLO `cap_plus` polarity marks to adjacent caps/polcaps
    cap_plus_stats = _attach_vision_cap_plus_marks(
        vision_res,
        fused_elements,
        binary=binary,
        min_conf=0.35,
    )

    # 5. Fuse YOLO + vector dot junctions, T-junctions, and plain crossings
    all_j, dot_j, tee_j, all_c = _fuse_junctions_and_crossings_typed(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
        binary=binary,
    )

    return GeometryFusionResult(
        elements=fused_elements,
        junctions=all_j,
        dot_junctions=dot_j,
        t_junctions=tee_j,
        crossings=all_c,
        vision_active=True,
        stats={
            "vision_active": True,
            "vision_model": vision_res.model_name,
            "vision_inference_ms": round(float(vision_res.inference_ms), 2),
            "vision_accepted": len(vis_elements),
            "junctions_fused": len(all_j),
            "dot_junctions_fused": len(dot_j),
            "t_junctions_fused": len(tee_j),
            "crossings_fused": len(all_c),
            "cap_plus_detected": len(getattr(vision_res, "cap_plus_marks", None) or ()),
            "cap_plus_attached": cap_plus_stats["attached"],
            "cap_plus_promoted_polcaps": cap_plus_stats["promoted"],
        },
    )

