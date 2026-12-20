"""
Hybrid Vision + Vector + OCR fusion module for RetroSchem.

Fuses offline YOLOv11n-pose detections (symbols, pixel-accurate pin keypoints,
wire junctions, and insulated 4-way wire crossings) with deterministic Stage 1-3
vector/magnetic primitives and Stage 4 RapidOCR annotations into a single unified
set of `DetectedElement`s + high-precision junctions & crossings for deterministic
wire graph tracing (`backend/vector_decomp/graph_tracer.py`).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.vector_decomp.cap_polarity_detector import (
    PLUS_SIDE_TO_POLCAP_ROT,
    _order_and_set_polcap_ports,
)
from backend.vector_decomp.coil_pin_detector import refine_coil_ports_and_taps
from backend.vector_decomp.variable_passive_detector import detect_variable_passives
from backend.vector_decomp.diode_verifier import (
    build_diode_ports,
    cathode_dir_to_rotation,
    classify_diode_or_polcap,
    detect_diagonal_bridge_diodes,
    reconcile_diodes_and_polcaps_pixel,
    sync_diode_zener_rotation,
)
from backend.vector_decomp.element_classifier import find_ports_for_bbox
from backend.vector_decomp.ocr_annotator import annotate_elements_with_ocr, classify_text_token
from backend.vector_decomp.schema import (
    AnnotatedTextToken,
    DetectedElement,
    VecSegment,
    VectorGraph,
)
from backend.vision_model.schema import (
    CLASS_PIN_COUNT,
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionResult,
)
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
    "transformer": "mag",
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

_STRUCTURAL_ANN_KEYS: Tuple[str, ...] = (
    "winding_count",
    "core_type",
    "core_bar_count",
    "loop_count",
    "coil_bboxes",
    "has_shield_can",
    "has_center_tap",
    "is_tapped_coil",
    "coil_taps",
    "coil_pins_refined",
    "winding_axis",
    "bulge_dir",
    "pin_count",
    "circled",
    "antenna_type",
    "rail_port_count",
    "crystal_terminals",
)

_TRANSISTOR_TYPES: Set[str] = {"npn", "pnp", "njf", "pjf", "nmos", "pmos"}
_DIODE_TYPES: Set[str] = {"diode", "zener"}
_IC_TYPES: Set[str] = {"opamp", "opamp2", "ic"}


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


@dataclass
class FusionResult:
    """Unified output of vision + vector + OCR fusion consumed by graph_tracer & cv_pipeline."""

    elements: List[DetectedElement]
    ocr_tokens: List[AnnotatedTextToken]
    net_flags: List[Dict[str, Any]]
    junctions: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    crossings: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    dot_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    t_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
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


def _point_to_seg_dist(px: float, py: float, s: VecSegment) -> float:
    dx = s.x2 - s.x1
    dy = s.y2 - s.y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - s.x1, py - s.y1)
    t = max(0.0, min(1.0, ((px - s.x1) * dx + (py - s.y1) * dy) / l2))
    return math.hypot(px - (s.x1 + t * dx), py - (s.y1 + t * dy))


def _is_border_terminal_distractor(det: VisionDetection, vg: VectorGraph) -> bool:
    """Reject low-confidence circular voltage/transistor FPs sitting directly on dash-dot PCB borders."""
    if det.confidence >= 0.62:
        return False
    if det.comp_type not in ("voltage", "npn", "pnp", "njf", "pjf"):
        return False
    border_segs = getattr(vg, "border_segments", None) or []
    if not border_segs:
        return False
    rad = 0.5 * max(det.bbox[2], det.bbox[3])
    if rad > 26.0:
        return False
    for bs in border_segs:
        if _point_to_seg_dist(det.cx, det.cy, bs) <= max(6.0, 0.75 * rad):
            return True
    return False


def _is_valid_gnd_vector_fallback(el: DetectedElement) -> bool:
    """Guard against low-precision bar_stack ground FPs when keeping unmatched vector grounds."""
    ev = el.vector_evidence or {}
    style = ev.get("style", "")
    if style == "bar_stack":
        return bool(ev.get("has_top_wire")) and int(ev.get("bar_count", 0)) >= 3
    if style == "chassis_rake":
        return bool(ev.get("has_top_wire")) and int(ev.get("tine_count", 0)) >= 2
    if style == "triangle_gnd":
        return el.confidence >= 0.82
    return el.confidence >= 0.88


# ---------------------------------------------------------------------------
# Vision Detection Filtering, Cross-Class NMS & Conversion
# ---------------------------------------------------------------------------

def _filter_and_dedup_vision_detections(
    detections: Sequence[VisionDetection],
    vg: VectorGraph,
    vision_conf_thresh: float,
) -> List[Tuple[VisionDetection, Optional[Tuple[str, float]]]]:
    """
    Filter low-confidence/border-distractor vision detections and resolve overlapping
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
            # Real DIP/SIP ICs score >= 0.75; rejecting weak <0.45 boxes prevents border wire-loop FPs,
            # and a tiny <=54px single-circle terminal badge is never a real DIP IC!
            thr = max(vision_conf_thresh + 0.17, 0.45)
            bw_i, bh_i = int(det.bbox[2]), int(det.bbox[3])
            if max(bw_i, bh_i) < 56 and abs(bw_i - bh_i) <= 14 and det.confidence < 0.85:
                continue
        if det.confidence < thr:
            continue
        if _is_border_terminal_distractor(det, vg):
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

    # Sort descending by confidence; prioritize unified transformers & wide ICs (NOT low-conf crystals!)
    filtered.sort(
        key=lambda d: (
            1 if (d.comp_type in ("transformer", "ic") and d.confidence >= 0.35) else 0,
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

            # Unified transformer absorbs overlapping individual inductor coils inside its bbox
            if prev.comp_type == "transformer" and det.comp_type == "ind" and (contain >= 0.42 or iou >= 0.25):
                suppressed = True
                break

            # Confident IC / transformer absorbs overlapping lower-conf false-positive crystal
            if (
                prev.comp_type in ("ic", "transformer")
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

            same_fam = (dfam == pfam)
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


def _crystal_has_physical_gnd_lead(
    binary: Optional[np.ndarray],
    bbox: Tuple[int, int, int, int],
    ports: Sequence[Dict[str, Any]],
) -> bool:
    """
    Verify actual continuous black wire/electrode ink exits the 3rd (`gnd`) side of a
    crystal/ceramic-filter body before promoting it to 3-pin (`crystal_terminals = 3`).
    Prevents 2-pin quartz crystals (e.g. Toshiba T103) with a weak hallucinated `gnd`
    keypoint from acquiring a spurious GND terminal, while preserving all true 3-pin
    ceramic filters (Z101, CF02, F1..F3, CF101..104).
    """
    gnd_p = next((p for p in ports if str(p.get("name", "")).strip().lower() == "gnd"), None)
    if gnd_p is None:
        return False
    if binary is None or not isinstance(binary, np.ndarray) or binary.size == 0:
        return True

    h, w = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    if bw < 8 or bh < 8:
        return True

    p0 = next((p for p in ports if str(p.get("name", "")).strip().lower() in ("p0", "1")), None)
    p1 = next((p for p in ports if str(p.get("name", "")).strip().lower() in ("p1", "2")), None)
    if p0 is not None and p1 is not None:
        horiz = abs(float(p1["x"]) - float(p0["x"])) >= abs(float(p1["y"]) - float(p0["y"]))
    else:
        horiz = bw >= bh

    ink = (binary > 0).astype(np.uint8)
    gx, gy = float(gnd_p["x"]), float(gnd_p["y"])
    probe_len = max(12, min(22, int(round(0.20 * max(bw, bh)))))

    def _max_line_cov(strip: np.ndarray, axis: int) -> float:
        if strip.size == 0 or strip.shape[axis] < 5:
            return 0.0
        # 3px perpendicular tolerance so slight scan skew never drops a real lead
        if axis == 0:
            s_l = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
            s_r = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
            s_tol = np.maximum(strip, np.maximum(s_l, s_r))
            return float(s_tol.mean(axis=0).max())
        s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        s_tol = np.maximum(strip, np.maximum(s_u, s_d))
        return float(s_tol.mean(axis=1).max())

    if horiz:
        is_bot = gy >= (by + 0.5 * bh)
        y_edge = (by + bh) if is_bot else by
        ya = min(h, y_edge + 2) if is_bot else max(0, y_edge - probe_len)
        yb = min(h, y_edge + probe_len) if is_bot else max(0, y_edge - 2)
        xa = max(0, int(round(bx + 0.18 * bw)))
        xb = min(w, int(round(bx + 0.82 * bw)))
        edge_cov = _max_line_cov(ink[ya:yb, xa:xb], axis=0)

        ya2 = min(h, int(round(gy)) + 2) if is_bot else max(0, int(round(gy)) - probe_len)
        yb2 = min(h, int(round(gy)) + probe_len) if is_bot else max(0, int(round(gy)) - 2)
        gxa = max(0, int(round(gx - max(12.0, 0.20 * bw))))
        gxb = min(w, int(round(gx + max(12.0, 0.20 * bw))))
        from_g_cov = _max_line_cov(ink[ya2:yb2, gxa:gxb], axis=0)
    else:
        is_right = gx >= (bx + 0.5 * bw)
        x_edge = (bx + bw) if is_right else bx
        xa = min(w, x_edge + 2) if is_right else max(0, x_edge - probe_len)
        xb = min(w, x_edge + probe_len) if is_right else max(0, x_edge - 2)
        ya = max(0, int(round(by + 0.18 * bh)))
        yb = min(h, int(round(by + 0.82 * bh)))
        edge_cov = _max_line_cov(ink[ya:yb, xa:xb], axis=1)

        xa2 = min(w, int(round(gx)) + 2) if is_right else max(0, int(round(gx)) - probe_len)
        xb2 = min(w, int(round(gx)) + probe_len) if is_right else max(0, int(round(gx)) - 2)
        gya = max(0, int(round(gy - max(12.0, 0.20 * bh))))
        gyb = min(h, int(round(gy + max(12.0, 0.20 * bh))))
        from_g_cov = _max_line_cov(ink[gya:gyb, xa2:xb2], axis=1)

    return max(edge_cov, from_g_cov) >= 0.55


def _vision_det_to_element(
    det: VisionDetection,
    alt: Optional[Tuple[str, float]],
    vg: VectorGraph,
    *,
    binary: Optional[np.ndarray] = None,
) -> DetectedElement:
    """Convert a VisionDetection (with exact YOLO pose pin keypoints) into a DetectedElement."""
    ports = det.to_ports(min_conf=0.20)
    if not ports and vg.wire_segments:
        ports = find_ports_for_bbox(det.bbox, vg.wire_segments, margin=12)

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

    if det.comp_type == "varres":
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
        has_gnd = has_gnd_kp and _crystal_has_physical_gnd_lead(binary, det.bbox, ports)
        if has_gnd_kp and not has_gnd:
            ports = [p for p in ports if str(p.get("name", "")).strip().lower() != "gnd"]
            ev["vision_port_count"] = sum(1 for p in ports if p.get("source") == "vision")
        n_terms = 3 if has_gnd else 2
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


def _infer_missing_structural_metadata(el: DetectedElement, vg: VectorGraph) -> None:
    """
    Populate structural metadata from VectorGraph when a VisionDetection did not match
    a vector element (e.g., circled flag on BJTs, pin_count on DIP ICs, winding_count on TX).
    """
    ev = el.vector_evidence
    ann = el.annotations

    if el.comp_type in _TRANSISTOR_TYPES and "circled" not in ann:
        rad_est = 0.5 * max(el.bbox[2], el.bbox[3])
        is_circled = any(
            (not c.is_filled_dot)
            and c.radius >= 8.0
            and math.hypot(c.cx - el.cx, c.cy - el.cy) <= max(10.0, 0.45 * max(rad_est, c.radius))
            and 0.45 <= (c.radius / max(rad_est, 1.0)) <= 1.65
            for c in vg.circles
        )
        ev["circled"] = is_circled
        ann["circled"] = is_circled

    if el.comp_type == "ic" and "pin_count" not in ann:
        best_pins = 0
        for r in vg.rects:
            if r.is_dashed:
                continue
            iou, contain, _ = _bbox_metrics(el.bbox, (r.x, r.y, r.w, r.h))
            if iou >= 0.30 or contain >= 0.60:
                best_pins = max(best_pins, int(r.pin_count))
        if best_pins < 4:
            wire_ports = find_ports_for_bbox(el.bbox, vg.wire_segments, margin=14)
            best_pins = max(best_pins, len(wire_ports), len(el.ports), 4)
        ev["pin_count"] = best_pins
        ann["pin_count"] = best_pins

    if el.comp_type == "transformer":
        if "winding_count" not in ann:
            w_cnt = max(2, len(el.ports) // 2)
            ev["winding_count"] = w_cnt
            ann["winding_count"] = w_cnt
        if "core_type" not in ann:
            ev["core_type"] = "air"
            ann["core_type"] = "air"


def _supplement_ports_from_vector(
    vis_el: DetectedElement,
    vec_el: DetectedElement,
) -> None:
    """
    Preserve exact YOLO pose keypoints as primary ports; only supplement missing pins
    from matched vector ports when YOLO emitted fewer keypoints than the symbol's pin count.
    """
    expected = CLASS_PIN_COUNT.get(vis_el.comp_type, 2)
    if len(vis_el.ports) >= expected or not vec_el.ports:
        return

    min_sep = max(8.0, 0.22 * min(vis_el.bbox[2], vis_el.bbox[3]))
    for vp in vec_el.ports:
        if len(vis_el.ports) >= expected:
            break
        vx = float(vp.get("x", 0.0))
        vy = float(vp.get("y", 0.0))
        if all(math.hypot(vx - float(p["x"]), vy - float(p["y"])) >= min_sep for p in vis_el.ports):
            extra = dict(vp)
            extra.setdefault("source", "vector")
            vis_el.ports.append(extra)


def _enrich_vision_with_vector(
    vis_el: DetectedElement,
    vec_el: DetectedElement,
    origin: str,
) -> None:
    """Enrich a Vision-derived DetectedElement with deterministic vector/magnetic evidence."""
    vev = vec_el.vector_evidence or {}
    vann = vec_el.annotations or {}

    for k, v in vev.items():
        if k not in vis_el.vector_evidence:
            vis_el.vector_evidence[k] = v

    for k in _STRUCTURAL_ANN_KEYS:
        if k in vann and k not in vis_el.annotations:
            vis_el.annotations[k] = vann[k]
        elif k in vev and k not in vis_el.annotations:
            vis_el.annotations[k] = vev[k]

    vis_el.vector_evidence["matched_vector_type"] = vec_el.comp_type
    vis_el.vector_evidence["matched_vector_origin"] = origin
    vis_el.vector_evidence["matched_vector_conf"] = round(float(vec_el.confidence), 4)

    # Preserve dual-supply 5-pin opamp2 when vector confirmed rail ports
    if (
        vis_el.comp_type == "opamp"
        and vec_el.comp_type == "opamp2"
        and int(vev.get("rail_port_count", 0)) >= 1
    ):
        vis_el.comp_type = "opamp2"

    # Preserve deterministic closed IEC resistor rectangles (which may contain text digits inside)
    # when vision mistakes a vertical rectangular resistor box for a cursive inductor coil
    if (
        vis_el.comp_type == "ind"
        and vec_el.comp_type == "res"
        and vev.get("style") == "iec_rect"
        and vec_el.confidence >= 0.88
    ):
        vis_el.annotations.setdefault("type_refined_from", "ind")
        vis_el.comp_type = "res"

    # Let high-confidence structural vector detections refine weak/borderline vision classes
    vis_conf = float(vis_el.annotations.get("vision_conf", vis_el.confidence))
    bw_v, bh_v = vis_el.bbox[2], vis_el.bbox[3]
    elong = float(max(bw_v, bh_v)) / max(1.0, float(min(bw_v, bh_v)))
    single_coil_confirmed = (
        vis_el.comp_type == "transformer"
        and vec_el.comp_type == "ind"
        and int(vev.get("winding_count", 1)) == 1
        and len(vev.get("coil_bboxes") or []) <= 1
        and vec_el.confidence >= 0.90
        and (vis_conf < 0.58 or (vis_conf < 0.85 and vec_el.confidence >= 0.92 and elong >= 1.85))
    )
    if single_coil_confirmed:
        # Single-winding iron/ferrite-core coil confirmed by magnetic_detector (not a 2-winding transformer!)
        vis_el.annotations.setdefault("type_refined_from", "transformer")
        vis_el.comp_type = "ind"
        vis_el.annotations["winding_count"] = 1
        vis_el.vector_evidence["winding_count"] = 1
    elif vis_conf < 0.58 and vec_el.confidence >= 0.85:
        if vec_el.comp_type == "transformer" and int(vev.get("winding_count", 0)) >= 2:
            vis_el.comp_type = "transformer"
        elif vec_el.comp_type == "ic" and int(vev.get("pin_count", 0)) >= 6:
            vis_el.comp_type = "ic"
        elif vec_el.comp_type == "antenna" and vev.get("antenna_type") in (
            "dipole",
            "whip",
            "fork_whip",
            "whip_fork",
            "whip_trident",
        ):
            vis_el.comp_type = "antenna"

    # Boost fused confidence when vision & vector agree on the same type family
    if _family_of(vis_el.comp_type) == _family_of(vec_el.comp_type):
        vis_el.confidence = min(
            0.99,
            max(vis_el.confidence, 0.55 * vis_el.confidence + 0.45 * vec_el.confidence + 0.06),
        )
        vis_el.annotations["source"] = "vision+vector"
        vis_el.vector_evidence["source"] = "vision+vector"

    _supplement_ports_from_vector(vis_el, vec_el)


def _match_vector_to_vision(
    ve: DetectedElement,
    vis_elements: Sequence[DetectedElement],
) -> Optional[int]:
    """Return the index of the best overlapping vision element for `ve`, or None."""
    vfam = _family_of(ve.comp_type)
    v_max = float(max(ve.bbox[2], ve.bbox[3], 1))
    best_idx: Optional[int] = None
    best_score = -1.0

    for idx, vd in enumerate(vis_elements):
        iou, contain, cdist = _bbox_metrics(ve.bbox, vd.bbox)
        dfam = _family_of(vd.comp_type)
        d_max = float(max(vd.bbox[2], vd.bbox[3], 1))
        same_fam = (vfam == dfam)

        matched = False
        if vd.comp_type == "transformer" and ve.comp_type in ("ind", "transformer", "antenna"):
            if contain >= 0.38 or iou >= 0.20:
                matched = True
        elif same_fam:
            if iou >= 0.20 or contain >= 0.42 or cdist <= 0.52 * max(v_max, d_max):
                matched = True
        else:
            if iou >= 0.36 or contain >= 0.65 or cdist <= 0.35 * min(v_max, d_max):
                matched = True

        if not matched:
            continue

        score = (0.35 if same_fam else 0.0) + 1.2 * iou + 0.6 * contain - (cdist / max(v_max, d_max, 20.0)) * 0.25
        if score > best_score:
            best_score = score
            best_idx = idx

    return best_idx


def _is_ocr_text_ghost_vision_fp(
    el: DetectedElement,
    ocr_tokens: Sequence[AnnotatedTextToken],
    vg: VectorGraph,
) -> bool:
    """
    Detect vision-only `antenna` or `ind` false positives fired directly on bold schematic
    text glyphs (e.g., `VC1`/`TC1`/`TC2`/`T1` read as whip antenna, or `2SC945A`/`2SA733`
    read as cursive inductor coils) when there is zero supporting vector/magnetic geometry.
    """
    if el.comp_type not in ("antenna", "ind"):
        return False
    if el.annotations.get("source") != "vision":
        return False

    ex, ey, ew, eh = el.bbox
    e_area = float(max(1, ew * eh))

    # Count vector arcs inside bbox for `ind` (keep real multi-arc coils unless completely
    # covered by a high-confidence alphanumeric part_number / label box!)
    arc_hits = 0
    if el.comp_type == "ind":
        arc_hits = sum(
            1
            for a in vg.arcs
            if (ex - 6) <= a.cx <= (ex + ew + 6) and (ey - 6) <= a.cy <= (ey + eh + 6)
        )
        # Reject skinny low-confidence vision-only `ind` FPs (e.g. terminal dot + vertical wire)
        # that have 0-1 tiny arcs and zero magnetic/vector coil support.
        if el.confidence < 0.56 and min(ew, eh) <= 18 and arc_hits <= 1:
            return True

    for tok in ocr_tokens:
        if tok.score < 0.44:
            continue
        if tok.role not in ("refdes", "part_number", "value", "net", "multi_refdes", "other"):
            continue
        if tok.role == "other":
            alnum_cnt = sum(1 for ch in tok.text if ch.isalnum())
            if alnum_cnt < 2 or tok.score < 0.45:
                continue
        # Never suppress a real antenna sitting near an explicit `ANT*` label
        if el.comp_type == "antenna" and tok.comp_hint == "antenna":
            continue
        tx, ty, tw, th = tok.bbox
        ix0 = max(ex, tx)
        iy0 = max(ey, ty)
        ix1 = min(ex + ew, tx + tw)
        iy1 = min(ey + eh, ty + th)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        inter = float((ix1 - ix0) * (iy1 - iy0))
        t_area = float(max(1, tw * th))
        min_cov = inter / max(1.0, min(e_area, t_area))
        det_cov = inter / e_area
        tok_center_in = (ex - 4) <= tok.cx <= (ex + ew + 4) and (ey - 4) <= tok.cy <= (ey + eh + 4)

        if el.comp_type == "ind":
            # A strong part_number / value / text token covering >= 65% of a vision-only `ind` box
            # (e.g. bold rounded `2SA733`, `2SC945A`, `-32V`, `21V`) is text, not a coil!
            if det_cov >= 0.65 and tok.score >= 0.45:
                return True
            if arc_hits < 2 and ((min_cov >= 0.48 and det_cov >= 0.25) or (tok_center_in and min_cov >= 0.42)):
                return True
        else:
            if (min_cov >= 0.48 and det_cov >= 0.20) or (tok_center_in and min_cov >= 0.42):
                return True

    return False


def _reconcile_polcap_diode_with_ocr_before_assign(
    elements: List[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    binary: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> None:
    """
    Break visual ambiguity between compact hatched-box electrolytic capacitors (`polcap`)
    and solid-triangle diodes/Zeners (`diode`/`zener`) using nearby unambiguous OCR tokens
    (e.g. Pioneer `1/25`, `4.7/25`, `47/6`, `C33`, `C43`, `C65`, `C11`, `C48` vs `D12`, `1S2473`, `WZ-140`)
    BEFORE global OCR assignment so RefDes + SPICE values bind cleanly to the corrected type!
    """
    if not elements or not ocr_tokens:
        return

    cap_indices = [i for i, e in enumerate(elements) if e.comp_type in ("cap", "polcap")]
    diode_indices = [i for i, e in enumerate(elements) if e.comp_type in _DIODE_TYPES]

    def _el_tok_dist(el: DetectedElement, tok: AnnotatedTextToken) -> float:
        ex, ey, ew, eh = el.bbox
        tx, ty, tw, th = tok.bbox
        # Edge-to-edge box distance (crucial for wide part-number labels like '1S2473' or '02Z15A'!)
        dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
        dy = max(0.0, ey - (ty + th), ty - (ey + eh))
        return math.hypot(dx, dy)

    # Identify clear electrolytic/cap tokens and clear diode/zener tokens
    polcap_toks: List[AnnotatedTextToken] = []
    cap_ref_toks: List[AnnotatedTextToken] = []
    diode_toks: List[AnnotatedTextToken] = []

    for tok in ocr_tokens:
        if tok.score < 0.45:
            continue
        info = classify_text_token(tok.raw_text or tok.text)
        extra = info.get("extra") or {}
        if tok.role == "value" and (tok.comp_hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit")):
            polcap_toks.append(tok)
        elif tok.role == "refdes" and tok.comp_hint == "cap":
            cap_ref_toks.append(tok)
        elif tok.comp_hint in ("diode", "zener") and tok.role in ("refdes", "part_number"):
            diode_toks.append(tok)

    for idx, el in enumerate(elements):
        ev = el.vector_evidence or {}
        vis_conf = float(el.annotations.get("vision_conf", el.confidence))

        # Case A: Vision diode/zener WITHOUT confirmed vector diode triangle or pixel diode -> check nearby electrolytic OCR!
        if (
            el.comp_type in _DIODE_TYPES
            and "triangle_id" not in ev
            and not el.annotations.get("pixel_verified_diode")
            and vis_conf < 0.90
        ):
            # Must NOT have a closer diode/zener OCR token
            d_diode = min((_el_tok_dist(el, t) for t in diode_toks), default=1e9)
            if d_diode <= 52.0:
                continue

            best_pol = None
            best_d = 64.0
            for t in polcap_toks + cap_ref_toks:
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                # Must be strictly closer to THIS element than to any existing cap/polcap
                other_cap_d = min(
                    (_el_tok_dist(elements[ci], t) for ci in cap_indices if ci != idx),
                    default=1e9,
                )
                if d + 6.0 < other_cap_d:
                    best_d = d
                    best_pol = t
            if best_pol is not None:
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "polcap"
                cap_indices.append(idx)

        # Case B: Vision polcap -> check nearby unambiguous diode/zener OCR!
        elif (
            el.comp_type == "polcap"
            and not el.annotations.get("plus_mark")
            and el.annotations.get("pixel_diode_verdict") != "polcap"
            and vis_conf < 0.90
        ):
            d_pol = min((_el_tok_dist(el, t) for t in polcap_toks + cap_ref_toks), default=1e9)
            if d_pol <= 48.0:
                continue

            best_dt = None
            best_d = 88.0
            for t in diode_toks:
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                other_d_d = min(
                    (_el_tok_dist(elements[di], t) for di in diode_indices if di != idx),
                    default=1e9,
                )
                if d + 6.0 < other_d_d:
                    best_d = d
                    best_dt = t
            if best_dt is not None:
                new_dtype = "zener" if best_dt.comp_hint == "zener" else "diode"
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = new_dtype
                if binary is not None:
                    an = classify_diode_or_polcap(binary, el.bbox, bgr=bgr)
                    if an.cathode_dir is not None and an.score >= 2.2:
                        el.rotation = cathode_dir_to_rotation(new_dtype, an.cathode_dir)
                        el.ports = build_diode_ports(
                            el.bbox,
                            an.cathode_dir,
                            wire_center_coord=an.wire_center_global,
                        )
                        el.annotations["ports"] = [dict(p) for p in el.ports]
                diode_indices.append(idx)


def _should_keep_vector_fallback(
    ve: DetectedElement,
    origin: str,
    vector_fallback_conf: float,
    has_vision_detections: bool,
    vg: VectorGraph,
    *,
    binary: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> bool:
    """Decide whether an unmatched deterministic vector/magnetic element should be kept."""
    if not has_vision_detections:
        return True

    ev = ve.vector_evidence or {}
    ctype = ve.comp_type
    style = str(ev.get("style") or "")

    # Full-chassis low-DPI dense scans (e.g. pioneer_sx550.jpg) have ~19px symbols smaller
    # than YOLO's single-stage training scale: preserve strong dense-sheet vector primitives!
    if vg.is_dense_sheet:
        if ctype == "ic" and int(ev.get("pin_count", 0)) >= 4:
            return True
        if ctype in _TRANSISTOR_TYPES and bool(ev.get("circled")) and ve.confidence >= 0.74:
            return True
        if ctype == "transformer" and int(ev.get("winding_count", 0)) >= 2:
            return True
        if ctype in ("res", "ind", "opamp", "opamp2", "voltage") and ve.confidence >= 0.80:
            return True
        return ve.confidence >= 0.88

    # High-structure primitives where deterministic vector geometry excels even alongside YOLO:
    if ctype == "ic" and int(ev.get("pin_count", 0)) >= 4:
        return True
    if ctype == "transformer" and int(ev.get("winding_count", 0)) >= 2:
        return True
    if ctype == "antenna" and ev.get("antenna_type") in ("dipole", "fork_whip", "whip_fork", "whip_trident"):
        return True
    if ctype == "opamp2" and int(ev.get("rail_port_count", 0)) >= 1 and ve.confidence >= 0.85:
        return True
    if (
        ctype in ("opamp", "opamp2")
        and bool(ev.get("triangular_ic"))
        and int(ev.get("base_port_count", 0)) >= 2
        and int(ev.get("apex_port_count", 0)) >= 1
        and ve.confidence >= 0.86
    ):
        return True

    if ctype == "gnd":
        return _is_valid_gnd_vector_fallback(ve) and ve.confidence >= max(0.84, vector_fallback_conf + 0.08)

    # Pioneer hatched-box & European hollow+solid electrolytic caps missed by vision
    if ctype == "polcap":
        if style == "pioneer_hatched_polcap" and int(ev.get("hatch_count", 0)) >= 2 and ve.confidence >= 0.90:
            return True
        if style in ("euro_hollow_solid", "euro_hollow_solid_3bar", "curved_plate") and ve.confidence >= 0.90:
            return True
        return False

    # Diodes/Zeners: keep verified diagonal bridge diodes, and require pixel verification
    # with BOTH axial leads (`lead_score >= 1.15`) for vector-only diode/zener fallbacks
    # so stray label/junction FPs (e.g. tile_11 D3, pioneer_01 D1, toshiba_06 D1) are dropped!
    if ctype in _DIODE_TYPES:
        if bool(ev.get("diagonal_bridge_diode")):
            return True
        if binary is not None:
            an = classify_diode_or_polcap(binary, ve.bbox, bgr=bgr)
            if (
                an.verdict in ("diode", "zener")
                and an.lead_score >= 1.15
                and an.score >= 3.05
                and an.corr >= 0.95
            ):
                if an.cathode_dir is not None:
                    ve.comp_type = an.verdict
                    ve.rotation = cathode_dir_to_rotation(ve.comp_type, an.cathode_dir)
                    ve.ports = build_diode_ports(
                        ve.bbox,
                        an.cathode_dir,
                        wire_center_coord=an.wire_center_global,
                    )
                return True
            return False
        return ("triangle_id" in ev) and ve.confidence >= 0.90

    if origin == "magnetic":
        if ctype == "ind" and int(ev.get("loop_count", 0)) >= 3 and int(ev.get("end_wire_count", 0)) >= 2 and ve.confidence >= 0.88:
            return True
        return False

    # Structured resistors (IEC rect or full 6+ tooth collinear zigzag)
    if ctype == "res":
        if style == "iec_rect" and ve.confidence >= 0.88:
            return True
        if style == "us_zigzag_segments" and int(ev.get("tooth_count", 0)) >= 6 and bool(ev.get("has_collinear_leads")) and ve.confidence >= 0.92:
            return True
        return False

    # Transistors: circled BJT with verified base bar + 2 legs + 3 ports, OR high-confidence
    # standalone uncircled BJT (e.g. ESP P37 BC559/BC549) with real non-wire base bar + 3 ports!
    if ctype in _TRANSISTOR_TYPES:
        if (
            bool(ev.get("circled"))
            and float(ev.get("circle_radius", 0.0)) >= 18.0
            and int(ev.get("diagonal_leg_count", 0)) >= 2
            and int(ev.get("port_count", 0)) >= 3
            and ve.confidence >= 0.92
        ):
            return True
        if (
            (not bool(ev.get("circled")))
            and (not bool(ev.get("base_bar_from_wire")))
            and float(ev.get("base_bar_length", 0.0)) >= 18.0
            and len(ev.get("diagonal_leg_ids") or ()) >= 2
            and int(ev.get("port_count", 0)) >= 3
            and ve.confidence >= 0.90
        ):
            return True
        return False

    # Clean non-tiny parallel-plate capacitors (reject tiny < 16px raster noise bars)
    if ctype == "cap":
        plens = ev.get("plate_lengths") or []
        if style == "parallel_plates" and len(plens) >= 2 and min(plens) >= 18.0 and ve.confidence >= 0.90:
            return True
        if style in ("thick_4edge_plates", "thick_3edge_cap") and ve.confidence >= 0.90:
            return True
        return False

    if ctype == "voltage":
        return ve.confidence >= 0.86

    return ve.confidence >= max(0.90, vector_fallback_conf + 0.14)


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
                if same_fam or (alt_cls == pn_hint) or vis_conf < 0.62:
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
    has_vec_dot: bool,
    is_vec_tee: bool,
    binary: Optional[np.ndarray],
    stroke_w: float,
) -> str:
    """Classify a fused electrical junction point as `'dot'` (filled solder dot) vs `'tee'` (3-way T-junction)."""
    if has_vec_dot:
        return "dot"
    if binary is None or binary.size == 0:
        return "tee" if is_vec_tee else "dot"

    h, w = binary.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    if not (0 <= ix < w and 0 <= iy < h):
        return "tee" if is_vec_tee else "dot"

    sw = max(1.2, float(stroke_w))
    r_dot = max(2, int(round(1.35 * sw)))
    y0, y1 = max(0, iy - r_dot), min(h, iy + r_dot + 1)
    x0, x1 = max(0, ix - r_dot), min(w, ix + r_dot + 1)
    patch = binary[y0:y1, x0:x1] > 0
    if patch.size == 0:
        return "tee" if is_vec_tee else "dot"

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
    if is_vec_tee and diag_hits <= 2:
        return "tee"
    return "dot" if arms >= 4 or disk_fill >= 0.80 else "tee"


def _extract_vector_plain_crossings(
    vg: VectorGraph,
    existing_junctions: Sequence[Tuple[float, float, float]],
    existing_crossings: Sequence[Tuple[float, float, float]],
    elements: Sequence[DetectedElement],
    *,
    binary: Optional[np.ndarray] = None,
) -> List[Tuple[float, float, float]]:
    """
    Detect pure vector 4-way non-dot orthogonal wire crossings (H wire crossing V wire
    strictly in both interiors without a filled solder dot) not already claimed by a
    junction, existing crossing, or component body.
    """
    if not vg.wire_segments:
        return []
    sw = max(1.2, float(vg.avg_stroke_width or 2.0))
    merge_r = max(9.0, 2.8 * sw)
    merge_r2 = merge_r * merge_r
    margin = max(6.0, 2.5 * sw)

    h_segs = []
    v_segs = []
    for s in vg.wire_segments:
        if s.orient == "H":
            x_lo, x_hi = min(s.x1, s.x2), max(s.x1, s.x2)
            if x_hi - x_lo >= 2.0 * margin:
                h_segs.append((0.5 * (s.y1 + s.y2), x_lo, x_hi))
        elif s.orient == "V":
            y_lo, y_hi = min(s.y1, s.y2), max(s.y1, s.y2)
            if y_hi - y_lo >= 2.0 * margin:
                v_segs.append((0.5 * (s.x1 + s.x2), y_lo, y_hi))

    extra: List[Tuple[float, float, float]] = []
    for hy, hx0, hx1 in h_segs:
        for vx, vy0, vy1 in v_segs:
            if not (hx0 + margin <= vx <= hx1 - margin and vy0 + margin <= hy <= vy1 - margin):
                continue
            if any((vx - j[0]) ** 2 + (hy - j[1]) ** 2 <= merge_r2 for j in existing_junctions):
                continue
            if any((vx - c[0]) ** 2 + (hy - c[1]) ** 2 <= merge_r2 for c in existing_crossings):
                continue
            if any((vx - c[0]) ** 2 + (hy - c[1]) ** 2 <= merge_r2 for c in extra):
                continue
            # Ignore crossings strictly inside a component body
            in_comp = False
            for el in elements:
                bx, by, bw, bh = el.bbox
                if (bx + 2) <= vx <= (bx + bw - 2) and (by + 2) <= hy <= (by + bh - 2):
                    in_comp = True
                    break
            if in_comp:
                continue
            # Verify no filled solder dot at this crossing
            if binary is not None:
                kind_chk = _classify_junction_dot_vs_tee(
                    vx, hy, has_vec_dot=False, is_vec_tee=False, binary=binary, stroke_w=sw
                )
                # Double check diagonals specifically (a plain 4-way crossing has 4 arms but empty diagonals!)
                h_b, w_b = binary.shape[:2]
                ix, iy = int(round(vx)), int(round(hy))
                d_diag = max(2, int(round(1.15 * sw)))
                diag_hits = sum(
                    1
                    for dx_s, dy_s in ((-d_diag, -d_diag), (d_diag, -d_diag), (-d_diag, d_diag), (d_diag, d_diag))
                    if 0 <= ix + dx_s < w_b and 0 <= iy + dy_s < h_b and binary[iy + dy_s, ix + dx_s] > 0
                )
                if diag_hits >= 3 and kind_chk == "dot":
                    continue
            extra.append((round(float(vx), 2), round(float(hy), 2), 0.74))
    return extra


def _reconcile_vision_variable_passives_pixel(
    elements: List[DetectedElement],
    *,
    binary: Optional[np.ndarray],
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> Dict[str, int]:
    """
    Cross-verify native YOLO `varres` / `varcap` predictions against the actual
    binary ink image using `detect_variable_passives` (analogous to
    `reconcile_diodes_and_polcaps_pixel` for diodes/polcaps).

    - Keeps native YOLO `varres` immediately if it carries a confident wiper
      keypoint `W` (`conf >= 0.25`) OR is pixel-verified by `detect_variable_passives`
      (perpendicular wiper shaft or bilateral diagonal arrow). Otherwise demotes
      the plain resistor back to `res` (preserving `vision_alt_class = "varres"`
      so OCR `VR*`/`RV*` can still promote it cleanly).
    - Keeps native YOLO `varcap` if it is pixel-verified (diagonal shaft crossing
      the inter-plate dielectric gap) OR has very high confidence (`>= 0.88`).
      Otherwise demotes plain empty-gap caps back to `cap` (`vision_alt_class = "varcap"`).
    """
    if binary is None or binary.size == 0 or not elements:
        return {"demoted_varres": 0, "demoted_varcap": 0}

    demoted_vr = 0
    demoted_vc = 0

    for el in elements:
        if el.comp_type == "varres":
            w_port = next(
                (p for p in (el.ports or ()) if str(p.get("name", "")).upper() == "W"),
                None,
            )
            if w_port is not None and float(w_port.get("conf", 1.0)) >= 0.25:
                continue
            probe = copy.deepcopy(el)
            probe.comp_type = "res"
            probe.ports = [p for p in (probe.ports or ()) if str(p.get("name", "")).upper() != "W"]
            vp = detect_variable_passives(binary, [probe], gray=gray, bgr=bgr)
            if vp.get("promoted_varres", 0) > 0:
                el.rotation = probe.rotation
                el.ports = probe.ports
                if "variable_symbol" in probe.annotations:
                    el.annotations["variable_symbol"] = probe.annotations["variable_symbol"]
                    el.vector_evidence["variable_symbol"] = probe.annotations["variable_symbol"]
            else:
                el.comp_type = "res"
                el.annotations["vision_alt_class"] = "varres"
                el.annotations.pop("variable_symbol", None)
                el.vector_evidence.pop("variable_symbol", None)
                el.ports = [p for p in (el.ports or ()) if str(p.get("name", "")).upper() != "W"]
                demoted_vr += 1

        elif el.comp_type == "varcap":
            vis_conf = float(el.annotations.get("vision_conf", el.confidence))
            if vis_conf >= 0.88:
                continue
            probe = copy.deepcopy(el)
            probe.comp_type = "cap"
            vp = detect_variable_passives(binary, [probe], gray=gray, bgr=bgr)
            if vp.get("promoted_varcap", 0) > 0:
                if "variable_symbol" in probe.annotations:
                    el.annotations["variable_symbol"] = probe.annotations["variable_symbol"]
                    el.vector_evidence["variable_symbol"] = probe.annotations["variable_symbol"]
            else:
                el.comp_type = "cap"
                el.annotations["vision_alt_class"] = "varcap"
                el.annotations.pop("variable_symbol", None)
                el.vector_evidence.pop("variable_symbol", None)
                demoted_vc += 1

    return {"demoted_varres": demoted_vr, "demoted_varcap": demoted_vc}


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
    elements: Optional[Sequence[DetectedElement]] = None,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
]:
    """
    Fuse YOLO-predicted junctions & insulated crossings with deterministic `vg.junctions`
    into conflict-free `(all_junctions, dot_junctions, t_junctions, plain_crossings)`.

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

    # Each junction entry: [x, y, conf, has_vector_dot, is_vector_tee]
    juncs: List[List[Any]] = []
    crosses: List[List[Any]] = []

    if vision_res is not None:
        for vj in sorted(vision_res.junctions, key=lambda item: item.confidence, reverse=True):
            if vj.confidence < junc_conf_thresh:
                continue
            if _near_cap_plus(float(vj.x), float(vj.y)):
                continue
            if all((vj.x - j[0]) ** 2 + (vj.y - j[1]) ** 2 > merge_r2 for j in juncs):
                juncs.append([float(vj.x), float(vj.y), float(vj.confidence), False, False])

        for vc in sorted(vision_res.crossings, key=lambda item: item.confidence, reverse=True):
            if vc.confidence < cross_conf_thresh:
                continue
            if _near_cap_plus(float(vc.x), float(vc.y)):
                continue
            if all((vc.x - c[0]) ** 2 + (vc.y - c[1]) ** 2 > merge_r2 for c in crosses):
                crosses.append([float(vc.x), float(vc.y), float(vc.confidence)])

    for gj in vg.junctions:
        gx, gy = float(gj.x), float(gj.y)
        is_dot = bool(gj.has_dot)
        is_tee = (getattr(gj, "kind", "dot") == "tee") or (gj.degree == 3 and not is_dot)

        best_j_idx = -1
        best_j_d2 = merge_r2
        for idx, j in enumerate(juncs):
            d2 = (gx - j[0]) ** 2 + (gy - j[1]) ** 2
            if d2 <= best_j_d2:
                best_j_d2 = d2
                best_j_idx = idx

        if best_j_idx >= 0:
            j = juncs[best_j_idx]
            w_vec = 0.65 if is_dot else 0.45
            j[0] = w_vec * gx + (1.0 - w_vec) * j[0]
            j[1] = w_vec * gy + (1.0 - w_vec) * j[1]
            j[2] = min(0.99, max(j[2], 0.92 if is_dot else 0.80))
            j[3] = j[3] or is_dot
            j[4] = (j[4] or is_tee) and (not j[3])
            continue

        near_cross_idx = -1
        near_cross_d2 = merge_r2
        for idx, c in enumerate(crosses):
            d2 = (gx - c[0]) ** 2 + (gy - c[1]) ** 2
            if d2 <= near_cross_d2:
                near_cross_d2 = d2
                near_cross_idx = idx

        if near_cross_idx >= 0:
            c_conf = crosses[near_cross_idx][2]
            if is_dot and c_conf < 0.72:
                juncs.append([gx, gy, 0.86, True, False])
                crosses.pop(near_cross_idx)
            continue

        if is_dot:
            juncs.append([gx, gy, 0.85, True, False])
        elif is_tee:
            juncs.append([gx, gy, 0.72, False, True])

    final_juncs: List[Tuple[float, float, float]] = []
    dot_juncs: List[Tuple[float, float, float]] = []
    tee_juncs: List[Tuple[float, float, float]] = []
    final_crosses: List[Tuple[float, float, float]] = []

    suppressed_cross: Set[int] = set()
    for j in juncs:
        jx, jy, jconf, has_dot, is_tee = j[0], j[1], j[2], j[3], j[4]
        keep_j = True
        for ci, c in enumerate(crosses):
            if ci in suppressed_cross:
                continue
            if (jx - c[0]) ** 2 + (jy - c[1]) ** 2 <= merge_r2:
                j_score = jconf + (0.08 if has_dot else 0.0)
                if j_score >= c[2]:
                    suppressed_cross.add(ci)
                else:
                    keep_j = False
                    break
        if keep_j:
            pt = (round(jx, 2), round(jy, 2), round(float(jconf), 4))
            final_juncs.append(pt)
            jkind = _classify_junction_dot_vs_tee(
                jx, jy, has_vec_dot=bool(has_dot), is_vec_tee=bool(is_tee), binary=binary, stroke_w=sw
            )
            if jkind == "dot":
                dot_juncs.append(pt)
            else:
                tee_juncs.append(pt)

    for ci, c in enumerate(crosses):
        if ci not in suppressed_cross:
            final_crosses.append((round(c[0], 2), round(c[1], 2), round(float(c[2]), 4)))

    # Add pure-vector 4-way non-dot orthogonal wire crossings not already detected
    if elements is not None:
        vec_crosses = _extract_vector_plain_crossings(
            vg, final_juncs, final_crosses, elements, binary=binary
        )
        if cap_plus_pts:
            vec_crosses = [vc for vc in vec_crosses if not _near_cap_plus(vc[0], vc[1])]
        final_crosses.extend(vec_crosses)

    return final_juncs, dot_juncs, tee_juncs, final_crosses


def _fuse_junctions_and_crossings(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Backward-compatible wrapper returning `(all_junctions, plain_crossings)`."""
    all_j, _, _, all_c = _fuse_junctions_and_crossings_typed(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
    )
    return all_j, all_c


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def fuse_vision_and_vector_geometry(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    mag_elements: List[DetectedElement],
    vec_elements: List[DetectedElement],
    *,
    ocr_tokens_for_ghost_guard: Optional[Sequence[AnnotatedTextToken]] = None,
    vision_conf_thresh: float = 0.28,
    vector_fallback_conf: float = 0.72,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
    binary: Optional[np.ndarray] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> GeometryFusionResult:
    """
    Layer 3 Geometry-Only Fusion: fuse YOLOv11n-pose detections + deterministic
    vector/magnetic primitives + pixel-verified diode/polcap & 45° bridge diodes +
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
        raw_elements = [copy.deepcopy(e) for e in (mag_elements + vec_elements)]
        for idx, el in enumerate(raw_elements, start=1):
            if not el.id:
                el.id = f"vec_{idx}"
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
            coil_stats_novis = refine_coil_ports_and_taps(
                binary, raw_elements, vg=vg, gray=gray, bgr=bgr
            )
        else:
            coil_stats_novis = {}
        all_j, dot_j, tee_j, all_c = _fuse_junctions_and_crossings_typed(
            None,
            vg,
            junc_conf_thresh=junc_conf_thresh,
            cross_conf_thresh=cross_conf_thresh,
            binary=binary,
            elements=raw_elements,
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
                "vector_enriched": 0,
                "vector_suppressed": 0,
                "vector_kept_fallback": len(raw_elements),
                "junctions_fused": len(all_j),
                "dot_junctions_fused": len(dot_j),
                "t_junctions_fused": len(tee_j),
                "crossings_fused": len(all_c),
                "coils_refined": int(coil_stats_novis.get("coils_refined", 0)),
                "tapped_coils": int(coil_stats_novis.get("tapped_coils", 0)),
            },
        )

    assert vision_res is not None

    # 1. Convert filtered & cross-class-NMS'd VisionDetections -> DetectedElements
    kept_vis = _filter_and_dedup_vision_detections(vision_res.detections, vg, vision_conf_thresh)
    vis_elements: List[DetectedElement] = [
        _vision_det_to_element(det, alt, vg, binary=binary) for det, alt in kept_vis
    ]

    # 2. Unify multi-winding transformers when magnetic detector sees 2+ coils inside YOLO ind boxes
    claimed_mag_ids: Set[int] = set()
    for m_idx, me in enumerate(mag_elements):
        if me.comp_type != "transformer" or int((me.vector_evidence or {}).get("winding_count", 0)) < 2:
            continue
        has_vis_tx = any(
            vd.comp_type == "transformer"
            and (_bbox_metrics(me.bbox, vd.bbox)[0] >= 0.20 or _bbox_metrics(me.bbox, vd.bbox)[1] >= 0.45)
            for vd in vis_elements
        )
        if has_vis_tx:
            continue
        inside_ind_idxs = [
            i for i, vd in enumerate(vis_elements)
            if vd.comp_type == "ind" and _bbox_metrics(vd.bbox, me.bbox)[1] >= 0.45
        ]
        if len(inside_ind_idxs) >= 2:
            merged_tx = copy.deepcopy(me)
            merged_ports: List[Dict[str, Any]] = []
            for i in inside_ind_idxs:
                for p in vis_elements[i].ports:
                    merged_ports.append(dict(p))
            if merged_ports:
                merged_tx.ports = merged_ports
            merged_tx.annotations["source"] = "vision+vector"
            merged_tx.vector_evidence["source"] = "vision+vector"
            merged_tx.confidence = max(
                merged_tx.confidence,
                max(vis_elements[i].confidence for i in inside_ind_idxs),
            )
            for i in sorted(inside_ind_idxs, reverse=True):
                vis_elements.pop(i)
            vis_elements.append(merged_tx)
            claimed_mag_ids.add(m_idx)

    # 3. Match deterministic magnetic + vector detections against Vision detections
    tagged_vec: List[Tuple[str, DetectedElement]] = [
        ("magnetic", copy.deepcopy(e))
        for idx, e in enumerate(mag_elements)
        if idx not in claimed_mag_ids
    ] + [("vector", copy.deepcopy(e)) for e in vec_elements]

    enriched_count = 0
    suppressed_count = 0
    fallback_elements: List[DetectedElement] = []
    vision_model_ran = bool(getattr(vision_res, "model_name", ""))
    has_vis_dets = bool(vis_elements) or vision_model_ran
    empty_vision_tile = (
        vision_model_ran
        and (not vis_elements)
        and (not vg.is_dense_sheet)
        and min(int(vg.width or 0), int(vg.height or 0)) >= 500
    )

    def _is_ocr_covered_vector_fallback(ve_cand: DetectedElement) -> bool:
        if not ocr_tokens_for_ghost_guard:
            return False
        if ve_cand.comp_type not in ("cap", "polcap", "res", "ind", "antenna", "diode", "zener"):
            return False
        ex_v, ey_v, ew_v, eh_v = ve_cand.bbox
        e_area_v = float(max(1, ew_v * eh_v))
        for tok in ocr_tokens_for_ghost_guard:
            if tok.score < 0.45:
                continue
            alnum_cnt = sum(1 for ch in tok.text if ch.isalnum())
            if alnum_cnt < 2:
                continue
            tx_v, ty_v, tw_v, th_v = tok.bbox
            ix0_v = max(ex_v, tx_v)
            iy0_v = max(ey_v, ty_v)
            ix1_v = min(ex_v + ew_v, tx_v + tw_v)
            iy1_v = min(ey_v + eh_v, ty_v + th_v)
            if ix1_v <= ix0_v or iy1_v <= iy0_v:
                continue
            det_cov_v = float((ix1_v - ix0_v) * (iy1_v - iy0_v)) / e_area_v
            if det_cov_v >= 0.55:
                return True
        return False

    for origin, ve in tagged_vec:
        match_idx = _match_vector_to_vision(ve, vis_elements)
        if match_idx is not None:
            _enrich_vision_with_vector(vis_elements[match_idx], ve, origin)
            enriched_count += 1
            suppressed_count += 1
        else:
            if (
                empty_vision_tile
                and ve.comp_type in ("cap", "polcap", "res", "ind", "antenna", "gnd", "voltage")
            ) or _is_ocr_covered_vector_fallback(ve):
                suppressed_count += 1
            elif _should_keep_vector_fallback(
                ve,
                origin,
                vector_fallback_conf,
                has_vis_dets,
                vg,
                binary=binary,
                bgr=bgr,
            ):
                # Suppress vector-fallback cap/polcap/ind hallucinations overlapping a vision
                # crystal, op-amp/IC wall (e.g. c9 on IC101 left wall), or stacked tightly onto
                # another cap/polcap (e.g. stacked c36/c38/c39 on blurry low-contrast scans!).
                skip_vec_dup = False
                if ve.comp_type in ("cap", "polcap", "ind", "opamp", "opamp2"):
                    for vd in vis_elements:
                        iou_v, cont_v, _ = _bbox_metrics(ve.bbox, vd.bbox)
                        if (
                            vd.comp_type == "crystal"
                            and vd.confidence >= 0.28
                            and (iou_v >= 0.20 or cont_v >= 0.50)
                        ):
                            skip_vec_dup = True
                            break
                        if (
                            ve.comp_type in ("cap", "polcap")
                            and vd.comp_type in ("opamp", "opamp2", "ic")
                            and (iou_v >= 0.15 or cont_v >= 0.40)
                        ):
                            skip_vec_dup = True
                            break
                if not skip_vec_dup and ve.comp_type in ("cap", "polcap"):
                    for prev_el in vis_elements + fallback_elements:
                        if prev_el.comp_type not in ("cap", "polcap"):
                            continue
                        iou_c, cont_c, cdist_c = _bbox_metrics(ve.bbox, prev_el.bbox)
                        mdim_c = float(max(ve.bbox[2], ve.bbox[3], prev_el.bbox[2], prev_el.bbox[3], 1))
                        if iou_c >= 0.25 or cont_c >= 0.50 or cdist_c <= max(28.0, 0.70 * mdim_c):
                            skip_vec_dup = True
                            break
                if skip_vec_dup:
                    suppressed_count += 1
                    continue
                ve.annotations.setdefault("source", "vector_fallback")
                ve.vector_evidence.setdefault("source", "vector_fallback")
                fallback_elements.append(ve)
            else:
                suppressed_count += 1

    # 3b. Suppress any residual vision-only `antenna`/`ind` text-ghost FP overlapping Layer 2 text regions
    #     and vision-only `ind` FPs fired on multi-circle mechanical switches (e.g. 3-circle SPDT slide switch)
    text_ghosts_suppressed = 0
    if vis_elements:
        import cv2 as _cv2_sw

        clean_vis: List[DetectedElement] = []
        for vd in vis_elements:
            if ocr_tokens_for_ghost_guard and _is_ocr_text_ghost_vision_fp(vd, ocr_tokens_for_ghost_guard, vg):
                text_ghosts_suppressed += 1
                continue
            # Reject vision-only `ind` with 0-1 coil arcs that encloses >=2 closed circular holes (slide switch / pin header)
            if (
                binary is not None
                and vd.comp_type == "ind"
                and vd.annotations.get("source") == "vision"
            ):
                ex_s, ey_s, ew_s, eh_s = vd.bbox
                arc_h = sum(
                    1
                    for a in vg.arcs
                    if (ex_s - 6) <= a.cx <= (ex_s + ew_s + 6) and (ey_s - 6) <= a.cy <= (ey_s + eh_s + 6)
                )
                if arc_h <= 1 and min(ew_s, eh_s) <= 28:
                    hb, wb = binary.shape[:2]
                    rx0, ry0 = max(0, ex_s - 2), max(0, ey_s - 2)
                    rx1, ry1 = min(wb, ex_s + ew_s + 2), min(hb, ey_s + eh_s + 2)
                    sub_sw = binary[ry0:ry1, rx0:rx1]
                    if sub_sw.size > 0:
                        cnts_sw, hier_sw = _cv2_sw.findContours(sub_sw, _cv2_sw.RETR_CCOMP, _cv2_sw.CHAIN_APPROX_SIMPLE)
                        hollow_holes = 0
                        if hier_sw is not None and len(hier_sw) > 0:
                            for ci_s, cnt_s in enumerate(cnts_sw):
                                if hier_sw[0][ci_s][3] >= 0:  # interior hole
                                    ha = _cv2_sw.contourArea(cnt_s)
                                    hp = _cv2_sw.arcLength(cnt_s, True)
                                    if 5.0 <= ha <= 140.0 and hp > 1e-3:
                                        circ_h = 4.0 * math.pi * ha / (hp * hp)
                                        if circ_h >= 0.50:
                                            hollow_holes += 1
                        if hollow_holes >= 2:
                            text_ghosts_suppressed += 1
                            continue
            clean_vis.append(vd)
        vis_elements = clean_vis

    # 4. Infer missing structural metadata (`circled`, `pin_count`, `winding_count`)
    for vd in vis_elements:
        _infer_missing_structural_metadata(vd, vg)

    # 5. Assign deterministic unique element IDs
    fused_elements: List[DetectedElement] = []
    for idx, el in enumerate(vis_elements, start=1):
        el.id = f"vis_{idx}"
        fused_elements.append(el)
    for idx, el in enumerate(fallback_elements, start=1):
        el.id = f"vec_{idx}"
        fused_elements.append(el)

    # 5b. Recover 45-degree diagonal diamond bridge rectifier diodes (e.g. Toshiba D901 M4C-41)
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

            if new_diag_diodes:
                fused_elements = [
                    el
                    for el in fused_elements
                    if not (
                        el.comp_type == "gnd"
                        and el.annotations.get("source") == "vector_fallback"
                        and any(
                            bd.bbox[0] <= el.cx <= bd.bbox[0] + bd.bbox[2]
                            and bd.bbox[1] <= el.cy <= bd.bbox[1] + bd.bbox[3]
                            for bd in new_diag_diodes
                        )
                    )
                ]
                for idx_d, bd in enumerate(new_diag_diodes, start=1):
                    bd.id = f"diag_{idx_d}"
                    fused_elements.append(bd)

    # 5c. Pure pixel-level diode/zener/polcap, variable-passive, and coil pin/tap verification
    coil_stats: Dict[str, Any] = {}
    if binary is not None:
        reconcile_diodes_and_polcaps_pixel(
            binary,
            fused_elements,
            gray=gray,
            bgr=bgr,
            ocr_tokens=None,
        )
        _reconcile_vision_variable_passives_pixel(
            fused_elements,
            binary=binary,
            gray=gray,
            bgr=bgr,
        )
        coil_stats = refine_coil_ports_and_taps(
            binary,
            fused_elements,
            vg=vg,
            gray=gray,
            bgr=bgr,
        )

    # 5d. Attach confident native YOLO `cap_plus` polarity marks to adjacent caps/polcaps
    cap_plus_stats = _attach_vision_cap_plus_marks(
        vision_res,
        fused_elements,
        binary=binary,
        min_conf=0.35,
    )

    # 6. Fuse YOLO + vector dot junctions, T-junctions, and plain crossings
    all_j, dot_j, tee_j, all_c = _fuse_junctions_and_crossings_typed(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
        binary=binary,
        elements=fused_elements,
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
            "text_ghosts_suppressed": text_ghosts_suppressed,
            "vector_enriched": enriched_count,
            "vector_suppressed": suppressed_count,
            "vector_kept_fallback": len(fallback_elements),
            "junctions_fused": len(all_j),
            "dot_junctions_fused": len(dot_j),
            "t_junctions_fused": len(tee_j),
            "crossings_fused": len(all_c),
            "cap_plus_detected": len(getattr(vision_res, "cap_plus_marks", None) or ()),
            "cap_plus_attached": cap_plus_stats["attached"],
            "cap_plus_promoted_polcaps": cap_plus_stats["promoted"],
            "coils_refined": int(coil_stats.get("coils_refined", 0)),
            "coil_rotations_corrected": int(coil_stats.get("rotations_corrected", 0)),
            "tapped_coils": int(coil_stats.get("tapped_coils", 0)),
            "coil_taps_detected": int(coil_stats.get("taps_detected", 0)),
        },
    )


def fuse_vision_and_vector(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    mag_elements: List[DetectedElement],
    vec_elements: List[DetectedElement],
    ocr_tokens: List[AnnotatedTextToken],
    *,
    vision_conf_thresh: float = 0.28,
    vector_fallback_conf: float = 0.72,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
    search_radius: float = 95.0,
    binary: Optional[np.ndarray] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> FusionResult:
    """
    Fuse YOLOv11n-pose `VisionResult` with deterministic Stage 1-3 vector/magnetic
    elements and Stage 4 OCR tokens into a unified `FusionResult`.

    Delegates geometry fusion to `fuse_vision_and_vector_geometry` and then performs
    OCR vertical rescue, polcap/diode disambiguation, global OCR annotation, and
    borderline class reconciliation for backward compatibility.
    """
    geom = fuse_vision_and_vector_geometry(
        vision_res=vision_res,
        vg=vg,
        mag_elements=mag_elements,
        vec_elements=vec_elements,
        ocr_tokens_for_ghost_guard=ocr_tokens if ocr_tokens else None,
        vision_conf_thresh=vision_conf_thresh,
        vector_fallback_conf=vector_fallback_conf,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
        binary=binary,
        gray=gray,
        bgr=bgr,
    )

    fused_elements = geom.elements
    tokens_copy = copy.deepcopy(ocr_tokens)

    if binary is not None and tokens_copy:
        reconcile_diodes_and_polcaps_pixel(
            binary,
            fused_elements,
            gray=gray,
            bgr=bgr,
            ocr_tokens=tokens_copy,
        )

    if geom.vision_active and binary is not None and gray is not None and not vg.is_dense_sheet and tokens_copy:
        try:
            import cv2 as _cv2

            from backend.vector_decomp.ocr_annotator import _get_ocr_engine
            from backend.vector_decomp.vertical_ocr import extract_component_anchored_vertical_tokens

            ocr_rgb_v = gray if gray.ndim == 3 else _cv2.cvtColor(gray, _cv2.COLOR_GRAY2BGR)
            rescued_v = extract_component_anchored_vertical_tokens(
                ocr_rgb_v,
                binary,
                fused_elements,
                tokens_copy,
                bgr=bgr,
                eng=_get_ocr_engine(),
            )
            if rescued_v:
                for rtok in rescued_v:
                    rx, ry, rw, rh = rtok.bbox
                    ra = float(max(1, rw * rh))
                    skip_new = False
                    filtered_toks: List[AnnotatedTextToken] = []
                    for ot in tokens_copy:
                        ox, oy, ow, oh = ot.bbox
                        ix0, iy0 = max(rx, ox), max(ry, oy)
                        ix1, iy1 = min(rx + rw, ox + ow), min(ry + rh, oy + oh)
                        if ix1 > ix0 and iy1 > iy0:
                            inter = float((ix1 - ix0) * (iy1 - iy0))
                            cov = inter / float(max(1.0, min(ra, float(max(1, ow * oh)))))
                            if cov >= 0.40 and ot.role == rtok.role:
                                if (
                                    (len(ot.text) > len(rtok.text) and ot.text.upper().startswith(rtok.text.upper()))
                                    or ot.score >= rtok.score + 0.03
                                    or (len(ot.text) > len(rtok.text) and ot.score >= rtok.score - 0.08)
                                ):
                                    skip_new = True
                                elif rtok.score > ot.score + 0.04 or len(rtok.text) > len(ot.text):
                                    continue
                            elif cov >= 0.55 and ot.role == "other" and ot.score < rtok.score + 0.10:
                                continue
                        filtered_toks.append(ot)
                    if not skip_new:
                        filtered_toks.append(rtok)
                        tokens_copy = filtered_toks
        except Exception:
            _log.warning("fusion.fuse_vision_and_vector: optional step failed", exc_info=True)

    if geom.vision_active:
        _reconcile_polcap_diode_with_ocr_before_assign(
            fused_elements,
            tokens_copy,
            binary=binary,
            bgr=bgr,
        )

    annotated_elements, tokens_out, net_flags = annotate_elements_with_ocr(
        fused_elements,
        tokens_copy,
        search_radius=search_radius,
    )
    if geom.vision_active:
        _reconcile_borderline_classes_with_ocr(annotated_elements)

    return FusionResult(
        elements=annotated_elements,
        ocr_tokens=tokens_out,
        net_flags=net_flags,
        junctions=geom.junctions,
        crossings=geom.crossings,
        dot_junctions=geom.dot_junctions,
        t_junctions=geom.t_junctions,
        vision_active=geom.vision_active,
        stats=geom.stats,
    )
