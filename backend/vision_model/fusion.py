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
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionResult,
)

BBox = Tuple[int, int, int, int]

TYPE_FAMILY: Dict[str, str] = {
    "res": "res",
    "cap": "cap",
    "polcap": "cap",
    "ind": "mag",
    "transformer": "mag",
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
    "winding_axis",
    "bulge_dir",
    "pin_count",
    "circled",
    "antenna_type",
    "rail_port_count",
)

_TRANSISTOR_TYPES: Set[str] = {"npn", "pnp", "njf", "pjf", "nmos", "pmos"}
_DIODE_TYPES: Set[str] = {"diode", "zener"}
_IC_TYPES: Set[str] = {"opamp", "opamp2", "ic"}


@dataclass
class FusionResult:
    """Unified output of vision + vector + OCR fusion consumed by graph_tracer & cv_pipeline."""

    elements: List[DetectedElement]
    ocr_tokens: List[AnnotatedTextToken]
    net_flags: List[Dict[str, Any]]
    junctions: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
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
    for det in detections:
        thr = vision_conf_thresh
        if det.comp_type in ("gnd", "antenna"):
            thr = max(vision_conf_thresh + 0.08, 0.36)
        elif det.comp_type == "ic":
            # Real DIP/SIP ICs score >= 0.75; rejecting weak <0.45 boxes prevents border wire-loop FPs
            thr = max(vision_conf_thresh + 0.17, 0.45)
        if det.confidence < thr:
            continue
        if _is_border_terminal_distractor(det, vg):
            continue
        filtered.append(det)

    # Unify any co-linear wide DIP IC box fragments (e.g. left/right halves of a 16-pin DIP)
    from backend.vision_model.tiler import merge_collinear_ic_detections

    filtered = merge_collinear_ic_detections(filtered, 0, 0)

    # Sort descending by confidence; prioritize unified transformers & wide ICs over fragments
    filtered.sort(
        key=lambda d: (1 if d.comp_type in ("transformer", "ic") and d.confidence >= 0.35 else 0, d.confidence),
        reverse=True,
    )

    kept: List[VisionDetection] = []
    alt_class: List[Optional[Tuple[str, float]]] = []

    for det in filtered:
        suppressed = False
        dfam = _family_of(det.comp_type)
        for idx, prev in enumerate(kept):
            iou, contain, cdist = _bbox_metrics(det.bbox, prev.bbox)
            pfam = _family_of(prev.comp_type)

            # Unified transformer absorbs overlapping individual inductor coils inside its bbox
            if prev.comp_type == "transformer" and det.comp_type == "ind" and (contain >= 0.42 or iou >= 0.25):
                suppressed = True
                break

            same_fam = (dfam == pfam)
            max_dim = float(max(det.bbox[2], det.bbox[3], prev.bbox[2], prev.bbox[3], 1))
            if same_fam and (iou >= 0.45 or contain >= 0.68 or cdist <= 0.32 * max_dim):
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
            kept.append(det)
            alt_class.append(None)

    return list(zip(kept, alt_class))


def _vision_det_to_element(
    det: VisionDetection,
    alt: Optional[Tuple[str, float]],
    vg: VectorGraph,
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
        dx = max(0.0, ex - tok.cx, tok.cx - (ex + ew))
        dy = max(0.0, ey - tok.cy, tok.cy - (ey + eh))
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

        # Case A: Vision diode/zener WITHOUT confirmed vector diode triangle -> check nearby electrolytic OCR!
        if el.comp_type in _DIODE_TYPES and "triangle_id" not in ev and vis_conf < 0.90:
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

        # Case B: Vision polcap WITHOUT confirmed vector polcap evidence -> check nearby diode/zener OCR!
        elif (
            el.comp_type == "polcap"
            and ev.get("matched_vector_type") not in ("polcap", "cap")
            and vis_conf < 0.90
        ):
            d_pol = min((_el_tok_dist(el, t) for t in polcap_toks + cap_ref_toks), default=1e9)
            if d_pol <= 48.0:
                continue

            best_dt = None
            best_d = 60.0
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
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "zener" if best_dt.comp_hint == "zener" else "diode"
                diode_indices.append(idx)


def _should_keep_vector_fallback(
    ve: DetectedElement,
    origin: str,
    vector_fallback_conf: float,
    has_vision_detections: bool,
    vg: VectorGraph,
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

    if ctype == "gnd":
        return _is_valid_gnd_vector_fallback(ve) and ve.confidence >= max(0.84, vector_fallback_conf + 0.08)

    # Pioneer hatched-box & European hollow+solid electrolytic caps missed by vision
    if ctype == "polcap":
        if style == "pioneer_hatched_polcap" and int(ev.get("hatch_count", 0)) >= 2 and ve.confidence >= 0.90:
            return True
        if style in ("euro_hollow_solid", "euro_hollow_solid_3bar", "curved_plate") and ve.confidence >= 0.90:
            return True
        return False

    # Triangle-backed diodes/Zeners ONLY (reject noisy `segment_wedge` fallbacks when YOLO is active)
    if ctype in _DIODE_TYPES:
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
        if el.comp_type == "gnd":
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
            has_elec_rating = bool(ann.get("voltage_rating")) or bool(ann.get("recovered_micro_unit"))
            has_plus = bool((el.vector_evidence or {}).get("has_plus_mark"))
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
        if alt_cls and vis_conf < 0.62 and el.refdes:
            ref_info = classify_text_token(el.refdes)
            ref_hint = ref_info.get("comp_hint")
            if ref_hint and _family_of(ref_hint) == _family_of(alt_cls) and _family_of(ref_hint) != _family_of(el.comp_type):
                ann.setdefault("type_refined_from", el.comp_type)
                el.comp_type = alt_cls


# ---------------------------------------------------------------------------
# Junction & Crossing Fusion
# ---------------------------------------------------------------------------

def _fuse_junctions_and_crossings(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """
    Fuse YOLO-predicted junctions & insulated crossings with deterministic `vg.junctions`
    into conflict-free `(x, y, conf)` lists for `graph_tracer.py`.
    """
    merge_r = max(9.0, 2.8 * max(1.0, float(vg.avg_stroke_width)))
    merge_r2 = merge_r * merge_r

    # 1. Start with filtered YOLO junctions and crossings
    #    Each entry: [x, y, conf, has_vector_dot]
    juncs: List[List[Any]] = []
    crosses: List[List[Any]] = []

    if vision_res is not None:
        for vj in sorted(vision_res.junctions, key=lambda item: item.confidence, reverse=True):
            if vj.confidence < junc_conf_thresh:
                continue
            if all((vj.x - j[0]) ** 2 + (vj.y - j[1]) ** 2 > merge_r2 for j in juncs):
                juncs.append([float(vj.x), float(vj.y), float(vj.confidence), False])

        for vc in sorted(vision_res.crossings, key=lambda item: item.confidence, reverse=True):
            if vc.confidence < cross_conf_thresh:
                continue
            if all((vc.x - c[0]) ** 2 + (vc.y - c[1]) ** 2 > merge_r2 for c in crosses):
                crosses.append([float(vc.x), float(vc.y), float(vc.confidence)])

    # 2. Fuse deterministic vector junctions (`vg.junctions`)
    for gj in vg.junctions:
        gx, gy = float(gj.x), float(gj.y)
        is_dot = bool(gj.has_dot)
        is_tee = (getattr(gj, "kind", "dot") == "tee") or (gj.degree == 3 and not is_dot)

        # Check nearest YOLO junction
        best_j_idx = -1
        best_j_d2 = merge_r2
        for idx, j in enumerate(juncs):
            d2 = (gx - j[0]) ** 2 + (gy - j[1]) ** 2
            if d2 <= best_j_d2:
                best_j_d2 = d2
                best_j_idx = idx

        if best_j_idx >= 0:
            j = juncs[best_j_idx]
            # Vector wire intersection vertex is sub-pixel crisp; blend 60/40 if confirmed dot
            w_vec = 0.65 if is_dot else 0.45
            j[0] = w_vec * gx + (1.0 - w_vec) * j[0]
            j[1] = w_vec * gy + (1.0 - w_vec) * j[1]
            j[2] = min(0.99, max(j[2], 0.92 if is_dot else 0.80))
            j[3] = j[3] or is_dot
            continue

        # Check if a YOLO crossing sits at this exact spot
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
                # Confirmed solid vector dot wins over weak/moderate YOLO crossing
                juncs.append([gx, gy, 0.86, True])
                crosses.pop(near_cross_idx)
            # Otherwise trust YOLO crossing (e.g. thick bus crossing that fooled vector dot check!)
            continue

        # No YOLO prediction at this vertex: preserve clean vector dot / T-junction
        if is_dot:
            juncs.append([gx, gy, 0.85, True])
        elif is_tee:
            juncs.append([gx, gy, 0.72, False])

    # 3. Resolve any residual spatial conflict between final junctions and crossings
    final_juncs: List[Tuple[float, float, float]] = []
    final_crosses: List[Tuple[float, float, float]] = []

    suppressed_cross: Set[int] = set()
    for j in juncs:
        jx, jy, jconf, has_dot = j[0], j[1], j[2], j[3]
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
            final_juncs.append((round(jx, 2), round(jy, 2), round(float(jconf), 4)))

    for ci, c in enumerate(crosses):
        if ci not in suppressed_cross:
            final_crosses.append((round(c[0], 2), round(c[1], 2), round(float(c[2]), 4)))

    return final_juncs, final_crosses


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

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
) -> FusionResult:
    """
    Fuse YOLOv11n-pose `VisionResult` with deterministic Stage 1-3 vector/magnetic
    elements and Stage 4 OCR tokens into a unified `FusionResult`.

    When `vision_res` is None (or empty), cleanly falls back to pure deterministic
    vector + OCR annotation with zero regressions.
    """
    has_vision = (
        vision_res is not None
        and (bool(vision_res.detections) or bool(vision_res.junctions) or bool(vision_res.crossings))
    )

    if not has_vision:
        raw_elements = [copy.deepcopy(e) for e in (mag_elements + vec_elements)]
        tokens_copy = copy.deepcopy(ocr_tokens)
        annotated, tokens_out, net_flags = annotate_elements_with_ocr(
            raw_elements,
            tokens_copy,
            search_radius=search_radius,
        )
        vec_juncs = [
            (round(float(j.x), 2), round(float(j.y), 2), 0.90 if j.has_dot else 0.72)
            for j in vg.junctions
        ]
        return FusionResult(
            elements=annotated,
            ocr_tokens=tokens_out,
            net_flags=net_flags,
            junctions=vec_juncs,
            crossings=[],
            vision_active=False,
            stats={
                "vision_active": False,
                "vision_accepted": 0,
                "vector_enriched": 0,
                "vector_suppressed": 0,
                "vector_kept_fallback": len(annotated),
                "junctions_fused": len(vec_juncs),
                "crossings_fused": 0,
            },
        )

    assert vision_res is not None

    # 1. Convert filtered & cross-class-NMS'd VisionDetections -> DetectedElements
    kept_vis = _filter_and_dedup_vision_detections(vision_res.detections, vg, vision_conf_thresh)
    vis_elements: List[DetectedElement] = [
        _vision_det_to_element(det, alt, vg) for det, alt in kept_vis
    ]

    # 2. Special unification: if magnetic detector found a multi-winding transformer (`winding_count >= 2`)
    #    where YOLO emitted 2+ separate `ind`s inside its bbox (and no `transformer`), merge them into
    #    ONE unified transformer carrying BOTH magnetic evidence AND YOLO's exact winding pin keypoints!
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
            # Replace split vision inductors with the single unified transformer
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
    has_vis_dets = bool(vis_elements)

    for origin, ve in tagged_vec:
        match_idx = _match_vector_to_vision(ve, vis_elements)
        if match_idx is not None:
            _enrich_vision_with_vector(vis_elements[match_idx], ve, origin)
            enriched_count += 1
            suppressed_count += 1
        else:
            if _should_keep_vector_fallback(ve, origin, vector_fallback_conf, has_vis_dets, vg):
                ve.annotations.setdefault("source", "vector_fallback")
                ve.vector_evidence.setdefault("source", "vector_fallback")
                fallback_elements.append(ve)
            else:
                suppressed_count += 1

    # 3b. Suppress vision-only `antenna`/`ind` text-ghost FPs overlapping bold OCR labels
    #     (e.g. `VC1`/`TC1`/`TC2`/`T1` or `2SC945A`/`2SA733` with zero vector/magnetic support)
    text_ghosts_suppressed = 0
    if ocr_tokens:
        clean_vis: List[DetectedElement] = []
        for vd in vis_elements:
            if _is_ocr_text_ghost_vision_fp(vd, ocr_tokens, vg):
                text_ghosts_suppressed += 1
            else:
                clean_vis.append(vd)
        vis_elements = clean_vis

    # 4. Infer missing structural metadata (`circled`, `pin_count`, `winding_count`) on vision elements
    for vd in vis_elements:
        _infer_missing_structural_metadata(vd, vg)

    # 5. Assign deterministic unique element IDs before global OCR assignment
    fused_elements: List[DetectedElement] = []
    for idx, el in enumerate(vis_elements, start=1):
        el.id = f"vis_{idx}"
        fused_elements.append(el)
    for idx, el in enumerate(fallback_elements, start=1):
        el.id = f"vec_{idx}"
        fused_elements.append(el)

    # 6. Pre-OCR diode/polcap disambiguation + Global OCR annotation + borderline class reconciliation
    tokens_copy = copy.deepcopy(ocr_tokens)
    _reconcile_polcap_diode_with_ocr_before_assign(fused_elements, tokens_copy)
    annotated_elements, tokens_out, net_flags = annotate_elements_with_ocr(
        fused_elements,
        tokens_copy,
        search_radius=search_radius,
    )
    _reconcile_borderline_classes_with_ocr(annotated_elements)

    # 7. Fuse YOLO junctions & crossings with deterministic vector junctions
    fused_juncs, fused_crosses = _fuse_junctions_and_crossings(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
    )

    return FusionResult(
        elements=annotated_elements,
        ocr_tokens=tokens_out,
        net_flags=net_flags,
        junctions=fused_juncs,
        crossings=fused_crosses,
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
            "junctions_fused": len(fused_juncs),
            "crossings_fused": len(fused_crosses),
        },
    )
