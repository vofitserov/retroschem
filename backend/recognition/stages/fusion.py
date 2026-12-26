"""Stage 3 — Hybrid Vision-to-Element Fusion and Ordered Verifier Pipeline.

Splits Layer-3 fusion cleanly into:
  1. Pure `vision_to_elements(...)`: converts offline YOLOv11n-pose detections
     (boxes, pixel-accurate pin keypoints, junctions, crossings) into typed
     `Element`s + deduplicated junctions/crossings WITHOUT touching pixel
     buffers or running verifiers.
  2. Configurable `VERIFIER_PIPELINE` + `run_verifiers(...)`: named, ordered
     pixel/polarity verification steps gated by `VerifierFlags`
     (`bjt_polarity_tta`, `diode_pixel`, `ind_tap_sides`, `polcap_plus`,
     `junction_dot_vs_tee`).
  3. Composed `fuse_vision_and_vector_geometry(...)` running
     `vision_to_elements` -> `run_verifiers`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.common.geometry import iou_cover_xywh
from backend.recognition.coils.tap_probe import (
    _IND_TAP_MIN_CONF,
    build_ind_pins_and_taps,
    compute_ind_tap_geometry,
    refine_ind_tap_sides_pixel,
)
from backend.recognition.core.config import VerifierFlags
from backend.recognition.core.types import CoilInfo, Element, Pin
from backend.recognition.core.vector_graph import VectorGraph
from backend.recognition.verifiers import dual_gate_mosfet as _dual_gate_mosfet_mod
from backend.recognition.verifiers import polarity_tta as _polarity_tta_mod
from backend.recognition.verifiers import transistor_arrow as _transistor_arrow_mod
from backend.recognition.verifiers.diode import reconcile_diodes_and_polcaps_pixel
from backend.recognition.verifiers.polcap_plus import (
    PLUS_SIDE_TO_POLCAP_ROT,
    attach_vision_cap_plus_marks,
    order_and_set_polcap_pins,
)
from backend.vision_model import detector as _detector_mod
from backend.vision_model.detector import suppress_crystal_cross_class_conflicts
from backend.vision_model.schema import VisionDetection, VisionResult, infer_port_side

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
    "nmos_dg": "transistor",
    "opamp": "ic",
    "opamp2": "ic",
    "ic": "ic",
    "voltage": "source",
    "current": "source",
    "gnd": "gnd",
}


@dataclass
class GeometryFusionResult:
    """Geometry-only output of Stage 3 fusion (components, dot/T junctions, crossings, telemetry)."""

    elements: List[Element]
    junctions: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    dot_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    t_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    crossings: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, conf)
    vision_active: bool = False
    stats: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Geometry & Keypoint Conversion Helpers
# ---------------------------------------------------------------------------


def _family_of(comp_type: str) -> str:
    """Map a fine component class name to its canonical cross-class NMS family.

    Stage: Stage 3 (Component Fusion — Cross-Class NMS).
    Inputs: Component type string `comp_type`.
    Outputs: Canonical family label from `TYPE_FAMILY`, or `comp_type` itself if unmapped.
    """
    return TYPE_FAMILY.get(comp_type, comp_type)


def _bbox_metrics(b1: BBox, b2: BBox) -> Tuple[float, float, float]:
    """Compute IoU, max min-area containment, and center distance between two XYWH boxes.

    Stage: Stage 3 (Component Fusion — Cross-Class NMS).
    Inputs: Two bounding boxes `b1`, `b2` as `(x, y, w, h)` integer tuples in `work_px`.
    Outputs: Tuple `(iou, max_containment, center_distance_px)`.
    """
    iou, cov1, cov2 = iou_cover_xywh(b1, b2)
    c1x, c1y = b1[0] + 0.5 * b1[2], b1[1] + 0.5 * b1[3]
    c2x, c2y = b2[0] + 0.5 * b2[2], b2[1] + 0.5 * b2[3]
    return iou, max(cov1, cov2), math.hypot(c1x - c2x, c1y - c2y)


def detection_to_pins(det: VisionDetection, *, min_conf: float = 0.25) -> List[Pin]:
    """Convert visible keypoints on a pure `VisionDetection` into typed `Pin` objects.

    Stage: Stage 3 (Component Fusion — Pure Vision-to-Element Conversion).
    Inputs: `det` (`VisionDetection` in `work_px`) and minimum keypoint confidence `min_conf`.
    Outputs: List of typed `Pin` objects tagged `source="vision"` with inferred bbox side.
    """
    pins: List[Pin] = []
    for kp in det.keypoints:
        if kp.conf < min_conf:
            continue
        pins.append(
            Pin(
                name=kp.name,
                x=float(kp.x),
                y=float(kp.y),
                conf=float(kp.conf),
                side=infer_port_side(kp.x, kp.y, det.bbox),
                source="vision",
            )
        )
    return pins


# ---------------------------------------------------------------------------
# Vision Detection Filtering, Cross-Class NMS & Conversion
# ---------------------------------------------------------------------------


def _filter_and_dedup_vision_detections(
    detections: Sequence[VisionDetection],
    vg: VectorGraph,
    vision_conf_thresh: float,
    *,
    postprocessed: bool = False,
) -> List[Tuple[VisionDetection, Optional[Tuple[str, float]]]]:
    """Filter low-confidence detections and deduplicate overlapping multi-class predictions.

    Stage: Stage 3 (Component Fusion — Filtering & Cross-Class NMS).
    Inputs: Raw `detections` sequence (`work_px`), `vg` (`VectorGraph` carrying `is_dense_sheet`),
        base `vision_conf_thresh`, and `postprocessed` flag skipping redundant crystal NMS.
    Outputs: List of `(kept_detection, runner_up_alt_class_or_none)` tuples for element creation.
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

    if not postprocessed:
        # Resolve cross-class crystal conflicts for un-postprocessed synthetic detection lists
        filtered = suppress_crystal_cross_class_conflicts(filtered)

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

    for det in filtered:
        suppressed = False
        dfam = _family_of(det.comp_type)
        for idx, prev in enumerate(kept):
            iou, contain, cdist = _bbox_metrics(det.bbox, prev.bbox)
            pfam = _family_of(prev.comp_type)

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

            if not same_fam:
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
            alt_class.append((det.alt_class, float(det.alt_conf)) if det.alt_class else None)

    return list(zip(kept, alt_class))


def _vision_det_to_element(
    det: VisionDetection,
    alt: Optional[Tuple[str, float]],
) -> Element:
    """Convert one filtered `VisionDetection` with YOLO pin keypoints into a typed `Element`.

    Stage: Stage 3 (Component Fusion — Pure Vision-to-Element Conversion).
    Inputs: `det` (`VisionDetection` in `work_px`) and optional runner-up `(alt_class, alt_conf)`.
    Outputs: Newly constructed `Element` with typed pins, `CoilInfo`, variable-passive/crystal
        metadata, and `vector_evidence` provenance dict.
    """
    ind_taps: List[Dict[str, Any]] = []
    ind_axis: Optional[str] = None
    if det.comp_type == "ind":
        pins, ind_taps, ind_axis = build_ind_pins_and_taps(
            det, end_min_conf=0.20, tap_min_conf=_IND_TAP_MIN_CONF
        )
    else:
        pins = detection_to_pins(det, min_conf=0.20)

    vis_conf = round(float(det.confidence), 4)
    ev: Dict[str, Any] = {
        "source": "vision",
        "vision_class": det.comp_type,
        "vision_conf": vis_conf,
        "keypoint_count": len(det.keypoints),
        "vision_port_count": sum(1 for p in pins if p.source == "vision"),
    }
    coil_info: Optional[CoilInfo] = None
    variable_symbol: Any = None
    crystal_terminals: Optional[int] = None

    if det.comp_type == "ind":
        if ind_axis or ind_taps:
            coil_info = CoilInfo(
                winding_axis=ind_axis,
                is_tapped_coil=True if ind_taps else None,
                has_center_tap=True if ind_taps else None,
                coil_taps=[dict(t) for t in ind_taps] if ind_taps else None,
            )
        if ind_axis:
            ev["winding_axis"] = ind_axis
        if ind_taps:
            ev["is_tapped_coil"] = True
            ev["has_center_tap"] = True
            ev["coil_taps"] = [dict(t) for t in ind_taps]
    elif det.comp_type == "varres":
        w_pin = next((p for p in pins if str(p.name or "").upper() == "W"), None)
        var_info: Dict[str, Any] = {
            "kind": "wiper_pot" if w_pin is not None else "diag_arrow",
            "source": "vision",
            "confidence": vis_conf,
        }
        if w_pin is not None:
            var_info["wiper_side"] = str(w_pin.side if w_pin.side is not None else "R")
            var_info["wiper_x"] = round(float(w_pin.x), 1) if w_pin.x is not None else 0.0
            var_info["wiper_y"] = round(float(w_pin.y), 1) if w_pin.y is not None else 0.0
        variable_symbol = dict(var_info)
        ev["variable_symbol"] = dict(var_info)
    elif det.comp_type == "varcap":
        var_info = {
            "kind": "vision_varcap",
            "source": "vision",
            "confidence": vis_conf,
        }
        variable_symbol = dict(var_info)
        ev["variable_symbol"] = dict(var_info)
    elif det.comp_type == "crystal":
        has_gnd_kp = any(
            str(p.name or "").strip().lower() == "gnd"
            and (1.0 if p.conf is None else float(p.conf)) >= 0.25
            for p in pins
        )
        n_terms = 3 if has_gnd_kp else 2
        crystal_terminals = n_terms
        ev["crystal_terminals"] = n_terms

    return Element(
        id="",
        comp_type=det.comp_type,
        bbox=det.bbox,
        cx=float(det.cx),
        cy=float(det.cy),
        rotation=det.rotation or "R0",
        confidence=float(det.confidence),
        pins=pins,
        vector_evidence=ev,
        crystal_terminals=crystal_terminals,
        vision_conf=vis_conf,
        vision_alt_class=alt[0] if alt is not None else None,
        vision_alt_conf=round(float(alt[1]), 4) if alt is not None else None,
        variable_symbol=variable_symbol,
        coil=coil_info,
        extras={"source": "vision"},
    )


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
    """Classify a fused electrical junction point as filled solder `'dot'` vs 3-way `'tee'`.

    Stage: Stage 3 (Component Fusion — Verifier Step `junction_dot_vs_tee`).
    Inputs: Junction point `(x, y)` in `work_px`, optional text-free `binary` ink mask,
        and wire `stroke_w` in px.
    Outputs: String `'dot'` or `'tee'`.
    """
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


def _dedup_junctions_and_crossings(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
    cap_plus_suppress_conf: float = 0.35,
    cap_plus_suppress_radius_px: float = 14.0,
) -> Tuple[
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
]:
    """Filter NN junctions/crossings, suppress `cap_plus` overlaps, and spatially deduplicate.

    Stage: Stage 3 (Component Fusion — Pure Vision-to-Element Conversion).
    Inputs: `vision_res` (`VisionResult`), `vg` (`VectorGraph` stroke width), confidence
        thresholds (`junc_conf_thresh`, `cross_conf_thresh`), and `cap_plus` suppression
        parameters (`cap_plus_suppress_conf`, `cap_plus_suppress_radius_px`).
    Outputs: Tuple `(junctions, crossings)` of rounded `(x, y, conf)` tuples in `work_px`.
    """
    if vision_res is None:
        return [], []

    cp_r2 = float(cap_plus_suppress_radius_px) ** 2
    cap_plus_pts = [
        (float(pm.x), float(pm.y))
        for pm in (getattr(vision_res, "cap_plus_marks", None) or ())
        if float(getattr(pm, "confidence", getattr(pm, "conf", 0.0))) >= cap_plus_suppress_conf
    ]
    raw_j = [
        (round(float(vj.x), 2), round(float(vj.y), 2), round(float(vj.confidence), 4))
        for vj in sorted(vision_res.junctions, key=lambda item: item.confidence, reverse=True)
        if vj.confidence >= junc_conf_thresh
        and not any((float(vj.x) - px) ** 2 + (float(vj.y) - py) ** 2 <= cp_r2 for px, py in cap_plus_pts)
    ]
    raw_c = [
        (round(float(vc.x), 2), round(float(vc.y), 2), round(float(vc.confidence), 4))
        for vc in sorted(vision_res.crossings, key=lambda item: item.confidence, reverse=True)
        if vc.confidence >= cross_conf_thresh
        and not any((float(vc.x) - px) ** 2 + (float(vc.y) - py) ** 2 <= cp_r2 for px, py in cap_plus_pts)
    ]
    if vision_res.postprocessed:
        return raw_j, raw_c

    merge_r2 = max(9.0, 2.8 * max(1.0, float(vg.avg_stroke_width or 2.0))) ** 2
    accepted: List[Tuple[float, float]] = []
    final_j: List[Tuple[float, float, float]] = []
    final_c: List[Tuple[float, float, float]] = []
    combined = sorted(
        [(True, *pt) for pt in raw_j] + [(False, *pt) for pt in raw_c],
        key=lambda t: (t[3], t[0]),
        reverse=True,
    )
    for is_j, x, y, conf in combined:
        if any((x - ax) ** 2 + (y - ay) ** 2 <= merge_r2 for ax, ay in accepted):
            continue
        accepted.append((x, y))
        (final_j if is_j else final_c).append((x, y, conf))
    return final_j, final_c


# ---------------------------------------------------------------------------
# Pure Vision-to-Elements Conversion & Named Verifier Pipeline
# ---------------------------------------------------------------------------


def _has_vision_payload(vision_res: Optional[VisionResult]) -> bool:
    """Return whether `vision_res` represents an active vision inference output.

    Stage: Stage 3 (Component Fusion — Vision Activity Check).
    Inputs: Optional `vision_res` (`VisionResult`).
    Outputs: `True` if `vision_res` has a model name or any detections/junctions/crossings/marks.
    """
    return (
        vision_res is not None
        and (
            bool(getattr(vision_res, "model_name", ""))
            or bool(vision_res.detections)
            or bool(vision_res.junctions)
            or bool(vision_res.crossings)
            or bool(getattr(vision_res, "cap_plus_marks", None))
        )
    )


def vision_to_elements(
    vision_res: Optional[VisionResult],
    vg: VectorGraph,
    *,
    vision_conf_thresh: float = 0.28,
    junc_conf_thresh: float = 0.28,
    cross_conf_thresh: float = 0.28,
) -> GeometryFusionResult:
    """Convert raw `VisionResult` detections/junctions/crossings into typed elements without pixel I/O.

    Stage: Stage 3 (Component Fusion — Pure Vision-to-Element Conversion).
    Inputs: Optional `vision_res` (`VisionResult` in `work_px`), `vg` (`VectorGraph`), and
        confidence thresholds (`vision_conf_thresh`, `junc_conf_thresh`, `cross_conf_thresh`).
    Outputs: `GeometryFusionResult` with filtered `Element`s, deduplicated junctions/crossings,
        and telemetry stats (no pixel verifiers executed).
    """
    if not _has_vision_payload(vision_res):
        return GeometryFusionResult(
            elements=[],
            junctions=[],
            dot_junctions=[],
            t_junctions=[],
            crossings=[],
            vision_active=False,
            stats={
                "vision_active": False,
                "vision_accepted": 0,
                "junctions_fused": 0,
                "dot_junctions_fused": 0,
                "t_junctions_fused": 0,
                "crossings_fused": 0,
            },
        )

    assert vision_res is not None

    kept_vis = _filter_and_dedup_vision_detections(
        vision_res.detections,
        vg,
        vision_conf_thresh,
        postprocessed=bool(vision_res.postprocessed),
    )
    elements: List[Element] = []
    for idx, (det, alt) in enumerate(kept_vis, start=1):
        el = _vision_det_to_element(det, alt)
        el.id = f"vis_{idx}"
        elements.append(el)

    all_j, all_c = _dedup_junctions_and_crossings(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
    )

    return GeometryFusionResult(
        elements=elements,
        junctions=all_j,
        dot_junctions=list(all_j),
        t_junctions=[],
        crossings=all_c,
        vision_active=True,
        stats={
            "vision_active": True,
            "vision_model": vision_res.model_name,
            "vision_inference_ms": round(float(vision_res.inference_ms), 2),
            "vision_accepted": len(elements),
            "junctions_fused": len(all_j),
            "dot_junctions_fused": len(all_j),
            "t_junctions_fused": 0,
            "crossings_fused": len(all_c),
            "cap_plus_detected": len(getattr(vision_res, "cap_plus_marks", None) or ()),
            "cap_plus_attached": 0,
            "cap_plus_promoted_polcaps": 0,
        },
    )


@dataclass
class VerifierContext:
    """Mutable working state threaded through the ordered `VERIFIER_PIPELINE`."""

    elements: List[Element]
    vg: VectorGraph
    vision_res: Optional[VisionResult] = None
    junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    dot_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    t_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    crossings: List[Tuple[float, float, float]] = field(default_factory=list)
    binary: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None
    bgr: Optional[np.ndarray] = None
    vision_active: bool = False
    detector: Optional[Any] = None
    stats: Dict[str, Any] = field(default_factory=dict)
    executed: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class VerifierStep:
    """Named, flag-gated verification step in `VERIFIER_PIPELINE`."""

    name: str
    fn: Callable[[VerifierContext], None]


def _verify_bjt_polarity_tta(vctx: VerifierContext) -> None:
    """Run pixel BJT arrow verification and multi-view TTA polarity refinement.

    Stage: Stage 3 (Component Fusion — Verifier Step `bjt_polarity_tta`).
    Inputs: `vctx` (`VerifierContext` providing `elements`, `gray`, `vision_active`, and `detector`).
    Outputs: None (mutates BJT elements' polarity annotations and `comp_type` in place).
    """
    if not vctx.vision_active or vctx.gray is None:
        return
    _transistor_arrow_mod.annotate_transistor_pixels(vctx.elements, vctx.gray)
    _dual_gate_mosfet_mod.annotate_dual_gate_mosfets(vctx.elements, vctx.gray)
    if any(el.comp_type in ("npn", "pnp") for el in vctx.elements):
        det = vctx.detector if vctx.detector is not None else _detector_mod.get_detector()
        _polarity_tta_mod.refine_bjt_polarity(vctx.gray, vctx.elements, det)


def _verify_diode_pixel(vctx: VerifierContext) -> None:
    """Run axial silhouette verification on diode, Zener, and polcap elements.

    Stage: Stage 3 (Component Fusion — Verifier Step `diode_pixel`).
    Inputs: `vctx` (`VerifierContext` providing `binary`, `elements`, `gray`, and `bgr`).
    Outputs: None (mutates element polarity verdicts and rotations in place).
    """
    binary = vctx.binary
    if binary is None:
        return
    reconcile_diodes_and_polcaps_pixel(
        binary,
        vctx.elements,
        gray=vctx.gray,
        bgr=vctx.bgr,
    )


def _verify_ind_tap_sides(vctx: VerifierContext) -> None:
    """Probe exiting tap wire ink on borderline spine-aligned `ind` middle taps.

    Stage: Stage 3 (Component Fusion — Verifier Step `ind_tap_sides`).
    Inputs: `vctx` (`VerifierContext` providing `binary`, `elements`, and `vg.avg_stroke_width`).
    Outputs: None (mutates `coil_taps` and matching tap `Pin` exit directions in place).
    """
    if vctx.binary is None:
        return
    sw = float(getattr(vctx.vg, "avg_stroke_width", 2.4) or 2.4)
    refine_ind_tap_sides_pixel(vctx.binary, vctx.elements, sw)


def _verify_polcap_plus(vctx: VerifierContext) -> None:
    """Attach confident YOLO `cap_plus` marks to adjacent `cap`/`polcap` elements.

    Stage: Stage 3 (Component Fusion — Verifier Step `polcap_plus`).
    Inputs: `vctx` (`VerifierContext` providing `vision_res`, `elements`, `binary`, and `stats`).
    Outputs: None (mutates matched capacitor elements and records attachment/promotion counts in `vctx.stats`).
    """
    cap_plus_stats = attach_vision_cap_plus_marks(
        vctx.vision_res,
        vctx.elements,
        binary=vctx.binary,
        min_conf=0.35,
    )
    vctx.stats["cap_plus_attached"] = cap_plus_stats["attached"]
    vctx.stats["cap_plus_promoted_polcaps"] = cap_plus_stats["promoted"]


def _verify_junction_dot_vs_tee(vctx: VerifierContext) -> None:
    """Partition fused junction points into filled solder `'dot'` vs 3-way `'tee'` lists.

    Stage: Stage 3 (Component Fusion — Verifier Step `junction_dot_vs_tee`).
    Inputs: `vctx` (`VerifierContext` providing `junctions`, `binary`, and `vg.avg_stroke_width`).
    Outputs: None (sets `vctx.dot_junctions` and `vctx.t_junctions` in place).
    """
    sw = max(1.0, float(vctx.vg.avg_stroke_width or 2.0))
    dot_j: List[Tuple[float, float, float]] = []
    tee_j: List[Tuple[float, float, float]] = []
    for pt in vctx.junctions:
        jkind = _classify_junction_dot_vs_tee(pt[0], pt[1], binary=vctx.binary, stroke_w=sw)
        if jkind == "dot":
            dot_j.append(pt)
        else:
            tee_j.append(pt)
    vctx.dot_junctions = dot_j
    vctx.t_junctions = tee_j


VERIFIER_PIPELINE: Tuple[VerifierStep, ...] = (
    VerifierStep("bjt_polarity_tta", _verify_bjt_polarity_tta),
    VerifierStep("diode_pixel", _verify_diode_pixel),
    VerifierStep("ind_tap_sides", _verify_ind_tap_sides),
    VerifierStep("polcap_plus", _verify_polcap_plus),
    VerifierStep("junction_dot_vs_tee", _verify_junction_dot_vs_tee),
)


def run_verifiers(
    elements: List[Element],
    *,
    vg: VectorGraph,
    vision_res: Optional[VisionResult] = None,
    junctions: Optional[Sequence[Tuple[float, float, float]]] = None,
    crossings: Optional[Sequence[Tuple[float, float, float]]] = None,
    binary: Optional[np.ndarray] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    verifiers: Optional[VerifierFlags] = None,
    vision_active: Optional[bool] = None,
    detector: Optional[Any] = None,
) -> GeometryFusionResult:
    """Execute enabled steps of `VERIFIER_PIPELINE` in canonical order on fused elements.

    Stage: Stage 3 (Component Fusion — Verifier Pipeline Orchestrator).
    Inputs: Mutable `elements` list (`work_px`), `vg` (`VectorGraph`), optional `vision_res`,
        `junctions`, `crossings`, text-free image buffers (`binary`, `gray`, `bgr`),
        optional `verifiers` (`VerifierFlags`; all enabled when `None`), `vision_active` flag,
        and optional ONNX `detector` instance.
    Outputs: `GeometryFusionResult` with verified elements, separated dot/tee junctions,
        crossings, and verifier telemetry; mutates `elements` in place.
    """
    flags = verifiers if verifiers is not None else VerifierFlags()
    is_vis = bool(vision_active) if vision_active is not None else _has_vision_payload(vision_res)
    j_list = list(junctions or ())
    c_list = list(crossings or ())

    vctx = VerifierContext(
        elements=elements,
        vg=vg,
        vision_res=vision_res,
        junctions=j_list,
        dot_junctions=list(j_list),
        t_junctions=[],
        crossings=c_list,
        binary=binary,
        gray=gray,
        bgr=bgr,
        vision_active=is_vis,
        detector=detector,
        stats={},
    )

    for step in VERIFIER_PIPELINE:
        if bool(getattr(flags, step.name, True)):
            step.fn(vctx)
            vctx.executed.append(step.name)

    stats: Dict[str, Any] = {
        "junctions_fused": len(vctx.junctions),
        "dot_junctions_fused": len(vctx.dot_junctions),
        "t_junctions_fused": len(vctx.t_junctions),
        "crossings_fused": len(vctx.crossings),
        "verifiers_run": list(vctx.executed),
    }
    if is_vis:
        stats["cap_plus_attached"] = int(vctx.stats.get("cap_plus_attached", 0))
        stats["cap_plus_promoted_polcaps"] = int(vctx.stats.get("cap_plus_promoted_polcaps", 0))

    return GeometryFusionResult(
        elements=vctx.elements,
        junctions=vctx.junctions,
        dot_junctions=vctx.dot_junctions,
        t_junctions=vctx.t_junctions,
        crossings=vctx.crossings,
        vision_active=is_vis,
        stats=stats,
    )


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
    verifiers: Optional[VerifierFlags] = None,
    detector: Optional[Any] = None,
) -> GeometryFusionResult:
    """Run Stage-3 geometry fusion: pure `vision_to_elements` followed by `run_verifiers`.

    Stage: Stage 3 (Component Fusion — Primary Entry Point).
    Inputs: Optional `vision_res` (`VisionResult` in `work_px`), `vg` (`VectorGraph`),
        detection/junction/crossing confidence thresholds, optional text-free image buffers
        (`binary`, `gray`, `bgr`), optional `verifiers` (`VerifierFlags`), and optional `detector`.
    Outputs: `GeometryFusionResult` merging base vision stats and verifier telemetry.
    """
    base = vision_to_elements(
        vision_res,
        vg,
        vision_conf_thresh=vision_conf_thresh,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
    )
    verified = run_verifiers(
        base.elements,
        vg=vg,
        vision_res=vision_res,
        junctions=base.junctions,
        crossings=base.crossings,
        binary=binary,
        gray=gray,
        bgr=bgr,
        verifiers=verifiers,
        vision_active=base.vision_active,
        detector=detector,
    )
    merged_stats = dict(base.stats)
    merged_stats.update(verified.stats)
    verified.stats = merged_stats
    return verified


_attach_vision_cap_plus_marks = attach_vision_cap_plus_marks
_order_and_set_polcap_pins = order_and_set_polcap_pins
_build_ind_pins_and_taps = build_ind_pins_and_taps
_refine_ind_tap_sides_pixel = refine_ind_tap_sides_pixel

__all__ = [
    "BBox",
    "GeometryFusionResult",
    "PLUS_SIDE_TO_POLCAP_ROT",
    "TYPE_FAMILY",
    "VERIFIER_PIPELINE",
    "VerifierContext",
    "VerifierStep",
    "_attach_vision_cap_plus_marks",
    "_bbox_metrics",
    "_build_ind_pins_and_taps",
    "_classify_junction_dot_vs_tee",
    "_dedup_junctions_and_crossings",
    "_family_of",
    "_filter_and_dedup_vision_detections",
    "_order_and_set_polcap_pins",
    "_refine_ind_tap_sides_pixel",
    "_vision_det_to_element",
    "attach_vision_cap_plus_marks",
    "build_ind_pins_and_taps",
    "compute_ind_tap_geometry",
    "detection_to_pins",
    "fuse_vision_and_vector_geometry",
    "order_and_set_polcap_pins",
    "reconcile_diodes_and_polcaps_pixel",
    "refine_ind_tap_sides_pixel",
    "run_verifiers",
    "vision_to_elements",
]
