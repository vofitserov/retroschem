"""
Hybrid Vision + Vector + OCR fusion module for RetroSchem.

Splits Layer-3 fusion cleanly into:
  1. Pure `vision_to_elements(...)`: converts offline YOLOv11n-pose detections
     (boxes, pixel-accurate pin keypoints, junctions, crossings) into
     `Element`s + deduplicated junctions/crossings WITHOUT touching pixel
     buffers or running verifiers.
  2. Configurable `VERIFIER_PIPELINE` + `run_verifiers(...)`: named, ordered
     pixel/polarity verification steps gated by `VerifierFlags`
     (`bjt_polarity_tta`, `diode_pixel`, `ind_tap_sides`, `polcap_plus`,
     `junction_dot_vs_tee`).
  3. Backward-compatible `fuse_vision_and_vector_geometry(...)` composing
     `vision_to_elements` -> `run_verifiers`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.common.geometry import iou_cover_xywh
from backend.ocr.classify import classify_text_token
from backend.recognition.core.config import VerifierFlags
from backend.recognition.core.types import CoilInfo, Element, Pin
from backend.recognition.core.vector_graph import VectorGraph
from backend.recognition.verifiers import transistor_arrow as _transistor_arrow_mod
from backend.recognition.verifiers.diode import (
    detect_diagonal_bridge_diodes,
    reconcile_diodes_and_polcaps_pixel,
    sync_diode_zener_rotation,
)
from backend.vintage_library import transform_point, transform_side
from backend.vision_model import detector as _detector_mod
from backend.vision_model import polarity_tta as _polarity_tta_mod
from backend.vision_model import tiler as _tiler_mod
from backend.vision_model.detector import suppress_crystal_cross_class_conflicts
from backend.vision_model.polarity_tta import part_number_overrides_polarity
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

    elements: List[Element]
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
    iou, cov1, cov2 = iou_cover_xywh(b1, b2)
    c1x, c1y = b1[0] + 0.5 * b1[2], b1[1] + 0.5 * b1[3]
    c2x, c2y = b2[0] + 0.5 * b2[2], b2[1] + 0.5 * b2[3]
    return iou, max(cov1, cov2), math.hypot(c1x - c2x, c1y - c2y)


# ---------------------------------------------------------------------------
# Vision Detection Filtering, Cross-Class NMS & Conversion
# ---------------------------------------------------------------------------

def _filter_and_dedup_vision_detections(
    detections: Sequence[VisionDetection],
    vg: VectorGraph,
    vision_conf_thresh: float,
    *,
    collinear_ics_merged: bool = False,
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

    if not collinear_ics_merged:
        # Unify any co-linear wide DIP IC box fragments (e.g. left/right halves of a 16-pin DIP)
        filtered = _tiler_mod.merge_collinear_ic_detections(filtered, 0, 0)

    # Resolve cross-class crystal conflicts (vs IC/cap/polcap/opamp/ind) via shared detector helper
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


def _build_ind_pins_and_taps(
    det: VisionDetection,
    *,
    end_min_conf: float = 0.20,
    tap_min_conf: float = _IND_TAP_MIN_CONF,
) -> Tuple[List[Pin], List[Dict[str, Any]], str]:
    """
    Convert an `ind` VisionDetection's `(p0, p1, tap1, tap2)` keypoints into
    normalized `Pin` objects and `coil_taps` metadata (with local R0 `"L"`/`"R"` exit sides).
    """
    rot = str(det.rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        rot = "R90" if det.bbox[2] > det.bbox[3] * 1.15 else "R0"
    axis = "H" if rot in ("R90", "R270") else "V"

    kp_by_name = {kp.name: kp for kp in (det.keypoints or ())}
    kp0 = kp_by_name.get("p0")
    kp1 = kp_by_name.get("p1")

    pins: List[Pin] = []
    for pname, kp in (("p0", kp0), ("p1", kp1)):
        if kp is not None and float(kp.conf) >= end_min_conf:
            pins.append(
                Pin(
                    name=pname,
                    x=float(kp.x),
                    y=float(kp.y),
                    conf=float(kp.conf),
                    side=infer_port_side(kp.x, kp.y, det.bbox),
                    source="vision",
                )
            )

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
        pins.append(
            Pin(
                name=t_name,
                x=round(tap["x"], 1),
                y=round(tap["y"], 1),
                conf=round(tap["conf"], 4),
                side=tap["world_side"],
                lead_exit_dir=tap["world_side"],
                local_side=tap["side"],
                tap_fraction=round(tap["t"], 3),
                lat_px=round(tap["lat_px"], 2),
                is_middle_tap=True,
                source="vision",
            )
        )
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

    return pins, coil_taps_meta, axis


def _refine_ind_tap_sides_pixel(
    binary: np.ndarray,
    elements: Sequence[Element],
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
        taps = el.coil.coil_taps if el.coil is not None else None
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
                for p in el.pins:
                    if p.is_middle_tap and str(p.name or "") == tname:
                        p.side = new_world
                        p.lead_exit_dir = new_world
                        p.local_side = new_local
        if el.vector_evidence is not None and el.coil is not None and el.coil.coil_taps is not None:
            el.vector_evidence["coil_taps"] = [dict(t) for t in el.coil.coil_taps]


def _vision_det_to_element(
    det: VisionDetection,
    alt: Optional[Tuple[str, float]],
) -> Element:
    """Convert a VisionDetection (with exact YOLO pose pin keypoints) into a typed Element."""
    ind_taps: List[Dict[str, Any]] = []
    ind_axis: Optional[str] = None
    if det.comp_type == "ind":
        pins, ind_taps, ind_axis = _build_ind_pins_and_taps(
            det, end_min_conf=0.20, tap_min_conf=_IND_TAP_MIN_CONF
        )
    else:
        pins = det.to_pins(min_conf=0.20)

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
# Post-OCR Borderline Visual Class Reconciliation
# ---------------------------------------------------------------------------

def _set_type_refined_from(el: Element, old_type: str) -> None:
    lbl = el.ensure_labels()
    if lbl.type_refined_from is None:
        lbl.type_refined_from = old_type


def _reconcile_borderline_classes_with_ocr(elements: List[Element]) -> None:
    """
    Reconcile borderline visual classes using attached OCR part numbers, SPICE values,
    and vintage ratings (e.g. Pioneer 10/25, 47/6, 0.1/35 -> polcap; 2SA* -> pnp;
    2SC* -> npn; 2SK* -> njf; 1S2473 -> diode; WZ-140 -> zener; TA7136P -> opamp).
    """
    for el in elements:
        if el.comp_type in ("gnd", "varres", "varcap", "crystal"):
            continue

        vis_conf = float(el.vision_conf if el.vision_conf is not None else el.confidence)
        alt_cls = el.vision_alt_class

        # 1. Explicit vintage part number reconciliation (unambiguous semiconductor/IC identity)
        if el.part_number:
            pn_info = classify_text_token(el.part_number)
            pn_hint = pn_info.get("comp_hint")
            if pn_hint and pn_hint != el.comp_type:
                same_fam = _family_of(pn_hint) == _family_of(el.comp_type)
                blocked = {pn_hint, el.comp_type} == {"npn", "pnp"} and not part_number_overrides_polarity(
                    el.polarity, el.comp_type, pn_hint
                )
                if not blocked and (same_fam or (alt_cls == pn_hint) or vis_conf < 0.62):
                    _set_type_refined_from(el, el.comp_type)
                    if el.comp_type in _DIODE_TYPES and pn_hint in _DIODE_TYPES:
                        sync_diode_zener_rotation(el, pn_hint)
                    else:
                        el.comp_type = pn_hint

        # 2. Capacitor <-> Electrolytic (polcap) reconciliation from OCR ratings/values
        lbl = el.labels
        pol = el.polarity
        has_elec_rating = bool(lbl and (lbl.voltage_rating or lbl.recovered_micro_unit))
        parsed_v = lbl.parsed_value if lbl is not None else None
        has_plus = bool(pol and pol.plus_mark) or bool((el.vector_evidence or {}).get("has_plus_mark"))

        if el.comp_type == "cap":
            if has_elec_rating:
                _set_type_refined_from(el, "cap")
                el.comp_type = "polcap"
            elif (
                isinstance(parsed_v, (int, float))
                and parsed_v >= 1e-6
                and (alt_cls == "polcap" or vis_conf < 0.72)
            ):
                _set_type_refined_from(el, "cap")
                el.comp_type = "polcap"
        elif el.comp_type == "polcap":
            # Non-polarized small values (pF / nF <= 220n) WITHOUT a Pioneer voltage rating (like 0.1/35)
            # and WITHOUT an explicit '+' mark are standard caps when visual class was borderline!
            # NEVER demote a polcap that carries a verified pixel '+' mark (`el.polarity.plus_mark`).
            if (
                not has_elec_rating
                and not has_plus
                and isinstance(parsed_v, (int, float))
                and 0.0 < parsed_v <= 2.2e-7
                and (alt_cls == "cap" or vis_conf < 0.78)
            ):
                _set_type_refined_from(el, "polcap")
                el.comp_type = "cap"

        # 3. Borderline cross-class tie-breaker via runner-up vision_alt_class + RefDes hint
        #    (Never flip an IC/op-amp to a discrete transistor just because vintage Japanese ICs use Q* RefDes,
        #     and never demote a pixel-verified `polcap` with `+` mark or `varres`/`varcap`!)
        if alt_cls and vis_conf < 0.62 and el.refdes:
            if el.comp_type == "polcap" and has_plus:
                continue
            if not (el.comp_type in ("ic", "opamp", "opamp2") and el.refdes.upper().startswith("Q")):
                ref_info = classify_text_token(el.refdes)
                ref_hint = ref_info.get("comp_hint")
                if ref_hint and _family_of(ref_hint) == _family_of(alt_cls) and _family_of(ref_hint) != _family_of(el.comp_type):
                    _set_type_refined_from(el, el.comp_type)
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


def _order_and_set_polcap_pins(el: Element, plus_side: str) -> None:
    """
    Order `el.pins` so `pins[0]` is `+` (`name="+"`, `extras["polarity"]="+"`, `side=plus_side`)
    and `pins[1]` is `-` (`name="-"`, `extras["polarity"]="-"`, `side=opp_side`).

    Guards against missing axial keypoints (e.g. a vertical `polcap` arriving with
    only `[T, L]` pins): only pairs two existing pins if they sit on opposite ends
    separated along the capacitor axis by `>= 0.35 * axis_span`. When only one valid
    axial pin exists, preserves it and synthesizes the missing opposite pin cleanly
    on the opposite bbox edge along the axial lead line.
    """
    opp_side = _POLCAP_OPP_SIDE[plus_side]
    bx, by, bw, bh = el.bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    is_vert = plus_side in ("T", "B")
    axis_span = float(bh if is_vert else bw)
    min_sep = 0.35 * max(1.0, axis_span)

    def _axial_sep(pa: Pin, pb: Pin) -> float:
        return abs(float(pa.y) - float(pb.y)) if is_vert else abs(float(pa.x) - float(pb.x))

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

    existing = [copy.deepcopy(p) for p in el.pins if p.x is not None and p.y is not None]
    by_side: Dict[str, Pin] = {}
    for p in existing:
        sd = str(p.side or "").upper()
        if sd in ("T", "B", "L", "R") and sd not in by_side:
            by_side[sd] = p

    pos_pin: Optional[Pin] = None
    neg_pin: Optional[Pin] = None

    # 1. Both explicit axial sides present and cleanly separated along capacitor axis
    if plus_side in by_side and opp_side in by_side:
        cand_p = copy.deepcopy(by_side[plus_side])
        cand_n = copy.deepcopy(by_side[opp_side])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_pin = cand_p
            neg_pin = cand_n

    # 2. Only ONE explicit axial side present (keep it, synthesize opposite pin along its axial lead!)
    if pos_pin is None and neg_pin is None:
        if plus_side in by_side and opp_side not in by_side:
            pos_pin = copy.deepcopy(by_side[plus_side])
            axis_c = float(pos_pin.x) if is_vert else float(pos_pin.y)
            nx, ny = _edge_point(opp_side, axis_c)
            neg_pin = Pin(x=nx, y=ny, source="cap_polarity_detector")
        elif opp_side in by_side and plus_side not in by_side:
            neg_pin = copy.deepcopy(by_side[opp_side])
            axis_c = float(neg_pin.x) if is_vert else float(neg_pin.y)
            px, py = _edge_point(plus_side, axis_c)
            pos_pin = Pin(x=px, y=py, source="cap_polarity_detector")

    # 3. Unlabeled-side pins fallback: accept extreme pair ONLY if separated >= 0.35 * axis_span
    if (pos_pin is None or neg_pin is None) and len(existing) >= 2:
        if plus_side == "T":
            ordered = sorted(existing, key=lambda p: float(p.y))
        elif plus_side == "B":
            ordered = sorted(existing, key=lambda p: -float(p.y))
        elif plus_side == "L":
            ordered = sorted(existing, key=lambda p: float(p.x))
        else:
            ordered = sorted(existing, key=lambda p: -float(p.x))
        cand_p, cand_n = copy.deepcopy(ordered[0]), copy.deepcopy(ordered[-1])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_pin = cand_p
            neg_pin = cand_n

    # 4. Final fallback: synthesize both pins cleanly on opposite bbox edges
    if pos_pin is None or neg_pin is None:
        axis_c = cx if is_vert else cy
        px, py = _edge_point(plus_side, axis_c)
        nx, ny = _edge_point(opp_side, axis_c)
        pos_pin = Pin(x=px, y=py, source="cap_polarity_detector")
        neg_pin = Pin(x=nx, y=ny, source="cap_polarity_detector")

    pos_pin.name = "+"
    pos_pin.extras["polarity"] = "+"
    pos_pin.side = plus_side

    neg_pin.name = "-"
    neg_pin.extras["polarity"] = "-"
    neg_pin.side = opp_side

    el.pins = [pos_pin, neg_pin]


def _attach_vision_cap_plus_marks(
    vision_res: Optional[VisionResult],
    elements: List[Element],
    *,
    binary: Optional[np.ndarray] = None,
    min_conf: float = 0.35,
) -> Dict[str, int]:
    """
    Attach confident native YOLO `cap_plus` detections (`conf >= min_conf`) to adjacent
    `cap` / `polcap` elements, promoting `cap -> polcap` when corroborated and setting
    canonical polarity rotation & ordered `[+, -]` pins.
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
        id(el) for el in cap_els if el.polarity is not None and el.polarity.plus_mark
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

        best_el: Optional[Element] = None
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
            tb = sum(1 for p in el.pins if str(p.side or "").upper() in ("T", "B"))
            lr = sum(1 for p in el.pins if str(p.side or "").upper() in ("L", "R"))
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
            best_lbl = best_el.labels
            corroborated = (
                pconf >= 0.50
                or best_el.vision_alt_class == "polcap"
                or bool(best_lbl and best_lbl.voltage_rating)
                or bool(best_lbl and best_lbl.recovered_micro_unit)
                or (has_ink_corrob and pconf >= 0.35)
                or (binary is None and pconf >= 0.42)
            )
            if not corroborated:
                continue
            _set_type_refined_from(best_el, "cap")
            best_el.comp_type = "polcap"
            promoted += 1

        best_el.rotation = PLUS_SIDE_TO_POLCAP_ROT[best_side]
        _order_and_set_polcap_pins(best_el, best_side)
        pol = best_el.ensure_polarity()
        pol.plus_mark = {
            "x": round(px, 1),
            "y": round(py, 1),
            "bbox": list(pm_bbox),
            "side": best_side,
            "confidence": round(pconf, 4),
            "source": "vision_cap_plus",
        }
        pol.positive_terminal_side = best_side
        best_el.vector_evidence["has_plus_mark"] = True
        best_el.vector_evidence["positive_terminal_side"] = best_side
        claimed_el_ids.add(id(best_el))
        attached += 1

    return {"attached": attached, "promoted": promoted}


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
    """
    Pure NN junction & insulated crossing deduplication (zero pixel access).

    Suppresses any YOLO `junction` or `crossing` within `14px` of a confident YOLO
    `cap_plus` detection (`conf >= 0.35`), then resolves overlapping junction/crossing
    pairs by confidence priority.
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
            final_juncs.append((round(jx, 2), round(jy, 2), round(float(jconf), 4)))

    for ci, c in enumerate(crosses):
        if ci not in suppressed_cross:
            final_crosses.append((round(c[0], 2), round(c[1], 2), round(float(c[2]), 4)))

    return final_juncs, final_crosses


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
    final_juncs, final_crosses = _dedup_junctions_and_crossings(
        vision_res,
        vg,
        junc_conf_thresh=junc_conf_thresh,
        cross_conf_thresh=cross_conf_thresh,
        cap_plus_suppress_conf=cap_plus_suppress_conf,
        cap_plus_suppress_radius_px=cap_plus_suppress_radius_px,
    )
    sw = max(1.0, float(vg.avg_stroke_width or 2.0))
    dot_juncs: List[Tuple[float, float, float]] = []
    tee_juncs: List[Tuple[float, float, float]] = []
    for pt in final_juncs:
        jkind = _classify_junction_dot_vs_tee(pt[0], pt[1], binary=binary, stroke_w=sw)
        if jkind == "dot":
            dot_juncs.append(pt)
        else:
            tee_juncs.append(pt)
    return final_juncs, dot_juncs, tee_juncs, final_crosses


# ---------------------------------------------------------------------------
# Pure Vision-to-Elements Conversion & Named Verifier Pipeline
# ---------------------------------------------------------------------------


def _has_vision_payload(vision_res: Optional[VisionResult]) -> bool:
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
    """
    Pure NN conversion step: filter, cross-class-NMS, and convert `VisionResult`
    boxes/keypoints/junctions/crossings into `Element`s + deduplicated
    junctions & crossings WITHOUT reading pixel arrays or running pixel verifiers.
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
        collinear_ics_merged=bool(getattr(vision_res, "_collinear_ics_merged", False)),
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
    """Pixel BJT body-ring / emitter-arrow check + multi-view TTA polarity refinement."""
    if not vctx.vision_active or vctx.gray is None:
        return
    _transistor_arrow_mod.annotate_transistor_pixels(vctx.elements, vctx.gray)
    if any(el.comp_type in ("npn", "pnp") for el in vctx.elements):
        det = vctx.detector if vctx.detector is not None else _detector_mod.get_detector()
        _polarity_tta_mod.refine_bjt_polarity(vctx.gray, vctx.elements, det)


def _verify_diode_pixel(vctx: VerifierContext) -> None:
    """Recover 45° diagonal bridge diodes and pixel-verify diode/zener/polcap orientation & class."""
    binary = vctx.binary
    if binary is None:
        return
    if not vctx.vg.is_dense_sheet:
        if vctx.vision_active:
            non_diode_existing = [el for el in vctx.elements if el.comp_type not in _DIODE_TYPES]
            diag_diodes = detect_diagonal_bridge_diodes(
                binary,
                existing_elements=non_diode_existing,
                bgr=vctx.bgr,
            )
            if diag_diodes:
                new_diag_diodes: List[Element] = []
                for bd in diag_diodes:
                    matched_diode: Optional[Element] = None
                    for el in vctx.elements:
                        if el.comp_type not in _DIODE_TYPES:
                            continue
                        iou_d, contain_d, _ = _bbox_metrics(bd.bbox, el.bbox)
                        if iou_d >= 0.20 or contain_d >= 0.25:
                            matched_diode = el
                            break
                    if matched_diode is not None:
                        mpol = matched_diode.ensure_polarity()
                        mpol.diagonal_bridge_diode = True
                        matched_diode.vector_evidence["diagonal_bridge_diode"] = True
                        bd_rot_dir = bd.polarity.diagonal_rot_dir if bd.polarity is not None else None
                        if bd_rot_dir and mpol.diagonal_rot_dir is None:
                            mpol.diagonal_rot_dir = bd_rot_dir
                        if bd.pins:
                            matched_diode.pins = [copy.deepcopy(p) for p in bd.pins]
                        matched_diode.rotation = bd.rotation
                    else:
                        new_diag_diodes.append(bd)

                for idx_d, bd in enumerate(new_diag_diodes, start=1):
                    bd.id = f"diag_{idx_d}"
                    vctx.elements.append(bd)
        else:
            diag_diodes = detect_diagonal_bridge_diodes(
                binary,
                existing_elements=vctx.elements,
                bgr=vctx.bgr,
            )
            for idx_d, bd in enumerate(diag_diodes, start=1):
                bd.id = f"diag_{idx_d}"
                vctx.elements.append(bd)

    reconcile_diodes_and_polcaps_pixel(
        binary,
        vctx.elements,
        gray=vctx.gray,
        bgr=vctx.bgr,
        ocr_tokens=None,
    )


def _verify_ind_tap_sides(vctx: VerifierContext) -> None:
    """Probe exiting tap wire ink on borderline spine-aligned `ind` middle taps."""
    if vctx.binary is None:
        return
    sw = float(getattr(vctx.vg, "avg_stroke_width", 2.4) or 2.4)
    _refine_ind_tap_sides_pixel(vctx.binary, vctx.elements, sw)


def _verify_polcap_plus(vctx: VerifierContext) -> None:
    """Attach confident YOLO `cap_plus` marks to adjacent `cap`/`polcap` elements."""
    cap_plus_stats = _attach_vision_cap_plus_marks(
        vctx.vision_res,
        vctx.elements,
        binary=vctx.binary,
        min_conf=0.35,
    )
    vctx.stats["cap_plus_attached"] = cap_plus_stats["attached"]
    vctx.stats["cap_plus_promoted_polcaps"] = cap_plus_stats["promoted"]


def _verify_junction_dot_vs_tee(vctx: VerifierContext) -> None:
    """Classify fused junction points into filled solder `'dot'` vs 3-way `'tee'` junctions."""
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
    """
    Execute the ordered `VERIFIER_PIPELINE` steps enabled by `verifiers` (all enabled
    when `verifiers=None`) against `elements` and `junctions`.

    Mutates `elements` in place and returns a `GeometryFusionResult` with verified
    elements, separated dot/tee junctions, crossings, and verifier telemetry.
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
    """
    Layer 3 Geometry-Only Fusion: pure `vision_to_elements(...)` followed by
    configurable `run_verifiers(...)` (`verifiers=None` enables all verifiers).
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

