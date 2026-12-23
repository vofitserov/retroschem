"""
5-Stage Layered Circuit Decomposition Engine for RetroSchem.

Strictly separates vintage schematic extraction into four clean geometric/semantic
layers followed by proximity-based circuit labeling so text and dotted/dashed block
outlines never confuse component recognition or wire tracing:

  Layer 1 — BackgroundLayer (`extract_background_layer`):
      Detects dotted, dashed, and dash-dot circuit-block outlines and masks them out
      while strictly protecting perpendicular crossing wires and actively healing any
      solid wire intersections across the masked outline.

  Layer 2 — TextLayer (`extract_text_layer`):
      Runs multi-orientation OCR (0° horizontal + dual-orientation 90° CW/CCW vertical)
      to capture part numbers, nominal values, transistor codes, IC codes, voltage points,
      external connection numbers, RefDes, and net labels — preserving exact bounding
      coordinates, reading direction (`"H"`, `"V"`, `"V_DOWN"`), angle (`0°/90°/270°`),
      and semantic category. Safely masks text glyphs from both binary and grayscale
      canvases while keeping every intersecting wire solidly connected.

  Layer 3 — ComponentsLayer (`extract_components_layer`):
      Runs YOLOv11n-pose + pixel diode/bridge detectors on the
      dotted-line-free, text-free canvas (`no_text_gray`, `no_text_binary`) to detect
      resistors, capacitors, transistors, diodes, coils, transformers, ICs, op-amps,
      grounds, AND all wire connection junctions (`dot_junctions`, `t_junctions`,
      `plain_crossings`) plus board-edge `external_ports` with their exact connection
      points.

  Layer 4 — LineLayer (`extract_line_layer`):
      Runs crossing-aware wire tracing between component connection points, dot/T
      junctions, plain crossings, and external connection points, enforcing zero
      dangling tips and zero unconnected floating wires.

  Stage 5 — Proximity Labeling (`label_circuit_from_layers`):
      After all four layers are built, uses horizontal and vertical proximity (plus
      direction-aligned affinity and E24/part-number priors) to associate part numbers,
      RefDes, nominal values, and net labels onto the placed circuit components and
      nets while preserving exact Layer 4 pin coordinates.
"""

from __future__ import annotations

import copy
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    TextNoteModel,
    WireModel,
)
from backend.vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    get_world_pins,
    normalize_vintage_value,
    snap_to_grid,
    transform_point,
)

from ..common.scale import (
    context_stroke_width,
    ensure_scale,
    median_symbol_span,
    median_text_height,
    update_scale,
)
from .external_ports import ExternalPort, detect_external_edge_ports
from .graph_tracer import (
    GraphTraceResult,
    build_grid_aligned_ic_geometry,
    trace_and_project_schematic_topology,
)
from .ic_pin_extractor import (
    bind_traced_nets_to_ic_pins,
    enrich_ic_elements_with_pins,
)
from .ocr_annotator import (
    annotate_elements_with_ocr,
    classify_token_category,
    extract_ocr_tokens,
)
from .schema import AnnotatedTextToken, DetectedElement, VecJunction, VecRect, VecSegment, VectorGraph
from .transistor_pins import TRANSISTOR_TYPES, rotation_preserving_roles
from .wire_repair import DottedDashedResult, empty_dotted_dashed_result, estimate_wire_stroke_width
from ..common.color import non_neutral_ink_mask
from ..common.geometry import auto_grid_scale, encode_png_b64, iou_cover_xywh, stroke_width
import logging

_log = logging.getLogger(__name__)

try:
    from backend.vision_model.detector import get_detector as _get_vision_detector
except Exception:  # pragma: no cover - optional vision model package
    _get_vision_detector = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Layer Data Models
# ---------------------------------------------------------------------------

@dataclass
class JunctionPoint:
    """Explicit wire-connection junction or crossing point in `ComponentsLayer`."""

    x: float
    y: float
    kind: str  # "dot" | "tee" | "crossing"
    confidence: float = 0.85
    source: str = "fused"  # "vision" | "vector" | "fused"

    def to_tuple(self) -> Tuple[float, float, float]:
        return (round(float(self.x), 2), round(float(self.y), 2), round(float(self.confidence), 4))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "kind": self.kind,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }


@dataclass
class BackgroundLayer:
    """Layer 1: Dotted/dashed circuit-block outlines masked with solid intersections healed."""

    orig_gray: np.ndarray
    orig_binary: np.ndarray
    orig_bgr: Optional[np.ndarray]
    clean_gray: np.ndarray
    clean_binary: np.ndarray
    clean_bgr: Optional[np.ndarray]
    dotted_mask: np.ndarray
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    border_segments: List[VecSegment] = field(default_factory=list)
    counts_by_kind: Dict[str, int] = field(default_factory=dict)
    healed_intersections: int = 0
    stroke_width: float = 2.0
    # Module/block-outline-only clean canvas for Layer 3 symbol detection (masks dash-dot,
    # dotted, and long circuit-block outlines while preserving short internal symbol dashes
    # such as ganged-capacitor shafts & transformer shield-can walls; Layer 4 still masks 100%).
    outline_mask: Optional[np.ndarray] = None
    symbol_clean_binary: Optional[np.ndarray] = None
    symbol_clean_gray: Optional[np.ndarray] = None
    symbol_clean_bgr: Optional[np.ndarray] = None
    outline_detection_deferred: bool = False
    # Cached 6-channel neural `wire_field` predictions from Layer 3 -> reused in Layer 4
    # with ZERO redundant ONNX forward passes!
    neural_probs_u8: Optional[np.ndarray] = None
    neural_probs_stride: int = 0
    neural_outlines_used: bool = False

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "dotted_pixels_masked": int(np.count_nonzero(self.dotted_mask)),
            "dotted_tracks": len(self.dotted_tracks),
            "border_segments": len(self.border_segments),
            "counts_by_kind": dict(self.counts_by_kind),
            "healed_intersections": int(self.healed_intersections),
            "stroke_width": round(float(self.stroke_width), 2),
        }


@dataclass
class TextLayer:
    """Layer 2: OCR tokens (with coordinates, reading direction & category) + clean text-free canvas."""

    tokens: List[AnnotatedTextToken]
    text_mask: np.ndarray
    no_text_binary: np.ndarray
    no_text_gray: np.ndarray
    no_text_bgr: Optional[np.ndarray]
    healed_intersections: int = 0
    counts_by_category: Dict[str, int] = field(default_factory=dict)
    counts_by_direction: Dict[str, int] = field(default_factory=dict)
    symbol_no_text_binary: Optional[np.ndarray] = None
    pass1_boxes_erased: int = 0
    pass2_residual_detected: int = 0
    pass2_boxes_cleaned: int = 0
    pass2_pixels_cleaned: int = 0
    raw_text_mask: Optional[np.ndarray] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "token_count": len(self.tokens),
            "text_pixels_masked": int(np.count_nonzero(self.text_mask)),
            "healed_intersections": int(self.healed_intersections),
            "counts_by_category": dict(self.counts_by_category),
            "counts_by_direction": dict(self.counts_by_direction),
            "pass1_boxes_erased": int(self.pass1_boxes_erased),
            "pass2_residual_detected": int(self.pass2_residual_detected),
            "pass2_boxes_cleaned": int(self.pass2_boxes_cleaned),
            "pass2_pixels_cleaned": int(self.pass2_pixels_cleaned),
        }


@dataclass
class ComponentsLayer:
    """Layer 3: Geometry-only components, pin connection points, dot/T junctions, crossings & external ports."""

    vector_graph: VectorGraph
    elements: List[DetectedElement]
    grounds: List[DetectedElement]
    dot_junctions: List[JunctionPoint] = field(default_factory=list)
    t_junctions: List[JunctionPoint] = field(default_factory=list)
    plain_crossings: List[JunctionPoint] = field(default_factory=list)
    external_ports: List[ExternalPort] = field(default_factory=list)
    plus_marks: List[Dict[str, Any]] = field(default_factory=list)
    plus_junctions_suppressed: int = 0
    plus_mask: Optional[np.ndarray] = None
    variable_passive_stats: Dict[str, Any] = field(default_factory=dict)
    vision_res: Optional[Any] = None
    fusion_stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_elements(self) -> List[DetectedElement]:
        return list(self.elements) + list(self.grounds)

    @property
    def junction_tuples(self) -> List[Tuple[float, float, float]]:
        return [j.to_tuple() for j in self.dot_junctions] + [j.to_tuple() for j in self.t_junctions]

    @property
    def crossing_tuples(self) -> List[Tuple[float, float, float]]:
        return [c.to_tuple() for c in self.plain_crossings]

    def to_summary_dict(self) -> Dict[str, Any]:
        type_counts = Counter(el.comp_type for el in self.elements)
        return {
            "component_count": len(self.elements),
            "ground_count": len(self.grounds),
            "components_by_type": dict(type_counts),
            "varres": int(type_counts.get("varres", 0)),
            "varcap": int(type_counts.get("varcap", 0)),
            "crystal": int(type_counts.get("crystal", 0)),
            "cap_plus_marks": len(self.plus_marks),
            "plus_junctions_suppressed": int(self.plus_junctions_suppressed),
            "dot_junctions": len(self.dot_junctions),
            "t_junctions": len(self.t_junctions),
            "plain_crossings": len(self.plain_crossings),
            "external_ports": len(self.external_ports),
            "vision_active": bool(self.fusion_stats.get("vision_active", False)),
            "text_ghosts_suppressed": int(self.fusion_stats.get("text_ghosts_suppressed", 0)),
        }


@dataclass
class LineLayer:
    """Layer 4: Connected wire graph linking component ports, junctions, crossings & external ports."""

    components: List[ComponentModel]
    comp_elements: List[DetectedElement]
    wires: List[WireModel]
    junctions: List[JunctionModel]
    labels: List[NetLabelModel]
    trace_result: GraphTraceResult
    grid_scale: float
    offset_x: float
    offset_y: float
    px_to_sch: Callable[[float, float], Tuple[int, int]]

    def to_summary_dict(self) -> Dict[str, Any]:
        rep = getattr(self.trace_result, "repair_stats", None) or {}
        return {
            "wire_count": len(self.wires),
            "traced_segments": len(self.trace_result.traced_segments),
            "traced_junctions": len(self.trace_result.traced_junctions),
            "traced_crossings": len(self.trace_result.traced_crossings),
            "schematic_junctions": len(self.junctions),
            "net_count": len(self.trace_result.net_to_comp_indices),
            "dangling_tips_remaining": int(rep.get("dangling_tips_remaining", 0)),
            "floating_segments_dropped": int(rep.get("floating_segments_dropped", 0)),
        }


def _net_sort_key(net_name: str) -> Tuple[int, int, str]:
    up = (net_name or "").strip().upper()
    if up in ("0", "GND", "EARTH"):
        return (0, 0, up)
    m = re.fullmatch(r"N(\d+)", up)
    if m:
        return (2, int(m.group(1)), up)
    return (1, 0, up)


def build_layers_catalog(
    *,
    bg_summary: Dict[str, Any],
    bg_items: List[Dict[str, Any]],
    text_summary: Dict[str, Any],
    ocr_tokens: Sequence[AnnotatedTextToken],
    comp_summary: Dict[str, Any],
    components: Sequence[ComponentModel],
    comp_elements: Sequence[DetectedElement],
    plus_marks: Sequence[Dict[str, Any]],
    dot_junctions: Sequence[Dict[str, Any]],
    t_junctions: Sequence[Dict[str, Any]],
    plain_crossings: Sequence[Dict[str, Any]],
    external_ports: Sequence[ExternalPort],
    lines_summary: Dict[str, Any],
    trace_result: GraphTraceResult,
    labeling_summary: Dict[str, Any],
    notes: Sequence[TextNoteModel],
) -> List[Dict[str, Any]]:
    """
    Build the canonical 5-stage `meta["layers"]["catalog"]` array shared identically
    between single-tile (`layers.py`) and full-sheet (`large_sheet_pipeline.py`) pipelines.
    """
    # ---- Stage 1: Background & Dotted Outlines ----
    s1_summary = {
        "dotted_pixels_masked": int(bg_summary.get("dotted_pixels_masked", 0)),
        "dotted_tracks": int(bg_summary.get("dotted_tracks", 0)),
        "border_segments": int(bg_summary.get("border_segments", 0)),
        "excluded_blocks": int(bg_summary.get("excluded_blocks", 0)),
        "counts_by_kind": dict(bg_summary.get("counts_by_kind") or {}),
        "healed_intersections": int(bg_summary.get("healed_intersections", 0)),
        "stroke_width": round(float(bg_summary.get("stroke_width", 2.0)), 2),
    }
    stage1 = {
        "id": "layer_background",
        "stage": 1,
        "title": "Background & Dotted Outlines",
        "short_label": "Background",
        "description": "Dotted/dashed circuit-block outlines, excluded non-circuit blocks, and healed solid wire intersections.",
        "preview_key": "layer_background",
        "item_count": len(bg_items),
        "summary": s1_summary,
        "items": list(bg_items),
    }

    # ---- Stage 2: Text & OCR Labels ----
    text_items: List[Dict[str, Any]] = []
    used_toks = 0
    for t in ocr_tokens:
        is_used = bool(t.assigned_element_id)
        if is_used:
            used_toks += 1
        text_items.append(
            {
                "text": str(t.text),
                "raw_text": str(t.raw_text),
                "role": str(t.role),
                "category": str(t.category or ""),
                "direction": str(t.direction or "H"),
                "angle_deg": float(t.angle_deg or 0.0),
                "score": round(float(t.score), 3),
                "bbox": [int(v) for v in t.bbox],
                "used": is_used,
                "assigned_element_id": t.assigned_element_id,
                "comp_hint": t.comp_hint,
            }
        )
    s2_summary = {
        "total": len(text_items),
        "used": used_toks,
        "unassigned": max(0, len(text_items) - used_toks),
        "text_pixels_masked": int(text_summary.get("text_pixels_masked", 0)),
        "healed_intersections": int(text_summary.get("healed_intersections", 0)),
        "by_category": dict(text_summary.get("counts_by_category") or {}),
        "by_direction": dict(text_summary.get("counts_by_direction") or {}),
    }
    stage2 = {
        "id": "layer_text",
        "stage": 2,
        "title": "Text & OCR Labels",
        "short_label": "Text",
        "description": "Multi-orientation OCR tokens (H/V) extracted and masked before component detection.",
        "preview_key": "layer_text",
        "item_count": len(text_items),
        "summary": s2_summary,
        "items": text_items,
    }

    # ---- Stage 3: Components, Polarity & Topology ----
    comp_by_type = Counter(c.type for c in components)
    el_id_to_comp: Dict[str, ComponentModel] = {}
    comp_items: List[Dict[str, Any]] = []
    labeled_comp_items: List[Dict[str, Any]] = []

    for idx_c, comp in enumerate(components):
        el = comp_elements[idx_c] if idx_c < len(comp_elements) else None
        el_id = el.id if el is not None else comp.id
        el_id_to_comp[el_id] = comp
        ann = comp.annotations or {}
        pm = ann.get("plus_mark")
        plus_side = ann.get("positive_terminal_side") or (pm.get("side") if isinstance(pm, dict) else None)
        has_plus = isinstance(pm, dict)
        var_sym = bool(ann.get("variable_symbol")) or comp.type in ("varres", "varcap")
        ref_str = (comp.refdes or "").strip()
        ref_src = str(ann.get("refdes_source") or ("ocr" if ref_str else "none"))
        bbox_list = list(comp.source_bbox) if comp.source_bbox else (list(el.bbox) if el is not None else [0, 0, 0, 0])
        ports_list = ann.get("ports") or (el.ports if el is not None else [])
        ic_pins_list = ann.get("ic_pins") or []
        port_cnt = len(ic_pins_list) if ic_pins_list else len(ports_list)

        comp_items.append(
            {
                "id": comp.id,
                "element_id": el_id,
                "type": comp.type,
                "refdes": ref_str,
                "refdes_source": ref_src,
                "value": comp.value,
                "part_number": comp.part_number,
                "rotation": comp.rotation,
                "confidence": round(float(comp.confidence), 3),
                "bbox": [int(v) for v in bbox_list],
                "port_count": int(port_cnt),
                "plus_side": plus_side,
                "has_plus_mark": has_plus,
                "variable_symbol": var_sym,
            }
        )
        labeled_comp_items.append(
            {
                "id": comp.id,
                "refdes": ref_str,
                "refdes_source": ref_src,
                "type": comp.type,
                "value": comp.value,
                "part_number": comp.part_number,
                "model": comp.model,
                "rotation": comp.rotation,
                "confidence": round(float(comp.confidence), 3),
                "bbox": [int(v) for v in bbox_list],
                "plus_side": plus_side,
                "variable_symbol": var_sym,
            }
        )

    pm_items: List[Dict[str, Any]] = []
    for pm in plus_marks:
        if not isinstance(pm, dict):
            continue
        el_id = str(pm.get("element_id") or "")
        matched_c = el_id_to_comp.get(el_id)
        bb_pm = pm.get("bbox")
        pm_items.append(
            {
                "element_id": el_id,
                "comp_id": matched_c.id if matched_c is not None else str(pm.get("comp_id") or ""),
                "refdes": (matched_c.refdes or "").strip() if matched_c is not None else str(pm.get("refdes") or "").strip(),
                "x": round(float(pm.get("x", 0.0)), 2),
                "y": round(float(pm.get("y", 0.0)), 2),
                "bbox": [int(round(float(v))) for v in bb_pm] if isinstance(bb_pm, (list, tuple)) and len(bb_pm) == 4 else [],
                "side": str(pm.get("side") or ""),
                "confidence": round(float(pm.get("confidence", 0.9)), 3),
            }
        )

    junc_items: List[Dict[str, Any]] = []
    for j in dot_junctions:
        junc_items.append(
            {
                "x": round(float(j.get("x", 0.0)), 2),
                "y": round(float(j.get("y", 0.0)), 2),
                "kind": "dot",
                "confidence": round(float(j.get("confidence", 0.85)), 3),
                "source": str(j.get("source") or "fused"),
            }
        )
    for j in t_junctions:
        junc_items.append(
            {
                "x": round(float(j.get("x", 0.0)), 2),
                "y": round(float(j.get("y", 0.0)), 2),
                "kind": "tee",
                "confidence": round(float(j.get("confidence", 0.85)), 3),
                "source": str(j.get("source") or "fused"),
            }
        )

    cross_items: List[Dict[str, Any]] = [
        {
            "x": round(float(c.get("x", 0.0)), 2),
            "y": round(float(c.get("y", 0.0)), 2),
            "kind": "crossing",
            "confidence": round(float(c.get("confidence", 0.85)), 3),
            "source": str(c.get("source") or "fused"),
        }
        for c in plain_crossings
    ]

    port_items: List[Dict[str, Any]] = [
        {
            "name": str(ep.label_name),
            "pin_number": ep.pin_number,
            "edge_side": str(ep.edge_side),
            "kind": str(ep.kind),
            "x": round(float(ep.x), 2),
            "y": round(float(ep.y), 2),
            "confidence": round(float(ep.confidence), 3),
        }
        for ep in external_ports
    ]

    s3_summary = {
        "components": len(components),
        "grounds": int(comp_summary.get("ground_count", 0)),
        "by_type": dict(comp_by_type),
        "varres": int(comp_by_type.get("varres", 0)),
        "varcap": int(comp_by_type.get("varcap", 0)),
        "crystal": int(comp_by_type.get("crystal", 0)),
        "polcaps": int(comp_by_type.get("polcap", 0)),
        "cap_plus_marks": len(pm_items),
        "plus_junctions_suppressed": int(comp_summary.get("plus_junctions_suppressed", 0)),
        "dot_junctions": len(dot_junctions),
        "t_junctions": len(t_junctions),
        "plain_crossings": len(cross_items),
        "external_ports": len(port_items),
    }
    stage3 = {
        "id": "layer_components",
        "stage": 3,
        "title": "Components, Polarity & Topology",
        "short_label": "Components",
        "description": "Detected schematic symbols (including varres/varcap), capacitor (+) polarity marks, dot/T junctions, insulated crossings, and external ports.",
        "preview_key": "layer_components",
        "item_count": len(comp_items) + len(pm_items) + len(junc_items) + len(cross_items) + len(port_items),
        "summary": s3_summary,
        "items": {
            "components": comp_items,
            "plus_marks": pm_items,
            "junctions": junc_items,
            "crossings": cross_items,
            "external_ports": port_items,
        },
    }

    # ---- Stage 4: Connected Wire Lines & Nets ----
    seg_counts_by_net: Counter[str] = Counter()
    for ts in getattr(trace_result, "traced_segments", ()) or ():
        nname = (ts.net_name or "").strip()
        if nname:
            seg_counts_by_net[nname] += 1

    pins_by_net: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_net_pins: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    def _add_net_pin(net_name: str, comp: ComponentModel, pin_name: str) -> None:
        nn = (net_name or "").strip()
        if not nn:
            return
        pname = str(pin_name or "pin")
        key = (comp.id, pname)
        if key in seen_net_pins[nn]:
            return
        seen_net_pins[nn].add(key)
        pins_by_net[nn].append(
            {
                "comp_id": comp.id,
                "refdes": (comp.refdes or "").strip(),
                "comp_type": comp.type,
                "pin": pname,
            }
        )

    el_pin_nets = getattr(trace_result, "element_pin_nets", None) or {}
    comp_touches = getattr(trace_result, "comp_touches", None) or {}
    for idx_c, comp in enumerate(components):
        el = comp_elements[idx_c] if idx_c < len(comp_elements) else None
        # 1. Bound IC/opamp pins
        for ip in (comp.annotations or {}).get("ic_pins") or []:
            if isinstance(ip, dict) and ip.get("net"):
                _add_net_pin(str(ip["net"]), comp, str(ip.get("pin") or "pin"))
        # 2. Named element pin-to-net bindings
        if el is not None and el.id in el_pin_nets:
            for pname, nname in (el_pin_nets.get(el.id) or {}).items():
                _add_net_pin(str(nname), comp, str(pname))
        # 3. Direct traced pin touches
        for touch in comp_touches.get(idx_c, ()) or ():
            if touch.net_name:
                _add_net_pin(str(touch.net_name), comp, str(touch.port_name or touch.side or "pin"))

    all_net_names: Set[str] = set(seg_counts_by_net.keys()) | set(pins_by_net.keys())
    for nname in (getattr(trace_result, "net_to_comp_indices", None) or {}).keys():
        if nname:
            all_net_names.add(str(nname))

    net_items: List[Dict[str, Any]] = []
    for nname in sorted(all_net_names, key=_net_sort_key):
        cpins = pins_by_net.get(nname, [])
        net_items.append(
            {
                "net_name": nname,
                "is_ground": nname.upper() in ("0", "GND", "EARTH"),
                "segment_count": int(seg_counts_by_net.get(nname, 0)),
                "connected_pin_count": len(cpins),
                "connected_pins": cpins,
            }
        )

    s4_summary = {
        "segments": int(lines_summary.get("traced_segments", len(getattr(trace_result, "traced_segments", ()) or ()))),
        "wires": int(lines_summary.get("wire_count", 0)),
        "nets": len(net_items),
        "junctions": int(lines_summary.get("traced_junctions", 0)),
        "crossings": int(lines_summary.get("traced_crossings", 0)),
        "dangling_endpoints": int(lines_summary.get("dangling_tips_remaining", 0)),
        "floating_segments_dropped": int(lines_summary.get("floating_segments_dropped", 0)),
    }
    stage4 = {
        "id": "layer_lines",
        "stage": 4,
        "title": "Connected Wire Lines & Nets",
        "short_label": "Lines",
        "description": "Crossing-aware wire segments stitched into electrical nets with zero dangling tips.",
        "preview_key": "layer_lines",
        "item_count": len(net_items),
        "summary": s4_summary,
        "items": net_items,
    }

    # ---- Stage 5: Final Annotated Schematic ----
    labeled_ref_cnt = sum(1 for c in components if (c.refdes or "").strip())
    unlabeled_ref_cnt = len(components) - labeled_ref_cnt
    note_items: List[Dict[str, Any]] = [
        {"id": n.id, "text": n.text, "x": int(n.x), "y": int(n.y)}
        for n in notes
    ]
    s5_summary = {
        "total_components": len(components),
        "labeled_refdes": labeled_ref_cnt,
        "unlabeled_refdes": unlabeled_ref_cnt,
        "values_assigned": int(labeling_summary.get("values_assigned", 0)),
        "part_numbers_assigned": int(labeling_summary.get("part_numbers_assigned", sum(1 for c in components if c.part_number))),
        "types_refined": int(labeling_summary.get("types_refined", 0)),
        "notes_emitted": len(note_items),
    }
    stage5 = {
        "id": "detections",
        "stage": 5,
        "title": "Final Annotated Schematic",
        "short_label": "Final",
        "description": "Proximity-labeled components with diagram RefDes (no auto-numbers), nominal values, part numbers, and notes.",
        "preview_key": "detections",
        "item_count": len(labeled_comp_items) + len(note_items),
        "summary": s5_summary,
        "items": {
            "labeled_components": labeled_comp_items,
            "notes": note_items,
        },
    }

    return [stage1, stage2, stage3, stage4, stage5]


@dataclass
class LayeredDecomposition:
    """Full 5-stage layered decomposition bundle (Layers 1-4 + Stage 5 Labeling)."""

    background: BackgroundLayer
    text: TextLayer
    components: ComponentsLayer
    lines: Optional[LineLayer]
    labeled_components: List[ComponentModel]
    labels: List[NetLabelModel]
    notes: List[TextNoteModel]
    labeling_stats: Dict[str, Any] = field(default_factory=dict)

    def to_meta_dict(self) -> Dict[str, Any]:
        bg_sum = self.background.to_summary_dict()
        txt_sum = self.text.to_summary_dict()
        comp_sum = self.components.to_summary_dict()
        line_sum = (
            self.lines.to_summary_dict()
            if self.lines is not None
            else {
                "wire_count": 0,
                "traced_segments": 0,
                "traced_junctions": 0,
                "traced_crossings": 0,
                "schematic_junctions": 0,
                "net_count": 0,
                "dangling_tips_remaining": 0,
                "floating_segments_dropped": 0,
            }
        )
        lbl_sum = dict(self.labeling_stats)

        # Build Stage 1 itemized dotted outline / border regions
        bg_items: List[Dict[str, Any]] = []
        if self.background.border_segments:
            for idx_b, bs in enumerate(self.background.border_segments, start=1):
                x0 = int(round(min(bs.x1, bs.x2)))
                y0 = int(round(min(bs.y1, bs.y2)))
                bw_s = max(1, int(round(abs(bs.x2 - bs.x1))))
                bh_s = max(1, int(round(abs(bs.y2 - bs.y1))))
                kind_b = str(getattr(bs, "kind", "") or getattr(bs, "role", "border") or "border")
                slen = round(float(math.hypot(bs.x2 - bs.x1, bs.y2 - bs.y1)), 1)
                bg_items.append(
                    {
                        "kind": "border_segment",
                        "subtype": kind_b,
                        "orient": str(bs.orient or ("H" if bw_s >= bh_s else "V")),
                        "bbox": [x0, y0, bw_s, bh_s],
                        "length": slen,
                        "label": f"{bs.orient or 'H'} {kind_b} outline #{idx_b} ({int(round(slen))}px)",
                    }
                )
        else:
            for idx_t, (orient, coord, s0, s1) in enumerate(self.background.dotted_tracks, start=1):
                span = round(abs(float(s1) - float(s0)), 1)
                if orient == "H":
                    bbox_t = [int(round(min(s0, s1))), int(round(coord)) - 2, max(1, int(round(span))), 4]
                else:
                    bbox_t = [int(round(coord)) - 2, int(round(min(s0, s1))), 4, max(1, int(round(span)))]
                bg_items.append(
                    {
                        "kind": "dotted_track",
                        "subtype": "dotted",
                        "orient": str(orient),
                        "bbox": bbox_t,
                        "length": span,
                        "label": f"{orient} dotted track #{idx_t} ({int(round(span))}px)",
                    }
                )

        catalog = build_layers_catalog(
            bg_summary=bg_sum,
            bg_items=bg_items,
            text_summary=txt_sum,
            ocr_tokens=self.text.tokens,
            comp_summary=comp_sum,
            components=self.labeled_components,
            comp_elements=(self.lines.comp_elements if self.lines is not None else self.components.elements),
            plus_marks=self.components.plus_marks,
            dot_junctions=[j.to_dict() for j in self.components.dot_junctions],
            t_junctions=[j.to_dict() for j in self.components.t_junctions],
            plain_crossings=[c.to_dict() for c in self.components.plain_crossings],
            external_ports=self.components.external_ports,
            lines_summary=line_sum,
            trace_result=(self.lines.trace_result if self.lines is not None else GraphTraceResult()),
            labeling_summary=lbl_sum,
            notes=self.notes,
        )

        return {
            "architecture": "5_stage_layered_v1",
            "background": bg_sum,
            "text": txt_sum,
            "components": comp_sum,
            "lines": line_sum,
            "labeling": lbl_sum,
            "catalog": catalog,
        }


# ---------------------------------------------------------------------------
# Solid Wire Intersection Healing & Grayscale Painting Helpers
# ---------------------------------------------------------------------------

def _build_thin_masks(bin_arr: np.ndarray, max_half_thick: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute per-pixel thinness masks matching `_measure_h_arm` and `_measure_v_arm` exactly."""
    h, w = bin_arr.shape[:2]
    k = max(1, int(max_half_thick))
    zero = (bin_arr == 0).astype(np.int32)

    cs_v = np.cumsum(zero, axis=0)
    top_clear = np.ones((h, w), dtype=np.bool_)
    if h > 1:
        up_cnt = cs_v[:-1].copy()
        if h - 1 > k:
            up_cnt[k:] -= cs_v[: h - 1 - k]
        top_clear[1:] = up_cnt > 0
    bot_clear = np.ones((h, w), dtype=np.bool_)
    if h > 1:
        idx_dn = np.minimum(h - 1, np.arange(h - 1) + k)
        bot_clear[:-1] = (cs_v[idx_dn] - cs_v[:-1]) > 0
    h_thin = top_clear & bot_clear

    cs_h = np.cumsum(zero, axis=1)
    lt_clear = np.ones((h, w), dtype=np.bool_)
    if w > 1:
        lt_cnt = cs_h[:, :-1].copy()
        if w - 1 > k:
            lt_cnt[:, k:] -= cs_h[:, : w - 1 - k]
        lt_clear[:, 1:] = lt_cnt > 0
    rt_clear = np.ones((h, w), dtype=np.bool_)
    if w > 1:
        idx_rt = np.minimum(w - 1, np.arange(w - 1) + k)
        rt_clear[:, :-1] = (cs_h[:, idx_rt] - cs_h[:, :-1]) > 0
    v_thin = lt_clear & rt_clear
    return h_thin, v_thin


def _refresh_thin_masks_patch(
    bin_arr: np.ndarray,
    h_thin: np.ndarray,
    v_thin: np.ndarray,
    max_half_thick: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> None:
    """Update `h_thin` and `v_thin` locally after mutating `bin_arr[y0:y1, x0:x1]`."""
    h, w = bin_arr.shape[:2]
    k = max(1, int(max_half_thick))
    py0, py1 = max(0, y0 - 2 * k), min(h, y1 + 2 * k)
    px0, px1 = max(0, x0 - 2 * k), min(w, x1 + 2 * k)
    sub_h, sub_v = _build_thin_masks(bin_arr[py0:py1, px0:px1], k)
    ay0, ay1 = max(0, y0 - k), min(h, y1 + k)
    ax0, ax1 = max(0, x0 - k), min(w, x1 + k)
    h_thin[ay0:ay1, x0:x1] = sub_h[ay0 - py0 : ay1 - py0, x0 - px0 : x1 - px0]
    v_thin[y0:y1, ax0:ax1] = sub_v[y0 - py0 : y1 - py0, ax0 - px0 : ax1 - px0]


def _measure_h_arm(
    bin_arr: np.ndarray,
    y: int,
    x_start: int,
    step: int,
    max_len: int,
    max_half_thick: int = 4,
    h_thin: Optional[np.ndarray] = None,
) -> int:
    """
    Measure a thin solid horizontal wire arm extending from `(x_start, y)` in `step` (-1 or +1)
    with ±1px vertical jitter. Rejects thick 2D blobs/plates that lack clear paper above & below.
    """
    h, w = bin_arr.shape[:2]
    run = 0
    thin_steps = 0
    x = x_start
    cy = y
    for _ in range(max_len):
        if x < 0 or x >= w:
            break
        if bin_arr[cy, x] > 0:
            pass
        elif cy > 0 and bin_arr[cy - 1, x] > 0:
            cy -= 1
        elif cy + 1 < h and bin_arr[cy + 1, x] > 0:
            cy += 1
        else:
            break
        run += 1
        if h_thin is not None:
            if h_thin[cy, x]:
                thin_steps += 1
        else:
            # Check wire is bounded vertically (paper above and below within ±max_half_thick)
            y_up = max(0, cy - max_half_thick)
            y_dn = min(h, cy + max_half_thick + 1)
            has_top_clear = (cy == 0) or bool(np.any(bin_arr[y_up:cy, x] == 0))
            has_bot_clear = (cy + 1 >= h) or bool(np.any(bin_arr[cy + 1 : y_dn, x] == 0))
            if has_top_clear and has_bot_clear:
                thin_steps += 1
        x += step
    if run > 0 and (thin_steps / float(run)) < 0.60:
        return 0
    return run


def _measure_v_arm(
    bin_arr: np.ndarray,
    x: int,
    y_start: int,
    step: int,
    max_len: int,
    max_half_thick: int = 4,
    v_thin: Optional[np.ndarray] = None,
) -> int:
    """
    Measure a thin solid vertical wire arm extending from `(x, y_start)` in `step` (-1 or +1)
    with ±1px horizontal jitter. Rejects thick 2D blobs/plates that lack clear paper left & right.
    """
    h, w = bin_arr.shape[:2]
    run = 0
    thin_steps = 0
    y = y_start
    cx = x
    for _ in range(max_len):
        if y < 0 or y >= h:
            break
        if bin_arr[y, cx] > 0:
            pass
        elif cx > 0 and bin_arr[y, cx - 1] > 0:
            cx -= 1
        elif cx + 1 < w and bin_arr[y, cx + 1] > 0:
            cx += 1
        else:
            break
        run += 1
        if v_thin is not None:
            if v_thin[y, cx]:
                thin_steps += 1
        else:
            x_lt = max(0, cx - max_half_thick)
            x_rt = min(w, cx + max_half_thick + 1)
            has_lt_clear = (cx == 0) or bool(np.any(bin_arr[y, x_lt:cx] == 0))
            has_rt_clear = (cx + 1 >= w) or bool(np.any(bin_arr[y, cx + 1 : x_rt] == 0))
            if has_lt_clear and has_rt_clear:
                thin_steps += 1
        y += step
    if run > 0 and (thin_steps / float(run)) < 0.60:
        return 0
    return run


def _paint_erased_pixels_on_gray_and_bgr(
    orig_bin: np.ndarray,
    clean_bin: np.ndarray,
    orig_gray: np.ndarray,
    orig_bgr: Optional[np.ndarray],
    *,
    extra_erase_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Paint masked-out pixels (including unbinarized faint-gray / red-ink text pixels in
    `extra_erase_mask`, plus their 1px anti-aliased fringe strictly outside surviving ink)
    to clean local paper white on grayscale & BGR copies while restoring exact original ink
    wherever `clean_bin > 0` (including healed wire intersections).
    """
    erased = (orig_bin > 0) & (clean_bin == 0)
    has_extra = (
        extra_erase_mask is not None
        and extra_erase_mask.shape[:2] == orig_bin.shape[:2]
        and bool(np.any(extra_erase_mask > 0))
    )
    if not np.any(erased) and not has_extra:
        return orig_gray.copy(), (orig_bgr.copy() if orig_bgr is not None else None)

    k3 = np.ones((3, 3), dtype=np.uint8)
    surv_u8 = (clean_bin > 0).astype(np.uint8) * 255
    surv_dil = cv2.dilate(surv_u8, k3) > 0

    if has_extra and extra_erase_mask is not None:
        extra_safe = (extra_erase_mask > 0) & (~surv_dil)
        erased_all = erased | extra_safe
    else:
        erased_all = erased

    if not np.any(erased_all):
        return orig_gray.copy(), (orig_bgr.copy() if orig_bgr is not None else None)

    erased_u8 = erased_all.astype(np.uint8) * 255
    halo_safe = (cv2.dilate(erased_u8, k3) > 0) & (~surv_dil)
    clear_mask = erased_all | halo_safe

    bg_pixels = orig_gray[orig_bin == 0]
    if bg_pixels.size >= 64:
        step = max(1, bg_pixels.size // 4096)
        paper_g = int(np.clip(round(float(np.percentile(bg_pixels[::step], 85))), 242, 255))
    else:
        paper_g = 255

    clean_gray = orig_gray.copy()
    clean_gray[clear_mask] = paper_g

    clean_bgr: Optional[np.ndarray] = None
    if orig_bgr is not None and orig_bgr.shape[:2] == orig_gray.shape[:2]:
        clean_bgr = orig_bgr.copy()
        clean_bgr[clear_mask] = (paper_g, paper_g, paper_g)

    return clean_gray, clean_bgr


def heal_wire_intersections_across_mask(
    orig_bin: np.ndarray,
    erased_mask: np.ndarray,
    clean_bin: np.ndarray,
    *,
    stroke_w: float = 2.0,
    max_bridge_gap: int = 24,
    min_arm: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Actively verify and heal solid H/V wire intersections (and T/L corner joins) broken
    when `erased_mask` (dotted outlines in Layer 1 or text glyphs in Layer 2) was masked
    out of `orig_bin` -> `clean_bin`.

    Only inspects erased connected components that physically border surviving ink in
    `clean_bin`, so floating dashes/letters are skipped in O(1) while every solid wire
    crossing a dotted line or text label stays 100% solidly connected.
    """
    healed = np.where(clean_bin > 0, 255, 0).astype(np.uint8)
    actual_erased = ((orig_bin > 0) & (healed == 0)).astype(np.uint8) * 255
    if erased_mask is not None and erased_mask.shape[:2] == orig_bin.shape[:2]:
        # Restrict to pixels attributable to the erasure operation (plus 1px border)
        actual_erased = cv2.bitwise_and(
            actual_erased,
            cv2.dilate(np.where(erased_mask > 0, 255, 0).astype(np.uint8), np.ones((3, 3), np.uint8)),
        )
    if not np.any(actual_erased):
        return healed, 0

    h, w = healed.shape[:2]
    sw = max(1.2, float(stroke_w))
    arm_req = int(min_arm) if min_arm is not None else max(9, int(round(sw * 4.2)))
    arm_check = max(arm_req + 4, 20)
    max_half_t = max(3, int(round(sw * 1.65)))
    gap_cap = max(int(max_bridge_gap), int(round(sw * 9.0)))
    orig_ink = orig_bin > 0

    # Fast pre-filter: only inspect erased CCs adjacent to surviving ink
    dil_surv = cv2.dilate(healed, np.ones((5, 5), dtype=np.uint8)) > 0
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(actual_erased, connectivity=8)
    if n_cc <= 1:
        return healed, 0

    h_thin, v_thin = _build_thin_masks(healed, max_half_t)
    healed_count = 0

    for cid in range(1, n_cc):
        ex = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        ey = int(cc_stats[cid, cv2.CC_STAT_TOP])
        ew = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        eh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        if ew <= 0 or eh <= 0:
            continue
        if not np.any(dil_surv[ey : ey + eh, ex : ex + ew]):
            continue

        cc_mask = cc_lbl[ey : ey + eh, ex : ex + ew] == cid

        # --- 1. Horizontal wire continuity across erased CC ---
        bridged_rows: List[int] = []
        for ry in range(eh):
            cols = np.nonzero(cc_mask[ry])[0]
            if cols.size == 0:
                continue
            y = ey + ry
            xl = ex + int(cols[0])
            xr = ex + int(cols[-1])
            gap_w = xr - xl + 1
            if gap_w > gap_cap * 2:
                continue

            # Find immediate surviving ink on left & right (search up to 2px outward)
            lx = xl - 1
            while lx >= max(0, xl - 2) and healed[y, lx] == 0:
                lx -= 1
            rx = xr + 1
            while rx <= min(w - 1, xr + 2) and healed[y, rx] == 0:
                rx += 1
            if lx < max(0, xl - 2) or rx > min(w - 1, xr + 2):
                continue
            if healed[y, lx] == 0 or healed[y, rx] == 0:
                continue

            l_arm = _measure_h_arm(healed, y, lx, -1, arm_check, max_half_thick=max_half_t, h_thin=h_thin)
            r_arm = _measure_h_arm(healed, y, rx, +1, arm_check, max_half_thick=max_half_t, h_thin=h_thin)
            if l_arm < arm_req or r_arm < arm_req:
                continue

            # Verify original binary had ink bridging across [lx..rx] (within ±1px)
            y_lo = max(0, y - 1)
            y_hi = min(h, y + 2)
            orig_span = np.any(orig_ink[y_lo:y_hi, lx : rx + 1], axis=0)
            orig_cov = float(np.mean(orig_span)) if orig_span.size > 0 else 0.0
            if (gap_w <= gap_cap and orig_cov >= 0.72) or (gap_w <= gap_cap * 2 and orig_cov >= 0.92):
                healed[y, lx : rx + 1] = 255
                _refresh_thin_masks_patch(healed, h_thin, v_thin, max_half_t, y, y + 1, lx, rx + 1)
                bridged_rows.append(y)

        if bridged_rows:
            # Count distinct horizontal wires healed (group consecutive rows)
            groups = 1 + sum(1 for i in range(1, len(bridged_rows)) if bridged_rows[i] - bridged_rows[i - 1] > 2)
            healed_count += groups

        # --- 2. Vertical wire continuity across erased CC ---
        bridged_cols: List[int] = []
        for rx_c in range(ew):
            rows = np.nonzero(cc_mask[:, rx_c])[0]
            if rows.size == 0:
                continue
            x = ex + rx_c
            yt = ey + int(rows[0])
            yb = ey + int(rows[-1])
            gap_h = yb - yt + 1
            if gap_h > gap_cap * 2:
                continue

            ty = yt - 1
            while ty >= max(0, yt - 2) and healed[ty, x] == 0:
                ty -= 1
            by_p = yb + 1
            while by_p <= min(h - 1, yb + 2) and healed[by_p, x] == 0:
                by_p += 1
            if ty < max(0, yt - 2) or by_p > min(h - 1, yb + 2):
                continue
            if healed[ty, x] == 0 or healed[by_p, x] == 0:
                continue

            t_arm = _measure_v_arm(healed, x, ty, -1, arm_check, max_half_thick=max_half_t, v_thin=v_thin)
            b_arm = _measure_v_arm(healed, x, by_p, +1, arm_check, max_half_thick=max_half_t, v_thin=v_thin)
            if t_arm < arm_req or b_arm < arm_req:
                continue

            x_lo = max(0, x - 1)
            x_hi = min(w, x + 2)
            orig_span = np.any(orig_ink[ty : by_p + 1, x_lo:x_hi], axis=1)
            orig_cov = float(np.mean(orig_span)) if orig_span.size > 0 else 0.0
            if (gap_h <= gap_cap and orig_cov >= 0.72) or (gap_h <= gap_cap * 2 and orig_cov >= 0.92):
                healed[ty : by_p + 1, x] = 255
                _refresh_thin_masks_patch(healed, h_thin, v_thin, max_half_t, ty, by_p + 1, x, x + 1)
                bridged_cols.append(x)

        if bridged_cols:
            groups = 1 + sum(1 for i in range(1, len(bridged_cols)) if bridged_cols[i] - bridged_cols[i - 1] > 2)
            healed_count += groups

        # --- 3. T-junction / L-corner join healing inside compact erased corners ---
        if ew <= gap_cap and eh <= gap_cap:
            # Find strong V-wires touching top/bottom of erased box
            v_cols: List[int] = []
            for x in range(max(0, ex - 1), min(w, ex + ew + 1)):
                t_ok = ey > 0 and healed[ey - 1, x] > 0 and _measure_v_arm(healed, x, ey - 1, -1, arm_check, max_half_thick=max_half_t, v_thin=v_thin) >= arm_req
                b_ok = (ey + eh) < h and healed[ey + eh, x] > 0 and _measure_v_arm(healed, x, ey + eh, +1, arm_check, max_half_thick=max_half_t, v_thin=v_thin) >= arm_req
                if t_ok or b_ok:
                    v_cols.append(x)
            # Find strong H-wires touching left/right of erased box
            h_rows: List[int] = []
            for y in range(max(0, ey - 1), min(h, ey + eh + 1)):
                l_ok = ex > 0 and healed[y, ex - 1] > 0 and _measure_h_arm(healed, y, ex - 1, -1, arm_check, max_half_thick=max_half_t, h_thin=h_thin) >= arm_req
                r_ok = (ex + ew) < w and healed[y, ex + ew] > 0 and _measure_h_arm(healed, y, ex + ew, +1, arm_check, max_half_thick=max_half_t, h_thin=h_thin) >= arm_req
                if l_ok or r_ok:
                    h_rows.append(y)

            if v_cols and h_rows:
                # Re-connect the exact (vx, hy) orthogonal corner if orig_bin had ink along both arms to (vx, hy)
                vx = int(round(float(np.median(v_cols))))
                hy = int(round(float(np.median(h_rows))))
                # Check vertical reach to hy
                ty_c = max(0, ey - 1) if (ey > 0 and healed[ey - 1, vx] > 0) else min(h - 1, ey + eh)
                by_c = min(h - 1, ey + eh) if ((ey + eh) < h and healed[ey + eh, vx] > 0) else max(0, ey - 1)
                lx_c = max(0, ex - 1) if (ex > 0 and healed[hy, ex - 1] > 0) else min(w - 1, ex + ew)
                rx_c = min(w - 1, ex + ew) if ((ex + ew) < w and healed[hy, ex + ew] > 0) else max(0, ex - 1)

                v_y0, v_y1 = min(hy, ty_c), max(hy, by_c)
                h_x0, h_x1 = min(vx, lx_c), max(vx, rx_c)
                v_orig = np.any(orig_ink[v_y0 : v_y1 + 1, max(0, vx - 1) : min(w, vx + 2)], axis=1)
                h_orig = np.any(orig_ink[max(0, hy - 1) : min(h, hy + 2), h_x0 : h_x1 + 1], axis=0)
                if (
                    v_orig.size > 0
                    and h_orig.size > 0
                    and float(np.mean(v_orig)) >= 0.85
                    and float(np.mean(h_orig)) >= 0.85
                ):
                    rad = max(0, int(round(0.5 * sw - 0.5)))
                    t_draw = max(1, 2 * rad + 1)
                    cv2.line(healed, (vx, v_y0), (vx, v_y1), 255, thickness=t_draw)
                    cv2.line(healed, (h_x0, hy), (h_x1, hy), 255, thickness=t_draw)
                    _refresh_thin_masks_patch(
                        healed,
                        h_thin,
                        v_thin,
                        max_half_t,
                        max(0, min(v_y0, hy - rad)),
                        min(h, max(v_y1, hy + rad) + 1),
                        max(0, min(h_x0, vx - rad)),
                        min(w, max(h_x1, vx + rad) + 1),
                    )
                    healed_count += 1

    return healed, healed_count


# ---------------------------------------------------------------------------
# Layer 1: Background Layer (Dotted / Dashed Outlines)
# ---------------------------------------------------------------------------

def _protect_crossing_wires_and_heal_outlines(
    bin_u8: np.ndarray,
    dd: DottedDashedResult,
    *,
    stroke_w: float,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Protect perpendicular crossing solid wires across `dd.tracks`, optionally clamp out
    any `exclude_mask` pixels, remove the resulting outline ink from `bin_u8`, and
    actively heal broken solid wire intersections.

    Returns `(final_dotted_mask, clean_binary, healed_intersections)`.
    """
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w)
    dotted_mask = dd.mask.copy() if dd.mask is not None else np.zeros((h, w), dtype=np.uint8)
    if exclude_mask is not None and exclude_mask.shape[:2] == (h, w):
        dotted_mask[exclude_mask > 0] = 0

    k_perp = max(14, int(round(sw * 6.5)))
    if np.any(dotted_mask > 0):
        long_h = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_perp, 1)))
        long_v = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_perp)))
        h_tracks = [t for t in dd.tracks if t[0] == "H"]
        v_tracks = [t for t in dd.tracks if t[0] == "V"]
        band = max(4, int(round(sw * 2.2)))
        for _, y_t, x0_t, x1_t in h_tracks:
            ya = max(0, int(round(y_t)) - band)
            yb = min(h, int(round(y_t)) + band + 1)
            xa = max(0, int(math.floor(x0_t)) - 2)
            xb = min(w, int(math.ceil(x1_t)) + 3)
            if yb > ya and xb > xa:
                dotted_mask[ya:yb, xa:xb][long_v[ya:yb, xa:xb] > 0] = 0
        for _, x_t, y0_t, y1_t in v_tracks:
            xa = max(0, int(round(x_t)) - band)
            xb = min(w, int(round(x_t)) + band + 1)
            ya = max(0, int(math.floor(y0_t)) - 2)
            yb = min(h, int(math.ceil(y1_t)) + 3)
            if yb > ya and xb > xa:
                dotted_mask[ya:yb, xa:xb][long_h[ya:yb, xa:xb] > 0] = 0

    clean_binary = bin_u8.copy()
    clean_binary[dotted_mask > 0] = 0

    clean_binary, healed_cnt = heal_wire_intersections_across_mask(
        bin_u8,
        dotted_mask,
        clean_binary,
        stroke_w=sw,
        max_bridge_gap=max(20, int(round(sw * 8.0))),
    )
    final_dotted_mask = ((bin_u8 > 0) & (clean_binary == 0)).astype(np.uint8) * 255
    if exclude_mask is not None and exclude_mask.shape[:2] == (h, w):
        final_dotted_mask[exclude_mask > 0] = 0
        clean_binary = bin_u8.copy()
        clean_binary[final_dotted_mask > 0] = 0
    return final_dotted_mask, clean_binary, healed_cnt


def build_post_component_exclude_mask(
    shape: Tuple[int, int],
    *,
    elements: Sequence[DetectedElement] = (),
    grounds: Sequence[DetectedElement] = (),
    ocr_tokens: Sequence[AnnotatedTextToken] = (),
    text_mask: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
) -> np.ndarray:
    """
    Build a uint8 (H, W) exclusion mask (255 = protected circuit symbol / GND / OCR text)
    so dotted/dashed outline detection NEVER erases real component bodies (transistors,
    resistors, capacitors, ICs, op-amps, diodes, inductors, crystals), ground symbols,
    or confirmed OCR text glyphs, while leaving `ext_port` terminal posts and enclosing
    board dividers / IF shield cans strictly unprotected.
    """
    h, w = int(shape[0]), int(shape[1])
    excl = np.zeros((h, w), dtype=np.uint8)
    if h <= 0 or w <= 0:
        return excl

    sw = max(1.0, float(stroke_w))
    gnd_pad = max(2, int(round(sw * 0.8)))
    tx_pad = max(2, int(round(sw * 0.6)))
    xfmr_inset = max(4, int(round(sw * 2.0)))

    def _fill_box(bx: int, by: int, bw: int, bh: int, pad_x: int = 0, pad_y: int = 0) -> None:
        x0 = max(0, int(bx) - pad_x)
        y0 = max(0, int(by) - pad_y)
        x1 = min(w, int(bx + bw) + pad_x)
        y1 = min(h, int(by + bh) + pad_y)
        if x1 > x0 and y1 > y0:
            excl[y0:y1, x0:x1] = 255

    for el in elements:
        ctype = (el.comp_type or "").strip().lower()
        if ctype == "ext_port":
            # External terminal posts sit directly on board dividers (`PIN_30`/`PIN_1`/`E1`/`IN1`)
            continue
        bx, by, bw, bh = el.bbox
        if bw <= 0 or bh <= 0:
            continue
        if ctype == "gnd":
            _fill_box(bx, by, bw, bh, pad_x=gnd_pad, pad_y=gnd_pad)
        elif ctype in TRANSISTOR_TYPES:
            _fill_box(bx, by, bw, bh, pad_x=tx_pad, pad_y=tx_pad)
        elif ctype == "transformer":
            # Inset so an enclosing dashed shield-can border stays intact
            ix = min(xfmr_inset, max(0, (bw - 8) // 4))
            iy = min(xfmr_inset, max(0, (bh - 8) // 4))
            _fill_box(bx + ix, by + iy, bw - 2 * ix, bh - 2 * iy)
        else:
            _fill_box(bx, by, bw, bh)

    for g in grounds:
        bx, by, bw, bh = g.bbox
        if bw > 0 and bh > 0:
            _fill_box(bx, by, bw, bh, pad_x=gnd_pad, pad_y=gnd_pad)

    for tok in ocr_tokens:
        txt = (tok.text or "").strip()
        if not txt:
            continue
        # Skip 1-character `other` OCR noise (e.g. a hallucinated '1' on a dashed box corner `┐`)
        if len(txt) < 2 and tok.role not in ("refdes", "value", "part_number", "multi_refdes", "net"):
            continue
        if tok.role == "other" and float(getattr(tok, "score", 0.0)) < 0.55 and len(txt) <= 2:
            continue
        bx, by, bw, bh = tok.bbox
        if bw <= 0 or bh <= 0:
            continue
        # Slight inset so a real dashed divider tangent to the outer rim of a label (e.g. `TA7060`)
        # is never blocked while the text strokes themselves are 100% protected.
        ix = max(1, min(5, int(round(bw * 0.08)))) if bw >= 12 else 0
        iy = max(2, min(6, int(round(bh * 0.14)))) if bh >= 12 else 0
        _fill_box(bx + ix, by + iy, max(1, bw - 2 * ix), max(1, bh - 2 * iy))

    # Optional text_mask pixels only inside confirmed multi-char/semantic token boxes
    if text_mask is not None and text_mask.shape[:2] == (h, w) and np.any(text_mask > 0):
        # Already covered by inset token boxes above; add exact erased glyph pixels inside un-inset
        # confirmed boxes only when away from outer 1px rim (avoids touching adjacent dividers).
        for tok in ocr_tokens:
            txt = (tok.text or "").strip()
            if len(txt) < 2 and tok.role not in ("refdes", "value", "part_number", "multi_refdes", "net"):
                continue
            bx, by, bw, bh = tok.bbox
            x0, y0 = max(0, int(bx) + 1), max(0, int(by) + 1)
            x1, y1 = min(w, int(bx + bw) - 1), min(h, int(by + bh) - 1)
            if x1 > x0 and y1 > y0:
                excl[y0:y1, x0:x1][text_mask[y0:y1, x0:x1] > 0] = 255

    return excl


def refine_dotted_outlines_post_components(
    orig_binary: np.ndarray,
    *,
    elements: Sequence[DetectedElement] = (),
    grounds: Sequence[DetectedElement] = (),
    ocr_tokens: Sequence[AnnotatedTextToken] = (),
    stroke_w: Optional[float] = None,
    vg: Optional[VectorGraph] = None,
    text_mask: Optional[np.ndarray] = None,
    extra_exclude_mask: Optional[np.ndarray] = None,
    protect_crossing_wires: bool = True,
    detect_fn: Optional[Callable[..., DottedDashedResult]] = None,
) -> Tuple[DottedDashedResult, np.ndarray, int]:
    """
    Post-Layer-3 / post-OCR non-wire outline detection & refinement.

    Builds an exclusion mask from Layer 3 detected component bodies (excluding
    `ext_port` terminal posts), ground symbols, and Layer 2 confirmed OCR text
    tokens, runs the supplied `detect_fn(..., exclude_mask=...)` (e.g. the offline
    teacher `training.outline_teacher.detect_dotted_dashed_outlines`), protects
    perpendicular solid crossing wires, and heals solid wire intersections.
    When `detect_fn` is `None`, returns an empty mask (runtime production uses
    the 6-channel neural `wire_field` path).

    Returns:
        `(refined_dd, clean_binary, healed_intersections)`
    """
    if orig_binary is None or orig_binary.size == 0:
        empty = np.zeros((0, 0), dtype=np.uint8)
        return DottedDashedResult(mask=empty), empty, 0

    bin_u8 = np.where(orig_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if detect_fn is None:
        return empty_dotted_dashed_result((h, w)), bin_u8.copy(), 0
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)

    exclude_mask = build_post_component_exclude_mask(
        (h, w),
        elements=elements,
        grounds=grounds,
        ocr_tokens=ocr_tokens,
        text_mask=text_mask,
        stroke_w=sw,
    )
    if extra_exclude_mask is not None and extra_exclude_mask.shape[:2] == (h, w):
        exclude_mask = cv2.bitwise_or(exclude_mask, np.where(extra_exclude_mask > 0, 255, 0).astype(np.uint8))

    dd = detect_fn(bin_u8, stroke_w=sw, vg=vg, exclude_mask=exclude_mask)
    if protect_crossing_wires:
        final_mask, clean_binary, healed_cnt = _protect_crossing_wires_and_heal_outlines(
            bin_u8, dd, stroke_w=sw, exclude_mask=exclude_mask
        )
    else:
        final_mask = dd.mask.copy() if dd.mask is not None else np.zeros((h, w), dtype=np.uint8)
        final_mask[exclude_mask > 0] = 0
        clean_binary = bin_u8.copy()
        clean_binary[final_mask > 0] = 0
        healed_cnt = 0

    refined_dd = DottedDashedResult(
        mask=final_mask,
        border_segments=list(dd.border_segments),
        tracks=list(dd.tracks),
        counts_by_kind=dict(dd.counts_by_kind),
    )
    return refined_dd, clean_binary, healed_cnt


def _apply_post_component_outline_refinement(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    detected_elements: Sequence[DetectedElement],
    vg: Optional[VectorGraph] = None,
    *,
    allow_neural: bool = True,
    detect_fn: Optional[Callable[..., DottedDashedResult]] = None,
) -> None:
    """
    Refine `bg_layer` (and sync `text_layer.no_text_binary` + `vg.border_segments`)
    strictly AFTER Layer 3 YOLO component detection and Layer 2 OCR, BEFORE
    external-port detection, Layer 4 wire tracing, and `layer_background` rendering.

    When a 6-channel `wire_field.onnx` model is active (`predictor.has_outline_channel`
    and `RETROSCHEM_NEURAL_OUTLINES != "off"`), runs `wire_field` ONCE here, caches
    `bg_layer.neural_probs_u8` so Layer 4 `extract_line_layer` reuses the EXACT same
    neural predictions with ZERO redundant ONNX forward passes, extracts neural
    `dotted_mask` / `dotted_tracks` / `border_segments`, and skips heuristic
    `refine_dotted_outlines_post_components`!
    """
    bin_u8 = bg_layer.orig_binary
    if bin_u8 is None or bin_u8.size == 0:
        return
    h, w = bin_u8.shape[:2]

    # Phase 3A: 6-channel neural outline path (runs ONCE, cached into Layer 4!)
    if allow_neural and (bg_layer.orig_bgr is not None or bg_layer.orig_gray is not None):
        pred = None
        use_neural = False
        try:
            from backend.vision_model.wire_field import (
                extract_neural_outline_tracks_and_mask,
                get_wire_field_predictor,
                is_neural_outlines_enabled,
            )

            pred = get_wire_field_predictor()
            use_neural = is_neural_outlines_enabled(pred)
        except Exception:
            _log.warning("layers._apply_post_component_outline_refinement: neural outline check failed", exc_info=True)
            use_neural = False

        if use_neural and pred is not None:
            try:
                from .wire_schema import (
                    _build_component_body_masks,
                    _fill_small_pinholes,
                    _is_valid_gnd_element,
                    compute_lattice_stride,
                )

                non_gnd = [el for el in detected_elements if el.comp_type != "gnd"]
                raw_gnds = [el for el in detected_elements if el.comp_type == "gnd"]
                sw_vg = max(
                    1.0,
                    float(getattr(vg, "avg_stroke_width", 0.0) or 0.0)
                    if vg is not None
                    else float(bg_layer.stroke_width or 1.8),
                )
                lat_stride = compute_lattice_stride(sw_vg)
                if bg_layer.neural_probs_u8 is None or bg_layer.neural_probs_u8.shape[0] < 6:
                    solid_l3 = _fill_small_pinholes(
                        text_layer.no_text_binary
                        if (text_layer.no_text_binary is not None and text_layer.no_text_binary.shape[:2] == (h, w))
                        else bin_u8,
                        max_area=10,
                    )
                    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_l3, non_gnd)]
                    vg_use = vg if vg is not None else VectorGraph(width=w, height=h, avg_stroke_width=sw_vg)
                    comp_body_mask, _, _ = _build_component_body_masks(
                        h, w, non_gnd, valid_gnds, vg_use, solid_l3, sw_vg
                    )
                    bgr_in = (
                        bg_layer.orig_bgr
                        if (bg_layer.orig_bgr is not None and bg_layer.orig_bgr.ndim == 3 and bg_layer.orig_bgr.shape[:2] == (h, w))
                        else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
                    )
                    probs_u8 = pred.predict_full_image(bgr_in, comp_body_mask, out_stride=lat_stride)
                    bg_layer.neural_probs_u8 = probs_u8
                    bg_layer.neural_probs_stride = lat_stride
                else:
                    probs_u8 = bg_layer.neural_probs_u8
                    lat_stride = bg_layer.neural_probs_stride or lat_stride

                p_h_lat = probs_u8[0].astype(np.float32) * (1.0 / 255.0)
                p_v_lat = probs_u8[1].astype(np.float32) * (1.0 / 255.0)
                p_d_lat = probs_u8[2].astype(np.float32) * (1.0 / 255.0)
                p_wmax_lat = np.maximum(np.maximum(p_h_lat, p_v_lat), p_d_lat)
                p_out_lat = probs_u8[5].astype(np.float32) * (1.0 / 255.0)

                neural_mask, neural_tracks, neural_borders = extract_neural_outline_tracks_and_mask(
                    p_out_lat,
                    bin_u8,
                    stride=lat_stride,
                    stroke_w=bg_layer.stroke_width,
                    p_wire_max_lat=p_wmax_lat,
                    p_h_lat=p_h_lat,
                    p_v_lat=p_v_lat,
                )

                had_pre_erased_dotted = (not bg_layer.outline_detection_deferred) and bool(np.any(bg_layer.dotted_mask > 0))
                bg_layer.outline_detection_deferred = False
                bg_layer.neural_outlines_used = True
                bg_layer.dotted_mask = neural_mask
                bg_layer.dotted_tracks = list(neural_tracks)
                bg_layer.border_segments = list(neural_borders)
                bg_layer.counts_by_kind = {
                    "dotted": 0,
                    "dashed": 0,
                    "dash_dot": 0,
                    "neural_outline": len(neural_tracks),
                }
                clean_bin_bg = np.where((bin_u8 > 0) & (neural_mask == 0), 255, 0).astype(np.uint8)
                bg_layer.clean_binary = clean_bin_bg
                bg_layer.healed_intersections = 0
                bg_layer.clean_gray, bg_layer.clean_bgr = _paint_erased_pixels_on_gray_and_bgr(
                    bin_u8, clean_bin_bg, bg_layer.orig_gray, bg_layer.orig_bgr
                )
                if vg is not None:
                    vg.border_segments = list(bg_layer.border_segments)

                # Keep Layer 4 `text_layer.no_text_binary` non-destructively untouched so
                # directional soft blocking operates on full ink (restore if Layer 1 had pre-erased).
                if had_pre_erased_dotted:
                    raw_txt = text_layer.raw_text_mask
                    if raw_txt is not None and raw_txt.shape[:2] == (h, w) and np.any(raw_txt > 0):
                        raw_l4 = bin_u8.copy()
                        raw_l4[raw_txt > 0] = 0
                        no_text_bin, _ = heal_wire_intersections_across_mask(
                            bin_u8,
                            raw_txt,
                            raw_l4,
                            stroke_w=bg_layer.stroke_width,
                            max_bridge_gap=max(22, int(round(bg_layer.stroke_width * 9.0))),
                        )
                        text_layer.no_text_binary = no_text_bin
                        text_layer.text_mask = ((bin_u8 > 0) & (no_text_bin == 0)).astype(np.uint8) * 255
                    else:
                        text_layer.no_text_binary = bin_u8.copy()
                        text_layer.text_mask = np.zeros_like(bin_u8)
                return
            except Exception:
                _log.warning(
                    "layers._apply_post_component_outline_refinement: 6-ch neural outline pass failed; skipping outline refinement",
                    exc_info=True,
                )
                bg_layer.neural_probs_u8 = None
                bg_layer.neural_probs_stride = 0
                bg_layer.neural_outlines_used = False

    if detect_fn is None:
        bg_layer.outline_detection_deferred = False
        return

    has_deferred = bool(bg_layer.outline_detection_deferred)
    has_existing = bool(np.any(bg_layer.dotted_mask > 0))
    if (not has_deferred) and (not has_existing):
        return

    non_gnd = [el for el in detected_elements if el.comp_type != "gnd"]
    gnds = [el for el in detected_elements if el.comp_type == "gnd"]
    refined_dd, refined_clean_bin, healed_cnt = refine_dotted_outlines_post_components(
        bin_u8,
        elements=non_gnd,
        grounds=gnds,
        ocr_tokens=text_layer.tokens,
        stroke_w=bg_layer.stroke_width,
        text_mask=text_layer.raw_text_mask,
        protect_crossing_wires=True,
        detect_fn=detect_fn,
    )

    changed = has_deferred or (not np.array_equal(refined_dd.mask, bg_layer.dotted_mask))
    bg_layer.outline_detection_deferred = False
    if not changed:
        return

    bg_layer.dotted_mask = refined_dd.mask
    bg_layer.dotted_tracks = list(refined_dd.tracks)
    bg_layer.border_segments = list(refined_dd.border_segments)
    bg_layer.counts_by_kind = dict(refined_dd.counts_by_kind)
    bg_layer.clean_binary = refined_clean_bin
    bg_layer.healed_intersections = int(healed_cnt)
    bg_layer.clean_gray, bg_layer.clean_bgr = _paint_erased_pixels_on_gray_and_bgr(
        bin_u8, refined_clean_bin, bg_layer.orig_gray, bg_layer.orig_bgr
    )
    if vg is not None:
        vg.border_segments = list(bg_layer.border_segments)

    # Rebuild Layer-4 `text_layer.no_text_binary` & `text_layer.text_mask` cleanly from
    # `refined_clean_bin` minus OCR text erasure + wire-intersection healing so any
    # component/GND/wire pixels recovered from false outlines stay 100% intact for Layer 4!
    raw_txt = text_layer.raw_text_mask
    if raw_txt is not None and raw_txt.shape[:2] == refined_clean_bin.shape[:2] and np.any(raw_txt > 0):
        l4_erase = raw_txt
        if (
            text_layer.symbol_no_text_binary is not None
            and text_layer.symbol_no_text_binary.shape[:2] == refined_clean_bin.shape[:2]
        ):
            l4_erase = np.where((raw_txt > 0) & (text_layer.symbol_no_text_binary == 0), 255, 0).astype(np.uint8)
        raw_l4 = refined_clean_bin.copy()
        raw_l4[l4_erase > 0] = 0
        no_text_bin, _ = heal_wire_intersections_across_mask(
            refined_clean_bin,
            l4_erase,
            raw_l4,
            stroke_w=bg_layer.stroke_width,
            max_bridge_gap=max(22, int(round(bg_layer.stroke_width * 9.0))),
        )
        text_layer.no_text_binary = no_text_bin
        text_layer.text_mask = ((refined_clean_bin > 0) & (no_text_bin == 0)).astype(np.uint8) * 255
    else:
        text_layer.no_text_binary = refined_clean_bin.copy()
        text_layer.text_mask = np.zeros_like(refined_clean_bin)


def extract_background_layer(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
    defer_outline_detection: bool = False,
    skip_symbol_outline_erasure: bool = False,
    detect_fn: Optional[Callable[..., DottedDashedResult]] = None,
) -> BackgroundLayer:
    """
    Layer 1 — Background Layer:
      1. Identify dotted, dashed, and dash-dot circuit-block outlines (unless
         `defer_outline_detection=True`, which defers outline detection until after
         Layer 2 OCR & Layer 3 YOLO so symbol detection sees untouched original ink).
      2. Mask the dotted/dashed outlines out of both binary and grayscale canvases.
      3. Strictly protect perpendicular solid crossing wires and actively heal any
         solid wire intersections across the masked outline.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)

    if defer_outline_detection:
        zeros = np.zeros((h, w), dtype=np.uint8)
        return BackgroundLayer(
            orig_gray=gray,
            orig_binary=bin_u8,
            orig_bgr=bgr,
            clean_gray=gray.copy(),
            clean_binary=bin_u8.copy(),
            clean_bgr=(bgr.copy() if bgr is not None else None),
            dotted_mask=zeros,
            dotted_tracks=[],
            border_segments=[],
            counts_by_kind={"dotted": 0, "dashed": 0, "dash_dot": 0},
            healed_intersections=0,
            stroke_width=sw,
            outline_mask=zeros.copy(),
            symbol_clean_binary=bin_u8.copy(),
            symbol_clean_gray=gray.copy(),
            symbol_clean_bgr=(bgr.copy() if bgr is not None else None),
            outline_detection_deferred=True,
        )

    used_neural = False
    if detect_fn is not None:
        dd = detect_fn(bin_u8, stroke_w=sw)
    else:
        dd = None
        try:
            from backend.vision_model.wire_field import detect_neural_outlines

            dd = detect_neural_outlines(bin_u8, gray=gray, bgr=bgr, stroke_w=sw)
            used_neural = dd is not None
        except Exception:
            _log.warning("layers.extract_background_layer: neural outline detection failed", exc_info=True)
            dd = None
        if dd is None:
            dd = empty_dotted_dashed_result((h, w))
    final_dotted_mask, clean_binary, healed_cnt = _protect_crossing_wires_and_heal_outlines(
        bin_u8, dd, stroke_w=sw
    )
    clean_gray, clean_bgr = _paint_erased_pixels_on_gray_and_bgr(bin_u8, clean_binary, gray, bgr)

    # Build module/block-outline-only mask for Layer 3 symbol detection (skipped when
    # `skip_symbol_outline_erasure=True` so Layer 3 YOLO sees untouched text-free ink).
    outline_mask = np.zeros((h, w), dtype=np.uint8)
    if (not skip_symbol_outline_erasure) and np.any(final_dotted_mask > 0):
        long_thr = max(280.0, 0.32 * float(min(h, w)))
        edge_band_x = max(50.0, 0.12 * float(w))
        edge_band_y = max(50.0, 0.12 * float(h))
        band_o = max(6, int(round(sw * 2.8)))
        for bs in dd.border_segments:
            kind_b = str(getattr(bs, "kind", "") or "")
            span_b = math.hypot(bs.x2 - bs.x1, bs.y2 - bs.y1)
            near_edge = (
                (bs.orient == "H" and (min(bs.y1, bs.y2) <= edge_band_y or max(bs.y1, bs.y2) >= h - edge_band_y))
                or (bs.orient == "V" and (min(bs.x1, bs.x2) <= edge_band_x or max(bs.x1, bs.x2) >= w - edge_band_x))
            )
            is_block_outline = (
                kind_b in ("dash_dot", "dotted", "neural_outline")
                or (span_b >= long_thr)
                or (near_edge and span_b >= 160.0)
            )
            if not is_block_outline:
                continue
            xa = max(0, int(math.floor(min(bs.x1, bs.x2))) - band_o)
            xb = min(w, int(math.ceil(max(bs.x1, bs.x2))) + band_o + 1)
            ya = max(0, int(math.floor(min(bs.y1, bs.y2))) - band_o)
            yb = min(h, int(math.ceil(max(bs.y1, bs.y2))) + band_o + 1)
            if xb > xa and yb > ya:
                outline_mask[ya:yb, xa:xb] = cv2.bitwise_or(
                    outline_mask[ya:yb, xa:xb], final_dotted_mask[ya:yb, xa:xb]
                )

    # `outline_mask` is a strict subset of `final_dotted_mask` (which already excludes
    # every solid crossing pixel healed above), so no second healing pass is needed.
    symbol_clean_binary = bin_u8.copy()
    symbol_clean_binary[outline_mask > 0] = 0
    symbol_clean_gray, symbol_clean_bgr = _paint_erased_pixels_on_gray_and_bgr(
        bin_u8, symbol_clean_binary, gray, bgr
    )

    return BackgroundLayer(
        orig_gray=gray,
        orig_binary=bin_u8,
        orig_bgr=bgr,
        clean_gray=clean_gray,
        clean_binary=clean_binary,
        clean_bgr=clean_bgr,
        dotted_mask=final_dotted_mask,
        dotted_tracks=list(dd.tracks),
        border_segments=list(dd.border_segments),
        counts_by_kind=dict(dd.counts_by_kind),
        healed_intersections=healed_cnt,
        stroke_width=sw,
        outline_mask=outline_mask,
        symbol_clean_binary=symbol_clean_binary,
        symbol_clean_gray=symbol_clean_gray,
        symbol_clean_bgr=symbol_clean_bgr,
        neural_outlines_used=used_neural,
    )


# ---------------------------------------------------------------------------
# Layer 2: Text Layer (OCR + Coordinates + Direction + Intersection-Safe Masking)
# ---------------------------------------------------------------------------

def extract_text_layer(
    bg_layer: BackgroundLayer,
    *,
    enable_ocr: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
) -> TextLayer:
    """
    Layer 2 — Text Layer:
      1. Run multi-orientation OCR on crisp original strokes (`bg_layer.orig_gray`),
         recognizing part numbers, nominal values, transistor codes, IC codes, voltage points,
         external connections, RefDes, and net labels without nibbling decimals near borders.
      2. Preserve explicit coordinates (`bbox`, `cx`, `cy`), reading direction
         (`"H"`, `"V"`, `"V_DOWN"`), angle (`0°`, `90°`, `270°`), and semantic `category`.
      3. Mask recognized text glyphs cleanly onto both the Layer 4 wire canvas (100% dotted-free
         + text-free) and the Layer 3 component canvas (block-outline-free + text-free) while
         keeping every intersecting wire solidly connected.
    """
    h, w = bg_layer.clean_binary.shape[:2]
    sym_bin_base = bg_layer.symbol_clean_binary if bg_layer.symbol_clean_binary is not None else bg_layer.clean_binary
    sym_gray_base = bg_layer.symbol_clean_gray if bg_layer.symbol_clean_gray is not None else bg_layer.clean_gray
    sym_bgr_base = bg_layer.symbol_clean_bgr if bg_layer.symbol_clean_bgr is not None else bg_layer.clean_bgr

    if not enable_ocr:
        return TextLayer(
            tokens=[],
            text_mask=np.zeros((h, w), dtype=np.uint8),
            no_text_binary=bg_layer.clean_binary.copy(),
            no_text_gray=sym_gray_base.copy(),
            no_text_bgr=(sym_bgr_base.copy() if sym_bgr_base is not None else None),
            healed_intersections=0,
            counts_by_category={},
            counts_by_direction={},
            symbol_no_text_binary=sym_bin_base.copy(),
        )

    # Read OCR directly from crisp original scan so decimal dots (e.g. '4.7M') and labels
    # adjacent to module borders (e.g. 'R60 3.6K') stay 100% intact!
    erasure_info: Dict[str, Any] = {}
    ocr_tokens, orig_no_text_bin = extract_ocr_tokens(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        is_dense_sheet=is_dense_sheet,
        min_wire_length=min_wire_length,
        bgr=bg_layer.orig_bgr,
        erasure_out=erasure_info,
        stroke_w=bg_layer.stroke_width,
    )

    # Guarantee direction, angle_deg, and semantic category on every token
    cat_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    for t in ocr_tokens:
        if t.direction not in ("H", "V", "V_DOWN"):
            _, _, tw_t, th_t = t.bbox
            t.direction = "V" if th_t > tw_t * 1.45 else "H"
        if t.direction == "V":
            t.angle_deg = 90.0
        elif t.direction == "V_DOWN":
            t.angle_deg = 270.0
        else:
            t.angle_deg = 0.0
        if not t.category:
            t.category = classify_token_category(t)
        cat_counts[t.category] += 1
        dir_counts[t.direction] += 1

    # Extract Pass-1 text erasure mask and heal once on the Layer 3 symbol canvas
    # (block-outline-free, so block outlines cannot interfere with wire arm checks).
    raw_text_mask = ((bg_layer.orig_binary > 0) & (orig_no_text_bin == 0)).astype(np.uint8) * 255
    gray_erase_mask: Optional[np.ndarray] = erasure_info.get("gray_erase_mask")
    max_gap_txt = max(22, int(round(bg_layer.stroke_width * 9.0)))

    # 1. Layer 3 symbol canvas: symbol_clean_binary minus Pass-1 text + single intersection heal
    #    Clip back to `sym_bin_base` so corner-heal lines only restore original foreground ink
    #    and never invent synthetic off-stroke pixels.
    raw_l3_bin = sym_bin_base.copy()
    raw_l3_bin[raw_text_mask > 0] = 0
    symbol_no_text_binary, healed_l3_p1 = heal_wire_intersections_across_mask(
        sym_bin_base,
        raw_text_mask,
        raw_l3_bin,
        stroke_w=bg_layer.stroke_width,
        max_bridge_gap=max_gap_txt,
    )
    symbol_no_text_binary = cv2.bitwise_and(symbol_no_text_binary, sym_bin_base)
    healed_cnt = int(healed_l3_p1)

    no_text_gray, no_text_bgr = _paint_erased_pixels_on_gray_and_bgr(
        sym_bin_base,
        symbol_no_text_binary,
        sym_gray_base,
        sym_bgr_base,
        extra_erase_mask=gray_erase_mask,
    )

    # 2. Optional lightweight closed-loop Pass-2 verify-and-clean on `no_text_gray`
    p1_erased_cnt = len(erasure_info.get("erased_boxes") or ())
    p2_detected = 0
    p2_cleaned = 0
    p2_pixels_cleaned = 0
    p2_bin_mask_applied: Optional[np.ndarray] = None
    try:
        from .ocr_recall_config import get_ocr_recall_config

        active_cfg = get_ocr_recall_config()
    except Exception:
        _log.warning("layers.extract_text_layer: failed to load OCR recall config", exc_info=True)
        active_cfg = None

    if active_cfg is not None and getattr(active_cfg, "text_remover_enable_pass2_cleanup", False):
        try:
            from .text_remover import verify_and_clean_residual_text_pass2

            p2_res, p2_telem = verify_and_clean_residual_text_pass2(
                no_text_gray,
                symbol_no_text_binary,
                no_text_bgr=no_text_bgr,
                pass1_boxes=erasure_info.get("pass1_boxes") or (),
                min_wire_length=min_wire_length,
                stroke_w=bg_layer.stroke_width,
                cfg=active_cfg,
            )
            p2_detected = int(p2_telem.get("pass2_detected", 0))
            p2_cleaned = int(p2_telem.get("pass2_cleaned", 0))
            p2_pixels_cleaned = int(p2_telem.get("pass2_pixels_cleaned", 0))

            p2_bin_mask = p2_res.bin_erase_mask
            p2_gray_mask = p2_res.gray_erase_mask
            if np.any(p2_bin_mask > 0) or np.any(p2_gray_mask > 0):
                if np.any(p2_bin_mask > 0):
                    p2_bin_mask_applied = p2_bin_mask
                    raw_l3_p2 = symbol_no_text_binary.copy()
                    raw_l3_p2[p2_bin_mask > 0] = 0
                    symbol_no_text_binary, healed_p2 = heal_wire_intersections_across_mask(
                        symbol_no_text_binary,
                        p2_bin_mask,
                        raw_l3_p2,
                        stroke_w=bg_layer.stroke_width,
                        max_bridge_gap=max_gap_txt,
                    )
                    healed_cnt += int(healed_p2)

                combined_gray_mask = p2_gray_mask
                if gray_erase_mask is not None and gray_erase_mask.shape[:2] == p2_gray_mask.shape[:2]:
                    combined_gray_mask = cv2.bitwise_or(gray_erase_mask, p2_gray_mask)
                no_text_gray, no_text_bgr = _paint_erased_pixels_on_gray_and_bgr(
                    sym_bin_base,
                    symbol_no_text_binary,
                    sym_gray_base,
                    sym_bgr_base,
                    extra_erase_mask=combined_gray_mask,
                )
        except Exception:
            _log.warning("layers.extract_text_layer: optional step failed", exc_info=True)

    # 3. Layer 4 wire canvas: reuse L3 directly when clean_binary == sym_bin_base,
    #    otherwise combine Pass-1 + Pass-2 erase masks and heal ONCE on clean_binary.
    combined_text_mask = (
        cv2.bitwise_or(raw_text_mask, p2_bin_mask_applied)
        if p2_bin_mask_applied is not None
        else raw_text_mask
    )
    if np.array_equal(bg_layer.clean_binary, sym_bin_base):
        no_text_binary = symbol_no_text_binary.copy()
    else:
        # Preserve every wire intersection already healed on the Layer 3 canvas
        l4_erase_mask = np.where(
            (combined_text_mask > 0) & (symbol_no_text_binary == 0), 255, 0
        ).astype(np.uint8)
        raw_l4_bin = bg_layer.clean_binary.copy()
        raw_l4_bin[l4_erase_mask > 0] = 0
        no_text_binary, healed_l4 = heal_wire_intersections_across_mask(
            bg_layer.clean_binary,
            l4_erase_mask,
            raw_l4_bin,
            stroke_w=bg_layer.stroke_width,
            max_bridge_gap=max_gap_txt,
        )
        healed_cnt += int(healed_l4)

    final_text_mask = ((bg_layer.clean_binary > 0) & (no_text_binary == 0)).astype(np.uint8) * 255

    return TextLayer(
        tokens=ocr_tokens,
        text_mask=final_text_mask,
        no_text_binary=no_text_binary,
        no_text_gray=no_text_gray,
        no_text_bgr=no_text_bgr,
        healed_intersections=healed_cnt,
        counts_by_category=dict(cat_counts),
        counts_by_direction=dict(dir_counts),
        symbol_no_text_binary=symbol_no_text_binary,
        pass1_boxes_erased=p1_erased_cnt,
        pass2_residual_detected=p2_detected,
        pass2_boxes_cleaned=p2_cleaned,
        pass2_pixels_cleaned=p2_pixels_cleaned,
        raw_text_mask=combined_text_mask,
    )


# ---------------------------------------------------------------------------
# Layer 3: Components Layer (Symbols + Dot/T Junctions + Crossings + External Ports)
# ---------------------------------------------------------------------------


def extract_components_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    *,
    is_dense_sheet: bool = False,
    use_vision_model: bool = True,
    enable_local_ocr: bool = True,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
    **_deprecated_kwargs: Any,
) -> ComponentsLayer:
    """
    Layer 3 — Components Layer:
      Runs vectorization and YOLOv11n-pose detection on the
      dotted-line-free & text-free canvas (`text_layer.no_text_gray` / `no_text_binary`).

      Stores component locations with exact connection points (`ports` / `ic_pins`),
      separated `dot_junctions`, `t_junctions`, `plain_crossings`, and board-edge
      `external_ports` — WITHOUT performing OCR RefDes/value labeling yet.
    """
    _unexpected = set(_deprecated_kwargs) - {"min_wire_length", "gap_bridge"}
    if _unexpected:
        raise TypeError(
            f"extract_components_layer() got unexpected keyword argument(s): {', '.join(sorted(_unexpected))}"
        )
    from backend.vision_model.fusion import fuse_vision_and_vector_geometry

    # 1. Lightweight VectorGraph (stroke width + Layer-1 borders; NN + graph_tracer drive recognition)
    sym_bin = text_layer.symbol_no_text_binary if text_layer.symbol_no_text_binary is not None else text_layer.no_text_binary
    h_sym, w_sym = (sym_bin.shape[:2] if sym_bin is not None and sym_bin.size else text_layer.no_text_gray.shape[:2])
    vg = VectorGraph(
        width=int(w_sym),
        height=int(h_sym),
        avg_stroke_width=round(float(stroke_width(sym_bin)), 2) if (sym_bin is not None and sym_bin.size) else 1.8,
        border_segments=list(bg_layer.border_segments or ()),
        is_dense_sheet=bool(is_dense_sheet),
    )

    # 2. YOLOv11n-pose detection strictly on text-free, block-outline-free grayscale!
    vision_res: Optional[Any] = None
    if use_vision_model and _get_vision_detector is not None:
        try:
            detector = _get_vision_detector()
            if detector is not None and detector.is_available:
                base_conf = float(getattr(detector, "conf_threshold", 0.25))
                t_trig = int(getattr(detector, "tile_trigger_px", 1100))

                def _run_detector(img: np.ndarray) -> Any:
                    im_h, im_w = img.shape[:2]
                    if is_tiled_crop:
                        # Already a symbol-calibrated tile crop: never trigger redundant inner YOLO sub-tiling.
                        if base_conf > 0.18:
                            return detector.detect(
                                img, conf_threshold=0.18, force_tiling=False, auto_scale_tiling=False
                            )
                        return detector.detect(img, force_tiling=False, auto_scale_tiling=False)
                    if max(im_h, im_w) <= t_trig and base_conf > 0.18:
                        return detector.detect(img, conf_threshold=0.18)
                    return detector.detect(img)

                from backend.vision_model.scale_norm import detect_scale_normalized

                vision_res = detect_scale_normalized(text_layer.no_text_gray, _run_detector)
                if vision_res is not None and getattr(vision_res, "detections", None):
                    vision_res.detections = [
                        det for det in vision_res.detections
                        if float(getattr(det, "confidence", 0.0)) >= base_conf
                    ]
        except Exception:
            _log.warning("layers.extract_components_layer: vision detector failed", exc_info=True)
            vision_res = None

    # 4. Geometry-only fusion (components + pixel diode/bridge check + typed junctions/crossings)
    geom = fuse_vision_and_vector_geometry(
        vision_res=vision_res,
        vg=vg,
        binary=sym_bin,
        gray=text_layer.no_text_gray,
        bgr=text_layer.no_text_bgr,
    )

    # 4. Enrich rectangular DIP ICs & multi-pin op-amps with exact numbered pin coordinates.
    #    Reads pin numbers from `bg_layer.orig_gray` / `orig_binary` (which preserves
    #    interior printed pin digits `1..16` before text masking!) and passes `orig_bgr`
    #    so pink halftone IC fills and red voltage callouts/arrows are cleanly stripped.
    # Scale context: median discrete-symbol span (feeds `alpha_ic` / `alpha_ports` symbol basis)
    update_scale(symbol_px=median_symbol_span(geom.elements))

    vision_ic_pins = (
        list(vision_res.ic_pins)
        if (vision_res is not None and hasattr(vision_res, "ic_pins") and vision_res.ic_pins)
        else None
    )
    enrich_ic_elements_with_pins(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        geom.elements,
        ocr_tokens=text_layer.tokens,
        bgr=bg_layer.orig_bgr,
        vision_ic_pins=vision_ic_pins,
    )

    # 5. Post-Layer-3 / post-OCR non-wire outline refinement:
    #    When 6-ch `wire_field.onnx` is active, runs neural prediction ONCE (cached
    #    for Layer 4!) and extracts neural outline mask/tracks/borders; otherwise
    #    falls back cleanly to Phase 1's post-YOLO heuristic refinement.
    _apply_post_component_outline_refinement(
        bg_layer, text_layer, geom.elements, vg=vg, allow_neural=use_vision_model
    )

    # 6. Identify external connection posts & boundary-exiting wire ports with connection points.
    #    Fuses native YOLOv11n-Pose class-23 `ext_port` detections (with pin keypoint) with
    #    deterministic hollow-circle / square-pad / boundary-wire detection + pin-number OCR.
    vision_ext_ports = (
        list(vision_res.ext_ports)
        if (vision_res is not None and hasattr(vision_res, "ext_ports"))
        else []
    )
    external_ports = detect_external_edge_ports(
        bg_layer.orig_gray,
        bg_layer.orig_binary,
        geom.elements,
        text_layer.tokens,
        vg=vg,
        dotted_mask=bg_layer.dotted_mask,
        border_tracks=bg_layer.dotted_tracks,
        vision_ext_ports=vision_ext_ports,
        enable_local_ocr=enable_local_ocr,
        seam_edges=seam_edges,
    )

    non_gnd: List[DetectedElement] = []
    grounds: List[DetectedElement] = []
    for el in geom.elements:
        if el.comp_type == "gnd":
            grounds.append(el)
        else:
            non_gnd.append(el)

    j_src = "fused" if geom.vision_active else "vector"
    dot_juncs = [
        JunctionPoint(x=jx, y=jy, kind="dot", confidence=jc, source=j_src)
        for jx, jy, jc in geom.dot_junctions
    ]
    tee_juncs = [
        JunctionPoint(x=jx, y=jy, kind="tee", confidence=jc, source=j_src)
        for jx, jy, jc in geom.t_junctions
    ]
    plain_cross = [
        JunctionPoint(x=cx_p, y=cy_p, kind="crossing", confidence=cc, source=j_src)
        for cx_p, cy_p, cc in geom.crossings
    ]

    return ComponentsLayer(
        vector_graph=vg,
        elements=non_gnd,
        grounds=grounds,
        dot_junctions=dot_juncs,
        t_junctions=tee_juncs,
        plain_crossings=plain_cross,
        external_ports=external_ports,
        vision_res=vision_res,
        fusion_stats=dict(geom.stats),
    )


# ---------------------------------------------------------------------------
# Layer 4: Line Layer (Connected Wires Between Ports, Junctions, Crossings & External Ports)
# ---------------------------------------------------------------------------

def _place_component_for_center(comp_type: str, rotation: str, cx: float, cy: float) -> Tuple[int, int]:
    """Compute grid-snapped LTspice (x, y) origin so the component's pins center on (cx, cy)."""
    pins = get_world_pins(comp_type, 0, 0, rotation)
    if not pins:
        return snap_to_grid(cx), snap_to_grid(cy)
    xs = [p["x"] for p in pins]
    ys = [p["y"] for p in pins]
    mid_x = (min(xs) + max(xs)) / 2.0
    mid_y = (min(ys) + max(ys)) / 2.0
    return snap_to_grid(cx - mid_x), snap_to_grid(cy - mid_y)


def _merge_element_annotations(el: DetectedElement) -> Dict[str, Any]:
    """Build clean component annotations combining OCR metadata and key vector_evidence fields."""
    ann: Dict[str, Any] = dict(el.annotations or {})
    ev = dict(el.vector_evidence or {})
    for key in (
        "winding_count",
        "winding_axis",
        "core_type",
        "core_bar_count",
        "magnetic_group_id",
        "magnetic_axis",
        "coupling_k",
        "has_center_tap",
        "is_tapped_coil",
        "coil_taps",
        "has_shield_can",
        "pin_count",
        "ic_shape",
        "apex_dir",
        "invert_polarity_flipped",
        "antenna_type",
        "loop_count",
        "circled",
        "source",
        "plus_mark",
        "positive_terminal_side",
        "variable_symbol",
        "crystal_terminals",
        "ic_pin_source",
        "has_circled_badges",
    ):
        if key in ev and key not in ann:
            ann[key] = ev[key]
    if ev:
        ann["vector_evidence"] = ev
    return ann


def _build_layer4_rail_and_port_flags(
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
) -> List[Dict[str, Any]]:
    """
    Assemble wire-anchoring net flags for Layer 4 from:
      1. `TextLayer` voltage/rail/ground tokens (`role == "net"`), and
      2. `ComponentsLayer.external_ports` (board-edge & partial-schematic connection points).
    """
    flags: List[Dict[str, Any]] = []
    for tok in text_layer.tokens:
        if tok.role != "net":
            continue
        name = tok.text.strip()
        if not name:
            continue
        flags.append(
            {
                "name": name,
                "cx": float(tok.cx),
                "cy": float(tok.cy),
                "is_ground": name.upper() in ("0", "GND", "EARTH"),
                "category": tok.category or "net_label",
            }
        )

    if comp_layer.external_ports:
        ext_dicts = [p.to_net_flag_dict() for p in comp_layer.external_ports]
        merged: List[Dict[str, Any]] = []
        for nf in flags:
            nx, ny = float(nf["cx"]), float(nf["cy"])
            is_gnd_nf = bool(nf.get("is_ground"))
            dup_ext = any(
                (not is_gnd_nf) and math.hypot(nx - ed["cx"], ny - ed["cy"]) <= 32.0
                for ed in ext_dicts
            )
            if not dup_ext:
                merged.append(nf)
        merged.extend(ext_dicts)
        return merged

    return flags


def _strip_red_annotation_ink(no_text_binary: np.ndarray, bg_layer: "BackgroundLayer") -> np.ndarray:
    """On 2-colour (single-hue-annotated + black) sheets all wires are black and chromatic pixels are
    annotations (voltage callouts, section bars) that can bridge pins: strip them from the wire mask and heal
    crossing black wires. B&W scans and multi-colour images are returned unchanged."""
    wire_no_text_bin = no_text_binary
    if (
        bg_layer.orig_bgr is not None
        and bg_layer.orig_bgr.ndim == 3
        and bg_layer.orig_bgr.shape[:2] == wire_no_text_bin.shape[:2]
        and min(wire_no_text_bin.shape[:2]) >= 600
    ):
        _obgr = bg_layer.orig_bgr
        _step = max(1, max(_obgr.shape[:2]) // 600)
        _sub = _obgr[::_step, ::_step]
        _sub_chr = non_neutral_ink_mask(_sub, sensitivity="default")
        if float(_sub_chr.mean()) >= 0.004:
            # Verify single-hue annotation (not a multi-colour schematic with e.g. green wires + red symbols)
            _dom = np.argmax(_sub[_sub_chr], axis=1)
            _total = max(1, int(_sub.shape[0] * _sub.shape[1]))
            _dom_counts = np.bincount(_dom, minlength=3)
            _top_ch = int(np.argmax(_dom_counts))
            _other_frac = float((int(_dom_counts.sum()) - int(_dom_counts[_top_ch])) / _total)
            if float(_dom_counts[_top_ch] / _total) >= 0.004 and _other_frac < 0.001:
                _chr_ann = non_neutral_ink_mask(_obgr, sensitivity="default")
                _chr_mask = ((wire_no_text_bin > 0) & _chr_ann).astype(np.uint8) * 255
                if np.any(_chr_mask):
                    _stripped = wire_no_text_bin.copy()
                    _stripped[_chr_mask > 0] = 0
                    wire_no_text_bin, _ = heal_wire_intersections_across_mask(
                        wire_no_text_bin,
                        _chr_mask,
                        _stripped,
                        stroke_w=bg_layer.stroke_width,
                        max_bridge_gap=max(14, int(round(bg_layer.stroke_width * 5.0))),
                    )
    return wire_no_text_bin


def build_line_layer_components(
    elements: Sequence[DetectedElement],
    external_ports: Sequence[ExternalPort],
    *,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    grid_scale: float,
    offset_x: float,
    offset_y: float,
    resize_scale: float = 1.0,
) -> Tuple[List[ComponentModel], List[DetectedElement], int]:
    """Place Layer-3 `DetectedElement`s and `ExternalPort`s onto the schematic grid.

    Returns `(components, comp_elements, ext_port_start_idx)` with 1:1 index alignment
    ready for wire tracing (`trace_pin_connectivity`) and CAD routing
    (`project_trace_to_schematic_grid`). Shared identically by single-tile
    `extract_line_layer` and full-sheet `tiled_layered.extract_tiled_layered`.
    """
    ordered_elements = sorted(elements, key=lambda e: (int(e.cy // 40), int(e.cx)))
    components: List[ComponentModel] = []
    comp_elements: List[DetectedElement] = []
    comp_id_num = 1

    for el in ordered_elements:
        ctype = el.comp_type
        sym = SYMBOL_LIBRARY.get(ctype)
        if not sym:
            continue

        scx = el.cx * grid_scale + offset_x
        scy = el.cy * grid_scale + offset_y
        sx, sy = _place_component_for_center(ctype, el.rotation, scx, scy)

        is_3pin_xtal = (
            ctype == "crystal"
            and (
                int((el.annotations or {}).get("crystal_terminals", 0) or 0) == 3
                or any(
                    str(p.get("name", "")).strip().lower() in ("gnd", "3")
                    for p in (el.ports or ())
                )
            )
        )

        # Align exact pin track to incoming wire axis for 2-terminal (and varres/varcap/2-pin crystal) components
        if el.ports and not is_3pin_xtal:
            if el.rotation in ("R0", "R180") and ctype in (
                "res", "varres", "cap", "varcap", "polcap", "ind", "crystal", "diode", "zener", "voltage", "current"
            ):
                tb_ports = [p for p in el.ports if p.get("side") in ("T", "B")]
                if tb_ports:
                    wx, _ = px_to_sch(float(np.mean([float(p["x"]) for p in tb_ports])), el.cy)
                    pin0_dx, _ = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                    sx = snap_to_grid(wx - pin0_dx)
            elif el.rotation in ("R90", "R270") and ctype in (
                "res", "varres", "cap", "varcap", "polcap", "ind", "crystal", "diode", "zener", "voltage", "current"
            ):
                lr_ports = [p for p in el.ports if p.get("side") in ("L", "R")]
                if lr_ports:
                    _, wy = px_to_sch(el.cx, float(np.mean([float(p["y"]) for p in lr_ports])))
                    _, pin0_dy = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                    sy = snap_to_grid(wy - pin0_dy)

        bx, by, bw_b, bh_b = el.bbox
        orig_bbox = [
            int(round(bx / resize_scale)),
            int(round(by / resize_scale)),
            int(round(bw_b / resize_scale)),
            int(round(bh_b / resize_scale)),
        ]
        ann = _merge_element_annotations(el)

        comp = ComponentModel(
            id=f"c{comp_id_num}",
            refdes="",
            type=ctype,
            value="",
            model=None,
            part_number=None,
            x=sx,
            y=sy,
            rotation=el.rotation,
            confidence=round(float(el.confidence), 2),
            source_bbox=orig_bbox,
            annotations=ann,
        )
        # Populate 2-pin vs 3-pin geometry for crystal oscillators & ceramic filters (`T103` vs `Z101`)
        if ctype == "crystal":
            if is_3pin_xtal:
                from backend.vintage_library import build_crystal_3pin_custom_pins

                cpins_x, cbbox_x = build_crystal_3pin_custom_pins()
                comp.custom_pins = cpins_x
                comp.custom_bbox = cbbox_x
                comp.params["terminals"] = 3
                comp.annotations["crystal_terminals"] = 3
                # Center 3-pin crystal (64x64 local bbox, center (32, 32)) directly on (scx, scy)
                ox_c, oy_c = transform_point(32, 32, comp.rotation)
                comp.x = snap_to_grid(scx - ox_c)
                comp.y = snap_to_grid(scy - oy_c)
            else:
                comp.params["terminals"] = 2
                comp.annotations["crystal_terminals"] = 2
        # Populate 3+-pin custom_pins/custom_bbox for middle-tapped coils (ind + is_tapped_coil)
        if ctype == "ind" and (ann.get("is_tapped_coil") or ann.get("coil_taps")):
            coil_taps = ann.get("coil_taps") or []
            from backend.vintage_library import build_tapped_ind_custom_pins

            cpins, cbbox = build_tapped_ind_custom_pins(coil_taps)
            comp.custom_pins = cpins
            comp.custom_bbox = cbbox
        build_grid_aligned_ic_geometry(el, comp, px_to_sch)
        components.append(comp)
        comp_elements.append(el)
        comp_id_num += 1

    # Materialize every detected ExternalPort as a unified 1-pin `ext_port` component
    # (pin `"1"` placed directly at `px_to_sch(ep.x, ep.y)`) so wires route cleanly to
    # AND from the port's pin during Layer 4 line layout!
    # Skip on 0-component non-circuit hard-negative tiles (title banners / ratings tables),
    # while allowing pure terminal-strip / board-edge crops containing >=2 terminal posts!
    ext_port_start_idx = len(components)
    n_terminal_posts = sum(
        1 for ep in external_ports if ep.kind in ("terminal_post", "square_pad")
    )
    if ext_port_start_idx > 0 or n_terminal_posts >= 2:
        for ep_idx, ep in enumerate(external_ports, start=1):
            ep_el = ep.to_detected_element(idx=ep_idx)
            ep_sx, ep_sy = px_to_sch(float(ep.x), float(ep.y))
            ep_bx, ep_by, ep_bw, ep_bh = ep_el.bbox
            ep_orig_bbox = [
                int(round(ep_bx / resize_scale)),
                int(round(ep_by / resize_scale)),
                int(round(ep_bw / resize_scale)),
                int(round(ep_bh / resize_scale)),
            ]
            ep_ann = _merge_element_annotations(ep_el)
            ep_comp = ComponentModel(
                id=f"c{comp_id_num}",
                refdes=(ep_el.refdes or ""),
                type="ext_port",
                value=(ep_el.value or ""),
                model=None,
                part_number=None,
                x=ep_sx,
                y=ep_sy,
                rotation="R0",
                confidence=round(float(ep.confidence), 2),
                source_bbox=ep_orig_bbox,
                annotations=ep_ann,
            )
            components.append(ep_comp)
            comp_elements.append(ep_el)
            comp_id_num += 1

    return components, comp_elements, ext_port_start_idx


def extract_line_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    *,
    resize_scale: float = 1.0,
    grid_scale_mult: float = 1.0,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    grid_phase_offset: Tuple[float, float] = (0.0, 0.0),
) -> LineLayer:
    """
    Layer 4 — Line Layer:
      Places all Layer 3 components onto the schematic grid with their exact connection
      points (including grid-aligned multi-pin ICs & op-amps), then runs crossing-aware
      wire tracing connecting component ports, dot/T junctions, plain crossings, and
      external connection points with strict zero-dangling / zero-floating-wire pruning.
    """
    h, w = text_layer.no_text_binary.shape[:2]

    auto_scale = auto_grid_scale(comp_layer.elements, w)
    grid_scale = auto_scale * float(grid_scale_mult)
    offset_x = 48.0 + float(grid_phase_offset[0])
    offset_y = 48.0 + float(grid_phase_offset[1])

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * grid_scale + offset_x), snap_to_grid(py * grid_scale + offset_y)

    components, comp_elements, ext_port_start_idx = build_line_layer_components(
        comp_layer.elements,
        comp_layer.external_ports,
        px_to_sch=px_to_sch,
        grid_scale=grid_scale,
        offset_x=offset_x,
        offset_y=offset_y,
        resize_scale=resize_scale,
    )

    layer4_net_flags = _build_layer4_rail_and_port_flags(text_layer, comp_layer)

    wire_no_text_bin = _strip_red_annotation_ink(text_layer.no_text_binary, bg_layer)

    # Phase 4.2: Coupled magnetic winding grouping & core-bar pixel detection on full ink
    # (orig_binary minus text_mask preserves BOTH solid iron bars and dashed ferrite cores!)
    from .magnetic_grouping import detect_and_annotate_magnetic_groups

    core_ink_bin = bg_layer.orig_binary
    if (
        text_layer.text_mask is not None
        and text_layer.text_mask.shape == core_ink_bin.shape
        and np.any(text_layer.text_mask)
    ):
        core_ink_bin = core_ink_bin.copy()
        core_ink_bin[text_layer.text_mask > 0] = 0
    mag_grouping = detect_and_annotate_magnetic_groups(
        comp_elements,
        binary=core_ink_bin,
        dotted_mask=bg_layer.dotted_mask,
        dotted_tracks=bg_layer.dotted_tracks,
        ocr_tokens=text_layer.tokens,
        bgr=bg_layer.orig_bgr,
        stroke_w=bg_layer.stroke_width,
    )
    if mag_grouping.groups:
        from backend.vintage_library import build_tapped_ind_custom_pins

        for grp in mag_grouping.groups:
            for m_idx in grp.member_indices:
                if 0 <= m_idx < len(components):
                    el_m = comp_elements[m_idx]
                    comp_m = components[m_idx]
                    if comp_m.annotations is None:
                        comp_m.annotations = {}
                    for mk in ("magnetic_group_id", "core_type", "magnetic_axis", "coupling_k"):
                        if mk in (el_m.annotations or {}):
                            comp_m.annotations[mk] = el_m.annotations[mk]
                    # Sync any outward-cleared middle tap sides onto `custom_pins` / `custom_bbox`
                    if comp_m.type == "ind" and (el_m.annotations or {}).get("coil_taps"):
                        taps_m = el_m.annotations["coil_taps"]
                        cpins_m, cbbox_m = build_tapped_ind_custom_pins(taps_m)
                        comp_m.custom_pins = cpins_m
                        comp_m.custom_bbox = cbbox_m
                        comp_m.annotations["is_tapped_coil"] = True
                        comp_m.annotations["coil_taps"] = [dict(t) for t in taps_m]

    seam_sch_bounds = None
    if seam_margins_px is not None:
        ml, mt, mr, mb = seam_margins_px
        seam_sch_bounds = (
            px_to_sch(float(ml), 0.0)[0] if ml > 0 else None,
            px_to_sch(0.0, float(mt))[1] if mt > 0 else None,
            px_to_sch(float(w - mr), 0.0)[0] if mr > 0 else None,
            px_to_sch(0.0, float(h - mb))[1] if mb > 0 else None,
        )

    # Reuse cached 6-channel neural `wire_field` predictions from Layer 3 (ZERO redundant ONNX calls!)
    cached_cost_field: Optional[Any] = None
    if bg_layer.neural_probs_u8 is not None:
        wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()
        if wf_mode not in ("off", "0", "false", "none") and (bg_layer.orig_bgr is not None or bg_layer.orig_gray is not None):
            try:
                from backend.vision_model.wire_field import build_neural_wire_cost_field
                from .wire_schema import (
                    _build_component_body_masks,
                    _fill_small_pinholes,
                    _is_valid_gnd_element,
                )

                sw_l4 = max(1.0, float(getattr(comp_layer.vector_graph, "avg_stroke_width", 1.8) or 1.8))
                solid_l4 = _fill_small_pinholes(wire_no_text_bin, max_area=10)
                valid_gnds_l4 = [g for g in comp_layer.grounds if _is_valid_gnd_element(g, solid_l4, comp_elements)]
                cb_l4, el_masks_l4, _ = _build_component_body_masks(
                    h, w, comp_elements, valid_gnds_l4, comp_layer.vector_graph, solid_l4, sw_l4
                )
                bgr_l4 = (
                    bg_layer.orig_bgr
                    if (bg_layer.orig_bgr is not None and bg_layer.orig_bgr.ndim == 3 and bg_layer.orig_bgr.shape[:2] == (h, w))
                    else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
                )
                cached_cost_field = build_neural_wire_cost_field(
                    bgr=bgr_l4,
                    gray=bg_layer.orig_gray,
                    no_text_bin=wire_no_text_bin,
                    elements=comp_elements,
                    el_masks=el_masks_l4,
                    probs_u8=bg_layer.neural_probs_u8,
                    stroke_w=sw_l4,
                    comp_body_mask=cb_l4,
                    ocr_tokens=text_layer.tokens,
                    yolo_junctions=comp_layer.junction_tuples,
                    yolo_crossings=comp_layer.crossing_tuples,
                    core_bar_mask=mag_grouping.core_bar_mask,
                    dotted_mask=bg_layer.dotted_mask,
                )
            except Exception:
                _log.warning("layers.extract_line_layer: failed building cached neural WireCostField", exc_info=True)
                cached_cost_field = None

    sch_wires, sch_junctions, labels, trace_result = trace_and_project_schematic_topology(
        no_text_bin=wire_no_text_bin,
        vg=comp_layer.vector_graph,
        comp_elements=comp_elements,
        components=components,
        gnd_elements=comp_layer.grounds,
        net_flags=layer4_net_flags,
        ocr_tokens=text_layer.tokens,
        px_to_sch=px_to_sch,
        yolo_junctions=comp_layer.junction_tuples,
        yolo_crossings=comp_layer.crossing_tuples,
        gray=bg_layer.orig_gray,
        bgr=bg_layer.orig_bgr,
        external_ports=comp_layer.external_ports,
        seam_margins_px=seam_margins_px,
        seam_sch_bounds=seam_sch_bounds,
        core_bar_mask=mag_grouping.core_bar_mask,
        dotted_mask=bg_layer.dotted_mask,
        dotted_tracks=bg_layer.dotted_tracks,
        dotted_counts=bg_layer.counts_by_kind,
        cost_field=cached_cost_field,
    )

    # Drop any disconnected orphan `ext_port` component whose pin `"1"` did not connect
    # to any schematic wire (keeping `comp_layer.external_ports` intact for metadata while
    # guaranteeing every placed `ext_port` component is genuinely wired in line layout!).
    if ext_port_start_idx < len(components) and sch_wires:
        kept_comps: List[ComponentModel] = []
        kept_els: List[DetectedElement] = []
        idx_remap: Dict[int, int] = {}
        for old_i, (c_it, el_it) in enumerate(zip(components, comp_elements)):
            if c_it.type == "ext_port":
                if not _point_touches_any_wire((int(c_it.x), int(c_it.y)), sch_wires):
                    continue
            idx_remap[old_i] = len(kept_comps)
            kept_comps.append(c_it)
            kept_els.append(el_it)
        if len(kept_comps) != len(components):
            components = kept_comps
            comp_elements = kept_els
            trace_result.comp_touches = {
                idx_remap[k]: v
                for k, v in (trace_result.comp_touches or {}).items()
                if k in idx_remap
            }
            trace_result.net_to_comp_indices = {
                n: [idx_remap[i] for i in idxs if i in idx_remap]
                for n, idxs in (trace_result.net_to_comp_indices or {}).items()
            }

    # Merge Layer 1's dotted-outline suppression counts cleanly into trace_result.dotted_counts
    merged_dotted: Dict[str, int] = dict(bg_layer.counts_by_kind)
    for k, v in (getattr(trace_result, "dotted_counts", None) or {}).items():
        merged_dotted[k] = max(int(merged_dotted.get(k, 0)), int(v))
    trace_result.dotted_counts = merged_dotted

    bind_traced_nets_to_ic_pins(comp_elements, components, trace_result)

    return LineLayer(
        components=components,
        comp_elements=comp_elements,
        wires=sch_wires,
        junctions=sch_junctions,
        labels=labels,
        trace_result=trace_result,
        grid_scale=grid_scale,
        offset_x=offset_x,
        offset_y=offset_y,
        px_to_sch=px_to_sch,
    )


# ---------------------------------------------------------------------------
# Stage 5: Horizontal & Vertical Proximity Labeling (Runs After All 4 Layers)
# ---------------------------------------------------------------------------

def _point_touches_any_wire(pt: Tuple[int, int], wires: Sequence[WireModel]) -> bool:
    """Return True if schematic point `pt` lies on any orthogonal wire in `wires`."""
    px, py = pt
    for w in wires:
        if w.y1 == w.y2 and abs(py - w.y1) <= 2 and min(w.x1, w.x2) - 2 <= px <= max(w.x1, w.x2) + 2:
            return True
        if w.x1 == w.x2 and abs(px - w.x1) <= 2 and min(w.y1, w.y2) - 2 <= py <= max(w.y1, w.y2) + 2:
            return True
    return False


def _append_wire_bridges(
    wires: List[WireModel], segs: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]]
) -> None:
    """Append orthogonal/L-elbow bridge wires with collision-free IDs."""
    if not segs:
        return
    next_wid = len(wires) + 1
    existing_ids = {w.id for w in wires}
    for p_a, p_b in segs:
        if p_a == p_b:
            continue
        legs = ((p_a, p_b),) if (p_a[0] == p_b[0] or p_a[1] == p_b[1]) else ((p_a, (p_b[0], p_a[1])), ((p_b[0], p_a[1]), p_b))
        for qa, qb in legs:
            while f"w{next_wid}" in existing_ids:
                next_wid += 1
            wid = f"w{next_wid}"
            existing_ids.add(wid)
            wires.append(WireModel(id=wid, x1=qa[0], y1=qa[1], x2=qb[0], y2=qb[1]))


def _trim_collinear_wire_tip(
    op: Tuple[int, int],
    np_pt: Tuple[int, int],
    wires: Sequence[WireModel],
    remove_wire_ids: Set[str],
) -> None:
    """If `op` is a dead-end wire tip on a single collinear wire through `np_pt`, trim back to `np_pt`."""
    at_op = [w for w in wires if _point_touches_any_wire(op, (w,))]
    if len(at_op) != 1:
        return
    w_only = at_op[0]
    is_ep1, is_ep2 = (w_only.x1, w_only.y1) == op, (w_only.x2, w_only.y2) == op
    if not ((is_ep1 or is_ep2) and _point_touches_any_wire(np_pt, (w_only,))):
        return
    if op[0] != np_pt[0] and op[1] != np_pt[1]:
        return
    is_v = op[0] == np_pt[0]
    ax_c, op_p, np_p = (op[0], op[1], np_pt[1]) if is_v else (op[1], op[0], np_pt[0])
    for w2 in wires:
        if w2 is w_only:
            continue
        c_lo, c_hi = (min(w2.x1, w2.x2), max(w2.x1, w2.x2)) if is_v else (min(w2.y1, w2.y2), max(w2.y1, w2.y2))
        p_lo, p_hi = (min(w2.y1, w2.y2), max(w2.y1, w2.y2)) if is_v else (min(w2.x1, w2.x2), max(w2.x1, w2.x2))
        if c_lo - 2 <= ax_c <= c_hi + 2 and (
            (op_p < np_p and p_lo < np_p and p_hi >= op_p) or (op_p > np_p and p_hi > np_p and p_lo <= op_p)
        ):
            return
    if is_ep1:
        w_only.x1, w_only.y1 = np_pt
    else:
        w_only.x2, w_only.y2 = np_pt
    if (w_only.x1, w_only.y1) == (w_only.x2, w_only.y2):
        remove_wire_ids.add(w_only.id)


def _update_component_type_preserving_pins(
    comp: ComponentModel,
    new_type: str,
    new_rotation: str,
    wires: Optional[List[WireModel]] = None,
) -> None:
    """
    Update `comp.type` / `comp.rotation` from post-Layer-4 OCR refinement (tiled sheet
    global assign or direct Stage-5 callers) while shifting `(comp.x, comp.y)` so every
    wired world pin stays strictly pinned to Layer 4's traced wires.
    """
    if comp.type == new_type and comp.rotation == new_rotation:
        return
    if comp.custom_pins:
        from backend.vintage_library import build_inline_transistor_custom_pins, is_inline_transistor

        if is_inline_transistor(comp) and new_type in ("npn", "pnp", "njf", "pjf"):
            ann = comp.annotations or {}
            old_pins_inl = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
            new_cpins, new_cbbox = build_inline_transistor_custom_pins(
                new_type, inline_c=bool(ann.get("bjt_inline_c", False)), inline_e=bool(ann.get("bjt_inline_e", False))
            )
            new_pins_inl = get_world_pins(new_type, comp.x, comp.y, new_rotation, custom_pins=new_cpins)
            _rmap = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
            old_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in old_pins_inl}
            new_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in new_pins_inl}
            dx_i = snap_to_grid(old_by_r["B"][0] - new_by_r["B"][0]) if ("B" in old_by_r and "B" in new_by_r) else 0
            dy_i = snap_to_grid(old_by_r["B"][1] - new_by_r["B"][1]) if ("B" in old_by_r and "B" in new_by_r) else 0
            comp.type, comp.rotation, comp.custom_pins, comp.custom_bbox = new_type, new_rotation, new_cpins, new_cbbox
            comp.x, comp.y = int(comp.x) + dx_i, int(comp.y) + dy_i
            if wires is not None:
                fin_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                fin_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in fin_pins}
                _append_wire_bridges(
                    wires,
                    [
                        (opt, fpt)
                        for r_key, opt in old_by_r.items()
                        if (fpt := fin_by_r.get(r_key)) is not None and fpt != opt and _point_touches_any_wire(opt, wires)
                    ],
                )
            return
        comp.type = new_type
        return

    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    new_sym = SYMBOL_LIBRARY.get(new_type)
    new_pins_raw = get_world_pins(new_type, comp.x, comp.y, new_rotation) if new_sym else []
    if not new_sym or not old_pins or not new_pins_raw:
        return

    if len(new_sym.pins) == len(old_pins):
        align_old, align_new = old_pins, new_pins_raw
    elif {comp.type, new_type} == {"res", "varres"} and len(old_pins) >= 2 and len(new_pins_raw) >= 2:
        align_old, align_new = old_pins[:2], new_pins_raw[:2]
    else:
        return

    dx = snap_to_grid(
        0.5 * (min(p["x"] for p in align_old) + max(p["x"] for p in align_old))
        - 0.5 * (min(p["x"] for p in align_new) + max(p["x"] for p in align_new))
    )
    dy = snap_to_grid(
        0.5 * (min(p["y"] for p in align_old) + max(p["y"] for p in align_old))
        - 0.5 * (min(p["y"] for p in align_new) + max(p["y"] for p in align_new))
    )

    if len(align_old) == 3 and comp.type in TRANSISTOR_TYPES and new_type in TRANSISTOR_TYPES:
        old_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_old}
        new_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_new}
        o_c, o_a, o_b = ("B", "C", "E") if comp.type in ("npn", "pnp") else ("G", "D", "S")
        n_c, n_a, n_b = ("B", "C", "E") if new_type in ("npn", "pnp") else ("G", "D", "S")
        if {o_c, o_a, o_b} <= old_by_nm.keys() and {n_c, n_a, n_b} <= new_by_nm.keys():
            oa, ob, oc = old_by_nm[o_a], old_by_nm[o_b], old_by_nm[o_c]
            na, nb, nc = new_by_nm[n_a], new_by_nm[n_b], new_by_nm[n_c]
            if oa[0] == ob[0] and na[0] == nb[0]:
                dx, dy = snap_to_grid(oa[0] - na[0]), snap_to_grid(oc[1] - nc[1])
            elif oa[1] == ob[1] and na[1] == nb[1]:
                dx, dy = snap_to_grid(oc[0] - nc[0]), snap_to_grid(oa[1] - na[1])

    bridge_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    if wires is not None and len(align_old) == len(align_new):
        if len(align_old) == 2:
            old_pts = sorted((int(p["x"]), int(p["y"])) for p in align_old)
            new_raw_pts = sorted((int(p["x"]), int(p["y"])) for p in align_new)
            if set(old_pts) != {(p[0] + dx, p[1] + dy) for p in new_raw_pts}:
                w0, w1 = _point_touches_any_wire(old_pts[0], wires), _point_touches_any_wire(old_pts[1], wires)
                if w0 ^ w1:
                    k_idx = 0 if w0 else 1
                    dx, dy = old_pts[k_idx][0] - new_raw_pts[k_idx][0], old_pts[k_idx][1] - new_raw_pts[k_idx][1]
                elif w0 and w1:
                    for op, nr in zip(old_pts, new_raw_pts):
                        np_pt = (nr[0] + dx, nr[1] + dy)
                        if op != np_pt and (op[0] == np_pt[0] or op[1] == np_pt[1]):
                            bridge_segs.append((op, np_pt))
        elif len(align_old) == 3:
            old_pts_3 = [(int(p["x"]), int(p["y"])) for p in align_old]
            new_pts_3 = [(int(p["x"]) + dx, int(p["y"]) + dy) for p in align_new]
            if set(old_pts_3) != set(new_pts_3):
                perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
                best_perm = min(
                    perms,
                    key=lambda pm: sum(
                        math.hypot(old_pts_3[i][0] - new_pts_3[pm[i]][0], old_pts_3[i][1] - new_pts_3[pm[i]][1])
                        for i in range(3)
                    ),
                )
                remove_wire_ids: Set[str] = set()
                for i in range(3):
                    op, np_pt = old_pts_3[i], new_pts_3[best_perm[i]]
                    if op == np_pt or not _point_touches_any_wire(op, wires) or abs(op[0] - np_pt[0]) + abs(op[1] - np_pt[1]) > 48:
                        continue
                    exact_stubs = [w for w in wires if {(w.x1, w.y1), (w.x2, w.y2)} == {op, np_pt}]
                    if exact_stubs and not any(_point_touches_any_wire(op, (w,)) for w in wires if w not in exact_stubs):
                        remove_wire_ids.update(sw.id for sw in exact_stubs)
                    elif any(_point_touches_any_wire(op, (w,)) and _point_touches_any_wire(np_pt, (w,)) for w in wires):
                        _trim_collinear_wire_tip(op, np_pt, wires, remove_wire_ids)
                    else:
                        bridge_segs.append((op, np_pt))
                if remove_wire_ids:
                    wires[:] = [w for w in wires if w.id not in remove_wire_ids]

    comp.type, comp.rotation, comp.x, comp.y = new_type, new_rotation, int(comp.x + dx), int(comp.y + dy)
    if wires is not None and bridge_segs:
        _append_wire_bridges(wires, bridge_segs)


def ocr_oversized_ic_tokens(
    gray: np.ndarray,
    bgr: Optional[np.ndarray],
    ic_bboxes: Sequence[Tuple[int, int, int, int]],
    existing_tokens: Sequence[AnnotatedTextToken],
) -> List[AnnotatedTextToken]:
    """
    Downscaled interior OCR for huge shaded ICs/op-amps (`max(bw, bh) >= 350`) whose
    display part numbers (e.g. `HA11211`, `uPC1161`, `RC4558P-L`, `STK-463`) are
    100+ px tall and exceed native single-scale YOLO-Text receptive fields.
    Uses the red channel when BGR is available so pink halftone shading drops cleanly.
    """
    if not ic_bboxes:
        return []
    from .ocr_annotator import _extract_tokens_from_raw_box, _get_ocr_engine

    eng = _get_ocr_engine()
    if eng is None:
        return []
    h, w = gray.shape[:2]
    added: List[AnnotatedTextToken] = []
    for bx, by, bw, bh in ic_bboxes:
        if max(bw, bh) < 350 or min(bw, bh) < 80:
            continue
        x0, y0 = max(0, int(bx)), max(0, int(by))
        x1, y1 = min(w, int(bx + bw)), min(h, int(by + bh))
        if x1 - x0 < 80 or y1 - y0 < 80:
            continue
        # Skip only if an interior known part_number token with good confidence already exists
        from ..ocr.parts import _KNOWN_PART_HINTS

        has_interior_pn = any(
            t.role == "part_number"
            and t.score >= 0.70
            and t.text.strip().upper() in _KNOWN_PART_HINTS
            and x0 - 16 <= t.cx <= x1 + 16
            and y0 - 16 <= t.cy <= y1 + 16
            for t in existing_tokens
        )
        if has_interior_pn:
            continue
        inner_ch = bgr[y0:y1, x0:x1, 2] if (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w)) else gray[y0:y1, x0:x1]
        if inner_ch.size == 0:
            continue
        sc_ic = min(0.50, 480.0 / float(max(x1 - x0, y1 - y0)))
        sm_ch = cv2.resize(inner_ch, (0, 0), fx=sc_ic, fy=sc_ic, interpolation=cv2.INTER_AREA)
        try:
            raw_res, _ = eng(cv2.cvtColor(sm_ch, cv2.COLOR_GRAY2BGR))
        except Exception:
            _log.warning("layers.ocr_oversized_ic_tokens: OCR engine call failed", exc_info=True)
            continue
        for item in raw_res or []:
            if len(item) < 3:
                continue
            poly_i, txt_i, sc_raw = item[0], str(item[1] or ""), float(item[2] or 0.0)
            if not txt_i.strip() or sc_raw < 0.40:
                continue
            xs_p = [float(pt[0]) / sc_ic for pt in poly_i]
            ys_p = [float(pt[1]) / sc_ic for pt in poly_i]
            tx0 = int(round(x0 + min(xs_p)))
            ty0 = int(round(y0 + min(ys_p)))
            tw_i = max(4, int(round(max(xs_p) - min(xs_p))))
            th_i = max(4, int(round(max(ys_p) - min(ys_p))))
            for sub_t in _extract_tokens_from_raw_box(txt_i, tx0, ty0, tw_i, th_i, sc_raw):
                if sub_t.role in ("part_number", "refdes", "multi_refdes"):
                    if not sub_t.category:
                        sub_t.category = classify_token_category(sub_t)
                    added.append(sub_t)
    return added


def _annotate_component_elements_with_ocr(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    circuit_elements: List[DetectedElement],
    *,
    is_dense_sheet: bool = False,
    search_radius: float = 95.0,
    core_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    skip_global_assign: bool = False,
) -> Tuple[int, int]:
    """
    Run component-anchored OCR rescues (oversized IC, vertical flanking strip,
    subscript RefDes) and optionally global proximity OCR association + type
    reconciliation on `circuit_elements` in place.

    Returns `(rescued_vertical_count, types_refined)`.
    """
    tokens_work = copy.deepcopy(text_layer.tokens)
    rescued_vertical_count = 0
    types_refined = 0
    vision_active = bool(comp_layer.fusion_stats.get("vision_active", False))

    if not circuit_elements:
        return 0, 0

    if core_bbox_px is not None:
        cx0_p, cy0_p, cx1_p, cy1_p = core_bbox_px
        rescue_elements = [
            el for el in circuit_elements
            if (cx0_p - 24) <= el.cx <= (cx1_p + 24) and (cy0_p - 24) <= el.cy <= (cy1_p + 24)
        ]
    else:
        rescue_elements = circuit_elements

    # 5a2. Downscaled interior display OCR for oversized shaded ICs / op-amps (>=350px)
    big_ic_boxes = [
        el.bbox for el in rescue_elements
        if el.comp_type in ("ic", "opamp", "opamp2") and max(el.bbox[2], el.bbox[3]) >= 350
    ]
    if big_ic_boxes:
        try:
            ic_toks = ocr_oversized_ic_tokens(bg_layer.orig_gray, bg_layer.orig_bgr, big_ic_boxes, tokens_work)
            if ic_toks:
                tokens_work.extend(ic_toks)
        except Exception:
            _log.warning("layers.label_circuit_from_layers: oversized IC OCR failed", exc_info=True)

    # 5b. Component-anchored vertical flanking-strip OCR rescue on crisp bg_layer.orig_gray
    if vision_active and not is_dense_sheet and tokens_work and rescue_elements:
        try:
            from .ocr_annotator import _get_ocr_engine
            from .vertical_ocr import extract_component_anchored_vertical_tokens

            src_rgb = (
                bg_layer.orig_gray
                if bg_layer.orig_gray.ndim == 3
                else cv2.cvtColor(bg_layer.orig_gray, cv2.COLOR_GRAY2BGR)
            )
            rescued_v = extract_component_anchored_vertical_tokens(
                src_rgb,
                bg_layer.orig_binary,
                rescue_elements,
                tokens_work,
                bgr=bg_layer.orig_bgr,
                eng=_get_ocr_engine(),
            )
            if rescued_v:
                for rtok in rescued_v:
                    if not rtok.category:
                        rtok.category = classify_token_category(rtok)
                    skip_new = False
                    filtered_toks: List[AnnotatedTextToken] = []
                    for ot in tokens_work:
                        _, cov_r, cov_o = iou_cover_xywh(rtok.bbox, ot.bbox)
                        cov = max(cov_r, cov_o)
                        if cov > 0.0:
                            if cov >= 0.40 and ot.role == rtok.role:
                                if (
                                    (len(ot.text) > len(rtok.text) and ot.text.upper().startswith(rtok.text.upper()))
                                    or ot.score >= rtok.score + 0.03
                                    or (len(ot.text) > len(rtok.text) and ot.score >= rtok.score - 0.08)
                                ):
                                    skip_new = True
                                elif rtok.score > ot.score + 0.04 or len(rtok.text) > len(ot.text):
                                    continue
                            elif (
                                cov >= 0.40
                                and ot.role in ("refdes", "value", "part_number", "net", "multi_refdes")
                                and ot.score >= 0.70
                            ):
                                skip_new = True
                            elif cov >= 0.55 and ot.role == "other" and ot.score < rtok.score + 0.10:
                                continue
                        filtered_toks.append(ot)
                    if not skip_new:
                        filtered_toks.append(rtok)
                        tokens_work = filtered_toks
                        rescued_vertical_count += 1
        except Exception:
            _log.warning("layers.label_circuit_from_layers: optional step failed", exc_info=True)

        # 5b2. Component-anchored subscript & constrained-CTC RefDes rescue
        try:
            from .ocr_annotator import _get_ocr_engine
            from .subscript_refdes import rescue_missing_component_refdes

            rescued_ref_toks = rescue_missing_component_refdes(
                bg_layer.orig_gray,
                bg_layer.orig_binary,
                rescue_elements,
                tokens_work,
                bgr=bg_layer.orig_bgr,
                eng=_get_ocr_engine(),
            )
            for rtok in rescued_ref_toks:
                if not rtok.category:
                    rtok.category = classify_token_category(rtok)
                skip_new = False
                filtered_toks_r: List[AnnotatedTextToken] = []
                for ot in tokens_work:
                    _, cov_r, cov_o = iou_cover_xywh(rtok.bbox, ot.bbox)
                    cov = max(cov_r, cov_o)
                    if cov > 0.0:
                        if cov >= 0.45 and ot.role == "refdes":
                            if ot.score >= rtok.score - 0.04:
                                skip_new = True
                            else:
                                continue
                        elif (
                            cov >= 0.40
                            and ot.role in ("value", "part_number", "net", "multi_refdes")
                            and ot.score >= 0.70
                        ):
                            skip_new = True
                        elif cov >= 0.55 and ot.role == "other":
                            continue
                    filtered_toks_r.append(ot)
                if not skip_new:
                    filtered_toks_r.append(rtok)
                    tokens_work = filtered_toks_r
                    rescued_vertical_count += 1
        except Exception:
            _log.warning("layers.label_circuit_from_layers: optional step failed", exc_info=True)

    if skip_global_assign:
        text_layer.tokens = tokens_work
        return rescued_vertical_count, 0

    prev_types = [el.comp_type for el in circuit_elements]
    prev_rots = [el.rotation for el in circuit_elements]

    # 5d. Joint weighted horizontal + vertical proximity OCR assignment
    annotated_elements, tokens_out, _ = annotate_elements_with_ocr(
        circuit_elements,
        tokens_work,
        search_radius=search_radius,
    )

    text_layer.tokens = tokens_out
    cat_c: Counter[str] = Counter()
    dir_c: Counter[str] = Counter()
    for t in text_layer.tokens:
        if not t.category:
            t.category = classify_token_category(t)
        cat_c[t.category] += 1
        dir_c[t.direction] += 1
    text_layer.counts_by_category = dict(cat_c)
    text_layer.counts_by_direction = dict(dir_c)

    el_by_id = {e.id: e for e in annotated_elements}
    for i, el in enumerate(circuit_elements):
        src_el = el_by_id.get(el.id) if el.id else (annotated_elements[i] if i < len(annotated_elements) else None)
        if src_el is not None and src_el is not el:
            el.comp_type = src_el.comp_type
            el.rotation = src_el.rotation
            el.refdes = src_el.refdes
            el.value = src_el.value
            el.part_number = src_el.part_number
            el.annotations = dict(src_el.annotations)
            el.ports = list(src_el.ports)
        old_t, old_r = prev_types[i], prev_rots[i]
        if el.comp_type != old_t:
            types_refined += 1
            if old_t in TRANSISTOR_TYPES and el.comp_type in TRANSISTOR_TYPES:
                el.rotation = rotation_preserving_roles(old_t, old_r, el.comp_type)
    return rescued_vertical_count, types_refined


def label_circuit_from_layers(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    line_layer: LineLayer,
    *,
    enable_ocr: bool = True,
    is_dense_sheet: bool = False,
    search_radius: float = 95.0,
    core_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    skip_global_assign: bool = False,
    _pre_annotated_counts: Optional[Tuple[int, int]] = None,
) -> Tuple[List[ComponentModel], List[NetLabelModel], List[TextNoteModel], Dict[str, Any]]:
    """
    Stage 5 — Proximity Circuit Labeling (strictly AFTER Layers 1-4):
      1. Optional component-anchored vertical flanking-strip OCR rescue around placed
         components (using `bg_layer.clean_gray`), enriching `text_layer.tokens` with
         explicit reading direction & category.
      2. Direction-aware horizontal & vertical proximity assignment (`annotate_elements_with_ocr`)
         associating RefDes, part numbers, and nominal values to components, strictly
         preserving exact Layer 4 pin world coordinates (`0px` pin drift!).
      3. Syncs finalized labels onto `line_layer.components`, re-binds IC pin nets, and
         emits unclaimed domain tokens as non-SPICE schematic notes.
    """
    comp_elements = line_layer.comp_elements
    circuit_elements = [el for el in comp_elements if el.comp_type != "ext_port"]
    components = line_layer.components

    rescued_vertical_count = 0
    types_refined = 0

    if _pre_annotated_counts is not None:
        rescued_vertical_count, types_refined = _pre_annotated_counts
    elif enable_ocr and circuit_elements:
        rescued_vertical_count, _ = _annotate_component_elements_with_ocr(
            bg_layer,
            text_layer,
            comp_layer,
            circuit_elements,
            is_dense_sheet=is_dense_sheet,
            search_radius=search_radius,
            core_bbox_px=core_bbox_px,
            skip_global_assign=skip_global_assign,
        )
        if skip_global_assign:
            for comp, el in zip(components, comp_elements):
                if comp.type == "ext_port":
                    ann_ep = _merge_element_annotations(el)
                    ref_ep = (el.refdes or "").strip()
                    if ref_ep and ann_ep.get("refdes_source") == "ocr":
                        comp.refdes = ref_ep
                        ann_ep["refdes_source"] = "ocr"
                    else:
                        comp.refdes = ""
                        ann_ep["refdes_source"] = "none"
                    comp.value = (el.value or ann_ep.get("pin_number") or ann_ep.get("port_label") or "").strip()
                    comp.annotations = ann_ep
            bind_traced_nets_to_ic_pins(comp_elements, components, line_layer.trace_result)
            return components, line_layer.labels, [], {
                "refdes_assigned": 0,
                "labeled_refdes": 0,
                "unlabeled_refdes": len(components),
                "values_assigned": 0,
                "part_numbers_assigned": 0,
                "types_refined": 0,
                "vertical_tokens_rescued": rescued_vertical_count,
                "tokens_used": 0,
                "tokens_total": len(text_layer.tokens),
                "notes_emitted": 0,
            }

    # 5e. Apply finalized RefDes (two-pass collision-free + source tagging), nominal value,
    #     part_number, SPICE model & refined class onto `line_layer.components` while strictly
    #     preserving Layer 4 world pin positions!
    from .subscript_refdes import assign_collision_free_refdes

    refdes_assigned = 0
    values_assigned = 0
    part_numbers_assigned = 0

    valid_pairs: List[Tuple[ComponentModel, DetectedElement, Any]] = []
    ext_port_pairs: List[Tuple[ComponentModel, DetectedElement]] = []
    for comp, el in zip(components, comp_elements):
        if comp.type == "ext_port":
            ext_port_pairs.append((comp, el))
            continue
        prev_type = comp.type
        from backend.vintage_library import is_inline_transistor

        if comp.type in TRANSISTOR_TYPES and el.comp_type in TRANSISTOR_TYPES and (not comp.custom_pins or is_inline_transistor(comp)):
            # Layer 4 bound the traced nets to pin NAMES: a polarity / family refinement keeps every
            # role (B/G, C/D, E/S) on its side so it never swaps the C and E nets.
            el.rotation = rotation_preserving_roles(comp.type, comp.rotation, el.comp_type)
        if el.comp_type != comp.type or el.rotation != comp.rotation:
            _update_component_type_preserving_pins(
                comp, el.comp_type, el.rotation, wires=line_layer.wires
            )
            if comp.type != prev_type:
                types_refined += 1

        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            continue
        valid_pairs.append((comp, el, sym))

    # Preserve unified `ext_port` OCR labels & metadata verbatim without auto-numbering
    for comp, el in ext_port_pairs:
        ann_ep = _merge_element_annotations(el)
        ref_ep = (el.refdes or "").strip()
        if ref_ep and ann_ep.get("refdes_source") == "ocr":
            comp.refdes = ref_ep
            ann_ep["refdes_source"] = "ocr"
        else:
            comp.refdes = ""
            ann_ep["refdes_source"] = "none"
        comp.value = (el.value or ann_ep.get("pin_number") or ann_ep.get("port_label") or "").strip()
        comp.annotations = ann_ep

    resolved_refs = assign_collision_free_refdes([(el, sym.prefix) for _, el, sym in valid_pairs])

    for (comp, el, sym), (refdes, refdes_source, dup_orig) in zip(valid_pairs, resolved_refs):
        # Strictly emit diagram-recognized RefDes only — NEVER invent auto-numbers!
        if refdes_source == "ocr" and refdes and refdes.strip():
            final_refdes = refdes.strip()
            final_source = "ocr"
            refdes_assigned += 1
        else:
            final_refdes = ""
            final_source = "none"
            dup_orig = None
        comp.refdes = final_refdes

        part_number = el.part_number.strip() if el.part_number else None
        ann = _merge_element_annotations(el)
        ann["refdes_source"] = final_source
        if dup_orig:
            ann.setdefault("orig_refdes", dup_orig)

        model_name: Optional[str] = ann.get("spice_model")
        if not model_name and part_number:
            if part_number in VINTAGE_MODELS:
                model_name = part_number
            elif comp.type in (
                "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"
            ):
                model_name = part_number

        # Strictly emit diagram-recognized values/part_numbers only — NEVER stamp
        # hardcoded placeholder defaults (uA741, 2N2222, 1N4148, 10k, 100n, 10m)
        # onto extracted schematics! SPICE/simulator apply defaults at simulation time.
        if el.value:
            value = normalize_vintage_value(el.value, comp.type)
            if comp.type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", value):
                value = f"{value}u"
            values_assigned += 1
            ann["value_source"] = "ocr"
        elif part_number:
            value = part_number
            ann["value_source"] = "ocr"
        else:
            value = ""
            ann["value_source"] = "none"

        if part_number:
            part_numbers_assigned += 1

        comp.value = value
        comp.model = model_name
        comp.part_number = part_number
        comp.annotations = ann

    bind_traced_nets_to_ic_pins(comp_elements, components, line_layer.trace_result)

    # 5f. Emit remaining unclaimed domain OCR tokens as non-SPICE schematic notes
    unmatched_notes: List[TextNoteModel] = []
    note_id = 1
    for tok in text_layer.tokens:
        if tok.assigned_element_id is not None:
            continue
        if tok.role in ("refdes", "value", "part_number", "multi_refdes"):
            lx, ly = line_layer.px_to_sch(tok.cx, tok.cy)
            unmatched_notes.append(TextNoteModel(id=f"n{note_id}", text=tok.text, x=lx, y=ly, is_spice=False))
            note_id += 1

    unlabeled_refdes = max(0, len(valid_pairs) - refdes_assigned)
    labeling_stats = {
        "refdes_assigned": refdes_assigned,
        "labeled_refdes": refdes_assigned,
        "unlabeled_refdes": unlabeled_refdes,
        "values_assigned": values_assigned,
        "part_numbers_assigned": part_numbers_assigned,
        "types_refined": types_refined,
        "vertical_tokens_rescued": rescued_vertical_count,
        "tokens_used": sum(1 for t in text_layer.tokens if t.assigned_element_id is not None),
        "tokens_total": len(text_layer.tokens),
        "notes_emitted": len(unmatched_notes),
    }

    return components, list(line_layer.labels), unmatched_notes, labeling_stats


# ---------------------------------------------------------------------------
# End-to-End 5-Stage Orchestrator
# ---------------------------------------------------------------------------

def _populate_diagnostic_vector_graph(
    vg: VectorGraph,
    trace_result: GraphTraceResult,
    elements: Sequence[DetectedElement],
) -> None:
    """Populate `vg` from Layer-4 traced wires/junctions and Layer-3 component boxes for SVG & previews."""
    wire_segs: List[VecSegment] = []
    for idx, s in enumerate(trace_result.traced_segments):
        slen = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
        wire_segs.append(
            VecSegment(
                id=idx,
                x1=float(s.x1),
                y1=float(s.y1),
                x2=float(s.x2),
                y2=float(s.y2),
                length=round(slen, 2),
                angle_deg=0.0 if s.orient == "H" else 90.0,
                width=round(max(1.2, float(s.hw) * 2.0), 2),
                orient=str(s.orient),
                role="wire",
            )
        )
    vg.wire_segments = wire_segs
    vg.segments = list(wire_segs)
    vg.junctions = [
        VecJunction(
            x=float(j.x),
            y=float(j.y),
            degree=int(j.degree),
            has_dot=(j.source != "tee"),
            kind=("tee" if j.source == "tee" else "dot"),
        )
        for j in trace_result.traced_junctions
    ]
    vg.rects = [
        VecRect(
            id=idx,
            x=int(el.bbox[0]),
            y=int(el.bbox[1]),
            w=int(el.bbox[2]),
            h=int(el.bbox[3]),
            aspect=round(float(max(1, el.bbox[2])) / float(max(1, el.bbox[3])), 2),
            fill_ratio=0.0,
            pin_count=len(el.ports),
            is_dashed=False,
        )
        for idx, el in enumerate(elements)
    ]


def run_layered_decomposition(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    enable_ocr: bool = True,
    use_vision_model: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 22,
    resize_scale: float = 1.0,
    grid_scale_mult: float = 1.0,
    skip_layer4: bool = False,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> LayeredDecomposition:
    """Execute the 5-stage layered decomposition pipeline strictly in order.

    When `skip_layer4=True` (used by full-sheet tiled perception in `tiled_layered.py`),
    runs Layers 1-3 only (`BackgroundLayer`, `TextLayer`, `ComponentsLayer`) and skips
    per-tile wire tracing, grid routing, and Stage-5 labeling so wire tracing runs ONCE
    globally across the complete circuit.
    """
    with ensure_scale():
        return _run_layered_decomposition(
            gray,
            binary,
            bgr=bgr,
            enable_ocr=enable_ocr,
            use_vision_model=use_vision_model,
            is_dense_sheet=is_dense_sheet,
            min_wire_length=min_wire_length,
            resize_scale=resize_scale,
            grid_scale_mult=grid_scale_mult,
            skip_layer4=skip_layer4,
            is_tiled_crop=is_tiled_crop,
            seam_edges=seam_edges,
        )


def _run_layered_decomposition(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray],
    enable_ocr: bool,
    use_vision_model: bool,
    is_dense_sheet: bool,
    min_wire_length: int,
    resize_scale: float,
    grid_scale_mult: float,
    skip_layer4: bool = False,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> LayeredDecomposition:
    # Scale context: wide-clamp stroke estimate of the working binary (context only; the
    # legacy per-stage stroke estimators are untouched).
    update_scale(stroke_w=context_stroke_width(binary))

    # Layer 1: Background initialization — defer non-wire outline masking until AFTER
    # Layer 2 OCR and Layer 3 YOLO so YOLO always sees untouched text-free symbol pixels
    # and outline detection runs ONCE with full component/GND/OCR exclusion masks.
    bg_layer = extract_background_layer(gray, binary, bgr=bgr, defer_outline_detection=True)

    # Layer 2: Text (OCR with coordinates/direction/category + intersection-safe text masking)
    text_layer = extract_text_layer(
        bg_layer,
        enable_ocr=enable_ocr,
        is_dense_sheet=is_dense_sheet,
        min_wire_length=min_wire_length,
    )
    update_scale(text_h=median_text_height(text_layer.tokens))

    # Layer 3: Components + Dot/T Junctions + Plain Crossings + External Ports (on text-free image!)
    comp_layer = extract_components_layer(
        bg_layer,
        text_layer,
        is_dense_sheet=is_dense_sheet,
        use_vision_model=use_vision_model,
        enable_local_ocr=enable_ocr,
        is_tiled_crop=is_tiled_crop,
        seam_edges=seam_edges,
    )

    if skip_layer4:
        return LayeredDecomposition(
            background=bg_layer,
            text=text_layer,
            components=comp_layer,
            lines=None,
            labeled_components=[],
            labels=[],
            notes=[],
            labeling_stats={},
        )

    # Experiment 4a: Reconcile OCR types ahead of Layer 4 wire projection
    pre_annotated_counts: Optional[Tuple[int, int]] = None
    if enable_ocr and comp_layer.elements:
        ordered_for_ocr = sorted(
            [el for el in comp_layer.elements if el.comp_type != "ext_port"],
            key=lambda e: (int(e.cy // 40), int(e.cx)),
        )
        pre_annotated_counts = _annotate_component_elements_with_ocr(
            bg_layer,
            text_layer,
            comp_layer,
            ordered_for_ocr,
            is_dense_sheet=is_dense_sheet,
        )

    # Layer 4: Connected Wire Lines between Component Ports, Junctions, Crossings & External Ports
    line_layer = extract_line_layer(
        bg_layer,
        text_layer,
        comp_layer,
        resize_scale=resize_scale,
        grid_scale_mult=grid_scale_mult,
    )
    _populate_diagnostic_vector_graph(
        comp_layer.vector_graph,
        line_layer.trace_result,
        list(comp_layer.elements) + list(comp_layer.grounds),
    )

    # Stage 5: Horizontal & Vertical Proximity Labeling (after all 4 layers are built)
    labeled_components, labels, notes, labeling_stats = label_circuit_from_layers(
        bg_layer,
        text_layer,
        comp_layer,
        line_layer,
        enable_ocr=enable_ocr,
        is_dense_sheet=is_dense_sheet,
        _pre_annotated_counts=pre_annotated_counts,
    )

    return LayeredDecomposition(
        background=bg_layer,
        text=text_layer,
        components=comp_layer,
        lines=line_layer,
        labeled_components=labeled_components,
        labels=labels,
        notes=notes,
        labeling_stats=labeling_stats,
    )


# ---------------------------------------------------------------------------
# Diagnostic Layer Previews
# ---------------------------------------------------------------------------

_encode_png_b64 = encode_png_b64


def render_layer_previews(decomp: LayeredDecomposition) -> Dict[str, str]:
    """
    Render crisp base64 PNG diagnostic previews for each of the 4 independent layers:
      - `layer_background`: clean ink + orange masked dotted/dashed outlines
      - `layer_text`: color-coded text tokens with direction badges + masked text overlay
      - `layer_components`: text-free grayscale + component bboxes, ports, dot/T junctions,
                            plain crossings & external connection posts
      - `layer_lines`: connected wire net graph + pin/junction/crossing/external endpoints
    """
    bg = decomp.background
    txt = decomp.text
    comp = decomp.components
    lines = decomp.lines
    h, w = bg.orig_binary.shape[:2]

    # 1. Layer 1 — Background Layer (clean ink in mint-white, masked dotted lines in amber-orange)
    vis_bg = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    vis_bg[bg.clean_binary > 0] = (175, 235, 210)
    vis_bg[bg.dotted_mask > 0] = (45, 145, 255)  # BGR amber-orange for masked dotted outlines

    # 2. Layer 2 — Text Layer (color-coded by semantic category + H/V direction badge)
    vis_txt = cv2.cvtColor(bg.clean_gray, cv2.COLOR_GRAY2BGR)
    # Soft magenta tint on masked text pixels so user sees exact text removal
    tmask = txt.text_mask > 0
    if np.any(tmask):
        vis_txt[tmask] = (
            vis_txt[tmask].astype(np.float32) * 0.35 + np.array([210, 60, 225], dtype=np.float32) * 0.65
        ).astype(np.uint8)

    cat_colors = {
        "refdes": (235, 130, 30),           # Blue
        "nominal_value": (40, 185, 95),     # Green
        "transistor_code": (190, 60, 235),  # Magenta
        "ic_code": (220, 90, 170),          # Purple
        "part_number": (180, 75, 235),      # Violet
        "voltage_point": (30, 150, 245),    # Orange
        "external_connection": (30, 200, 235),  # Yellow-gold
        "net_label": (210, 180, 40),        # Cyan
        "label": (140, 140, 150),           # Gray
    }
    for tok in txt.tokens:
        tx, ty, tw_b, th_b = tok.bbox
        col = cat_colors.get(tok.category, (140, 140, 150))
        cv2.rectangle(vis_txt, (tx, ty), (tx + tw_b, ty + th_b), col, 2)
        dbadge = "V↓" if tok.direction == "V_DOWN" else ("V" if tok.direction == "V" else "H")
        cv2.putText(
            vis_txt,
            f"[{dbadge}] {tok.text}",
            (tx, max(13, ty - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

    # 3. Layer 3 — Components Layer (on clean text-free grayscale canvas!)
    vis_comp = cv2.cvtColor(txt.no_text_gray, cv2.COLOR_GRAY2BGR)
    drawn_plus: List[Tuple[int, int]] = []

    def _draw_plus_badge(pm_x: float, pm_y: float, side: str) -> None:
        px_i, py_i = int(round(pm_x)), int(round(pm_y))
        if any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= 64 for ox, oy in drawn_plus):
            return
        drawn_plus.append((px_i, py_i))
        cv2.circle(vis_comp, (px_i, py_i), 7, (25, 195, 255), -1, cv2.LINE_AA)
        cv2.circle(vis_comp, (px_i, py_i), 8, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.line(vis_comp, (px_i - 4, py_i), (px_i + 4, py_i), (15, 15, 15), 2, cv2.LINE_AA)
        cv2.line(vis_comp, (px_i, py_i - 4), (px_i, py_i + 4), (15, 15, 15), 2, cv2.LINE_AA)
        plbl = f"+{side}" if side else "+"
        cv2.putText(vis_comp, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis_comp, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 125, 220), 1, cv2.LINE_AA)

    for el in comp.all_elements:
        bx, by, bw_b, bh_b = el.bbox
        col = (235, 130, 30) if el.comp_type != "gnd" else (90, 195, 90)
        if el.comp_type == "varres":
            col = (55, 205, 195)   # Teal-gold for variable resistor
        elif el.comp_type == "varcap":
            col = (180, 225, 55)   # Cyan-green for variable capacitor
        elif el.comp_type == "polcap":
            col = (35, 165, 245)   # Warm amber-orange for polarized cap
        elif el.comp_type in ("ic", "opamp", "opamp2"):
            col = (225, 95, 180)
        elif el.comp_type == "ind":
            col = (200, 75, 230)
        elif el.comp_type in ("diode", "zener"):
            col = (40, 175, 240)
        cv2.rectangle(vis_comp, (bx, by), (bx + bw_b, by + bh_b), col, 2)
        for p in el.ports:
            if "x" in p and "y" in p:
                px_i, py_i = int(round(float(p["x"]))), int(round(float(p["y"])))
                cv2.circle(vis_comp, (px_i, py_i), 3, (0, 215, 255), -1)
                cv2.circle(vis_comp, (px_i, py_i), 4, (20, 20, 20), 1)
        pm_el = (el.annotations or {}).get("plus_mark")
        if isinstance(pm_el, dict) and "x" in pm_el and "y" in pm_el:
            _draw_plus_badge(float(pm_el["x"]), float(pm_el["y"]), str(pm_el.get("side") or ""))
        ref_clean = (el.refdes or "").strip()
        tag = ref_clean if ref_clean else el.comp_type.upper()
        cv2.putText(vis_comp, tag, (bx, max(13, by - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    for pm in comp.plus_marks:
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _draw_plus_badge(float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

    # Dot junctions (solid bright green circles), T-junctions (cyan diamonds), plain crossings (red X)
    for dj in comp.dot_junctions:
        cv2.circle(vis_comp, (int(round(dj.x)), int(round(dj.y))), 5, (40, 220, 80), -1)
    for tj in comp.t_junctions:
        cv2.drawMarker(
            vis_comp,
            (int(round(tj.x)), int(round(tj.y))),
            (235, 210, 40),
            cv2.MARKER_DIAMOND,
            10,
            2,
        )
    for pc in comp.plain_crossings:
        cv2.drawMarker(
            vis_comp,
            (int(round(pc.x)), int(round(pc.y))),
            (45, 45, 240),
            cv2.MARKER_TILTED_CROSS,
            11,
            2,
        )
    for ep in comp.external_ports:
        ex_i, ey_i = int(round(ep.x)), int(round(ep.y))
        cx_i = int(round(ep.center_x)) if ep.center_x > 0 else ex_i
        cy_i = int(round(ep.center_y)) if ep.center_y > 0 else ey_i
        rad_i = max(7, int(round(ep.radius)) if ep.radius > 0 else 10)
        # Unified external port style: single consistent cyan-amber hollow circle + yellow pin dot
        cv2.circle(vis_comp, (cx_i, cy_i), rad_i, (235, 190, 20), 2, cv2.LINE_AA)
        cv2.circle(vis_comp, (ex_i, ey_i), 4, (0, 215, 255), -1)
        cv2.circle(vis_comp, (ex_i, ey_i), 5, (20, 20, 20), 1)
        cv2.putText(
            vis_comp,
            ep.label_name,
            (ex_i + 6, max(13, ey_i - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (210, 40, 210),
            1,
            cv2.LINE_AA,
        )

    # 4. Layer 4 — Line Layer (connected wire graph colored by net + endpoints)
    vis_lines = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    vis_lines[txt.no_text_binary > 0] = (55, 65, 78)
    palette = [
        (80, 220, 255),
        (110, 240, 140),
        (255, 190, 90),
        (235, 130, 245),
        (120, 200, 255),
        (180, 250, 120),
        (250, 150, 150),
    ]
    net_color_map: Dict[str, Tuple[int, int, int]] = {}
    if lines is not None:
        for ts in lines.trace_result.traced_segments:
            net_k = ts.net_name or ""
            if net_k not in net_color_map:
                net_color_map[net_k] = (
                    (90, 235, 110) if net_k.upper() in ("0", "GND") else palette[len(net_color_map) % len(palette)]
                )
            cv2.line(
                vis_lines,
                (int(round(ts.x1)), int(round(ts.y1))),
                (int(round(ts.x2)), int(round(ts.y2))),
                net_color_map[net_k],
                2,
            )
        for j in lines.trace_result.traced_junctions:
            cv2.circle(vis_lines, (int(round(j.x)), int(round(j.y))), 5, (70, 255, 120), -1)
        for c in lines.trace_result.traced_crossings:
            cv2.drawMarker(
                vis_lines,
                (int(round(c.x)), int(round(c.y))),
                (70, 70, 255),
                cv2.MARKER_TILTED_CROSS,
                11,
                2,
            )
    for ep in comp.external_ports:
        cv2.drawMarker(
            vis_lines,
            (int(round(ep.x)), int(round(ep.y))),
            (240, 95, 245),
            cv2.MARKER_SQUARE,
            11,
            2,
        )

    # 2b. Clean Text-Removed Image — exact grayscale input fed into Layer 3 component recognition
    vis_text_removed = cv2.cvtColor(txt.no_text_gray, cv2.COLOR_GRAY2BGR)

    return {
        "layer_background": _encode_png_b64(vis_bg),
        "layer_text": _encode_png_b64(vis_txt),
        "layer_text_removed": _encode_png_b64(vis_text_removed),
        "layer_components": _encode_png_b64(vis_comp),
        "layer_lines": _encode_png_b64(vis_lines),
    }
