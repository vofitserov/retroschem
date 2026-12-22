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

import base64
import copy
import math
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
from .diode_verifier import classify_diode_or_polcap, reconcile_diodes_and_polcaps_pixel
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
from .wire_repair import detect_dotted_dashed_outlines, estimate_wire_stroke_width
from ..common.geometry import iou_xywh, stroke_width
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
    lines: LineLayer
    labeled_components: List[ComponentModel]
    labels: List[NetLabelModel]
    notes: List[TextNoteModel]
    labeling_stats: Dict[str, Any] = field(default_factory=dict)

    def to_meta_dict(self) -> Dict[str, Any]:
        bg_sum = self.background.to_summary_dict()
        txt_sum = self.text.to_summary_dict()
        comp_sum = self.components.to_summary_dict()
        line_sum = self.lines.to_summary_dict()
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
            comp_elements=self.lines.comp_elements,
            plus_marks=self.components.plus_marks,
            dot_junctions=[j.to_dict() for j in self.components.dot_junctions],
            t_junctions=[j.to_dict() for j in self.components.t_junctions],
            plain_crossings=[c.to_dict() for c in self.components.plain_crossings],
            external_ports=self.components.external_ports,
            lines_summary=line_sum,
            trace_result=self.lines.trace_result,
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

def extract_background_layer(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
) -> BackgroundLayer:
    """
    Layer 1 — Background Layer:
      1. Identify dotted, dashed, and dash-dot circuit-block outlines.
      2. Mask the dotted/dashed outlines out of both binary and grayscale canvases.
      3. Strictly protect perpendicular solid crossing wires and actively heal any
         solid wire intersections across the masked outline.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)

    dd = detect_dotted_dashed_outlines(bin_u8, stroke_w=sw)
    dotted_mask = dd.mask.copy() if dd.mask is not None else np.zeros((h, w), dtype=np.uint8)

    # Protect long continuous solid wires crossing perpendicular to any dotted/dashed track
    k_perp = max(14, int(round(sw * 6.5)))
    if np.any(dotted_mask > 0):
        long_h = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_perp, 1)))
        long_v = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_perp)))
        # Keep perpendicular crossing pixels strictly out of dotted_mask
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

    # Active directional healing for any solid wire crossing broken right at a dash intersection
    clean_binary, healed_cnt = heal_wire_intersections_across_mask(
        bin_u8,
        dotted_mask,
        clean_binary,
        stroke_w=sw,
        max_bridge_gap=max(20, int(round(sw * 8.0))),
    )
    # Sync final dotted_mask to strictly the pixels actually removed
    final_dotted_mask = ((bin_u8 > 0) & (clean_binary == 0)).astype(np.uint8) * 255
    clean_gray, clean_bgr = _paint_erased_pixels_on_gray_and_bgr(bin_u8, clean_binary, gray, bgr)

    # Build module/block-outline-only mask for Layer 3 symbol detection:
    # Always masks `dash_dot` & `dotted` outlines AND long circuit-block `dashed` outlines
    # (span >= 280px or near outer frame edges), while leaving short interior component
    # dashes (ganged-cap shafts ~120px, transformer shield cans ~240px) intact for Layer 3.
    # Layer 4 wire tracing STILL uses `clean_binary` (100% of `final_dotted_mask` removed).
    outline_mask = np.zeros((h, w), dtype=np.uint8)
    if np.any(final_dotted_mask > 0):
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
                kind_b in ("dash_dot", "dotted")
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
    if np.array_equal(bg_layer.clean_binary, sym_bin_base):
        no_text_binary = symbol_no_text_binary.copy()
    else:
        combined_text_mask = (
            cv2.bitwise_or(raw_text_mask, p2_bin_mask_applied)
            if p2_bin_mask_applied is not None
            else raw_text_mask
        )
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
    )


# ---------------------------------------------------------------------------
# Layer 3: Components Layer (Symbols + Dot/T Junctions + Crossings + External Ports)
# ---------------------------------------------------------------------------

_BJT_FET_TYPES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})


def _is_empty_or_erased_bjt_fp(
    det: Any,
    sym_bin: np.ndarray,
    text_mask: Optional[np.ndarray],
    has_tm: bool,
) -> bool:
    """Return True if a BJT/FET detection looks like an empty/text-erased circled IC pin badge."""
    h, w = sym_bin.shape[:2]
    bx, by, bw, bh = det.bbox
    if bw < 12 or bh < 12:
        return False
    conf = float(getattr(det, "confidence", 0.0))
    x0 = max(0, bx + int(round(bw * 0.27)))
    x1 = min(w, bx + int(round(bw * 0.73)))
    y0 = max(0, by + int(round(bh * 0.27)))
    y1 = min(h, by + int(round(bh * 0.73)))
    if x1 <= x0 or y1 <= y0:
        return False
    area = float((x1 - x0) * (y1 - y0))
    core_ink = float(np.count_nonzero(sym_bin[y0:y1, x0:x1])) / area
    core_txt = (
        float(np.count_nonzero(text_mask[y0:y1, x0:x1])) / area
        if has_tm
        else 0.0
    )
    touches_edge = (
        bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2)
    )
    is_empty_core = core_ink < 0.04
    is_erased_badge = (
        core_txt >= 0.06
        and core_ink <= 0.30
        and core_txt >= 0.45 * max(core_ink, 1e-6)
    )
    is_edge_hollow = touches_edge and conf < 0.38 and core_ink < 0.28
    is_stretched_erased_badge = False
    if (
        has_tm
        and not (is_empty_core or is_erased_badge or is_edge_hollow)
        and max(bw, bh) >= int(round(1.35 * min(bw, bh)))
    ):
        sq = min(bw, bh)
        end_squares = (
            [(bx, by, sq, sq), (bx, by + bh - sq, sq, sq)]
            if bh >= bw
            else [(bx, by, sq, sq), (bx + bw - sq, by, sq, sq)]
        )
        for sx, sy, sw, sh in end_squares:
            ex0 = max(0, sx + int(round(sw * 0.25)))
            ex1 = min(w, sx + int(round(sw * 0.75)))
            ey0 = max(0, sy + int(round(sh * 0.25)))
            ey1 = min(h, sy + int(round(sh * 0.75)))
            if ex1 > ex0 and ey1 > ey0:
                e_area = float((ex1 - ex0) * (ey1 - ey0))
                e_ink = float(np.count_nonzero(sym_bin[ey0:ey1, ex0:ex1])) / e_area
                e_txt = float(np.count_nonzero(text_mask[ey0:ey1, ex0:ex1])) / e_area
                if e_txt >= 0.10 and e_ink <= 0.14 and e_txt >= 1.2 * max(e_ink, 1e-6):
                    is_stretched_erased_badge = True
                    break
    return bool(is_empty_core or is_erased_badge or is_edge_hollow or is_stretched_erased_badge)


def _trim_cap_junction_overhang(det: Any, sym_bin: np.ndarray, juncs_v: Sequence[Any]) -> None:
    """Trim junction-dot overhang off a cap/polcap edge when a junction sits within <= 14px outside it."""
    h, w = sym_bin.shape[:2]
    bx, by, bw, bh = det.bbox
    if not juncs_v or bw < 16 or bh < 16:
        return
    cx_m0 = max(0, bx + int(round(0.15 * bw)))
    cx_m1 = min(w, bx + int(round(0.85 * bw)))
    cy_m0 = max(0, by + int(round(0.15 * bh)))
    cy_m1 = min(h, by + int(round(0.85 * bh)))
    pinch_max_w = max(9, int(round(0.35 * bw)))
    plate_min_w = max(14, int(round(0.55 * bw)))
    pinch_max_h = max(9, int(round(0.35 * bh)))
    plate_min_h = max(14, int(round(0.55 * bh)))
    for jv in juncs_v:
        jx, jy = float(jv.x), float(jv.y)
        if bx <= jx <= bx + bw and 0.0 < (float(by) - jy) <= 14.0 and bh >= 24:
            max_trim = min(10, bh - 20)
            pinch_y: Optional[int] = None
            for dy_t in range(max_trim + 1):
                ry = by + dy_t
                if 0 <= ry < h:
                    rw_ink = int(np.count_nonzero(sym_bin[ry, cx_m0:cx_m1]))
                    if rw_ink <= pinch_max_w:
                        pinch_y = ry
                    elif pinch_y is not None and rw_ink >= plate_min_w:
                        break
            if pinch_y is not None and pinch_y > by:
                plate_below = any(
                    int(np.count_nonzero(sym_bin[py_c, cx_m0:cx_m1])) >= plate_min_w
                    for py_c in range(pinch_y + 1, min(h, pinch_y + 7))
                )
                if plate_below:
                    new_bh = (by + bh) - pinch_y
                    if new_bh >= 20:
                        det.bbox = (bx, pinch_y, bw, new_bh)
                        by, bh = pinch_y, new_bh
                        for kp in det.keypoints[:2]:
                            if float(kp.y) < float(by) + 1.0:
                                kp.y = float(by) + 2.0
        elif bx <= jx <= bx + bw and 0.0 < (jy - float(by + bh)) <= 14.0 and bh >= 24:
            max_trim = min(10, bh - 20)
            pinch_y = None
            for dy_t in range(max_trim + 1):
                ry = (by + bh - 1) - dy_t
                if 0 <= ry < h:
                    rw_ink = int(np.count_nonzero(sym_bin[ry, cx_m0:cx_m1]))
                    if rw_ink <= pinch_max_w:
                        pinch_y = ry
                    elif pinch_y is not None and rw_ink >= plate_min_w:
                        break
            if pinch_y is not None and pinch_y < (by + bh - 1):
                plate_above = any(
                    int(np.count_nonzero(sym_bin[py_c, cx_m0:cx_m1])) >= plate_min_w
                    for py_c in range(max(0, pinch_y - 6), pinch_y)
                )
                if plate_above:
                    new_bh = (pinch_y + 1) - by
                    if new_bh >= 20:
                        det.bbox = (bx, by, bw, new_bh)
                        bh = new_bh
                        for kp in det.keypoints[:2]:
                            if float(kp.y) > float(by + bh) - 1.0:
                                kp.y = float(by + bh) - 2.0
        elif by <= jy <= by + bh and 0.0 < (float(bx) - jx) <= 14.0 and bw >= 24:
            max_trim = min(10, bw - 20)
            pinch_x: Optional[int] = None
            for dx_t in range(max_trim + 1):
                rx = bx + dx_t
                if 0 <= rx < w:
                    rh_ink = int(np.count_nonzero(sym_bin[cy_m0:cy_m1, rx]))
                    if rh_ink <= pinch_max_h:
                        pinch_x = rx
                    elif pinch_x is not None and rh_ink >= plate_min_h:
                        break
            if pinch_x is not None and pinch_x > bx:
                plate_right = any(
                    int(np.count_nonzero(sym_bin[cy_m0:cy_m1, px_c])) >= plate_min_h
                    for px_c in range(pinch_x + 1, min(w, pinch_x + 7))
                )
                if plate_right:
                    new_bw = (bx + bw) - pinch_x
                    if new_bw >= 20:
                        det.bbox = (pinch_x, by, new_bw, bh)
                        bx, bw = pinch_x, new_bw
                        for kp in det.keypoints[:2]:
                            if float(kp.x) < float(bx) + 1.0:
                                kp.x = float(bx) + 2.0
        elif by <= jy <= by + bh and 0.0 < (jx - float(bx + bw)) <= 14.0 and bw >= 24:
            max_trim = min(10, bw - 20)
            pinch_x = None
            for dx_t in range(max_trim + 1):
                rx = (bx + bw - 1) - dx_t
                if 0 <= rx < w:
                    rh_ink = int(np.count_nonzero(sym_bin[cy_m0:cy_m1, rx]))
                    if rh_ink <= pinch_max_h:
                        pinch_x = rx
                    elif pinch_x is not None and rh_ink >= plate_min_h:
                        break
            if pinch_x is not None and pinch_x < (bx + bw - 1):
                plate_left = any(
                    int(np.count_nonzero(sym_bin[cy_m0:cy_m1, px_c])) >= plate_min_h
                    for px_c in range(max(0, pinch_x - 6), pinch_x)
                )
                if plate_left:
                    new_bw = (pinch_x + 1) - bx
                    if new_bw >= 20:
                        det.bbox = (bx, by, new_bw, bh)
                        bw = new_bw
                        for kp in det.keypoints[:2]:
                            if float(kp.x) > float(bx + bw) - 1.0:
                                kp.x = float(bx + bw) - 2.0


def _rescue_low_conf_diode_dets(
    low_diode_cands: Sequence[Any],
    kept: List[Any],
    sym_bin: np.ndarray,
    no_text_gray: np.ndarray,
    no_text_bgr: Optional[np.ndarray],
) -> None:
    """Rescue low-confidence diode/zener detections when pixel geometry confirms a solid/winged diode."""
    for cand in low_diode_cands:
        cbx, cby, cbw, cbh = cand.bbox
        if cbw < 10 or cbh < 10:
            continue
        ccx = cbx + 0.5 * cbw
        ccy = cby + 0.5 * cbh
        overlaps = False
        for k in kept:
            if iou_xywh(cand.bbox, k.bbox) >= 0.20:
                overlaps = True
                break
            kx, ky, kw, kh = k.bbox
            if kx <= ccx <= kx + kw and ky <= ccy <= ky + kh:
                overlaps = True
                break
        if overlaps:
            continue
        try:
            analysis = classify_diode_or_polcap(
                sym_bin,
                cand.bbox,
                gray=no_text_gray,
                bgr=no_text_bgr,
            )
        except Exception:
            _log.warning("layers._rescue_low_conf_diode_dets: classify_diode_or_polcap failed", exc_info=True)
            continue
        if (
            analysis.verdict in ("diode", "zener")
            and (not analysis.has_zero_gap)
            and analysis.score >= 2.75
            and analysis.corr >= 0.93
            and analysis.tri_fill >= 0.90
            and analysis.lead_score >= 1.50
        ):
            cand.comp_type = analysis.verdict
            cand.confidence = max(float(cand.confidence), 0.34)
            kept.append(cand)


def _filter_and_rescue_text_removed_vision_dets(
    vision_res: Any,
    *,
    sym_bin: np.ndarray,
    text_mask: Optional[np.ndarray],
    no_text_gray: np.ndarray,
    no_text_bgr: Optional[np.ndarray],
    base_conf: float,
) -> None:
    """
    Post-filter YOLOv11n-pose detections on the text-free canvas:
      1. Drop empty/text-erased circled-badge false-positive BJTs/FETs.
      2. Repair collapsed cap/polcap keypoints & trim junction-dot overhang.
      3. Rescue low-confidence (`0.18 <= conf < base_conf`) `diode`/`zener`
         detections confirmed by pixel-profile geometry.
    """
    dets = list(getattr(vision_res, "detections", None) or [])
    if not dets:
        return
    h, w = sym_bin.shape[:2]
    has_tm = (
        text_mask is not None
        and isinstance(text_mask, np.ndarray)
        and text_mask.shape[:2] == (h, w)
    )
    juncs_v = list(getattr(vision_res, "junctions", None) or ())

    kept: List[Any] = []
    low_diode_cands: List[Any] = []

    for det in dets:
        conf = float(getattr(det, "confidence", 0.0))
        ctype = str(getattr(det, "comp_type", ""))
        if conf < base_conf:
            if ctype in ("diode", "zener") and conf >= 0.18:
                low_diode_cands.append(det)
            continue

        if ctype in _BJT_FET_TYPES:
            if _is_empty_or_erased_bjt_fp(det, sym_bin, text_mask, has_tm):
                continue
        elif ctype in ("cap", "polcap") and len(getattr(det, "keypoints", None) or ()) >= 2:
            _trim_cap_junction_overhang(det, sym_bin, juncs_v)
        kept.append(det)

    _rescue_low_conf_diode_dets(low_diode_cands, kept, sym_bin, no_text_gray, no_text_bgr)
    vision_res.detections = kept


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
                    _filter_and_rescue_text_removed_vision_dets(
                        vision_res,
                        sym_bin=sym_bin,
                        text_mask=text_layer.text_mask,
                        no_text_gray=text_layer.no_text_gray,
                        no_text_bgr=text_layer.no_text_bgr,
                        base_conf=base_conf,
                    )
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
    """On 2-colour red+black sheets (near-zero green/blue ink) all wires are black and chromatic red pixels are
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
        _sb = _sub[:, :, 0].astype(np.int16)
        _sg = _sub[:, :, 1].astype(np.int16)
        _sr = _sub[:, :, 2].astype(np.int16)
        _rf = float((((_sr - _sg) >= 34) & ((_sr - _sb) >= 28) & (_sr >= 110)).mean())
        _gf = float((((_sg - _sr) >= 34) & ((_sg - _sb) >= 28) & (_sg >= 110)).mean())
        _bf = float((((_sb - _sr) >= 34) & ((_sb - _sg) >= 28) & (_sb >= 110)).mean())
        if _rf >= 0.004 and _gf < 0.001 and _bf < 0.001:
            _b = _obgr[:, :, 0].astype(np.int16)
            _g = _obgr[:, :, 1].astype(np.int16)
            _r = _obgr[:, :, 2].astype(np.int16)
            _red_ann = ((_r - _g) >= 34) & ((_r - _b) >= 28) & (_r >= 110)
            _red_mask = ((wire_no_text_bin > 0) & _red_ann).astype(np.uint8) * 255
            if np.any(_red_mask):
                _stripped = wire_no_text_bin.copy()
                _stripped[_red_mask > 0] = 0
                wire_no_text_bin, _ = heal_wire_intersections_across_mask(
                    wire_no_text_bin,
                    _red_mask,
                    _stripped,
                    stroke_w=bg_layer.stroke_width,
                    max_bridge_gap=max(14, int(round(bg_layer.stroke_width * 5.0))),
                )
    return wire_no_text_bin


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

    spans = [
        max(el.bbox[2], el.bbox[3])
        for el in comp_layer.elements
        if el.comp_type in ("res", "varres", "ind", "npn", "pnp", "voltage")
    ]
    if spans:
        med_span = float(np.median(spans))
        auto_scale = float(np.clip(80.0 / max(24.0, med_span), 0.75, 2.2))
    else:
        auto_scale = float(np.clip(800.0 / max(320.0, float(w)), 0.75, 2.0))
    grid_scale = auto_scale * float(grid_scale_mult)
    offset_x = 48.0 + float(grid_phase_offset[0])
    offset_y = 48.0 + float(grid_phase_offset[1])

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * grid_scale + offset_x), snap_to_grid(py * grid_scale + offset_y)

    ordered_elements = sorted(comp_layer.elements, key=lambda e: (int(e.cy // 40), int(e.cx)))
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
        1 for ep in comp_layer.external_ports if ep.kind in ("terminal_post", "square_pad")
    )
    if ext_port_start_idx > 0 or n_terminal_posts >= 2:
        for ep_idx, ep in enumerate(comp_layer.external_ports, start=1):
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


def _update_component_type_preserving_pins(
    comp: ComponentModel,
    new_type: str,
    new_rotation: str,
    wires: Optional[List[WireModel]] = None,
) -> None:
    """
    Update `comp.type` / `comp.rotation` from Stage 5 OCR refinement (e.g. polcap <-> diode,
    cap <-> polcap, cap <-> varcap, res <-> varres, diode <-> zener, npn <-> pnp) while
    shifting `(comp.x, comp.y)` so every wired world pin coordinate remains strictly pinned
    to Layer 4's traced wires (including when a 2-pin symbol span changes 64u <-> 80u).
    """
    if comp.type == new_type and comp.rotation == new_rotation:
        return
    if comp.custom_pins:
        from backend.vintage_library import build_inline_transistor_custom_pins, is_inline_transistor

        if is_inline_transistor(comp) and new_type in ("npn", "pnp", "njf", "pjf"):
            # Rebuild inline transistor custom_pins/custom_bbox under `new_type` + `new_rotation`
            # and shift (x, y) so every wired world pin stays pinned to Layer 4's exact coordinates!
            ann = comp.annotations or {}
            inl_c = bool(ann.get("bjt_inline_c", False))
            inl_e = bool(ann.get("bjt_inline_e", False))
            old_pins_inl = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
            new_cpins, new_cbbox = build_inline_transistor_custom_pins(new_type, inline_c=inl_c, inline_e=inl_e)
            new_pins_inl = get_world_pins(new_type, comp.x, comp.y, new_rotation, custom_pins=new_cpins)
            # Align by role (B/G -> B, C/D -> C, E/S -> E) so B/C/E stay on identical tracks
            _rmap = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
            old_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in old_pins_inl}
            new_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in new_pins_inl}
            if "B" in old_by_r and "B" in new_by_r:
                dx_i = snap_to_grid(old_by_r["B"][0] - new_by_r["B"][0])
                dy_i = snap_to_grid(old_by_r["B"][1] - new_by_r["B"][1])
            else:
                dx_i, dy_i = 0, 0
            comp.type = new_type
            comp.rotation = new_rotation
            comp.custom_pins = new_cpins
            comp.custom_bbox = new_cbbox
            comp.x = int(comp.x) + dx_i
            comp.y = int(comp.y) + dy_i
            # Bridge any residual pin shift (e.g. npn <-> njf where G/B offset differs by 16u)
            if wires is not None:
                final_pins_inl = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                fin_by_r = {_rmap.get(str(p["name"]).upper()): (int(p["x"]), int(p["y"])) for p in final_pins_inl}
                next_w = len(wires) + 1
                for r_key, opt in old_by_r.items():
                    fpt = fin_by_r.get(r_key)
                    if fpt is not None and fpt != opt and _point_touches_any_wire(opt, wires):
                        if opt[0] == fpt[0] or opt[1] == fpt[1]:
                            wires.append(WireModel(id=f"w{next_w}", x1=opt[0], y1=opt[1], x2=fpt[0], y2=fpt[1]))
                            next_w += 1
                        else:
                            wires.append(WireModel(id=f"w{next_w}", x1=opt[0], y1=opt[1], x2=fpt[0], y2=opt[1]))
                            next_w += 1
                            wires.append(WireModel(id=f"w{next_w}", x1=fpt[0], y1=opt[1], x2=fpt[0], y2=fpt[1]))
                            next_w += 1
            return
        # Multi-pin custom-geometry IC/opamp/tapped-coil keeps its exact pin coordinates
        comp.type = new_type
        return

    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    new_sym = SYMBOL_LIBRARY.get(new_type)
    if not new_sym or not old_pins:
        return

    new_pins_raw = get_world_pins(new_type, comp.x, comp.y, new_rotation)
    if not new_pins_raw:
        return

    if len(new_sym.pins) == len(old_pins):
        align_old = old_pins
        align_new = new_pins_raw
    elif {comp.type, new_type} == {"res", "varres"} and len(old_pins) >= 2 and len(new_pins_raw) >= 2:
        # res (2 pins: 1, 2) <-> varres (3 pins: 1, 2, W): keep pins 1 & 2 aligned identically!
        align_old = old_pins[:2]
        align_new = new_pins_raw[:2]
    else:
        return

    old_mid_x = 0.5 * (min(p["x"] for p in align_old) + max(p["x"] for p in align_old))
    old_mid_y = 0.5 * (min(p["y"] for p in align_old) + max(p["y"] for p in align_old))
    new_mid_x = 0.5 * (min(p["x"] for p in align_new) + max(p["x"] for p in align_new))
    new_mid_y = 0.5 * (min(p["y"] for p in align_new) + max(p["y"] for p in align_new))

    dx = snap_to_grid(old_mid_x - new_mid_x)
    dy = snap_to_grid(old_mid_y - new_mid_y)

    # For 3-pin transistor class refinements (e.g. pjf/njf -> npn/pnp where symbol width
    # shifts 48u <-> 64u and control pin shifts 32u <-> 48u), lock the new symbol's shared
    # C/E (D/S) track AND control B/G track directly onto the old symbol's wired tracks so
    # all 3 pins stay collinear on their straight Layer 4 wires with ZERO 16u elbow stubs!
    _tr_3pin = {"npn", "pnp", "njf", "pjf", "nmos", "pmos"}
    if len(align_old) == 3 and comp.type in _tr_3pin and new_type in _tr_3pin:
        old_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_old}
        new_by_nm = {str(p["name"]): (int(p["x"]), int(p["y"])) for p in align_new}
        old_ctrl = "B" if comp.type in ("npn", "pnp") else "G"
        old_pair = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
        new_ctrl = "B" if new_type in ("npn", "pnp") else "G"
        new_pair = ("C", "E") if new_type in ("npn", "pnp") else ("D", "S")
        if (
            old_ctrl in old_by_nm
            and old_pair[0] in old_by_nm
            and old_pair[1] in old_by_nm
            and new_ctrl in new_by_nm
            and new_pair[0] in new_by_nm
            and new_pair[1] in new_by_nm
        ):
            oa, ob, oc = old_by_nm[old_pair[0]], old_by_nm[old_pair[1]], old_by_nm[old_ctrl]
            na, nb, nc = new_by_nm[new_pair[0]], new_by_nm[new_pair[1]], new_by_nm[new_ctrl]
            if oa[0] == ob[0] and na[0] == nb[0]:
                # Vertical C/E & D/S axis: lock X to old C/E track, Y to old B/G track!
                dx = snap_to_grid(oa[0] - na[0])
                dy = snap_to_grid(oc[1] - nc[1])
            elif oa[1] == ob[1] and na[1] == nb[1]:
                # Horizontal C/E & D/S axis: lock Y to old C/E track, X to old B/G track!
                dy = snap_to_grid(oa[1] - na[1])
                dx = snap_to_grid(oc[0] - nc[0])

    # If a Stage 5 type refinement changes pin geometry (e.g. cap 64u <-> res 80u, or
    # npn <-> nmos/njf), anchor directly onto a single wired pin or emit clean orthogonal
    # bridges from each wired old pin to its corresponding new pin so Stage 5 NEVER strands
    # an attached wire endpoint or creates dangling tips!
    bridge_segs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    if wires is not None and len(align_old) == len(align_new):
        if len(align_old) == 2:
            old_pts = sorted(((int(p["x"]), int(p["y"])) for p in align_old))
            new_raw_pts = sorted(((int(p["x"]), int(p["y"])) for p in align_new))
            new_mid_pts = [(p[0] + dx, p[1] + dy) for p in new_raw_pts]
            if set(old_pts) != set(new_mid_pts):
                w0 = _point_touches_any_wire(old_pts[0], wires)
                w1 = _point_touches_any_wire(old_pts[1], wires)
                if w0 and not w1:
                    dx = old_pts[0][0] - new_raw_pts[0][0]
                    dy = old_pts[0][1] - new_raw_pts[0][1]
                elif w1 and not w0:
                    dx = old_pts[1][0] - new_raw_pts[1][0]
                    dy = old_pts[1][1] - new_raw_pts[1][1]
                elif w0 and w1:
                    for op, np_raw in zip(old_pts, new_raw_pts):
                        np_pt = (np_raw[0] + dx, np_raw[1] + dy)
                        if op != np_pt and (op[0] == np_pt[0] or op[1] == np_pt[1]):
                            bridge_segs.append((op, np_pt))
        elif len(align_old) == 3:
            old_pts_3 = [(int(p["x"]), int(p["y"])) for p in align_old]
            new_pts_3 = [(int(p["x"]) + dx, int(p["y"]) + dy) for p in align_new]
            # Only bridge when the 3-pin coordinate set actually changed (e.g. npn -> nmos/njf).
            # When the coordinate set is identical (e.g. npn <-> pnp, where C & E swap ends),
            # every pin stays 100% pinned with ZERO bridge wires (never short C to E!).
            if set(old_pts_3) != set(new_pts_3):
                # Optimal 1-to-1 nearest-distance pairing across the 6 permutations of 3 pins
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
                    op = old_pts_3[i]
                    np_pt = new_pts_3[best_perm[i]]
                    if op == np_pt or not _point_touches_any_wire(op, wires):
                        continue
                    if abs(op[0] - np_pt[0]) + abs(op[1] - np_pt[1]) > 48:
                        continue
                    exact_stubs = [w for w in wires if {(w.x1, w.y1), (w.x2, w.y2)} == {op, np_pt}]
                    other_at_op = [w for w in wires if w not in exact_stubs and _point_touches_any_wire(op, (w,))]
                    if exact_stubs and not other_at_op:
                        # Old pin was only connected via a stub from np_pt -> drop redundant stub!
                        for sw in exact_stubs:
                            remove_wire_ids.add(sw.id)
                        continue
                    already_linked = any(
                        _point_touches_any_wire(op, (w,)) and _point_touches_any_wire(np_pt, (w,))
                        for w in wires
                    )
                    if already_linked:
                        # If `op` is a dead-end wire tip that only belongs to the single collinear
                        # wire connecting `op -> np_pt` (with no branch touching the trimmed span),
                        # trim that endpoint back to `np_pt` so shifting the pin along its wire
                        # never leaves an orphaned overshoot stub tip.
                        at_op = [w for w in wires if _point_touches_any_wire(op, (w,))]
                        if len(at_op) == 1:
                            w_only = at_op[0]
                            is_ep1 = (w_only.x1, w_only.y1) == op
                            is_ep2 = (w_only.x2, w_only.y2) == op
                            if (is_ep1 or is_ep2) and _point_touches_any_wire(np_pt, (w_only,)):
                                branch_on_trim = False
                                for w2 in wires:
                                    if w2 is w_only:
                                        continue
                                    wx_lo, wx_hi = min(w2.x1, w2.x2), max(w2.x1, w2.x2)
                                    wy_lo, wy_hi = min(w2.y1, w2.y2), max(w2.y1, w2.y2)
                                    if op[0] == np_pt[0]:
                                        if wx_lo - 2 <= op[0] <= wx_hi + 2:
                                            if op[1] < np_pt[1] and wy_lo < np_pt[1] and wy_hi >= op[1]:
                                                branch_on_trim = True
                                                break
                                            if op[1] > np_pt[1] and wy_hi > np_pt[1] and wy_lo <= op[1]:
                                                branch_on_trim = True
                                                break
                                    elif op[1] == np_pt[1]:
                                        if wy_lo - 2 <= op[1] <= wy_hi + 2:
                                            if op[0] < np_pt[0] and wx_lo < np_pt[0] and wx_hi >= op[0]:
                                                branch_on_trim = True
                                                break
                                            if op[0] > np_pt[0] and wx_hi > np_pt[0] and wx_lo <= op[0]:
                                                branch_on_trim = True
                                                break
                                if not branch_on_trim:
                                    if is_ep1:
                                        w_only.x1, w_only.y1 = np_pt[0], np_pt[1]
                                    else:
                                        w_only.x2, w_only.y2 = np_pt[0], np_pt[1]
                                    if (w_only.x1, w_only.y1) == (w_only.x2, w_only.y2):
                                        remove_wire_ids.add(w_only.id)
                        continue
                    if op[0] == np_pt[0] or op[1] == np_pt[1]:
                        bridge_segs.append((op, np_pt))
                    else:
                        elbow = (np_pt[0], op[1])
                        bridge_segs.append((op, elbow))
                        bridge_segs.append((elbow, np_pt))
                if remove_wire_ids:
                    wires[:] = [w for w in wires if w.id not in remove_wire_ids]

    comp.type = new_type
    comp.rotation = new_rotation
    comp.x = int(comp.x + dx)
    comp.y = int(comp.y + dy)

    if wires is not None and bridge_segs:
        next_wid = len(wires) + 1
        existing_ids = {w.id for w in wires}
        for p_a, p_b in bridge_segs:
            if p_a == p_b:
                continue
            while f"w{next_wid}" in existing_ids:
                next_wid += 1
            wid = f"w{next_wid}"
            existing_ids.add(wid)
            wires.append(WireModel(id=wid, x1=p_a[0], y1=p_a[1], x2=p_b[0], y2=p_b[1]))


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
    tokens_work = copy.deepcopy(text_layer.tokens)

    rescued_vertical_count = 0
    vision_active = bool(comp_layer.fusion_stats.get("vision_active", False))

    if enable_ocr and circuit_elements:
        # When running inside a tiled large-sheet worker, only run expensive per-component
        # OCR rescues on components inside this tile's keep-core (+ small pad).
        if core_bbox_px is not None:
            cx0_p, cy0_p, cx1_p, cy1_p = core_bbox_px
            rescue_elements = [
                el for el in circuit_elements
                if (cx0_p - 24) <= el.cx <= (cx1_p + 24) and (cy0_p - 24) <= el.cy <= (cy1_p + 24)
            ]
        else:
            rescue_elements = circuit_elements

        # 5a. Pixel + OCR diode/polcap context refinement
        reconcile_diodes_and_polcaps_pixel(
            text_layer.no_text_binary,
            rescue_elements,
            gray=text_layer.no_text_gray,
            bgr=text_layer.no_text_bgr,
            ocr_tokens=tokens_work,
        )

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
                        rx, ry, rw, rh = rtok.bbox
                        ra = float(max(1, rw * rh))
                        skip_new = False
                        filtered_toks: List[AnnotatedTextToken] = []
                        for ot in tokens_work:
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

            # 5b2. Component-anchored subscript & constrained-CTC RefDes rescue for ALL components
            #      still missing a nearby compatible RefDes (horizontal, vertical, transistors, ICs)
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
                    rx, ry, rw, rh = rtok.bbox
                    ra = float(max(1, rw * rh))
                    skip_new = False
                    filtered_toks_r: List[AnnotatedTextToken] = []
                    for ot in tokens_work:
                        ox, oy, ow, oh = ot.bbox
                        ix0, iy0 = max(rx, ox), max(ry, oy)
                        ix1, iy1 = min(rx + rw, ox + ow), min(ry + rh, oy + oh)
                        if ix1 > ix0 and iy1 > iy0:
                            inter = float((ix1 - ix0) * (iy1 - iy0))
                            cov = inter / float(max(1.0, min(ra, float(max(1, ow * oh)))))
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
            # Tiled sheet mode: sheet-level OCR association runs globally after stitching.
            # Persist rescued vertical/subscript/IC tokens onto text_layer, preserve ext_port
            # OCR labels, and apply pixel-verified diode/polcap type updates (preserving Layer 4 pins).
            text_layer.tokens = tokens_work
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
                    continue
                if el.comp_type != comp.type or el.rotation != comp.rotation:
                    from backend.vintage_library import is_inline_transistor

                    new_rot = el.rotation
                    if comp.type in TRANSISTOR_TYPES and el.comp_type in TRANSISTOR_TYPES and (not comp.custom_pins or is_inline_transistor(comp)):
                        new_rot = rotation_preserving_roles(comp.type, comp.rotation, el.comp_type)
                    _update_component_type_preserving_pins(comp, el.comp_type, new_rot, wires=line_layer.wires)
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
                "tokens_total": len(tokens_work),
                "notes_emitted": 0,
            }

        # 5d. Joint weighted horizontal + vertical proximity OCR assignment
        annotated_elements, tokens_out, _ = annotate_elements_with_ocr(
            circuit_elements,
            tokens_work,
            search_radius=search_radius,
        )

        # Update text_layer.tokens in place with assignment metadata & rescued vertical tokens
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

        # Copy annotated fields back onto circuit_elements (1-to-1 ordered; ext_port stays untouched)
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

    # 5e. Apply finalized RefDes (two-pass collision-free + source tagging), nominal value,
    #     part_number, SPICE model & refined class onto `line_layer.components` while strictly
    #     preserving Layer 4 world pin positions!
    from .subscript_refdes import assign_collision_free_refdes

    refdes_assigned = 0
    values_assigned = 0
    part_numbers_assigned = 0
    types_refined = 0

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
) -> LayeredDecomposition:
    """Execute the full 5-stage layered decomposition pipeline strictly in order."""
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
) -> LayeredDecomposition:
    # Scale context: wide-clamp stroke estimate of the working binary (context only; the
    # legacy per-stage stroke estimators are untouched).
    update_scale(stroke_w=context_stroke_width(binary))

    # Layer 1: Background (dotted/dashed outline masking + solid intersection healing)
    bg_layer = extract_background_layer(gray, binary, bgr=bgr)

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

def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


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
