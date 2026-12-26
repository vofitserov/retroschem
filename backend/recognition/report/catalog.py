"""Pure read-only UI layers catalog and `meta['layers']` construction.

Extracted from `layers.py` (`build_layers_catalog`, `LayeredDecomposition.to_meta_dict`,
`_net_sort_key`) and `tiled_layered.py` (`_build_layers_meta`).
Zero algorithm logic; zero imports from `cv_pipeline`, `layers`, `tiled_layered`, `stages`, or `ocr`.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.models import ComponentModel, JunctionModel, TextNoteModel, WireModel
from backend.recognition.wires.schema import (
    GraphTraceResult,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
)
from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken

PIPELINE_ORDER: Tuple[str, ...] = (
    "original",
    "layer_text",
    "layer_components",
    "layer_background",
    "layer_lines",
    "detections",
)

_DEFAULT_GRID_OFFSET = 48.0


def net_sort_key(net_name: str) -> Tuple[int, int, str]:
    """Compute canonical UI sort key for schematic net names: ground first, named nets second, ``N<k>`` last.

    Algorithm stage: Stage 8 (Reporting — UI Layers Catalog).
    Inputs: ``net_name`` string (e.g., ``"GND"``, ``"VCC"``, ``"N12"``).
    Outputs: 3-tuple ``(tier, numeric_index, upper_name)`` for deterministic sorting.
    """
    up = (net_name or "").strip().upper()
    if up in ("0", "GND", "EARTH"):
        return (0, 0, up)
    m = re.fullmatch(r"N(\d+)", up)
    if m:
        return (2, int(m.group(1)), up)
    return (1, 0, up)


def classify_token_category(tok: Any) -> str:
    """Classify an ``AnnotatedTextToken`` into its semantic UI Text Layer category without mutating the token.

    Algorithm stage: Stage 8 (Reporting — Text Layer Classification).
    Inputs: ``tok`` token object carrying ``role``, ``comp_hint``, and ``text`` attributes.
    Outputs: Semantic category string (e.g., ``"refdes"``, ``"nominal_value"``, ``"voltage_point"``, ``"transistor_code"``).
    """
    role = getattr(tok, "role", "") or ""
    hint = getattr(tok, "comp_hint", None)
    txt_u = str(getattr(tok, "text", "") or "").strip().upper()
    if role == "part_number":
        if hint in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"):
            return "transistor_code"
        if hint in ("ic", "opamp", "opamp2"):
            return "ic_code"
        return "part_number"
    if role == "value":
        if hint == "voltage" or re.fullmatch(r"[+-]?\d+(?:\.\d+)?V", txt_u):
            return "voltage_point"
        return "nominal_value"
    if role in ("refdes", "multi_refdes"):
        return "refdes"
    if role == "net":
        if re.fullmatch(r"(?:VCC|VDD|VEE|VSS|B\+|\+B|\+VE|-VE|\+V|-V|[+-]\d+(?:\.\d+)?V)", txt_u):
            return "voltage_point"
        if txt_u in ("IN", "OUT", "VIN", "VOUT", "INPUT", "OUTPUT", "RF IN", "AF OUT"):
            return "external_connection"
        return "net_label"
    if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d+)?V", txt_u):
        return "voltage_point"
    if re.fullmatch(r"\d{1,2}", txt_u):
        return "external_connection"
    return "label"


@dataclass(frozen=True)
class _NormalizedTokenView:
    """Read-only wrapper providing normalized direction/angle/category without mutating source tokens."""

    text: str
    raw_text: str
    role: str
    category: str
    direction: str
    angle_deg: float
    score: float
    bbox: Tuple[int, int, int, int]
    assigned_element_id: Optional[str]
    comp_hint: Optional[str]


def _normalize_token_readonly(
    tok: Any,
    classify_fn: Callable[[Any], str] = classify_token_category,
) -> _NormalizedTokenView:
    """Wrap an OCR token in an immutable view with backfilled direction, angle, and semantic category.

    Algorithm stage: Stage 8 (Reporting — Tiled Token Normalization).
    Inputs: Source OCR token ``tok`` (sheet/work pixel ``bbox``) and ``classify_fn`` fallback classifier.
    Outputs: Frozen :class:`_NormalizedTokenView` with canonical ``H``/``V``/``V_DOWN`` orientation and category.
    """
    bbox = tuple(int(v) for v in tok.bbox)
    direction = tok.direction
    if direction not in ("H", "V", "V_DOWN"):
        direction = "V" if bbox[3] > bbox[2] * 1.45 else "H"
    angle_deg = 90.0 if direction == "V" else (270.0 if direction == "V_DOWN" else 0.0)
    category = tok.category or classify_fn(tok)
    return _NormalizedTokenView(
        text=str(tok.text),
        raw_text=str(tok.raw_text),
        role=str(tok.role),
        category=str(category),
        direction=str(direction),
        angle_deg=float(angle_deg),
        score=float(tok.score),
        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
        assigned_element_id=tok.assigned_element_id,
        comp_hint=tok.comp_hint,
    )


def _junction_dict(item: Any, default_kind: str) -> Dict[str, Any]:
    """Serialize a junction or crossing object/dict into a uniform catalog item dictionary.

    Algorithm stage: Stage 8 (Reporting — Components Layer Catalog).
    Inputs: Junction/crossing dict or point object in work/native pixel coordinates and ``default_kind`` label.
    Outputs: Normalized dict with rounded ``x``, ``y``, ``kind``, ``confidence``, and ``source``.
    """
    if isinstance(item, dict):
        return {
            "x": round(float(item.get("x", 0.0)), 2),
            "y": round(float(item.get("y", 0.0)), 2),
            "kind": default_kind,
            "confidence": round(float(item.get("confidence", 0.85)), 3),
            "source": str(item.get("source") or "fused"),
        }
    return {
        "x": round(float(item.x), 2),
        "y": round(float(item.y), 2),
        "kind": default_kind,
        "confidence": round(float(getattr(item, "confidence", 0.85)), 3),
        "source": str(getattr(item, "source", "fused") or "fused"),
    }


def _port_item_dict(ep: Any) -> Dict[str, Any]:
    """Serialize an external port object or dict into a uniform Stage 3 catalog entry.

    Algorithm stage: Stage 8 (Reporting — Components Layer Catalog).
    Inputs: ``ExternalPort`` instance or port dictionary in work/native pixel coordinates.
    Outputs: Normalized dict with ``name``, ``pin_number``, ``edge_side``, ``kind``, ``x``, ``y``, and ``confidence``.
    """
    if isinstance(ep, dict):
        return {
            "name": str(ep.get("name") if "name" in ep else ep.get("label_name", "")),
            "pin_number": ep.get("pin_number"),
            "edge_side": str(ep.get("edge_side") or "BOARD"),
            "kind": str(ep.get("kind") or "ext_port"),
            "x": round(float(ep.get("x", 0.0)), 2),
            "y": round(float(ep.get("y", 0.0)), 2),
            "confidence": round(float(ep.get("confidence", 0.8)), 3),
        }
    return {
        "name": str(ep.label_name),
        "pin_number": ep.pin_number,
        "edge_side": str(ep.edge_side),
        "kind": str(ep.kind),
        "x": round(float(ep.x), 2),
        "y": round(float(ep.y), 2),
        "confidence": round(float(ep.confidence), 3),
    }


def build_background_items(
    *,
    border_segments: Sequence[Any] = (),
    dotted_tracks: Sequence[Tuple[str, float, float, float]] = (),
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]] = (),
    neural_outlines_used: bool = False,
    default_track_subtype: str = "dotted",
    max_tracks: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build itemized Stage 1 (``layer_background``) catalog entries for excluded blocks and non-wire outlines.

    Algorithm stage: Stage 8 (Reporting — Background/Outlines Layer Catalog).
    Inputs: Detected ``border_segments``, ``dotted_tracks``, ``non_circuit_blocks`` (work/native ``px``), and outline flags/limits.
    Outputs: List of serialized background-layer item dicts with ``kind``, ``subtype``, ``orient``, ``bbox``, ``length``, and ``label``.
    """
    bg_items: List[Dict[str, Any]] = []
    for idx_blk, (bx0, by0, bx1, by1) in enumerate(non_circuit_blocks, start=1):
        bw_b, bh_b = max(1, int(bx1 - bx0)), max(1, int(by1 - by0))
        bg_items.append(
            {
                "kind": "excluded_block",
                "subtype": "non_circuit_block",
                "orient": "block",
                "bbox": [int(bx0), int(by0), bw_b, bh_b],
                "length": round(float(max(bw_b, bh_b)), 1),
                "label": f"Excluded non-circuit block #{idx_blk} ({bw_b}x{bh_b}px)",
            }
        )

    default_bg_kind = "neural_outline" if neural_outlines_used else "border"
    if border_segments:
        for idx_b, bs in enumerate(border_segments, start=1):
            x0 = int(round(min(bs.x1, bs.x2)))
            y0 = int(round(min(bs.y1, bs.y2)))
            bw_s = max(1, int(round(abs(bs.x2 - bs.x1))))
            bh_s = max(1, int(round(abs(bs.y2 - bs.y1))))
            kind_b = str(getattr(bs, "kind", "") or default_bg_kind)
            if neural_outlines_used and kind_b in ("border", "dotted", "dashed", "dash_dot"):
                kind_b = "neural_outline"
            slen = round(float(math.hypot(bs.x2 - bs.x1, bs.y2 - bs.y1)), 1)
            lbl_kind = "neural outline" if kind_b == "neural_outline" else f"{kind_b} outline"
            bg_items.append(
                {
                    "kind": "border_segment",
                    "subtype": kind_b,
                    "orient": str(bs.orient or ("H" if bw_s >= bh_s else "V")),
                    "bbox": [x0, y0, bw_s, bh_s],
                    "length": slen,
                    "label": f"{bs.orient or 'H'} {lbl_kind} #{idx_b} ({int(round(slen))}px)",
                }
            )
    else:
        tracks_iter = dotted_tracks[:max_tracks] if max_tracks is not None else dotted_tracks
        for idx_t, (orient, coord, s0, s1) in enumerate(tracks_iter, start=1):
            span = round(abs(float(s1) - float(s0)), 1)
            if orient == "H":
                bbox_t = [int(round(min(s0, s1))), int(round(coord)) - 2, max(1, int(round(span))), 4]
            else:
                bbox_t = [int(round(coord)) - 2, int(round(min(s0, s1))), 4, max(1, int(round(span)))]
            sub_t = "neural_outline" if neural_outlines_used else default_track_subtype
            lbl_t = "neural outline" if neural_outlines_used else "outline track"
            bg_items.append(
                {
                    "kind": "dotted_track",
                    "subtype": sub_t,
                    "orient": str(orient),
                    "bbox": bbox_t,
                    "length": span,
                    "label": f"{orient} {lbl_t} #{idx_t} ({int(round(span))}px)",
                }
            )
    return bg_items


_STAGE_SPECS: Dict[str, Dict[str, Any]] = {
    "layer_background": {
        "id": "layer_background",
        "stage": 1,
        "execution_step": 4,
        "title": "Non-Wire Outlines",
        "short_label": "Outlines",
        "description": (
            "Post-YOLO 6-channel wire_field.onnx (ch 5) non-wire outline segmentation on original BGR. "
            "Outlines are soft-blocked along their axis during wire tracing and used for terminal-post / shield-box grouping — never erased before OCR or YOLO."
        ),
        "input_source": "Original BGR + Step 3 component body masks",
        "engine": "wire_field.onnx (6-ch CNN, ch 5 non_wire_outline)",
        "diagnose_hint": "Check if a real wire was wrongly marked orange (false block) or a dashed border / shield box was missed.",
        "preview_key": "layer_background",
    },
    "layer_text": {
        "id": "layer_text",
        "stage": 2,
        "execution_step": 2,
        "title": "Text & OCR",
        "short_label": "OCR",
        "description": "Multi-orientation OCR (H/V) on the untouched original scan (dotted lines intact), plus wire-safe glyph masking for YOLO's input.",
        "input_source": "Original grayscale scan (dotted lines & text intact)",
        "engine": "Multi-orientation OCR + wire-safe text masker",
        "diagnose_hint": "Missing or misread RefDes, values, or vertical labels originate here. Magenta marks glyphs masked for Step 3 YOLO input.",
        "preview_key": "layer_text",
    },
    "layer_components": {
        "id": "layer_components",
        "stage": 3,
        "execution_step": 3,
        "title": "Components, Pins & Topology",
        "short_label": "Components",
        "description": "YOLOv11n-pose symbol detection on text-masked grayscale (dotted lines intact), IC pin digits read on original scan, plus junctions, crossings, and external ports.",
        "input_source": "Text-masked grayscale (dotted lines intact); IC pins & ports read original scan",
        "engine": "YOLOv11n-pose + fusion + IC pin reader + external ports",
        "diagnose_hint": "Missing symbols, wrong type/rotation, or misplaced pins/junctions originate here.",
        "preview_key": "layer_components",
    },
    "layer_lines": {
        "id": "layer_lines",
        "stage": 4,
        "execution_step": 5,
        "title": "Wire Tracing & Nets",
        "short_label": "Wire Tracing",
        "description": "Crossing-aware soft-cost tracer fusing cached 6-channel wire_field probabilities (with directional outline soft-blocking) and text-masked binary ink into connected nets.",
        "input_source": "Cached 6-ch wire_field probs + text-masked binary + external ports",
        "engine": "Soft-cost 2-layer Dijkstra + Kruskal + Steiner A* router",
        "diagnose_hint": "Unwired pins, shorts across dashed dividers/crossings, or wrong net merges originate here.",
        "preview_key": "layer_lines",
    },
    "detections": {
        "id": "detections",
        "stage": 5,
        "execution_step": 6,
        "title": "Labeled Schematic",
        "short_label": "Labeling",
        "description": "Proximity-labeled components with diagram RefDes (no auto-numbers), nominal values, part numbers, and notes.",
        "input_source": "Step 3 components + Step 2 OCR tokens + Step 5 routed nets",
        "engine": "Proximity RefDes / value / part-# association",
        "diagnose_hint": "Wrong RefDes or value attached to a component (when Step 2 OCR read it right) originates here.",
        "preview_key": "detections",
    },
}


def _build_stage_entry(
    stage_key: str,
    *,
    item_count: int,
    summary: Dict[str, Any],
    items: Any,
    title: Optional[str] = None,
    short_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble one canonical UI diagnostic catalog stage dictionary from ``_STAGE_SPECS``.

    Algorithm stage: Stage 8 (Reporting — UI Layers Catalog).
    Inputs: ``stage_key`` in ``_STAGE_SPECS``, ``item_count``, ``summary`` metrics, ``items`` payload, and optional label overrides.
    Outputs: Shallow-copied stage descriptor dict ready for ``meta['layers']['catalog']``.
    """
    entry = dict(_STAGE_SPECS[stage_key])
    if title is not None:
        entry["title"] = title
    if short_label is not None:
        entry["short_label"] = short_label
    entry["item_count"] = int(item_count)
    entry["summary"] = summary
    entry["items"] = items
    return entry


def _make_lines_summary(
    *,
    wire_count: int = 0,
    traced_segments: int = 0,
    traced_junctions: int = 0,
    traced_crossings: int = 0,
    schematic_junctions: int = 0,
    net_count: int = 0,
    dangling_tips_remaining: int = 0,
    floating_segments_dropped: int = 0,
) -> Dict[str, int]:
    """Build the canonical ``meta['layers']['lines']`` integer summary dictionary.

    Algorithm stage: Stage 8 (Reporting — Wire Layer Summary).
    Inputs: Wire, traced-segment, junction, crossing, net, and cleanup counts from Stages 5–6.
    Outputs: Dict of integer counts matching both single-tile and multi-tile schemas.
    """
    return {
        "wire_count": int(wire_count),
        "traced_segments": int(traced_segments),
        "traced_junctions": int(traced_junctions),
        "traced_crossings": int(traced_crossings),
        "schematic_junctions": int(schematic_junctions),
        "net_count": int(net_count),
        "dangling_tips_remaining": int(dangling_tips_remaining),
        "floating_segments_dropped": int(floating_segments_dropped),
    }


def _build_background_stage_summary(bg_summary: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Build the catalog Stage 1 (``layer_background``) summary payload and neural-outline indicator.

    Algorithm stage: Stage 8 (Reporting — Background/Outlines Layer Catalog).
    Inputs: Raw ``bg_summary`` dictionary from Stage 4 outline aggregation.
    Outputs: Tuple ``(is_neural_bg, summary_dict)`` for the background catalog entry.
    """
    is_neural_bg = bool(
        bg_summary.get("neural_outlines_used")
        or (bg_summary.get("counts_by_kind") or {}).get("neural_outline", 0) > 0
    )
    summary = {
        "dotted_pixels_masked": int(bg_summary.get("dotted_pixels_masked", 0)),
        "dotted_tracks": int(bg_summary.get("dotted_tracks", 0)),
        "border_segments": int(bg_summary.get("border_segments", 0)),
        "excluded_blocks": int(bg_summary.get("excluded_blocks", 0)),
        "counts_by_kind": dict(bg_summary.get("counts_by_kind") or {}),
        "healed_intersections": int(bg_summary.get("healed_intersections", 0)),
        "stroke_width": round(float(bg_summary.get("stroke_width", 2.0)), 2),
        "neural_outlines_used": is_neural_bg,
        "deferred_post_yolo": True,
    }
    return is_neural_bg, summary


def _build_text_items(
    ocr_tokens: Sequence[Any],
    text_summary: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build itemized Stage 2 (``layer_text``) OCR token entries and aggregate token usage summary.

    Algorithm stage: Stage 8 (Reporting — Text Layer Catalog).
    Inputs: Sequence of OCR tokens (``work_px``/native ``px`` ``bbox``) and Stage 2 ``text_summary`` metrics.
    Outputs: Tuple ``(text_items, summary_dict)`` for the ``layer_text`` catalog stage.
    """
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
    summary = {
        "total": len(text_items),
        "used": used_toks,
        "unassigned": max(0, len(text_items) - used_toks),
        "text_pixels_masked": int(text_summary.get("text_pixels_masked", 0)),
        "healed_intersections": int(text_summary.get("healed_intersections", 0)),
        "by_category": dict(text_summary.get("counts_by_category") or {}),
        "by_direction": dict(text_summary.get("counts_by_direction") or {}),
    }
    return text_items, summary


def _extract_comp_catalog_fields(comp: ComponentModel, el: Optional[Element]) -> Dict[str, Any]:
    """Extract normalized component metadata fields shared across components and labeling catalog stages.

    Algorithm stage: Stage 8 (Reporting — Component Catalog Normalization).
    Inputs: Routed ``ComponentModel`` and optional corresponding Stage 3 ``Element`` (``work_px`` bbox/pins).
    Outputs: Dict of normalized ``el_id``, ``ref_str``, ``ref_src``, ``bbox``, polarity, variable flag, and ``port_cnt``.
    """
    ann = comp.annotations or {}
    pm = ann.get("plus_mark")
    plus_side = ann.get("positive_terminal_side") or (pm.get("side") if isinstance(pm, dict) else None)
    ref_str = (comp.refdes or "").strip()
    bbox_list = list(comp.source_bbox) if comp.source_bbox else (list(el.bbox) if el is not None else [0, 0, 0, 0])
    ports_list = ann.get("ports") or ([p.to_dict() for p in el.pins] if el is not None else [])
    ic_pins_list = ann.get("ic_pins") or (
        [p.to_dict() for p in el.ic.ic_pins]
        if (el is not None and el.ic is not None and el.ic.ic_pins)
        else []
    )
    return {
        "el_id": el.id if el is not None else comp.id,
        "ref_str": ref_str,
        "ref_src": str(ann.get("refdes_source") or ("ocr" if ref_str else "none")),
        "bbox": [int(v) for v in bbox_list],
        "plus_side": plus_side,
        "has_plus": isinstance(pm, dict),
        "var_sym": bool(ann.get("variable_symbol")) or comp.type in ("varres", "varcap"),
        "port_cnt": len(ic_pins_list) if ic_pins_list else len(ports_list),
    }


def _build_plus_mark_items(
    plus_marks: Sequence[Dict[str, Any]],
    el_id_to_comp: Dict[str, ComponentModel],
) -> List[Dict[str, Any]]:
    """Serialize polarized-capacitor plus marks and link each mark to its owning component.

    Algorithm stage: Stage 8 (Reporting — Components Layer Catalog).
    Inputs: Sequence of Stage 3 ``plus_marks`` dicts (``work_px``) and ``el_id_to_comp`` lookup mapping.
    Outputs: List of normalized plus-mark item dicts with ``comp_id``, ``refdes``, ``x``, ``y``, ``bbox``, and ``side``.
    """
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
                "refdes": (
                    (matched_c.refdes or "").strip()
                    if matched_c is not None
                    else str(pm.get("refdes") or "").strip()
                ),
                "x": round(float(pm.get("x", 0.0)), 2),
                "y": round(float(pm.get("y", 0.0)), 2),
                "bbox": (
                    [int(round(float(v))) for v in bb_pm]
                    if isinstance(bb_pm, (list, tuple)) and len(bb_pm) == 4
                    else []
                ),
                "side": str(pm.get("side") or ""),
                "confidence": round(float(pm.get("confidence", 0.9)), 3),
            }
        )
    return pm_items


def _build_component_items(
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    plus_marks: Sequence[Dict[str, Any]],
    dot_junctions: Sequence[Any],
    t_junctions: Sequence[Any],
    plain_crossings: Sequence[Any],
    external_ports: Sequence[Any],
    comp_summary: Dict[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build Stage 3 (``layer_components``) categorized items map and component-count summary.

    Algorithm stage: Stage 8 (Reporting — Components Layer Catalog).
    Inputs: Finalized ``components``, Stage 3 ``comp_elements``, ``plus_marks``, junctions/crossings, ``external_ports``, and ``comp_summary``.
    Outputs: Tuple ``(items_by_group, summary_dict)`` for the ``layer_components`` catalog stage.
    """
    comp_by_type = Counter(c.type for c in components)
    el_id_to_comp: Dict[str, ComponentModel] = {}
    comp_items: List[Dict[str, Any]] = []

    for idx_c, comp in enumerate(components):
        el = comp_elements[idx_c] if idx_c < len(comp_elements) else None
        fields = _extract_comp_catalog_fields(comp, el)
        el_id_to_comp[fields["el_id"]] = comp
        comp_items.append(
            {
                "id": comp.id,
                "element_id": fields["el_id"],
                "type": comp.type,
                "refdes": fields["ref_str"],
                "refdes_source": fields["ref_src"],
                "value": comp.value,
                "part_number": comp.part_number,
                "rotation": comp.rotation,
                "confidence": round(float(comp.confidence), 3),
                "bbox": fields["bbox"],
                "port_count": int(fields["port_cnt"]),
                "plus_side": fields["plus_side"],
                "has_plus_mark": fields["has_plus"],
                "variable_symbol": fields["var_sym"],
            }
        )

    items = {
        "components": comp_items,
        "plus_marks": _build_plus_mark_items(plus_marks, el_id_to_comp),
        "junctions": [_junction_dict(j, "dot") for j in dot_junctions]
        + [_junction_dict(j, "tee") for j in t_junctions],
        "crossings": [_junction_dict(c, "crossing") for c in plain_crossings],
        "external_ports": [_port_item_dict(ep) for ep in external_ports],
    }
    summary = {
        "components": len(components),
        "grounds": int(comp_summary.get("ground_count", 0)),
        "by_type": dict(comp_by_type),
        "varres": int(comp_by_type.get("varres", 0)),
        "varcap": int(comp_by_type.get("varcap", 0)),
        "crystal": int(comp_by_type.get("crystal", 0)),
        "polcaps": int(comp_by_type.get("polcap", 0)),
        "cap_plus_marks": len(items["plus_marks"]),
        "plus_junctions_suppressed": int(comp_summary.get("plus_junctions_suppressed", 0)),
        "dot_junctions": len(dot_junctions),
        "t_junctions": len(t_junctions),
        "plain_crossings": len(items["crossings"]),
        "external_ports": len(items["external_ports"]),
    }
    return items, summary


def _build_line_items(
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    trace_result: GraphTraceResult,
    lines_summary: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build Stage 4 (``layer_lines``) per-net connectivity items and wire-tracing summary payload.

    Algorithm stage: Stage 8 (Reporting — Wire Layer Catalog).
    Inputs: Finalized ``components``, Stage 3 ``comp_elements``, Stage 5 ``trace_result``, and ``lines_summary`` counts.
    Outputs: Tuple ``(sorted_net_items, summary_dict)`` listing connected pins and segment counts per net.
    """
    seg_counts_by_net: Counter[str] = Counter()
    for ts in getattr(trace_result, "traced_segments", ()) or ():
        nname = (ts.net_name or "").strip()
        if nname:
            seg_counts_by_net[nname] += 1

    pins_by_net: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_net_pins: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    def _add_net_pin(net_name: str, comp: ComponentModel, pin_name: str) -> None:
        """Record a unique ``(comp_id, pin_name)`` attachment under ``net_name``.

        Algorithm stage: Stage 8 (Reporting — Wire Layer Catalog).
        Inputs: ``net_name`` string, owning ``ComponentModel``, and ``pin_name`` identifier.
        Outputs: Mutates closure maps ``seen_net_pins`` and ``pins_by_net`` in place.
        """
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
        for ip in (comp.annotations or {}).get("ic_pins") or []:
            if isinstance(ip, dict) and ip.get("net"):
                _add_net_pin(str(ip["net"]), comp, str(ip.get("pin") or "pin"))
        if el is not None and el.id in el_pin_nets:
            for pname, nname in (el_pin_nets.get(el.id) or {}).items():
                _add_net_pin(str(nname), comp, str(pname))
        for touch in comp_touches.get(idx_c, ()) or ():
            if touch.net_name:
                _add_net_pin(str(touch.net_name), comp, str(touch.port_name or touch.side or "pin"))

    all_net_names: Set[str] = set(seg_counts_by_net.keys()) | set(pins_by_net.keys())
    for nname in (getattr(trace_result, "net_to_comp_indices", None) or {}).keys():
        if nname:
            all_net_names.add(str(nname))

    net_items = [
        {
            "net_name": nname,
            "is_ground": nname.upper() in ("0", "GND", "EARTH"),
            "segment_count": int(seg_counts_by_net.get(nname, 0)),
            "connected_pin_count": len(pins_by_net.get(nname, [])),
            "connected_pins": pins_by_net.get(nname, []),
        }
        for nname in sorted(all_net_names, key=net_sort_key)
    ]
    summary = {
        "segments": int(lines_summary.get("traced_segments", len(getattr(trace_result, "traced_segments", ()) or ()))),
        "wires": int(lines_summary.get("wire_count", 0)),
        "nets": len(net_items),
        "junctions": int(lines_summary.get("traced_junctions", 0)),
        "crossings": int(lines_summary.get("traced_crossings", 0)),
        "dangling_endpoints": int(lines_summary.get("dangling_tips_remaining", 0)),
        "floating_segments_dropped": int(lines_summary.get("floating_segments_dropped", 0)),
    }
    return net_items, summary


def _build_label_items(
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    notes: Sequence[TextNoteModel],
    labeling_summary: Dict[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build Stage 5 (``detections``) labeled-component and schematic-note items plus labeling summary.

    Algorithm stage: Stage 8 (Reporting — Labeling Layer Catalog).
    Inputs: Labeled ``components``, Stage 3 ``comp_elements``, emitted ``notes`` (``schematic_grid``), and Stage 7 ``labeling_summary``.
    Outputs: Tuple ``({"labeled_components": ..., "notes": ...}, summary_dict)`` for the ``detections`` catalog entry.
    """
    labeled_comp_items: List[Dict[str, Any]] = []
    labeled_ref_cnt = 0
    for idx_c, comp in enumerate(components):
        el = comp_elements[idx_c] if idx_c < len(comp_elements) else None
        fields = _extract_comp_catalog_fields(comp, el)
        if fields["ref_str"]:
            labeled_ref_cnt += 1
        labeled_comp_items.append(
            {
                "id": comp.id,
                "refdes": fields["ref_str"],
                "refdes_source": fields["ref_src"],
                "type": comp.type,
                "value": comp.value,
                "part_number": comp.part_number,
                "model": comp.model,
                "rotation": comp.rotation,
                "confidence": round(float(comp.confidence), 3),
                "bbox": fields["bbox"],
                "plus_side": fields["plus_side"],
                "variable_symbol": fields["var_sym"],
            }
        )
    note_items = [{"id": n.id, "text": n.text, "x": int(n.x), "y": int(n.y)} for n in notes]
    summary = {
        "total_components": len(components),
        "labeled_refdes": labeled_ref_cnt,
        "unlabeled_refdes": len(components) - labeled_ref_cnt,
        "values_assigned": int(labeling_summary.get("values_assigned", 0)),
        "part_numbers_assigned": int(
            labeling_summary.get("part_numbers_assigned", sum(1 for c in components if c.part_number))
        ),
        "types_refined": int(labeling_summary.get("types_refined", 0)),
        "notes_emitted": len(note_items),
    }
    return {"labeled_components": labeled_comp_items, "notes": note_items}, summary


def build_layers_catalog(
    *,
    bg_summary: Dict[str, Any],
    bg_items: List[Dict[str, Any]],
    text_summary: Dict[str, Any],
    ocr_tokens: Sequence[Any],
    comp_summary: Dict[str, Any],
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    plus_marks: Sequence[Dict[str, Any]],
    dot_junctions: Sequence[Any],
    t_junctions: Sequence[Any],
    plain_crossings: Sequence[Any],
    external_ports: Sequence[Any],
    lines_summary: Dict[str, Any],
    trace_result: GraphTraceResult,
    labeling_summary: Dict[str, Any],
    notes: Sequence[TextNoteModel],
) -> List[Dict[str, Any]]:
    """Build the canonical 5-stage ``meta['layers']['catalog']`` array shared by single-tile and multi-tile pipelines.

    Algorithm stage: Stage 8 (Reporting — UI Diagnostic Catalog).
    Inputs: Stage summaries, itemized background entries, OCR tokens, components, elements, topology markers, trace result, and notes.
    Outputs: Ordered 5-element list of UI layer catalog dicts (``layer_background`` through ``detections``).
    """
    is_neural_bg, s1_summary = _build_background_stage_summary(bg_summary)
    text_items, s2_summary = _build_text_items(ocr_tokens, text_summary)
    comp_items_map, s3_summary = _build_component_items(
        components, comp_elements, plus_marks, dot_junctions, t_junctions, plain_crossings, external_ports, comp_summary
    )
    net_items, s4_summary = _build_line_items(components, comp_elements, trace_result, lines_summary)
    label_items_map, s5_summary = _build_label_items(components, comp_elements, notes, labeling_summary)

    return [
        _build_stage_entry(
            "layer_background",
            title="Neural Non-Wire Outlines" if is_neural_bg else "Non-Wire Outlines",
            short_label="Outlines (NN)" if is_neural_bg else "Outlines",
            item_count=len(bg_items),
            summary=s1_summary,
            items=list(bg_items),
        ),
        _build_stage_entry("layer_text", item_count=len(text_items), summary=s2_summary, items=text_items),
        _build_stage_entry(
            "layer_components",
            item_count=sum(len(v) for v in comp_items_map.values()),
            summary=s3_summary,
            items=comp_items_map,
        ),
        _build_stage_entry("layer_lines", item_count=len(net_items), summary=s4_summary, items=net_items),
        _build_stage_entry(
            "detections",
            item_count=len(label_items_map["labeled_components"]) + len(label_items_map["notes"]),
            summary=s5_summary,
            items=label_items_map,
        ),
    ]


def build_layers_meta(
    *,
    architecture: str,
    bg_summary: Dict[str, Any],
    bg_items: List[Dict[str, Any]],
    text_summary: Dict[str, Any],
    ocr_tokens: Sequence[Any],
    comp_summary: Dict[str, Any],
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    plus_marks: Sequence[Dict[str, Any]],
    dot_junctions: Sequence[Any],
    t_junctions: Sequence[Any],
    plain_crossings: Sequence[Any],
    external_ports: Sequence[Any],
    lines_summary: Dict[str, Any],
    trace_result: GraphTraceResult,
    labeling_summary: Dict[str, Any],
    notes: Sequence[TextNoteModel],
) -> Dict[str, Any]:
    """Assemble the complete ``meta['layers']`` payload shared between single-tile and multi-tile pipelines.

    Algorithm stage: Stage 8 (Reporting — Layers Metadata Assembly).
    Inputs: ``architecture`` tag plus per-stage summaries, tokens, components, topology markers, trace result, and notes.
    Outputs: Dict with ``architecture``, ``pipeline_order``, per-stage summaries, and 5-stage ``catalog``.
    """
    catalog = build_layers_catalog(
        bg_summary=bg_summary,
        bg_items=bg_items,
        text_summary=text_summary,
        ocr_tokens=ocr_tokens,
        comp_summary=comp_summary,
        components=components,
        comp_elements=comp_elements,
        plus_marks=plus_marks,
        dot_junctions=dot_junctions,
        t_junctions=t_junctions,
        plain_crossings=plain_crossings,
        external_ports=external_ports,
        lines_summary=lines_summary,
        trace_result=trace_result,
        labeling_summary=labeling_summary,
        notes=notes,
    )
    return {
        "architecture": architecture,
        "pipeline_order": list(PIPELINE_ORDER),
        "background": bg_summary,
        "text": text_summary,
        "components": comp_summary,
        "lines": lines_summary,
        "labeling": labeling_summary,
        "catalog": catalog,
    }


def build_layered_decomposition_meta(decomp: Any) -> Dict[str, Any]:
    """Build ``meta['layers']`` from a single-tile ``LayeredDecomposition`` view without mutating it.

    Algorithm stage: Stage 8 (Reporting — Single-Tile Layers Metadata).
    Inputs: Duck-typed single-tile decomposition object exposing ``background``, ``text``, ``components``, ``lines``, ``labeled_components``, ``notes``, and ``labeling_stats``.
    Outputs: Dict conforming to the public ``meta['layers']`` schema (``5_stage_layered_v1``).
    """
    bg = decomp.background
    txt = decomp.text
    comp = decomp.components
    lines = decomp.lines

    bg_sum = bg.to_summary_dict()
    txt_sum = txt.to_summary_dict()
    comp_sum = comp.to_summary_dict()
    line_sum = lines.to_summary_dict() if lines is not None else _make_lines_summary()
    lbl_sum = dict(decomp.labeling_stats)

    bg_items = build_background_items(
        border_segments=bg.border_segments,
        dotted_tracks=bg.dotted_tracks,
        neural_outlines_used=bool(bg.neural_outlines_used),
        default_track_subtype="dotted",
    )

    return build_layers_meta(
        architecture="5_stage_layered_v1",
        bg_summary=bg_sum,
        bg_items=bg_items,
        text_summary=txt_sum,
        ocr_tokens=txt.tokens,
        comp_summary=comp_sum,
        components=decomp.labeled_components,
        comp_elements=(lines.comp_elements if lines is not None else comp.elements),
        plus_marks=comp.plus_marks,
        dot_junctions=[j.to_dict() for j in comp.dot_junctions],
        t_junctions=[j.to_dict() for j in comp.t_junctions],
        plain_crossings=[c.to_dict() for c in comp.plain_crossings],
        external_ports=comp.external_ports,
        lines_summary=line_sum,
        trace_result=(lines.trace_result if lines is not None else GraphTraceResult()),
        labeling_summary=lbl_sum,
        notes=decomp.notes,
    )


def _normalize_sheet_tokens(
    sheet_tokens: Sequence[Any],
    classify_fn: Callable[[Any], str],
) -> Tuple[List[_NormalizedTokenView], Counter[str], Counter[str]]:
    """Normalize sheet-level OCR tokens read-only and tally category and orientation histograms.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Token Aggregation).
    Inputs: Sequence of sheet OCR tokens (native/work ``px``) and ``classify_fn`` fallback classifier.
    Outputs: Tuple ``(norm_tokens, cat_counts, dir_counts)``.
    """
    cat_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    norm_tokens: List[_NormalizedTokenView] = []
    for tk in sheet_tokens:
        ntk = _normalize_token_readonly(tk, classify_fn=classify_fn)
        norm_tokens.append(ntk)
        cat_counts[ntk.category] += 1
        dir_counts[ntk.direction] += 1
    return norm_tokens, cat_counts, dir_counts


def _aggregate_tiled_tile_outputs(
    outs: Sequence[Dict[str, Any]],
    *,
    global_dotted_tracks_native: Optional[Sequence[Tuple[str, float, float, float]]],
    global_dotted_counts_override: Optional[Dict[str, int]],
) -> Tuple[Counter[str], List[Tuple[str, float, float, float]], List[Dict[str, Any]], bool, float]:
    """Aggregate outline counts/tracks, polarity plus marks, neural flag, and median stroke width across tiles.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Telemetry Aggregation).
    Inputs: Per-tile summary dicts ``outs`` plus optional sheet-global outline track and count overrides (native ``px``).
    Outputs: Tuple ``(dotted_counts, dotted_tracks, plus_marks, is_neural_tracks, avg_stroke_width)``.
    """
    dotted_counts: Counter[str] = Counter()
    dotted_tracks: List[Tuple[str, float, float, float]] = []
    plus_marks: List[Dict[str, Any]] = []
    for o in outs:
        if global_dotted_counts_override is None:
            for k, v in (o.get("dotted_counts") or {}).items():
                dotted_counts[k] += int(v)
        if global_dotted_tracks_native is None:
            dotted_tracks.extend(o.get("dotted_tracks") or ())
        plus_marks.extend(o.get("plus_marks") or ())
    if global_dotted_counts_override is not None:
        dotted_counts.update(global_dotted_counts_override)
    if global_dotted_tracks_native is not None:
        dotted_tracks = list(global_dotted_tracks_native)

    is_neural_tracks = bool("neural_outline" in dotted_counts) or any(
        bool(o.get("neural_outlines_used")) for o in outs
    )
    sws = [float(o.get("stroke_width") or 2.0) for o in outs if o.get("stroke_width")]
    avg_sw = round(float(np.median(sws)), 2) if sws else 2.2
    return dotted_counts, dotted_tracks, plus_marks, is_neural_tracks, avg_sw


def _build_tiled_trace_and_topology(
    components: Sequence[ComponentModel],
    wire_models: Sequence[WireModel],
    junction_models: Sequence[JunctionModel],
    topo_final: Any,
    global_trace: GraphTraceResult,
    RS: float,
    R_eff: float,
    offset: float,
) -> Tuple[GraphTraceResult, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Project routed schematic wires/junctions and traced crossings back onto native-sheet pixel coordinates.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Trace Projection).
    Inputs: Routed ``components``, ``wire_models``, ``junction_models`` (``schematic_grid``), ``topo_final``, Stage 5 ``global_trace`` (``work_px``), scale factors ``RS``/``R_eff``, and ``offset``.
    Outputs: Tuple ``(trace_proxy, dot_juncs, plain_crossings, ext_ports)`` in native sheet pixels.
    """
    inv_rs = 1.0 / max(1e-6, RS)
    inv_r = 1.0 / max(1e-6, R_eff)
    traced_segs = [
        TraceSegment(
            id=i,
            orient=("H" if w.y1 == w.y2 else "V"),
            x1=(w.x1 - offset) * inv_rs,
            y1=(w.y1 - offset) * inv_rs,
            x2=(w.x2 - offset) * inv_rs,
            y2=(w.y2 - offset) * inv_rs,
            hw=1.2,
            net_name=topo_final.point_to_net.get((w.x1, w.y1), ""),
        )
        for i, w in enumerate(wire_models)
    ]
    traced_juncs = [
        TracedJunction(x=(j.x - offset) * inv_rs, y=(j.y - offset) * inv_rs, degree=3, source="fused")
        for j in junction_models
    ]
    traced_cross = [
        TracedCrossing(x=float(c.x) * inv_r, y=float(c.y) * inv_r, source=str(c.source))
        for c in (global_trace.traced_crossings or ())
    ]
    trace_proxy = GraphTraceResult(
        traced_segments=traced_segs,
        traced_junctions=traced_juncs,
        traced_crossings=traced_cross,
    )
    dot_juncs = [{"x": j.x, "y": j.y, "kind": "dot", "confidence": 0.9, "source": "fused"} for j in traced_juncs]
    plain_crossings = [
        {"x": c.x, "y": c.y, "kind": "crossing", "confidence": 0.9, "source": c.source}
        for c in traced_cross
    ]
    ext_ports = [
        {
            "name": c.refdes or c.value or (c.annotations or {}).get("port_label") or "",
            "pin_number": (c.annotations or {}).get("pin_number"),
            "edge_side": str((c.annotations or {}).get("edge_side") or "BOARD"),
            "kind": str((c.annotations or {}).get("kind") or "ext_port"),
            "x": float(c.source_bbox[0] + c.source_bbox[2] // 2) if c.source_bbox else float(c.x),
            "y": float(c.source_bbox[1] + c.source_bbox[3] // 2) if c.source_bbox else float(c.y),
            "confidence": float(c.confidence or 0.8),
        }
        for c in components
        if c.type == "ext_port"
    ]
    return trace_proxy, dot_juncs, plain_crossings, ext_ports


@dataclass(frozen=True)
class TiledStageSummaryInputs:
    """Typed parameter bundle for assembling the 5 multi-tile ``meta['layers']`` summary dicts.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Layers Summary).
    Inputs: Per-tile telemetry, finalized components/wires/junctions/notes, normalized OCR counts, topology, and outline stats.
    Outputs: Immutable dataclass consumed by :func:`_build_tiled_stage_summaries`.
    """

    outs: Sequence[Dict[str, Any]]
    components: Sequence[ComponentModel]
    wire_models: Sequence[WireModel]
    junction_models: Sequence[JunctionModel]
    norm_tokens: Sequence[_NormalizedTokenView]
    cat_counts: Counter[str]
    dir_counts: Counter[str]
    notes: Sequence[TextNoteModel]
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]]
    topo_final: Any
    global_trace: GraphTraceResult
    dotted_counts: Counter[str]
    dotted_tracks: Sequence[Tuple[str, float, float, float]]
    plus_marks: Sequence[Dict[str, Any]]
    dot_juncs: Sequence[Dict[str, Any]]
    ext_ports: Sequence[Dict[str, Any]]
    is_neural_tracks: bool
    avg_sw: float
    dotted_pixels_total: int
    global_border_segments_count: int


def _build_tiled_stage_summaries(
    inputs: TiledStageSummaryInputs,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Assemble the 5 tiled stage summary dicts matching the single-tile ``meta['layers']`` contract.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Stage Summaries).
    Inputs: Frozen :class:`TiledStageSummaryInputs` bundle aggregating per-tile and sheet-global recognition outputs.
    Outputs: 5-tuple ``(bg_summary, txt_summary, comp_summary, lines_summary, lbl_summary)``.
    """
    comp_by_type = dict(Counter(c.type for c in inputs.components))
    refdes_assigned = sum(1 for c in inputs.components if (c.refdes or "").strip())
    values_assigned = sum(1 for c in inputs.components if (c.value or "").strip())
    traced_crossings_n = len(inputs.global_trace.traced_crossings or ())

    bg_summary = {
        "dotted_pixels_masked": int(inputs.dotted_pixels_total),
        "dotted_tracks": len(inputs.dotted_tracks),
        "border_segments": int(inputs.global_border_segments_count),
        "excluded_blocks": len(inputs.non_circuit_blocks),
        "counts_by_kind": dict(inputs.dotted_counts),
        "healed_intersections": sum(int(o.get("bg_healed", 0)) for o in inputs.outs),
        "stroke_width": inputs.avg_sw,
        "neural_outlines_used": inputs.is_neural_tracks,
    }
    txt_summary = {
        "token_count": len(inputs.norm_tokens),
        "text_pixels_masked": sum(int(o.get("text_pixels_masked", 0)) for o in inputs.outs),
        "healed_intersections": sum(int(o.get("text_healed", 0)) for o in inputs.outs),
        "counts_by_category": dict(inputs.cat_counts),
        "counts_by_direction": dict(inputs.dir_counts),
    }
    comp_summary = {
        "component_count": len(inputs.components),
        "ground_count": len(inputs.global_trace.valid_gnd_elements or ()),
        "components_by_type": comp_by_type,
        "varres": int(comp_by_type.get("varres", 0)),
        "varcap": int(comp_by_type.get("varcap", 0)),
        "cap_plus_marks": len(inputs.plus_marks),
        "plus_junctions_suppressed": sum(int(o.get("plus_junctions_suppressed", 0)) for o in inputs.outs),
        "dot_junctions": len(inputs.dot_juncs),
        "t_junctions": 0,
        "plain_crossings": traced_crossings_n,
        "external_ports": len(inputs.ext_ports),
        "vision_active": True,
    }
    lines_summary = _make_lines_summary(
        wire_count=len(inputs.wire_models),
        traced_segments=len(inputs.global_trace.traced_segments or ()),
        traced_junctions=len(inputs.global_trace.traced_junctions or ()),
        traced_crossings=traced_crossings_n,
        schematic_junctions=len(inputs.junction_models),
        net_count=len(inputs.topo_final.nets),
    )
    lbl_summary = {
        "refdes_assigned": refdes_assigned,
        "labeled_refdes": refdes_assigned,
        "unlabeled_refdes": max(0, len(inputs.components) - refdes_assigned),
        "values_assigned": values_assigned,
        "tokens_used": sum(1 for t in inputs.norm_tokens if t.assigned_element_id is not None),
        "tokens_total": len(inputs.norm_tokens),
        "part_numbers_assigned": sum(1 for c in inputs.components if c.part_number),
        "notes_emitted": len(inputs.notes),
    }
    return bg_summary, txt_summary, comp_summary, lines_summary, lbl_summary


def build_tiled_layers_meta(
    outs: Sequence[Dict[str, Any]],
    components: Sequence[ComponentModel],
    wire_models: Sequence[WireModel],
    junction_models: Sequence[JunctionModel],
    sheet_tokens: Sequence[Any],
    notes: Sequence[TextNoteModel],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    topo_final: Any,
    global_trace: GraphTraceResult,
    RS: float,
    R_eff: float,
    dotted_pixels_total: int,
    *,
    global_dotted_tracks_native: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    global_border_segments_count: int = 0,
    global_dotted_counts_override: Optional[Dict[str, int]] = None,
    offset: float = _DEFAULT_GRID_OFFSET,
    classify_category_fn: Callable[[Any], str] = classify_token_category,
) -> Dict[str, Any]:
    """Build the 5-stage ``meta['layers']`` catalog for tiled full-sheet pipelines without mutating inputs.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Layers Metadata).
    Inputs: Per-tile summary dicts ``outs``, routed schematic models, sheet OCR tokens, topology, global trace, scale factors, and global outline overrides.
    Outputs: Dict conforming to ``meta['layers']`` (``5_stage_layered_global``) with all 5 UI diagnostic stages.
    """
    norm_tokens, cat_counts, dir_counts = _normalize_sheet_tokens(sheet_tokens, classify_category_fn)
    dotted_counts, dotted_tracks, plus_marks, is_neural_tracks, avg_sw = _aggregate_tiled_tile_outputs(
        outs,
        global_dotted_tracks_native=global_dotted_tracks_native,
        global_dotted_counts_override=global_dotted_counts_override,
    )
    bg_items = build_background_items(
        dotted_tracks=dotted_tracks,
        non_circuit_blocks=non_circuit_blocks,
        neural_outlines_used=is_neural_tracks,
        default_track_subtype="outline",
        max_tracks=400,
    )
    trace_proxy, dot_juncs, plain_crossings, ext_ports = _build_tiled_trace_and_topology(
        components, wire_models, junction_models, topo_final, global_trace, RS, R_eff, offset
    )
    bg_summary, txt_summary, comp_summary, lines_summary, lbl_summary = _build_tiled_stage_summaries(
        TiledStageSummaryInputs(
            outs=outs,
            components=components,
            wire_models=wire_models,
            junction_models=junction_models,
            norm_tokens=norm_tokens,
            cat_counts=cat_counts,
            dir_counts=dir_counts,
            notes=notes,
            non_circuit_blocks=non_circuit_blocks,
            topo_final=topo_final,
            global_trace=global_trace,
            dotted_counts=dotted_counts,
            dotted_tracks=dotted_tracks,
            plus_marks=plus_marks,
            dot_juncs=dot_juncs,
            ext_ports=ext_ports,
            is_neural_tracks=is_neural_tracks,
            avg_sw=avg_sw,
            dotted_pixels_total=dotted_pixels_total,
            global_border_segments_count=global_border_segments_count,
        )
    )
    return build_layers_meta(
        architecture="5_stage_layered_global",
        bg_summary=bg_summary,
        bg_items=bg_items,
        text_summary=txt_summary,
        ocr_tokens=norm_tokens,
        comp_summary=comp_summary,
        components=components,
        comp_elements=[],
        plus_marks=plus_marks,
        dot_junctions=dot_juncs,
        t_junctions=[],
        plain_crossings=plain_crossings,
        external_ports=ext_ports,
        lines_summary=lines_summary,
        trace_result=trace_proxy,
        labeling_summary=lbl_summary,
        notes=notes,
    )
