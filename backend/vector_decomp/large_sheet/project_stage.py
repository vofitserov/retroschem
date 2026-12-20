"""Step D: project the stitched global trace onto the LTspice 16-unit schematic grid."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ...models import ComponentModel, SchematicModel, TextNoteModel
from ...vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    get_world_pins,
    normalize_vintage_value,
    snap_to_grid,
    transform_point,
)
from ..external_ports import ExternalPort
from ..graph_tracer import (
    GraphTraceResult,
    PinTouch,
    build_grid_aligned_ic_geometry,
    project_trace_to_schematic_grid,
)
from ..schema import AnnotatedTextToken, DetectedElement
from .context import LargeSheetContext
from .trace_stage import TracingResult

_PxToSch = Callable[[float, float], Tuple[int, int]]
_OFFSET_X = 48.0
_OFFSET_Y = 48.0
_TWO_TERMINAL_TYPES = ("res", "varres", "cap", "varcap", "polcap", "ind", "diode", "zener", "voltage", "current")
_MODEL_FROM_PART_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic")


def _place_component_for_center(comp_type: str, rotation: str, cx: float, cy: float) -> Tuple[int, int]:
    pins = get_world_pins(comp_type, 0, 0, rotation)
    if not pins:
        return snap_to_grid(cx), snap_to_grid(cy)
    xs = [p["x"] for p in pins]
    ys = [p["y"] for p in pins]
    return snap_to_grid(cx - 0.5 * (min(xs) + max(xs))), snap_to_grid(cy - 0.5 * (min(ys) + max(ys)))


def _merge_element_annotations(el: DetectedElement) -> Dict[str, Any]:
    ann: Dict[str, Any] = dict(el.annotations or {})
    ev = dict(el.vector_evidence or {})
    for key in (
        "winding_count",
        "core_type",
        "core_bar_count",
        "has_center_tap",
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
    ):
        if key in ev and key not in ann:
            ann[key] = ev[key]
    if el.ports and "ports" not in ann:
        ann["ports"] = [dict(p) for p in el.ports]
    if ev:
        ann["vector_evidence"] = ev
    return ann


@dataclass
class Projection:
    """Step D output: the schematic plus the projected trace and labeling stats."""

    schematic: SchematicModel
    grid_scale: float
    components: List[ComponentModel]
    comp_elements: List[DetectedElement]
    trace: GraphTraceResult
    wires: List[Any]
    junctions: List[Any]
    notes: List[TextNoteModel]
    net_count: int
    refdes_assigned: int
    values_assigned: int


@dataclass
class _ComponentBuild:
    components: List[ComponentModel]
    comp_elements: List[DetectedElement]
    touches: Dict[int, List[PinTouch]]
    two_pin_is_horiz: Dict[int, bool]
    old_to_new_idx: Dict[int, int]
    refdes_assigned: int
    values_assigned: int
    next_comp_num: int


def _grid_scale(ctx: LargeSheetContext) -> float:
    """Auto-scale so the median discrete-part span maps to ~80 schematic units."""
    spans = [
        max(el.bbox[2], el.bbox[3])
        for el in ctx.elements
        if el.comp_type in ("res", "varres", "ind", "npn", "pnp", "voltage")
    ]
    if spans:
        med_span = float(np.median(spans))
        auto_scale = float(np.clip(80.0 / max(24.0, med_span), 0.55, 2.2))
    else:
        auto_scale = float(np.clip(80.0 / max(24.0, float(ctx.tile_plan.estimated_symbol_px or 80.0)), 0.55, 2.0))
    return auto_scale * float(ctx.opts.grid_scale)


def _make_px_to_sch(grid_scale: float, offset_x: float, offset_y: float) -> _PxToSch:
    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * grid_scale + offset_x), snap_to_grid(py * grid_scale + offset_y)

    return px_to_sch


def _component_origin(el: DetectedElement, sym: Any, grid_scale: float, px_to_sch: _PxToSch) -> Tuple[int, int]:
    """Grid origin centering the symbol on the element, aligned to its detected wire ports."""
    ctype = el.comp_type
    scx = el.cx * grid_scale + _OFFSET_X
    scy = el.cy * grid_scale + _OFFSET_Y
    sx, sy = _place_component_for_center(ctype, el.rotation, scx, scy)
    if el.ports:
        if el.rotation in ("R0", "R180") and ctype in _TWO_TERMINAL_TYPES:
            tb_ports = [p for p in el.ports if p.get("side") in ("T", "B")]
            if tb_ports:
                wx, _ = px_to_sch(float(np.mean([float(p["x"]) for p in tb_ports])), el.cy)
                pin0_dx, _ = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                sx = snap_to_grid(wx - pin0_dx)
        elif el.rotation in ("R90", "R270") and ctype in _TWO_TERMINAL_TYPES:
            lr_ports = [p for p in el.ports if p.get("side") in ("L", "R")]
            if lr_ports:
                _, wy = px_to_sch(el.cx, float(np.mean([float(p["y"]) for p in lr_ports])))
                _, pin0_dy = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                sy = snap_to_grid(wy - pin0_dy)
    return sx, sy


def _component_value(el: DetectedElement, part_number: Optional[str], ann: Dict[str, Any]) -> Tuple[str, bool]:
    """OCR-recognized value / part number only (no placeholder defaults); True if from el.value."""
    ctype = el.comp_type
    if el.value:
        value = normalize_vintage_value(el.value, ctype)
        if ctype == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", value):
            value = f"{value}u"
        ann["value_source"] = "ocr"
        return value, True
    if part_number:
        ann["value_source"] = "ocr"
        return part_number, False
    ann["value_source"] = "none"
    return "", False


def _build_components(global_trace: GraphTraceResult, grid_scale: float, px_to_sch: _PxToSch) -> _ComponentBuild:
    """ComponentModels in deterministic reading order, with trace indices remapped to match."""
    from ..subscript_refdes import assign_collision_free_refdes

    comp_elements_ordered = list(global_trace.comp_elements)
    order_indices = sorted(
        range(len(comp_elements_ordered)),
        key=lambda i: (int(comp_elements_ordered[i].cy // 64), int(comp_elements_ordered[i].cx)),
    )
    valid_ordered: List[Tuple[int, DetectedElement, Any]] = []
    for old_idx in order_indices:
        el = comp_elements_ordered[old_idx]
        sym = SYMBOL_LIBRARY.get(el.comp_type)
        if not sym:
            continue
        valid_ordered.append((old_idx, el, sym))
    resolved_refs = assign_collision_free_refdes([(el, sym.prefix) for _, el, sym in valid_ordered])

    out = _ComponentBuild([], [], {}, {}, {}, 0, 0, 1)
    for (old_idx, el, sym), (refdes, refdes_source, dup_orig) in zip(valid_ordered, resolved_refs):
        ctype = el.comp_type
        if refdes_source == "ocr" and refdes and refdes.strip():
            final_refdes = refdes.strip()
            final_refdes_source = "ocr"
            out.refdes_assigned += 1
        else:
            final_refdes = ""
            final_refdes_source = "none"
            dup_orig = None

        sx, sy = _component_origin(el, sym, grid_scale, px_to_sch)

        part_number = el.part_number.strip() if el.part_number else None
        ann = _merge_element_annotations(el)
        ann["refdes_source"] = final_refdes_source
        if dup_orig:
            ann.setdefault("orig_refdes", dup_orig)

        model_name: Optional[str] = ann.get("spice_model")
        if not model_name and part_number:
            if part_number in VINTAGE_MODELS:
                model_name = part_number
            elif ctype in _MODEL_FROM_PART_TYPES:
                model_name = part_number

        value, from_value = _component_value(el, part_number, ann)
        if from_value:
            out.values_assigned += 1

        bx, by, bw_b, bh_b = el.bbox
        new_idx = len(out.components)
        out.old_to_new_idx[old_idx] = new_idx
        out.touches[new_idx] = global_trace.comp_touches.get(old_idx, [])
        if old_idx in global_trace.two_pin_is_horiz:
            out.two_pin_is_horiz[new_idx] = global_trace.two_pin_is_horiz[old_idx]

        comp = ComponentModel(
            id=f"c{out.next_comp_num}",
            refdes=final_refdes,
            type=ctype,
            value=value,
            model=model_name,
            part_number=part_number,
            x=sx,
            y=sy,
            rotation=el.rotation,
            confidence=round(float(el.confidence), 2),
            source_bbox=[int(bx), int(by), int(bw_b), int(bh_b)],
            annotations=ann,
        )
        build_grid_aligned_ic_geometry(el, comp, px_to_sch)
        out.components.append(comp)
        out.comp_elements.append(el)
        out.next_comp_num += 1
    return out


def _project_electrical_trace(
    global_trace: GraphTraceResult, built: _ComponentBuild, stitched_net_count: int
) -> Tuple[GraphTraceResult, int]:
    """Remap nets to ordered components and prune floating mechanical/title-block nets."""
    remapped_net_to_comps: Dict[str, Set[int]] = {}
    for net_name, old_set in global_trace.net_to_comp_indices.items():
        mapped = {built.old_to_new_idx[i] for i in old_set if i in built.old_to_new_idx}
        if mapped:
            remapped_net_to_comps[net_name] = mapped

    if built.components:
        # Strictly component-anchored electrical nets
        electrical_nets: Set[str] = set(remapped_net_to_comps.keys())
        elec_segments = [s for s in global_trace.traced_segments if s.net_name in electrical_nets]
        elec_junctions = [j for j in global_trace.traced_junctions if j.net_name in electrical_nets]
        elec_crossings = [
            c
            for c in global_trace.traced_crossings
            if (c.h_net in electrical_nets) or (c.v_net in electrical_nets)
        ]
        reported_net_count = len(electrical_nets)
    else:
        elec_segments = global_trace.traced_segments
        elec_junctions = global_trace.traced_junctions
        elec_crossings = global_trace.traced_crossings
        reported_net_count = int(stitched_net_count)

    projected_trace = GraphTraceResult(
        element_pin_nets=global_trace.element_pin_nets,
        comp_touches=built.touches,
        traced_segments=elec_segments,
        traced_junctions=elec_junctions,
        traced_crossings=elec_crossings,
        valid_gnd_elements=global_trace.valid_gnd_elements,
        comp_elements=built.comp_elements,
        flag_to_net=global_trace.flag_to_net,
        crossing_zones=global_trace.crossing_zones,
        net_to_comp_indices=remapped_net_to_comps,
        two_pin_is_horiz=built.two_pin_is_horiz,
    )
    return projected_trace, reported_net_count


def _materialize_ext_ports(
    ext_ports: List[ExternalPort], sch_wires: List[Any], built: _ComponentBuild, px_to_sch: _PxToSch
) -> None:
    """Add wired external ports as 1-pin `ext_port` components on their schematic wire."""
    from ..layers import _merge_element_annotations as merge_layer_annotations
    from ..layers import _point_touches_any_wire

    for ep_idx, ep in enumerate(ext_ports, start=1):
        ep_sx, ep_sy = px_to_sch(float(ep.x), float(ep.y))
        snap_pt: Optional[Tuple[int, int]] = None
        if _point_touches_any_wire((ep_sx, ep_sy), sch_wires):
            snap_pt = (ep_sx, ep_sy)
        else:
            # Snap within 1 grid step (16u) onto an adjacent wire
            for ddx, ddy in ((0, -16), (0, 16), (-16, 0), (16, 0)):
                cand_pt = (ep_sx + ddx, ep_sy + ddy)
                if _point_touches_any_wire(cand_pt, sch_wires):
                    snap_pt = cand_pt
                    break
        if snap_pt is None:
            continue
        ep_el = ep.to_detected_element(idx=ep_idx)
        ep_bx, ep_by, ep_bw, ep_bh = ep_el.bbox
        ep_ann = merge_layer_annotations(ep_el)
        built.components.append(
            ComponentModel(
                id=f"c{built.next_comp_num}",
                refdes=(ep_el.refdes or ""),
                type="ext_port",
                value=(ep_el.value or ""),
                model=None,
                part_number=None,
                x=snap_pt[0],
                y=snap_pt[1],
                rotation="R0",
                confidence=round(float(ep.confidence), 2),
                source_bbox=[int(ep_bx), int(ep_by), int(ep_bw), int(ep_bh)],
                annotations=ep_ann,
            )
        )
        built.comp_elements.append(ep_el)
        built.next_comp_num += 1


def _unmatched_label_notes(ocr_tokens: List[AnnotatedTextToken], px_to_sch: _PxToSch) -> List[TextNoteModel]:
    notes: List[TextNoteModel] = []
    note_id = 1
    for tok in ocr_tokens:
        if tok.assigned_element_id is not None:
            continue
        if tok.role in ("refdes", "value", "part_number", "multi_refdes"):
            lx, ly = px_to_sch(tok.cx, tok.cy)
            notes.append(TextNoteModel(id=f"n{note_id}", text=tok.text, x=lx, y=ly, is_spice=False))
            note_id += 1
    return notes


def project_to_schematic(ctx: LargeSheetContext, tracing: TracingResult, filename: str) -> Projection:
    from ..ic_pin_extractor import bind_traced_nets_to_ic_pins

    orig_w, orig_h = ctx.orig_w, ctx.orig_h
    grid_scale = _grid_scale(ctx)
    offset_x, offset_y = _OFFSET_X, _OFFSET_Y
    px_to_sch = _make_px_to_sch(grid_scale, offset_x, offset_y)

    global_trace = tracing.global_trace
    built = _build_components(global_trace, grid_scale, px_to_sch)
    projected_trace, reported_net_count = _project_electrical_trace(
        global_trace, built, tracing.stitched.stitched_net_count
    )

    sch_wires, sch_junctions, labels = project_trace_to_schematic_grid(
        trace=projected_trace,
        comp_elements=built.comp_elements,
        components=built.components,
        net_flags=ctx.net_flags,
        ocr_tokens=ctx.ocr_tokens,
        px_to_sch=px_to_sch,
    )
    bind_traced_nets_to_ic_pins(built.comp_elements, built.components, projected_trace)

    if tracing.external_ports and sch_wires:
        _materialize_ext_ports(tracing.external_ports, sch_wires, built, px_to_sch)

    notes = _unmatched_label_notes(ctx.ocr_tokens, px_to_sch)

    sheet_w = max(880, snap_to_grid(orig_w * grid_scale + offset_x * 2 + 80))
    sheet_h = max(680, snap_to_grid(orig_h * grid_scale + offset_y * 2 + 80))
    clean_title = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip().title()
    schematic = SchematicModel(
        title=clean_title or "Vintage Circuit Diagram",
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        components=built.components,
        wires=sch_wires,
        junctions=sch_junctions,
        labels=labels,
        notes=notes,
        image_transform={
            "scale": round(grid_scale, 4),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "img_width": orig_w,
            "img_height": orig_h,
        },
    )
    return Projection(
        schematic=schematic,
        grid_scale=grid_scale,
        components=built.components,
        comp_elements=built.comp_elements,
        trace=projected_trace,
        wires=sch_wires,
        junctions=sch_junctions,
        notes=notes,
        net_count=reported_net_count,
        refdes_assigned=built.refdes_assigned,
        values_assigned=built.values_assigned,
    )
