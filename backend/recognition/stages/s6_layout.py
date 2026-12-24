"""Stage 6 — CAD Grid Placement, A* Orthogonal Net Routing, and IC Pin Net Binding.

Single source of truth for:
  - `LineLayer` container
  - Component grid placement (`build_line_layer_components`, `merge_element_annotations`)
  - Corridor-guided orthogonal Steiner A* routing (`route_schematic_grid`)
  - Combined 1-tile Stage 5 + Stage 6 helper (`extract_line_layer`)
  - Final topology IC pin net synchronization (`sync_ic_pin_nets`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.common.geometry import auto_grid_scale
from backend.models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from backend.recognition.core import StageContext
from backend.recognition.layout import (
    GridPlacementResult,
    place_components_on_grid,
    project_trace_to_schematic_grid,
    route_placed_components,
)
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s3_components import ComponentsLayer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s5_wires import (
    apply_magnetic_grouping_and_sync_taps,
    build_cached_neural_cost_field,
    build_rail_and_port_flags,
    prune_disconnected_ext_ports,
    strip_red_annotation_ink,
    trace_wires,
)
from backend.recognition.ic import bind_traced_nets_to_ic_pins
from backend.recognition.ports import ExternalPort
from backend.recognition.wires.schema import GraphTraceResult, WireCostField
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.vector_decomp.ic_geometry import build_grid_aligned_ic_geometry
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from backend.vintage_library import (
    SYMBOL_LIBRARY,
    build_crystal_3pin_custom_pins,
    build_tapped_ind_custom_pins,
    get_world_pins,
    snap_to_grid,
    transform_point,
)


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


def merge_element_annotations(el: DetectedElement) -> Dict[str, Any]:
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


_merge_element_annotations = merge_element_annotations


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
    ready for wire tracing (`s5_wires.trace_wires`) and CAD routing (`route_schematic_grid`).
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
        ann = merge_element_annotations(el)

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
        if ctype == "crystal":
            if is_3pin_xtal:
                cpins_x, cbbox_x = build_crystal_3pin_custom_pins()
                comp.custom_pins = cpins_x
                comp.custom_bbox = cbbox_x
                comp.params["terminals"] = 3
                comp.annotations["crystal_terminals"] = 3
                ox_c, oy_c = transform_point(32, 32, comp.rotation)
                comp.x = snap_to_grid(scx - ox_c)
                comp.y = snap_to_grid(scy - oy_c)
            else:
                comp.params["terminals"] = 2
                comp.annotations["crystal_terminals"] = 2
        if ctype == "ind" and (ann.get("is_tapped_coil") or ann.get("coil_taps")):
            coil_taps = ann.get("coil_taps") or []
            cpins, cbbox = build_tapped_ind_custom_pins(coil_taps)
            comp.custom_pins = cpins
            comp.custom_bbox = cbbox
        build_grid_aligned_ic_geometry(el, comp, px_to_sch)
        components.append(comp)
        comp_elements.append(el)
        comp_id_num += 1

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
            ep_ann = merge_element_annotations(ep_el)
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


def route_schematic_grid(
    *,
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    ext_port_start_idx: Optional[int] = None,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[ComponentModel], List[DetectedElement], List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """Place components onto the 16-unit schematic CAD grid, run corridor-guided orthogonal
    Steiner A* routing, prune orphan `ext_port`s, and bind IC pin nets."""
    wires, junctions, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
    )
    if ext_port_start_idx is not None:
        components, comp_elements = prune_disconnected_ext_ports(
            components, comp_elements, ext_port_start_idx, wires, trace
        )
    bind_traced_nets_to_ic_pins(comp_elements, components, trace)
    return components, comp_elements, wires, junctions, labels


def sync_ic_pin_nets(components: Sequence[ComponentModel], topo: Any) -> None:
    """Propagate final traced net names onto each IC/op-amp's `annotations['ic_pins']`."""
    for c in components:
        ann = c.annotations or {}
        ic_pins = ann.get("ic_pins")
        if not ic_pins:
            continue
        pnets = topo.component_pin_nets.get(c.id, {})
        if not pnets:
            continue
        for ip in ic_pins:
            pnum = str(ip.get("pin", ""))
            net_val = pnets.get(pnum) or pnets.get(f"pin{pnum}")
            if net_val:
                ip["net"] = net_val


def extract_line_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    *,
    resize_scale: float = 1.0,
    grid_scale_mult: float = 1.0,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    grid_phase_offset: Tuple[float, float] = (0.0, 0.0),
    ctx: Optional[StageContext] = None,
) -> LineLayer:
    """
    Execute Stage 5 (wire tracing) + Stage 6 (CAD grid placement & A* routing) for a single-tile sheet.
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

    seam_sch_bounds = None
    if seam_margins_px is not None:
        ml, mt, mr, mb = seam_margins_px
        seam_sch_bounds = (
            px_to_sch(float(ml), 0.0)[0] if ml > 0 else None,
            px_to_sch(0.0, float(mt))[1] if mt > 0 else None,
            px_to_sch(float(w - mr), 0.0)[0] if mr > 0 else None,
            px_to_sch(0.0, float(h - mb))[1] if mb > 0 else None,
        )

    def _run_s5() -> Tuple[List[Dict[str, Any]], GraphTraceResult]:
        layer4_net_flags = build_rail_and_port_flags(text_layer.tokens, comp_layer.external_ports)
        wire_no_text_bin = strip_red_annotation_ink(
            text_layer.no_text_binary, bg_layer.orig_bgr, bg_layer.stroke_width
        )

        core_ink_bin = bg_layer.orig_binary
        if (
            text_layer.text_mask is not None
            and text_layer.text_mask.shape == core_ink_bin.shape
            and np.any(text_layer.text_mask)
        ):
            core_ink_bin = core_ink_bin.copy()
            core_ink_bin[text_layer.text_mask > 0] = 0

        mag_grouping, core_bar_mask = apply_magnetic_grouping_and_sync_taps(
            comp_elements,
            components,
            binary=core_ink_bin,
            dotted_mask=bg_layer.dotted_mask,
            dotted_tracks=bg_layer.dotted_tracks,
            ocr_tokens=text_layer.tokens,
            bgr=bg_layer.orig_bgr,
            stroke_w=bg_layer.stroke_width,
        )

        sw_l4 = max(1.0, float(getattr(comp_layer.vector_graph, "avg_stroke_width", 1.8) or 1.8))
        cached_cost_field = build_cached_neural_cost_field(
            bgr=bg_layer.orig_bgr,
            gray=bg_layer.orig_gray,
            no_text_bin=wire_no_text_bin,
            elements=comp_elements,
            grounds=comp_layer.grounds,
            vg=comp_layer.vector_graph,
            probs_u8=bg_layer.neural_probs_u8,
            stroke_w=sw_l4,
            ocr_tokens=text_layer.tokens,
            yolo_junctions=comp_layer.junction_tuples,
            yolo_crossings=comp_layer.crossing_tuples,
            core_bar_mask=mag_grouping.core_bar_mask,
            dotted_mask=bg_layer.dotted_mask,
            ctx=ctx,
        )

        trace_res = trace_wires(
            no_text_bin=wire_no_text_bin,
            vg=comp_layer.vector_graph,
            comp_elements=comp_elements,
            gnd_elements=comp_layer.grounds,
            yolo_junctions=comp_layer.junction_tuples,
            yolo_crossings=comp_layer.crossing_tuples,
            net_flags=layer4_net_flags,
            ocr_tokens=text_layer.tokens,
            gray=bg_layer.orig_gray,
            bgr=bg_layer.orig_bgr,
            external_ports=comp_layer.external_ports,
            seam_margins_px=seam_margins_px,
            core_bar_mask=core_bar_mask,
            dotted_mask=bg_layer.dotted_mask,
            dotted_tracks=bg_layer.dotted_tracks,
            dotted_counts=bg_layer.counts_by_kind,
            cost_field=cached_cost_field,
        )
        return layer4_net_flags, trace_res

    if ctx is not None:
        with ctx.stage("s5_wires"):
            layer4_net_flags, trace_result = _run_s5()
    else:
        layer4_net_flags, trace_result = _run_s5()

    def _run_s6() -> Tuple[List[ComponentModel], List[DetectedElement], List[WireModel], List[JunctionModel], List[NetLabelModel]]:
        comps_out, els_out, wires_out, juncs_out, labels_out = route_schematic_grid(
            trace=trace_result,
            comp_elements=comp_elements,
            components=components,
            net_flags=layer4_net_flags,
            ocr_tokens=text_layer.tokens,
            px_to_sch=px_to_sch,
            ext_port_start_idx=ext_port_start_idx,
            seam_sch_bounds=seam_sch_bounds,
        )
        merged_dotted: Dict[str, int] = dict(bg_layer.counts_by_kind)
        for k, v in (getattr(trace_result, "dotted_counts", None) or {}).items():
            merged_dotted[k] = max(int(merged_dotted.get(k, 0)), int(v))
        trace_result.dotted_counts = merged_dotted
        return comps_out, els_out, wires_out, juncs_out, labels_out

    if ctx is not None:
        with ctx.stage("s6_layout"):
            components, comp_elements, sch_wires, sch_junctions, labels = _run_s6()
    else:
        components, comp_elements, sch_wires, sch_junctions, labels = _run_s6()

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


def trace_and_project_schematic_topology(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    gnd_elements: List[DetectedElement],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    dotted_counts: Optional[Dict[str, int]] = None,
    cost_field: Optional[WireCostField] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel], GraphTraceResult]:
    """Run crossing-aware wire tracing (`wires`) and CAD grid routing (`layout`) end-to-end."""
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg,
        elements=list(comp_elements) + list(gnd_elements),
        yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        gray=gray,
        bgr=bgr,
        external_ports=external_ports,
        seam_margins_px=seam_margins_px,
        core_bar_mask=core_bar_mask,
        dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks,
        dotted_counts=dotted_counts,
        cost_field=cost_field,
    )
    sch_wires, sch_junctions, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
    )
    return sch_wires, sch_junctions, labels, trace


__all__ = [
    "GridPlacementResult",
    "LineLayer",
    "_merge_element_annotations",
    "_place_component_for_center",
    "build_line_layer_components",
    "extract_line_layer",
    "merge_element_annotations",
    "place_components_on_grid",
    "project_trace_to_schematic_grid",
    "route_placed_components",
    "route_schematic_grid",
    "sync_ic_pin_nets",
    "trace_and_project_schematic_topology",
]
