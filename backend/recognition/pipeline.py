"""Single unified recognition orchestrator (`recognize` / `recognize_dict`).

Executes one clean end-to-end DAG for BOTH 1-tile and multi-tile schematics:
  `s1_scan` -> `plan_tiles` -> `perceive_tiles` -> `stitch_tiles`
  -> `s4_outlines` -> `s5_wires` -> `s6_layout` -> `s7_values` -> `report`

Records per-stage timings, frozen configuration, and recoverable degradations via
`StageContext`, exposing them in `meta["config"]`, `meta["stage_timings_s"]`, and
`meta["degraded"]` without breaking any legacy API / UI / test `meta` keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.common.geometry import auto_grid_scale
from backend.common.scale import ensure_scale
from backend.models import CVOptions, ComponentModel, JunctionModel, NetLabelModel, TextNoteModel, WireModel
from backend.recognition.core import PipelineConfig, RecognitionResult, SheetState, StageContext
from backend.recognition.report import (
    build_compact_vector_svg,
    build_detected_modules,
    build_diagnostic_previews,
    build_layered_decomposition_meta,
    build_quality_warning,
    build_recognition_meta,
    build_schematic_model,
    build_sheet_previews,
    build_tiled_layers_meta,
    build_tiling_stats,
    build_vector_summary,
    populate_diagnostic_vector_graph,
    render_layer_previews,
    serialize_ocr_tokens,
)
from backend.recognition.stages import s1_scan, s4_outlines, s5_wires, s6_layout, s7_values
from backend.recognition.tiling import (
    TilePlan,
    _shift_port_dict,
    perceive_tiles,
    plan_tiles,
    stitch_tiles,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from backend.vector_decomp.wire_schema import GraphTraceResult
from backend.vintage_library import GRID_SIZE, snap_to_grid

_log = logging.getLogger(__name__)


def _snap(v: float, grid_step: int = GRID_SIZE) -> int:
    return int(round(v / grid_step) * grid_step)


def _resolve_detector(
    cfg: PipelineConfig,
    ctx: StageContext,
    *,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> Optional[Any]:
    if not cfg.use_vision_model:
        return None
    try:
        if get_detector_fn is not None:
            detector = get_detector_fn()
        else:
            import backend.vision_model.detector as _det_mod

            detector = _det_mod.get_detector()
        if detector is not None and not detector.is_available:
            return None
        return detector
    except Exception as exc:
        ctx.degrade("plan_tiles", "failed to load vision detector", exc=exc)
        return None


@dataclass
class _SheetStagesOutput:
    """Shared output of unified sheet-global Stages 5 (`s5_wires`) and 6 (`s6_layout`)."""

    components: List[ComponentModel]
    comp_elements: List[DetectedElement]
    wires: List[WireModel]
    junctions: List[JunctionModel]
    labels: List[NetLabelModel]
    trace: GraphTraceResult
    t_trace_s: float
    t_route_s: float


def _run_sheet_wire_and_layout(
    ctx: StageContext,
    *,
    components: List[ComponentModel],
    comp_elements: List[DetectedElement],
    ext_port_start_idx: int,
    grounds: Sequence[DetectedElement],
    external_ports: Sequence[Any],
    yolo_junctions: Sequence[Any],
    yolo_crossings: Sequence[Any],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    vg: VectorGraph,
    wire_no_text_bin: np.ndarray,
    core_ink_bin: np.ndarray,
    work_bgr: Optional[np.ndarray],
    work_gray: Optional[np.ndarray],
    stroke_width: float,
    vg_stroke_width: float,
    probs_u8: Optional[np.ndarray],
    dotted_mask: Optional[np.ndarray],
    dotted_tracks: Sequence[Tuple[str, float, float, float]],
    dotted_counts: Dict[str, int],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    comp_body_mask: Optional[np.ndarray] = None,
    el_masks: Optional[Any] = None,
    release_rasters_fn: Optional[Callable[[], None]] = None,
    rescale_annotations_r_eff: float = 1.0,
) -> _SheetStagesOutput:
    """
    Unified sheet-global execution of Stage 5 (`s5_wires`) and Stage 6 (`s6_layout`)
    shared by BOTH single-tile and multi-tile sheets:
      - Magnetic grouping runs ONCE globally (unconditional when >= 2 `ind` elements)
      - Cached neural `WireCostField` built from precomputed 6-ch `probs_u8`
      - ONE global wire trace (`s5_wires.trace_wires`)
      - Optional raster release before CAD routing
      - ONE global CAD grid route (`s6_layout.route_schematic_grid`)
    """
    t_tr0 = time.perf_counter()
    with ctx.stage("s5_wires"):
        core_bar_mask: Optional[np.ndarray] = None
        if sum(1 for el in comp_elements if el.comp_type in ("ind", "ind_tapped")) >= 2:
            try:
                _, core_bar_mask = s5_wires.apply_magnetic_grouping_and_sync_taps(
                    comp_elements,
                    components,
                    binary=core_ink_bin,
                    dotted_mask=dotted_mask,
                    dotted_tracks=dotted_tracks,
                    ocr_tokens=ocr_tokens,
                    bgr=work_bgr,
                    stroke_w=stroke_width,
                )
            except Exception as exc:
                ctx.degrade("s5_wires", "magnetic grouping failed", exc=exc)
                core_bar_mask = None

        cost_field = s5_wires.build_cached_neural_cost_field(
            bgr=work_bgr,
            gray=work_gray,
            no_text_bin=wire_no_text_bin,
            elements=comp_elements,
            grounds=grounds,
            vg=vg,
            probs_u8=probs_u8,
            stroke_w=vg_stroke_width,
            ocr_tokens=ocr_tokens,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            core_bar_mask=core_bar_mask,
            dotted_mask=dotted_mask,
            comp_body_mask=comp_body_mask,
            el_masks=el_masks,
            ctx=ctx,
        )

        trace = s5_wires.trace_wires(
            no_text_bin=wire_no_text_bin,
            vg=vg,
            comp_elements=comp_elements,
            gnd_elements=grounds,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            net_flags=net_flags,
            ocr_tokens=ocr_tokens,
            gray=work_gray,
            bgr=work_bgr,
            external_ports=external_ports,
            promote_boundary_ports=True,
            prune_unanchored_segments=True,
            seam_margins_px=None,
            core_bar_mask=core_bar_mask,
            dotted_mask=dotted_mask,
            dotted_tracks=dotted_tracks,
            dotted_counts=dict(dotted_counts),
            cost_field=cost_field,
        )
    t_trace_s = time.perf_counter() - t_tr0

    del core_bar_mask, cost_field
    if release_rasters_fn is not None:
        release_rasters_fn()

    t_rt0 = time.perf_counter()
    with ctx.stage("s6_layout"):
        components, comp_elements, wire_models, junction_models, labels = s6_layout.route_schematic_grid(
            trace=trace,
            comp_elements=comp_elements,
            components=components,
            net_flags=net_flags,
            ocr_tokens=ocr_tokens,
            px_to_sch=px_to_sch,
            ext_port_start_idx=ext_port_start_idx,
            seam_sch_bounds=None,
        )
        if rescale_annotations_r_eff != 1.0:
            inv_r = 1.0 / rescale_annotations_r_eff
            for comp in components:
                ann_c = comp.annotations
                if not isinstance(ann_c, dict):
                    continue
                if ann_c.get("ic_pins"):
                    ann_c["ic_pins"] = [_shift_port_dict(ip, 0.0, 0.0, inv_r) for ip in ann_c["ic_pins"]]
                if ann_c.get("coil_taps"):
                    ann_c["coil_taps"] = [_shift_port_dict(tp, 0.0, 0.0, inv_r) for tp in ann_c["coil_taps"]]
    t_route_s = time.perf_counter() - t_rt0

    return _SheetStagesOutput(
        components=components,
        comp_elements=comp_elements,
        wires=wire_models,
        junctions=junction_models,
        labels=labels,
        trace=trace,
        t_trace_s=t_trace_s,
        t_route_s=t_route_s,
    )


def _finish_single_tile(
    ctx: StageContext,
    state: SheetState,
    bgr: np.ndarray,
    filename: str,
    cropped: bool,
) -> RecognitionResult:
    cfg = ctx.config
    bundle = getattr(state, "_single_tile_bundle", None)
    assert bundle is not None, "Single-tile execution requires perception bundle"
    bg_layer = bundle["bg_layer"]
    text_layer = bundle["text_layer"]
    comp_layer = bundle["comp_layer"]
    pre_annotated_counts = bundle["pre_annotated_counts"]
    skew_deg = float(bundle["skew_deg"])
    sym_norm = bundle["sym_norm"]
    gray = bundle["orig_gray"]
    binary = bundle["orig_binary"]

    img_meta = dict(state.img_meta)
    if sym_norm is not None:
        img_meta["symbol_normalization"] = sym_norm

    resize_scale = float(state.frames.resize_scale)
    is_dense_sheet = bool(state.is_dense_sheet)
    h, w = binary.shape

    grid_scale = auto_grid_scale(comp_layer.elements, w) * float(cfg.grid_scale)
    offset_x = float(cfg.grid_offset)
    offset_y = float(cfg.grid_offset)

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * grid_scale + offset_x), snap_to_grid(py * grid_scale + offset_y)

    components_init, comp_elements_init, ext_port_start_idx = s6_layout.build_line_layer_components(
        comp_layer.elements,
        comp_layer.external_ports,
        px_to_sch=px_to_sch,
        grid_scale=grid_scale,
        offset_x=offset_x,
        offset_y=offset_y,
        resize_scale=resize_scale,
    )

    net_flags = s5_wires.build_rail_and_port_flags(text_layer.tokens, comp_layer.external_ports)
    wire_no_text_bin = s5_wires.strip_red_annotation_ink(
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

    vg_sw = max(1.0, float(getattr(comp_layer.vector_graph, "avg_stroke_width", 1.8) or 1.8))

    # Stages 5 & 6: Unified global wire tracing + CAD grid layout & routing
    sheet_out = _run_sheet_wire_and_layout(
        ctx,
        components=components_init,
        comp_elements=comp_elements_init,
        ext_port_start_idx=ext_port_start_idx,
        grounds=comp_layer.grounds,
        external_ports=comp_layer.external_ports,
        yolo_junctions=comp_layer.junction_tuples,
        yolo_crossings=comp_layer.crossing_tuples,
        net_flags=net_flags,
        ocr_tokens=text_layer.tokens,
        vg=comp_layer.vector_graph,
        wire_no_text_bin=wire_no_text_bin,
        core_ink_bin=core_ink_bin,
        work_bgr=bg_layer.orig_bgr,
        work_gray=bg_layer.orig_gray,
        stroke_width=float(bg_layer.stroke_width),
        vg_stroke_width=vg_sw,
        probs_u8=bg_layer.neural_probs_u8,
        dotted_mask=bg_layer.dotted_mask,
        dotted_tracks=bg_layer.dotted_tracks,
        dotted_counts=bg_layer.counts_by_kind,
        px_to_sch=px_to_sch,
    )

    merged_dotted: Dict[str, int] = dict(bg_layer.counts_by_kind)
    for k, v in (getattr(sheet_out.trace, "dotted_counts", None) or {}).items():
        merged_dotted[k] = max(int(merged_dotted.get(k, 0)), int(v))
    sheet_out.trace.dotted_counts = merged_dotted

    line_layer = s6_layout.LineLayer(
        components=sheet_out.components,
        comp_elements=sheet_out.comp_elements,
        wires=sheet_out.wires,
        junctions=sheet_out.junctions,
        labels=sheet_out.labels,
        trace_result=sheet_out.trace,
        grid_scale=grid_scale,
        offset_x=offset_x,
        offset_y=offset_y,
        px_to_sch=px_to_sch,
    )
    populate_diagnostic_vector_graph(
        comp_layer.vector_graph,
        line_layer.trace_result,
        list(comp_layer.elements) + list(comp_layer.grounds),
    )

    # Stage 7: ONE global proximity circuit labeling pass
    with ctx.stage("s7_values"):
        components, labels, unmatched_notes, labeling_stats = s7_values.label_circuit_from_layers(
            bg_layer,
            text_layer,
            comp_layer,
            line_layer,
            enable_ocr=bool(cfg.enable_ocr),
            is_dense_sheet=is_dense_sheet,
            _pre_annotated_counts=pre_annotated_counts,
            ctx=ctx,
        )

    # Reporting (pure read-only)
    with ctx.stage("report"):
        vg = comp_layer.vector_graph
        ocr_tokens = text_layer.tokens
        annotated_elements = comp_layer.all_elements
        external_ports = comp_layer.external_ports
        yolo_junctions = comp_layer.junction_tuples
        yolo_crossings = comp_layer.crossing_tuples
        vision_res = comp_layer.vision_res
        trace_result = line_layer.trace_result

        schematic = build_schematic_model(
            filename=filename,
            components=components,
            wires=line_layer.wires,
            junctions=line_layer.junctions,
            labels=labels,
            notes=unmatched_notes,
            canvas_width=w,
            canvas_height=h,
            grid_scale=line_layer.grid_scale,
            resize_scale=resize_scale,
            offset_x=line_layer.offset_x,
            offset_y=line_layer.offset_y,
            orig_width=img_meta["orig_width"],
            orig_height=img_meta["orig_height"],
        )

        # Build lightweight duck-typed view for read-only report builders
        decomp_view = SimpleNamespace(
            background=bg_layer,
            text=text_layer,
            components=comp_layer,
            lines=line_layer,
            labeled_components=components,
            labels=labels,
            notes=unmatched_notes,
            labeling_stats=labeling_stats,
        )
        previews = build_diagnostic_previews(
            bgr,
            gray,
            binary,
            vg,
            annotated_elements,
            ocr_tokens,
            trace_result=trace_result,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            plus_marks=comp_layer.plus_marks,
        )
        previews.update(render_layer_previews(decomp_view))
        layers_meta = build_layered_decomposition_meta(decomp_view)
        vector_summary = build_vector_summary(vg=vg)
        vector_svg = vg.to_svg()
        quality_warning = build_quality_warning(
            img_meta["orig_width"],
            img_meta["orig_height"],
            is_dense_sheet=is_dense_sheet,
            cropped=cropped,
            resize_scale=resize_scale,
        )

        vision_active = vision_res is not None
        vision_model_name = getattr(vision_res, "model_name", None) if vision_active else None
        vision_det_count = len(getattr(vision_res, "detections", []) or []) if vision_active else 0
        vision_junc_count = len(getattr(vision_res, "junctions", []) or []) if vision_active else 0
        vision_cross_count = len(getattr(vision_res, "crossings", []) or []) if vision_active else 0

    meta = build_recognition_meta(
        img_meta=img_meta,
        work_width=w,
        work_height=h,
        skew_corrected_deg=skew_deg,
        dense_sheet_mode=is_dense_sheet,
        wire_segments_detected=len(vg.wire_segments),
        junctions_detected=len(vg.junctions),
        components_detected=len(components),
        ocr_tokens_detected=len(ocr_tokens),
        vector_primitives_detected=len(vg.segments) + len(vg.rects),
        vision_model_active=vision_active,
        vision_model_name=vision_model_name,
        vision_detections=vision_det_count,
        vision_junctions=vision_junc_count,
        vision_crossings=vision_cross_count,
        traced_junctions=len(trace_result.traced_junctions),
        traced_crossings=len(trace_result.traced_crossings),
        external_ports=external_ports,
        layers=layers_meta,
        quality_warning=quality_warning,
        wire_repair_stats=trace_result.repair_stats,
        dotted_outlines_suppressed=trace_result.dotted_counts,
        config=ctx.config,
        degraded=ctx.degraded,
        stage_timings_s=ctx.timings_s,
    )

    return RecognitionResult(
        schematic=schematic,
        meta=meta,
        ocr_tokens=serialize_ocr_tokens(ocr_tokens),
        previews=previews,
        vector_summary=vector_summary,
        vector_svg=vector_svg,
    )


def _finish_multi_tile(
    ctx: StageContext,
    state: SheetState,
    bgr: np.ndarray,
    filename: str,
    *,
    detector: Optional[Any],
    n_workers: int,
    t0_total: float,
    t_tiles: float,
    t_assemble_start: float,
) -> RecognitionResult:
    cfg = ctx.config
    bundle = getattr(state, "_multi_tile_bundle", None)
    assert bundle is not None, "Multi-tile execution requires assembly bundle"

    plan: TilePlan = bundle["plan"]
    global_elements = bundle["global_elements"]
    global_grounds = bundle["global_grounds"]
    global_yolo_junctions = bundle["global_yolo_junctions"]
    global_yolo_crossings = bundle["global_yolo_crossings"]
    paste_order = bundle["paste_order"]
    has_dotted_mask = bool(bundle["has_dotted_mask"])
    tile_stats = bundle["tile_stats"]

    H, W = plan.native_h, plan.native_w
    R_eff = plan.resize_scale
    S = plan.grid_scale
    RS = R_eff * S
    offset = float(cfg.grid_offset)
    grid_step = int(cfg.grid_step)

    assert state.no_text_bin is not None
    assert state.dotted_mask is not None
    assert state.work_bgr is not None
    assert state.work_gray is not None
    assert state.vector_graph is not None

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return _snap(px * S + offset, grid_step), _snap(py * S + offset, grid_step)

    components, comp_elements, ext_port_start_idx = s6_layout.build_line_layer_components(
        global_elements,
        state.external_ports,
        px_to_sch=px_to_sch,
        grid_scale=S,
        offset_x=offset,
        offset_y=offset,
        resize_scale=R_eff,
    )

    # Stage 4 (sheet-global): Stitch per-tile 6-ch neural outlines & extract global tracks/shield boxes
    with ctx.stage("s4_outlines"):
        outlines = s4_outlines.stitch_sheet_outlines(
            paste_order=paste_order,
            tile_results=state.tile_results,
            global_no_text_bin=state.no_text_bin,
            global_dotted_mask=state.dotted_mask,
            has_dotted_mask=has_dotted_mask,
            work_bgr=state.work_bgr,
            comp_elements=comp_elements,
            global_grounds=global_grounds,
            global_vg=state.vector_graph,
            median_stroke_w=state.stroke_width,
            median_vg_stroke_w=state.vg_stroke_width,
            R_eff=R_eff,
            native_hw=(H, W),
            use_vision_model=bool(cfg.use_vision_model),
            ctx=ctx,
        )

    global_dotted_mask = outlines.dotted_mask if outlines.has_dotted_mask else None
    global_dotted_tracks = outlines.dotted_tracks
    if not global_dotted_tracks:
        global_dotted_tracks = [
            (orient, float(coord) * R_eff, float(s0) * R_eff, float(s1) * R_eff)
            for tr in state.tile_results
            for orient, coord, s0, s1 in (tr.dotted_tracks or ())
        ]
    global_dotted_counts = dict(
        outlines.dotted_counts_override if outlines.dotted_counts_override is not None else state.dotted_counts
    )

    # Stages 5 & 6 (sheet-global): Unified magnetic grouping (ONCE) + WireCostField + wire trace + CAD route
    t_assemble = time.perf_counter() - t_assemble_start
    probs_u8 = outlines.probs_u8
    outlines.probs_u8 = None
    sheet_out = _run_sheet_wire_and_layout(
        ctx,
        components=components,
        comp_elements=comp_elements,
        ext_port_start_idx=ext_port_start_idx,
        grounds=global_grounds,
        external_ports=state.external_ports,
        yolo_junctions=global_yolo_junctions,
        yolo_crossings=global_yolo_crossings,
        net_flags=state.net_flags,
        ocr_tokens=state.tokens_work,
        vg=state.vector_graph,
        wire_no_text_bin=state.no_text_bin,
        core_ink_bin=state.no_text_bin,
        work_bgr=state.work_bgr,
        work_gray=state.work_gray,
        stroke_width=float(state.stroke_width),
        vg_stroke_width=float(state.vg_stroke_width),
        probs_u8=probs_u8,
        dotted_mask=global_dotted_mask,
        dotted_tracks=global_dotted_tracks,
        dotted_counts=global_dotted_counts,
        px_to_sch=px_to_sch,
        comp_body_mask=outlines.comp_body_mask,
        el_masks=outlines.el_masks,
        release_rasters_fn=state.release_rasters,
        rescale_annotations_r_eff=R_eff,
    )
    del probs_u8, global_dotted_mask

    components = sheet_out.components
    wire_models = sheet_out.wires
    junction_models = sheet_out.junctions
    labels = sheet_out.labels
    global_trace = sheet_out.trace
    t_global_trace = sheet_out.t_trace_s
    t_global_route = sheet_out.t_route_s

    # Stage 7 (sheet-global): ONE unified global OCR labeling pass
    t_post0 = time.perf_counter()
    sheet_tokens = state.tokens
    notes: List[TextNoteModel] = []
    with ctx.stage("s7_values"):
        if cfg.enable_ocr:
            sheet_tokens, notes = s7_values.associate_sheet_ocr(
                components, wire_models, sheet_tokens, RS, offset=offset, ctx=ctx
            )

    # Reporting (pure read-only)
    with ctx.stage("report"):
        schematic = build_schematic_model(
            filename=filename,
            components=components,
            wires=wire_models,
            junctions=junction_models,
            labels=labels,
            notes=notes,
            canvas_width=W,
            canvas_height=H,
            grid_scale=RS,
            resize_scale=1.0,
            offset_x=offset,
            offset_y=offset,
            orig_width=state.img_meta.get("orig_width", W),
            orig_height=state.img_meta.get("orig_height", H),
        )

        from backend.netlist import extract_topology

        topo_final = extract_topology(schematic)
        s6_layout.sync_ic_pin_nets(components, topo_final)

        detected_modules = build_detected_modules(components, W, H, plan.estimated_symbol_px)
        outs_summary = [
            {
                "dotted_counts": tr.dotted_counts,
                "dotted_tracks": tr.dotted_tracks,
                "plus_marks": tr.plus_marks,
                "neural_outlines_used": tr.neural_outlines_used,
                "stroke_width": tr.stroke_width,
                "bg_healed": tr.bg_healed,
                "text_pixels_masked": tr.text_pixels_masked,
                "text_healed": tr.text_healed,
                "plus_junctions_suppressed": tr.plus_junctions_suppressed,
            }
            for tr in state.tile_results
        ]
        layers_meta = build_tiled_layers_meta(
            outs_summary,
            components,
            wire_models,
            junction_models,
            sheet_tokens,
            notes,
            state.non_circuit_blocks,
            topo_final,
            global_trace,
            RS,
            R_eff,
            outlines.dotted_pixels_total,
            global_dotted_tracks_native=outlines.dotted_tracks_native,
            global_border_segments_count=outlines.border_segments_count,
            global_dotted_counts_override=outlines.dotted_counts_override,
            offset=offset,
        )
        previews = build_sheet_previews(
            bgr,
            components,
            wire_models,
            junction_models,
            sheet_tokens,
            state.non_circuit_blocks,
            RS,
            dotted_preview_mask=outlines.dotted_preview_mask,
            offset=offset,
        )
        vector_svg = build_compact_vector_svg(W, H, wire_models, components, junction_models, RS, offset=offset)
        tokens_out = serialize_ocr_tokens(sheet_tokens, normalize_missing=True)

    t_post = time.perf_counter() - t_post0
    runtime_total = time.perf_counter() - t0_total
    tiling_stats = build_tiling_stats(
        native_width=W,
        native_height=H,
        tile_size=plan.tile_size,
        overlap=plan.overlap,
        estimated_symbol_px=plan.estimated_symbol_px,
        rows=plan.rows,
        cols=plan.cols,
        total_tiles=plan.total_tiles,
        active_tiles=plan.active_tiles,
        skipped_tiles=plan.skipped_tiles,
        skipped_ncb_tiles=plan.skipped_ncb_tiles,
        ic_tiles=len(plan.ic_cores_px),
        traced_tiles=len(plan.tiles),
        non_circuit_blocks_count=len(state.non_circuit_blocks),
        stitched_nets=len(topo_final.nets),
        resize_scale=R_eff,
        grid_scale=S,
        dense_tile_frac=plan.dense_tile_frac,
        workers=n_workers,
        sheet_ocr_mode="unified",
        t_plan=plan.plan_time_s,
        t_tiles=t_tiles,
        t_assemble=t_assemble,
        t_global_trace=t_global_trace,
        t_global_route=t_global_route,
        t_post=t_post,
        runtime_total=runtime_total,
        tile_stats=tile_stats,
    )
    meta = build_recognition_meta(
        img_meta=state.img_meta,
        work_width=W,
        work_height=H,
        skew_corrected_deg=0.0,
        dense_sheet_mode=False,
        wire_segments_detected=len(wire_models),
        junctions_detected=len(junction_models),
        components_detected=len(components),
        ocr_tokens_detected=len(tokens_out),
        vector_primitives_detected=len(wire_models) + len(components),
        vision_model_active=detector is not None,
        vision_model_name=getattr(detector, "model_name", None) if detector is not None else None,
        vision_detections=sum(tr.vision_detections for tr in state.tile_results),
        vision_junctions=sum(tr.vision_junctions for tr in state.tile_results),
        vision_crossings=sum(tr.vision_crossings for tr in state.tile_results),
        traced_junctions=len(junction_models),
        traced_crossings=len(global_trace.traced_crossings or ()),
        external_ports=[c for c in components if c.type == "ext_port"],
        layers=layers_meta,
        quality_warning=None,
        large_sheet_tiled=True,
        tiling_stats=tiling_stats,
        detected_modules=detected_modules,
        non_circuit_blocks=state.non_circuit_blocks,
        config=ctx.config,
        degraded=ctx.degraded,
        stage_timings_s=ctx.timings_s,
    )
    vector_summary = build_vector_summary(
        width=W,
        height=H,
        wire_count=len(wire_models),
        component_count=len(components),
        junction_count=len(junction_models),
        avg_stroke_width=layers_meta["background"]["stroke_width"],
        is_dense_sheet=False,
        large_sheet_tiled=True,
    )

    return RecognitionResult(
        schematic=schematic,
        meta=meta,
        ocr_tokens=tokens_out,
        previews=previews,
        vector_summary=vector_summary,
        vector_svg=vector_svg,
    )


def recognize_sheet_bgr(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str = "schematic.gif",
    options: Optional[CVOptions] = None,
    *,
    config: Optional[PipelineConfig] = None,
    ctx: Optional[StageContext] = None,
    cropped: bool = False,
    force_tiled: bool = False,
    max_workers: Optional[int] = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> RecognitionResult:
    """Run the unified recognition pipeline on an already-decoded BGR sheet image."""
    with ensure_scale():
        t0 = time.perf_counter()
        cfg = config if config is not None else PipelineConfig.from_options(options)
        run_ctx = ctx if ctx is not None else StageContext(config=cfg)

        h, w = bgr.shape[:2]
        will_tile = bool(force_tiled or max(h, w) > cfg.large_sheet_min_px)
        detector = _resolve_detector(cfg, run_ctx, get_detector_fn=get_detector_fn) if will_tile else None

        with run_ctx.stage("plan_tiles"):
            plan = plan_tiles(run_ctx, bgr.shape, bgr=bgr, detector=detector, force_tiled=force_tiled)

        tile_results, n_workers, t_tiles = perceive_tiles(
            run_ctx,
            plan,
            bgr,
            max_workers=max_workers,
            get_detector_fn=get_detector_fn,
        )

        t_assemble_start = time.perf_counter()
        with run_ctx.stage("stitch_tiles"):
            state = stitch_tiles(run_ctx, tile_results, plan=plan, bgr=bgr, img_meta=img_meta)

        if not state.is_tiled:
            return _finish_single_tile(run_ctx, state, bgr, filename, cropped=cropped)

        return _finish_multi_tile(
            run_ctx,
            state,
            bgr,
            filename,
            detector=detector,
            n_workers=n_workers,
            t0_total=t0,
            t_tiles=t_tiles,
            t_assemble_start=t_assemble_start,
        )


def recognize(
    image_bytes: bytes,
    filename: str = "schematic.gif",
    options: Optional[CVOptions] = None,
    *,
    config: Optional[PipelineConfig] = None,
    max_workers: Optional[int] = None,
) -> RecognitionResult:
    """Primary typed recognition entrypoint: raw schematic bytes -> `RecognitionResult`."""
    with ensure_scale():
        cfg = config if config is not None else PipelineConfig.from_options(options)
        ctx = StageContext(config=cfg)

        with ctx.stage("s1_scan"):
            prep = s1_scan.prepare_scan(image_bytes, cfg, ctx=ctx)

        return recognize_sheet_bgr(
            bgr=prep.bgr,
            img_meta=prep.img_meta,
            filename=filename,
            options=options,
            config=cfg,
            ctx=ctx,
            cropped=prep.cropped,
            force_tiled=False,
            max_workers=max_workers,
        )


def recognize_dict(
    image_bytes: bytes,
    filename: str = "schematic.gif",
    options: Optional[CVOptions] = None,
    *,
    config: Optional[PipelineConfig] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Legacy-schema dict entrypoint returning `schematic`, `meta`, `ocr_tokens`, `previews`, `vector_summary`, `vector_svg`."""
    return recognize(
        image_bytes,
        filename=filename,
        options=options,
        config=config,
        max_workers=max_workers,
    ).to_legacy_dict()


__all__ = [
    "recognize",
    "recognize_dict",
    "recognize_sheet_bgr",
]
