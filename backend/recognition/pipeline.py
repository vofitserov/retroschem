"""Single unified recognition orchestrator (`recognize` / `recognize_dict`).

Executes one clean end-to-end DAG for BOTH 1-tile and multi-tile schematics:
  `s1_scan` -> `plan_tiles` -> `perceive_tiles` -> `stitch_tiles`
  -> `s4_outlines` -> `s5_wires` -> `s6_layout` -> `s7_values` -> `report`

Records per-stage timings, frozen configuration, and recoverable degradations via
`StageContext`, exposing them in `meta["config"]`, `meta["stage_timings_s"]`, and
`meta["degraded"]` without breaking any legacy API / UI / test `meta` keys.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.common.scale import ensure_scale
from backend.models import CVOptions, TextNoteModel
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
from backend.vintage_library import GRID_SIZE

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

    # Stages 5 & 6: Wire tracing + CAD grid layout & routing
    line_layer = s6_layout.extract_line_layer(
        bg_layer,
        text_layer,
        comp_layer,
        resize_scale=resize_scale,
        grid_scale_mult=float(cfg.grid_scale),
        ctx=ctx,
    )
    populate_diagnostic_vector_graph(
        comp_layer.vector_graph,
        line_layer.trace_result,
        list(comp_layer.elements) + list(comp_layer.grounds),
    )

    # Stage 7: Proximity circuit labeling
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
        from types import SimpleNamespace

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
    has_core_bar_mask = bool(bundle["has_core_bar_mask"])
    tile_stats = bundle["tile_stats"]

    H, W = plan.native_h, plan.native_w
    R_eff = plan.resize_scale
    S = plan.grid_scale
    RS = R_eff * S
    offset = float(cfg.grid_offset)
    grid_step = int(cfg.grid_step)
    sheet_ocr_mode = cfg.tiled_ocr_mode

    assert state.no_text_bin is not None
    assert state.dotted_mask is not None
    assert state.core_bar_mask is not None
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
    if cfg.enable_ocr and sheet_ocr_mode != "full":
        for comp, el in zip(components, comp_elements):
            if comp.type == "ext_port":
                continue
            if el.refdes:
                comp.refdes = el.refdes.strip()
                comp.annotations["refdes_source"] = "ocr"
            if el.part_number:
                comp.part_number = el.part_number.strip()
            if el.value:
                comp.value = el.value.strip()
                comp.annotations["value_source"] = "ocr"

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

    global_dotted_mask = outlines.dotted_mask
    has_dotted_mask = outlines.has_dotted_mask
    global_core_bar_mask = state.core_bar_mask

    # Stage 5 (sheet-global): Magnetic grouping + cached neural WireCostField + ONE global wire trace
    t_assemble = time.perf_counter() - t_assemble_start
    t_tr0 = time.perf_counter()
    with ctx.stage("s5_wires"):
        if outlines.probs_u8 is not None and outlines.probs_u8.shape[0] >= 6:
            if sum(1 for el in comp_elements if el.comp_type in ("ind", "ind_tapped")) >= 2:
                _, merged_cb = s5_wires.apply_magnetic_grouping_and_sync_taps(
                    comp_elements,
                    components,
                    binary=state.no_text_bin,
                    dotted_mask=global_dotted_mask,
                    dotted_tracks=outlines.dotted_tracks,
                    ocr_tokens=state.tokens_work,
                    bgr=state.work_bgr,
                    stroke_w=state.stroke_width,
                    existing_core_bar_mask=global_core_bar_mask,
                )
                if merged_cb is not None:
                    global_core_bar_mask = merged_cb
                    has_core_bar_mask = True

        global_cost_field = s5_wires.build_cached_neural_cost_field(
            bgr=state.work_bgr,
            gray=state.work_gray,
            no_text_bin=state.no_text_bin,
            elements=comp_elements,
            grounds=global_grounds,
            vg=state.vector_graph,
            probs_u8=outlines.probs_u8,
            stroke_w=state.vg_stroke_width,
            ocr_tokens=state.tokens_work,
            yolo_junctions=global_yolo_junctions,
            yolo_crossings=global_yolo_crossings,
            core_bar_mask=(global_core_bar_mask if has_core_bar_mask else None),
            dotted_mask=(global_dotted_mask if has_dotted_mask else None),
            comp_body_mask=outlines.comp_body_mask,
            el_masks=outlines.el_masks,
            ctx=ctx,
        )
        outlines.probs_u8 = None

        global_trace = s5_wires.trace_wires(
            no_text_bin=state.no_text_bin,
            vg=state.vector_graph,
            comp_elements=comp_elements,
            gnd_elements=global_grounds,
            yolo_junctions=global_yolo_junctions,
            yolo_crossings=global_yolo_crossings,
            net_flags=state.net_flags,
            ocr_tokens=state.tokens_work,
            gray=state.work_gray,
            bgr=state.work_bgr,
            external_ports=state.external_ports,
            promote_boundary_ports=True,
            prune_unanchored_segments=True,
            seam_margins_px=None,
            core_bar_mask=(global_core_bar_mask if has_core_bar_mask else None),
            dotted_mask=(global_dotted_mask if has_dotted_mask else None),
            dotted_tracks=outlines.dotted_tracks,
            dotted_counts=dict(
                outlines.dotted_counts_override if outlines.dotted_counts_override is not None else state.dotted_counts
            ),
            cost_field=global_cost_field,
        )
    t_global_trace = time.perf_counter() - t_tr0

    # Release large pixel buffers immediately before CAD grid routing
    state.release_rasters()
    del global_dotted_mask, global_core_bar_mask, global_cost_field

    # Stage 6 (sheet-global): ONE Global CAD Grid Route
    t_rt0 = time.perf_counter()
    with ctx.stage("s6_layout"):
        components, comp_elements, wire_models, junction_models, labels = s6_layout.route_schematic_grid(
            trace=global_trace,
            comp_elements=comp_elements,
            components=components,
            net_flags=state.net_flags,
            ocr_tokens=state.tokens_work,
            px_to_sch=px_to_sch,
            ext_port_start_idx=ext_port_start_idx,
            seam_sch_bounds=None,
        )
        if R_eff != 1.0:
            inv_r = 1.0 / R_eff
            for comp in components:
                ann_c = comp.annotations
                if not isinstance(ann_c, dict):
                    continue
                if ann_c.get("ic_pins"):
                    ann_c["ic_pins"] = [_shift_port_dict(ip, 0.0, 0.0, inv_r) for ip in ann_c["ic_pins"]]
                if ann_c.get("coil_taps"):
                    ann_c["coil_taps"] = [_shift_port_dict(tp, 0.0, 0.0, inv_r) for tp in ann_c["coil_taps"]]
    t_global_route = time.perf_counter() - t_rt0

    # Stage 7 (sheet-global): OCR association
    t_post0 = time.perf_counter()
    sheet_tokens = state.tokens
    notes: List[TextNoteModel] = []
    with ctx.stage("s7_values"):
        if cfg.enable_ocr and sheet_ocr_mode != "off":
            sheet_tokens, notes = s7_values.associate_sheet_ocr(
                components, wire_models, sheet_tokens, RS, sheet_ocr_mode, offset=offset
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
        sheet_ocr_mode=sheet_ocr_mode,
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
