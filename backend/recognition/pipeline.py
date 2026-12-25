"""Single unified recognition orchestrator (`recognize` / `recognize_sheet_bgr`).

Executes one clean end-to-end DAG for BOTH 1-tile and multi-tile schematics:
  `s1_scan` -> `plan_tiles` -> `perceive_tiles` -> `stitch_tiles`
  -> `_finish_sheet` (`s4_outlines` -> `s5_wires` -> `s6_layout` -> `s7_values` -> `report`)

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
from backend.models import CVOptions, ComponentModel, JunctionModel, NetLabelModel, SchematicModel, TextNoteModel, WireModel
from backend.recognition.core import Element, PipelineConfig, RecognitionResult, SheetState, StageContext
from backend.recognition.report import (
    RecognitionMetaInputs,
    TilingStatsInputs,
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
from backend.recognition.tiling import TilePlan, _shift_port_dict, perceive_tiles, plan_tiles, stitch_tiles
from backend.recognition.wires.schema import GraphTraceResult
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.vintage_library import snap_to_grid

_log = logging.getLogger(__name__)


def _resolve_detector(
    cfg: PipelineConfig,
    ctx: StageContext,
    *,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> Optional[Any]:
    """Load the YOLO symbol detector if enabled by config, degrading cleanly on load error.

    Algorithm stage: Stage 0 (Sheet Planning & Detector Setup).
    Inputs: Frozen ``PipelineConfig``, active ``StageContext``, and optional ``get_detector_fn`` injection hook.
    Outputs: Available detector instance or ``None`` when disabled/unavailable (records degradation on failure).
    """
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
class _SheetGrid:
    """Resolved coordinate transform and canvas dimensions for `_finish_sheet`."""

    grid_scale: float
    offset: float
    resize_scale: float
    canvas_w: int
    canvas_h: int
    sch_grid_scale: float
    sch_resize_scale: float
    img_meta: Dict[str, Any]
    px_to_sch: Callable[[float, float], Tuple[int, int]]


@dataclass
class _FinishPrep:
    """Stage-4 / mask outputs prepared before `_run_sheet_wire_and_layout`."""

    wire_no_text_bin: Optional[np.ndarray]
    core_ink_bin: Optional[np.ndarray]
    probs_u8: Optional[np.ndarray]
    dotted_mask: Optional[np.ndarray]
    vg_stroke_width: float
    comp_body_mask: Optional[np.ndarray] = None
    el_masks: Optional[Any] = None
    outlines: Optional[Any] = None
    t_assemble_s: float = 0.0
    release_rasters_fn: Optional[Callable[[], None]] = None
    rescale_r_eff: float = 1.0

    def release_rasters(self) -> None:
        """Drop references to full-sheet raster buffers once Stage 5 wire tracing completes.

        Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Memory Cleanup).
        Inputs: ``self`` (:class:`_FinishPrep`) holding optional ``release_rasters_fn`` and mask arrays.
        Outputs: Invokes ``release_rasters_fn`` and clears raster fields on ``self`` in place.
        """
        if self.release_rasters_fn is not None:
            self.release_rasters_fn()
            self.wire_no_text_bin = None
            self.core_ink_bin = None
            self.probs_u8 = None
            self.dotted_mask = None
            self.comp_body_mask = None
            self.el_masks = None


@dataclass
class _SheetStagesOutput:
    """Shared output of unified sheet-global Stages 5 (`s5_wires`) and 6 (`s6_layout`)."""

    components: List[ComponentModel]
    comp_elements: List[Element]
    wires: List[WireModel]
    junctions: List[JunctionModel]
    labels: List[NetLabelModel]
    trace: GraphTraceResult
    t_trace_s: float
    t_route_s: float


def _rescale_component_annotations(components: Sequence[ComponentModel], r_eff: float) -> None:
    """Rescale per-component IC-pin and coil-tap annotations from work pixels back to native sheet pixels.

    Algorithm stage: Stage 6 (Schematic Grid Projection & Orthogonal A* Routing).
    Inputs: Routed ``components`` sequence and effective sheet resize factor ``r_eff`` (``work_px / orig_px``).
    Outputs: Mutates ``comp.annotations['ic_pins']`` and ``comp.annotations['coil_taps']`` in place when ``r_eff != 1.0``.
    """
    if r_eff == 1.0:
        return
    inv_r = 1.0 / r_eff
    for comp in components:
        ann = comp.annotations
        if not isinstance(ann, dict):
            continue
        if ann.get("ic_pins"):
            ann["ic_pins"] = [_shift_port_dict(ip, 0.0, 0.0, inv_r) for ip in ann["ic_pins"]]
        if ann.get("coil_taps"):
            ann["coil_taps"] = [_shift_port_dict(tp, 0.0, 0.0, inv_r) for tp in ann["coil_taps"]]


def _run_magnetic_grouping(
    ctx: StageContext,
    state: SheetState,
    prep: _FinishPrep,
    comp_elements: List[Element],
    components: List[ComponentModel],
) -> Optional[np.ndarray]:
    """Detect coupled magnetic windings and synchronize tapped-coil pins when at least two inductors exist.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Magnetic Grouping).
    Inputs: ``StageContext``, ``SheetState``, ``_FinishPrep`` masks (``work_px``), ``comp_elements``, and ``components``.
    Outputs: Combined core-bar mask ``(H, W)`` uint8 or ``None``; updates coil annotations/pins in place and degrades safely on error.
    """
    if sum(1 for el in comp_elements if el.comp_type in ("ind", "ind_tapped")) < 2:
        return None
    try:
        _, core_bar_mask = s5_wires.apply_magnetic_grouping_and_sync_taps(
            comp_elements,
            components,
            binary=prep.core_ink_bin,
            dotted_mask=prep.dotted_mask,
            dotted_tracks=state.dotted_tracks,
            ocr_tokens=state.tokens_work,
            bgr=state.work_bgr,
            stroke_w=float(state.stroke_width),
        )
        return core_bar_mask
    except Exception as exc:
        ctx.degrade("s5_wires", "magnetic grouping failed", exc=exc)
        return None


def _run_sheet_wire_and_layout(
    ctx: StageContext,
    state: SheetState,
    prep: _FinishPrep,
    *,
    components: List[ComponentModel],
    comp_elements: List[Element],
    ext_port_start_idx: int,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> _SheetStagesOutput:
    """Execute unified sheet-global Stage 5 wire tracing and Stage 6 schematic grid routing.

    Algorithm stage: Stage 5 (Wire Tracing) & Stage 6 (Schematic Grid Layout & A* Routing).
    Inputs: ``StageContext``, ``SheetState``, ``_FinishPrep`` masks (``work_px``), initialized components/elements, port offset, and ``px_to_sch`` mapper.
    Outputs: :class:`_SheetStagesOutput` holding routed components, wires, junctions, net labels, trace result, and stage runtimes; releases rasters afterward.
    """
    assert prep.wire_no_text_bin is not None and prep.core_ink_bin is not None and state.vector_graph is not None

    round_pts = not state.is_tiled
    yolo_junctions = [j.to_tuple(rounded=round_pts) for j in state.junctions]
    yolo_crossings = [c.to_tuple(rounded=round_pts) for c in state.crossings]

    t_tr0 = time.perf_counter()
    with ctx.stage("s5_wires"):
        core_bar_mask = _run_magnetic_grouping(ctx, state, prep, comp_elements, components)
        cost_field = s5_wires.build_cached_neural_cost_field(
            bgr=state.work_bgr,
            gray=state.work_gray,
            no_text_bin=prep.wire_no_text_bin,
            elements=comp_elements,
            grounds=state.grounds,
            vg=state.vector_graph,
            probs_u8=prep.probs_u8,
            stroke_w=prep.vg_stroke_width,
            ocr_tokens=state.tokens_work,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            core_bar_mask=core_bar_mask,
            dotted_mask=prep.dotted_mask,
            comp_body_mask=prep.comp_body_mask,
            el_masks=prep.el_masks,
            ctx=ctx,
        )
        trace = s5_wires.trace_wires(
            no_text_bin=prep.wire_no_text_bin,
            vg=state.vector_graph,
            comp_elements=comp_elements,
            gnd_elements=state.grounds,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            net_flags=state.net_flags,
            ocr_tokens=state.tokens_work,
            gray=state.work_gray,
            bgr=state.work_bgr,
            external_ports=state.external_ports,
            promote_boundary_ports=True,
            prune_unanchored_segments=True,
            seam_margins_px=None,
            core_bar_mask=core_bar_mask,
            dotted_mask=prep.dotted_mask,
            dotted_tracks=state.dotted_tracks,
            dotted_counts=dict(state.dotted_counts),
            cost_field=cost_field,
        )
    t_trace_s = time.perf_counter() - t_tr0

    del core_bar_mask, cost_field
    prep.release_rasters()

    t_rt0 = time.perf_counter()
    with ctx.stage("s6_layout"):
        components, comp_elements, wire_models, junction_models, labels = s6_layout.route_schematic_grid(
            trace=trace,
            comp_elements=comp_elements,
            components=components,
            net_flags=state.net_flags,
            ocr_tokens=state.tokens_work,
            px_to_sch=px_to_sch,
            ext_port_start_idx=ext_port_start_idx,
            seam_sch_bounds=None,
        )
        _rescale_component_annotations(components, prep.rescale_r_eff)
    t_route_s = time.perf_counter() - t_rt0

    return _SheetStagesOutput(components, comp_elements, wire_models, junction_models, labels, trace, t_trace_s, t_route_s)


def _resolve_sheet_grid(ctx: StageContext, state: SheetState) -> _SheetGrid:
    """Resolve sheet canvas dimensions and the ``work_px``-to-``schematic_grid`` coordinate transform.

    Algorithm stage: Stage 6 (Schematic Grid Projection Setup).
    Inputs: ``StageContext`` (grid step/offset/scale config) and ``SheetState`` (single- or multi-tile perception bundle).
    Outputs: :class:`_SheetGrid` carrying scales, canvas size, updated ``img_meta``, and ``px_to_sch`` callable.
    """
    cfg = ctx.config
    offset = float(cfg.grid_offset)
    grid_step = int(cfg.grid_step)
    resize_scale = float(state.frames.resize_scale)
    img_meta = dict(state.img_meta)

    if not state.is_tiled:
        bundle = getattr(state, "_single_tile_bundle", None)
        assert bundle is not None, "Single-tile execution requires perception bundle"
        canvas_h, canvas_w = bundle["orig_binary"].shape
        grid_scale = auto_grid_scale(state.elements, canvas_w) * float(cfg.grid_scale)
        if bundle["sym_norm"] is not None:
            img_meta["symbol_normalization"] = bundle["sym_norm"]
        sch_grid_scale, sch_resize_scale = grid_scale, resize_scale
    else:
        bundle = getattr(state, "_multi_tile_bundle", None)
        assert bundle is not None, "Multi-tile execution requires assembly bundle"
        plan: TilePlan = bundle["plan"]
        canvas_w, canvas_h = plan.native_w, plan.native_h
        grid_scale = plan.grid_scale
        sch_grid_scale, sch_resize_scale = resize_scale * grid_scale, 1.0

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        """Project a ``work_px`` point onto the snapped ``schematic_grid`` (16u) canvas.

        Algorithm stage: Stage 6 (Schematic Grid Projection).
        Inputs: Pixel coordinates ``px``, ``py`` in work-image space.
        Outputs: Snapped integer tuple ``(sch_x, sch_y)`` in schematic grid units.
        """
        return (
            snap_to_grid(px * grid_scale + offset, grid_step),
            snap_to_grid(py * grid_scale + offset, grid_step),
        )

    return _SheetGrid(
        grid_scale=grid_scale,
        offset=offset,
        resize_scale=resize_scale,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        sch_grid_scale=sch_grid_scale,
        sch_resize_scale=sch_resize_scale,
        img_meta=img_meta,
        px_to_sch=px_to_sch,
    )


def _prepare_single_tile_finish_inputs(state: SheetState) -> _FinishPrep:
    """Prepare single-tile rail flags, chromatic-ink-stripped wire binary, and core ink mask.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Single-Tile Input Prep).
    Inputs: ``SheetState`` carrying ``_single_tile_bundle`` (background and text layers in ``work_px``).
    Outputs: :class:`_FinishPrep` bundle; populates ``state.net_flags`` in place.
    """
    bundle = getattr(state, "_single_tile_bundle")
    bg_layer, text_layer = bundle["bg_layer"], bundle["text_layer"]

    state.net_flags = s5_wires.build_rail_and_port_flags(state.tokens_work, state.external_ports)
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

    vg_sw = max(1.0, float(getattr(state.vector_graph, "avg_stroke_width", 1.8) or 1.8))
    return _FinishPrep(
        wire_no_text_bin=wire_no_text_bin,
        core_ink_bin=core_ink_bin,
        probs_u8=bg_layer.neural_probs_u8,
        dotted_mask=bg_layer.dotted_mask,
        vg_stroke_width=vg_sw,
    )


def _prepare_multi_tile_finish_inputs(
    ctx: StageContext,
    state: SheetState,
    grid: _SheetGrid,
    comp_elements: List[Element],
    *,
    t_assemble_start: float,
) -> _FinishPrep:
    """Stitch sheet-global 6-channel neural outlines and prepare multi-tile Stage 5 masks.

    Algorithm stage: Stage 4 (Neural Non-Wire Outline Detection — Sheet-Global Stitching).
    Inputs: ``StageContext``, stitched ``SheetState``, ``_SheetGrid``, ``comp_elements`` (``work_px``), and assembly start timestamp.
    Outputs: :class:`_FinishPrep` bundle with stitched ``probs_u8``, body/dotted masks, and raster-release callback; updates ``state.dotted_tracks``/``dotted_counts``.
    """
    assert state.no_text_bin is not None and state.dotted_mask is not None
    assert state.work_bgr is not None and state.work_gray is not None and state.vector_graph is not None

    bundle = getattr(state, "_multi_tile_bundle")
    R_eff = grid.resize_scale
    with ctx.stage("s4_outlines"):
        outlines = s4_outlines.stitch_sheet_outlines(
            paste_order=bundle["paste_order"],
            tile_results=state.tile_results,
            global_no_text_bin=state.no_text_bin,
            global_dotted_mask=state.dotted_mask,
            has_dotted_mask=bool(bundle["has_dotted_mask"]),
            work_bgr=state.work_bgr,
            comp_elements=comp_elements,
            global_grounds=state.grounds,
            global_vg=state.vector_graph,
            median_stroke_w=state.stroke_width,
            median_vg_stroke_w=state.vg_stroke_width,
            R_eff=R_eff,
            native_hw=(grid.canvas_h, grid.canvas_w),
            use_vision_model=bool(ctx.config.use_vision_model),
            ctx=ctx,
        )

    state.dotted_tracks = outlines.dotted_tracks or [
        (orient, float(coord) * R_eff, float(s0) * R_eff, float(s1) * R_eff)
        for tr in state.tile_results
        for orient, coord, s0, s1 in (tr.dotted_tracks or ())
    ]
    if outlines.dotted_counts_override is not None:
        state.dotted_counts = dict(outlines.dotted_counts_override)

    t_assemble = time.perf_counter() - t_assemble_start
    probs_u8 = outlines.probs_u8
    outlines.probs_u8 = None
    return _FinishPrep(
        wire_no_text_bin=state.no_text_bin,
        core_ink_bin=state.no_text_bin,
        probs_u8=probs_u8,
        dotted_mask=outlines.dotted_mask if outlines.has_dotted_mask else None,
        vg_stroke_width=float(state.vg_stroke_width),
        comp_body_mask=outlines.comp_body_mask,
        el_masks=outlines.el_masks,
        outlines=outlines,
        t_assemble_s=t_assemble,
        release_rasters_fn=state.release_rasters,
        rescale_r_eff=R_eff,
    )


def _run_sheet_labeling(
    ctx: StageContext,
    state: SheetState,
    grid: _SheetGrid,
    sheet_out: _SheetStagesOutput,
) -> Dict[str, Any]:
    """Run sheet-global Stage 7 semantic RefDes, value, and part-number labeling.

    Algorithm stage: Stage 7 (Semantic RefDes, Value & Part-Number Labeling).
    Inputs: ``StageContext``, ``SheetState``, ``_SheetGrid``, and Stage 5–6 :class:`_SheetStagesOutput`.
    Outputs: Auxiliary dict for Stage 8 reporting (``line_layer``/``labeling_stats`` or ``sheet_tokens``/``t_post0``); writes ``state.components``, ``state.labels``, and ``state.notes``.
    """
    cfg = ctx.config
    if not state.is_tiled:
        bundle = getattr(state, "_single_tile_bundle")
        bg_layer, text_layer, comp_layer = bundle["bg_layer"], bundle["text_layer"], bundle["comp_layer"]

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
            grid_scale=grid.grid_scale,
            offset_x=grid.offset,
            offset_y=grid.offset,
            px_to_sch=grid.px_to_sch,
        )
        populate_diagnostic_vector_graph(comp_layer.vector_graph, line_layer.trace_result, state.all_elements)

        with ctx.stage("s7_values"):
            components, labels, notes, labeling_stats = s7_values.label_circuit_from_layers(
                bg_layer,
                text_layer,
                comp_layer,
                line_layer,
                enable_ocr=bool(cfg.enable_ocr),
                is_dense_sheet=bool(state.is_dense_sheet),
                _pre_annotated_counts=bundle["pre_annotated_counts"],
                ctx=ctx,
            )
        state.components, state.labels, state.notes = components, labels, notes
        return {"line_layer": line_layer, "labeling_stats": labeling_stats}

    t_post0 = time.perf_counter()
    sheet_tokens: Sequence[AnnotatedTextToken] = state.tokens
    notes = []
    with ctx.stage("s7_values"):
        if cfg.enable_ocr:
            sheet_tokens, notes = s7_values.associate_sheet_ocr(
                sheet_out.components,
                sheet_out.wires,
                sheet_tokens,
                grid.sch_grid_scale,
                comp_elements=sheet_out.comp_elements,
                offset=grid.offset,
                ctx=ctx,
            )
    state.components, state.labels, state.notes = sheet_out.components, sheet_out.labels, notes
    return {"sheet_tokens": sheet_tokens, "t_post0": t_post0}


def _finalize_single_tile_report(
    state: SheetState,
    grid: _SheetGrid,
    bgr: np.ndarray,
    label_aux: Dict[str, Any],
    *,
    cropped: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, Any], str, Dict[str, Any]]:
    """Build single-tile diagnostic previews, vector summary/SVG, layers catalog, and ``meta`` field overrides.

    Algorithm stage: Stage 8 (Reporting, Previews & Metadata Assembly — Single-Tile).
    Inputs: Finalized ``SheetState``, ``_SheetGrid``, ``bgr`` scan (``work_px``), Stage 7 ``label_aux``, and ``cropped`` flag.
    Outputs: 5-tuple ``(ocr_tokens, previews, vector_summary, vector_svg, meta_kwargs)``.
    """
    bundle = getattr(state, "_single_tile_bundle")
    bg_layer, text_layer, comp_layer = bundle["bg_layer"], bundle["text_layer"], bundle["comp_layer"]
    line_layer = label_aux["line_layer"]
    vg, ocr_tokens, trace_result, vision_res = (
        comp_layer.vector_graph,
        text_layer.tokens,
        line_layer.trace_result,
        comp_layer.vision_res,
    )
    decomp_view = SimpleNamespace(
        background=bg_layer,
        text=text_layer,
        components=comp_layer,
        lines=line_layer,
        labeled_components=state.components,
        labels=state.labels,
        notes=state.notes,
        labeling_stats=label_aux["labeling_stats"],
    )
    previews = build_diagnostic_previews(
        bgr,
        bundle["orig_gray"],
        bundle["orig_binary"],
        vg,
        comp_layer.all_elements,
        ocr_tokens,
        trace_result=trace_result,
        yolo_junctions=comp_layer.junction_tuples,
        yolo_crossings=comp_layer.crossing_tuples,
        plus_marks=comp_layer.plus_marks,
    )
    previews.update(render_layer_previews(decomp_view))

    vision_active = vision_res is not None
    meta_kwargs: Dict[str, Any] = {
        "skew_corrected_deg": float(bundle["skew_deg"]),
        "dense_sheet_mode": bool(state.is_dense_sheet),
        "wire_segments_detected": len(vg.wire_segments),
        "junctions_detected": len(vg.junctions),
        "vector_primitives_detected": len(vg.segments) + len(vg.rects),
        "vision_model_active": vision_active,
        "vision_model_name": getattr(vision_res, "model_name", None) if vision_active else None,
        "vision_detections": len(getattr(vision_res, "detections", []) or []) if vision_active else 0,
        "vision_junctions": len(getattr(vision_res, "junctions", []) or []) if vision_active else 0,
        "vision_crossings": len(getattr(vision_res, "crossings", []) or []) if vision_active else 0,
        "traced_junctions": len(trace_result.traced_junctions),
        "traced_crossings": len(trace_result.traced_crossings),
        "external_ports": comp_layer.external_ports,
        "layers": build_layered_decomposition_meta(decomp_view),
        "quality_warning": build_quality_warning(
            grid.img_meta["orig_width"],
            grid.img_meta["orig_height"],
            is_dense_sheet=bool(state.is_dense_sheet),
            cropped=cropped,
            resize_scale=grid.resize_scale,
        ),
        "wire_repair_stats": trace_result.repair_stats,
        "dotted_outlines_suppressed": trace_result.dotted_counts,
    }
    return serialize_ocr_tokens(ocr_tokens), previews, build_vector_summary(vg=vg), vg.to_svg(), meta_kwargs


def _summarize_tile_result(tr: Any) -> Dict[str, Any]:
    """Project a per-tile perception result onto the lightweight dict expected by tiled catalog builders.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Telemetry Projection).
    Inputs: Per-tile ``TilePerceptionResult`` object ``tr``.
    Outputs: Dict of outline counts/tracks, plus marks, stroke width, and text-masking counters.
    """
    return {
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


def _finalize_multi_tile_report(
    state: SheetState,
    grid: _SheetGrid,
    bgr: np.ndarray,
    schematic: SchematicModel,
    prep: _FinishPrep,
    label_aux: Dict[str, Any],
    *,
    detector: Optional[Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, str], Dict[str, Any], str, Dict[str, Any], int]:
    """Build multi-tile netlist topology, module clusters, previews, compact SVG, catalog, and ``meta`` overrides.

    Algorithm stage: Stage 8 (Reporting, Previews & Metadata Assembly — Multi-Tile).
    Inputs: Finalized ``SheetState``, ``_SheetGrid``, native ``bgr`` scan, ``SchematicModel``, ``_FinishPrep``, ``label_aux``, and active ``detector``.
    Outputs: 6-tuple ``(tokens_out, previews, vector_summary, vector_svg, meta_kwargs, stitched_net_count)``; syncs IC pin net names in place.
    """
    from backend.netlist import extract_topology

    plan: TilePlan = getattr(state, "_multi_tile_bundle")["plan"]
    outlines = prep.outlines
    assert outlines is not None and state.trace_result is not None

    W, H, RS, offset = grid.canvas_w, grid.canvas_h, grid.sch_grid_scale, grid.offset
    components, wire_models, junction_models = state.components, state.wires, state.schematic_junctions
    sheet_tokens = label_aux["sheet_tokens"]

    topo_final = extract_topology(schematic)
    s6_layout.sync_ic_pin_nets(components, topo_final)

    detected_modules = build_detected_modules(components, W, H, plan.estimated_symbol_px)
    layers_meta = build_tiled_layers_meta(
        [_summarize_tile_result(tr) for tr in state.tile_results],
        components,
        wire_models,
        junction_models,
        sheet_tokens,
        state.notes,
        state.non_circuit_blocks,
        topo_final,
        state.trace_result,
        RS,
        grid.resize_scale,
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
    meta_kwargs: Dict[str, Any] = {
        "skew_corrected_deg": 0.0,
        "dense_sheet_mode": False,
        "wire_segments_detected": len(wire_models),
        "junctions_detected": len(junction_models),
        "vector_primitives_detected": len(wire_models) + len(components),
        "vision_model_active": detector is not None,
        "vision_model_name": getattr(detector, "model_name", None) if detector is not None else None,
        "vision_detections": sum(tr.vision_detections for tr in state.tile_results),
        "vision_junctions": sum(tr.vision_junctions for tr in state.tile_results),
        "vision_crossings": sum(tr.vision_crossings for tr in state.tile_results),
        "traced_junctions": len(junction_models),
        "traced_crossings": len(state.trace_result.traced_crossings or ()),
        "external_ports": [c for c in components if c.type == "ext_port"],
        "layers": layers_meta,
        "quality_warning": None,
        "large_sheet_tiled": True,
        "detected_modules": detected_modules,
        "non_circuit_blocks": state.non_circuit_blocks,
    }
    return tokens_out, previews, vector_summary, vector_svg, meta_kwargs, len(topo_final.nets)


def _build_multi_tile_tiling_stats(
    state: SheetState,
    grid: _SheetGrid,
    sheet_out: _SheetStagesOutput,
    prep: _FinishPrep,
    label_aux: Dict[str, Any],
    *,
    stitched_nets: int,
    n_workers: int,
    t0_total: float,
    t_tiles: float,
) -> Dict[str, Any]:
    """Assemble ``meta['tiling_stats']`` for a multi-tile run via :class:`TilingStatsInputs`.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Telemetry).
    Inputs: ``SheetState``, ``_SheetGrid``, Stage 5–6 ``sheet_out``, ``_FinishPrep``, ``label_aux``, net/worker counts, and wall-clock timestamps.
    Outputs: Serialized ``tiling_stats`` dictionary with live metrics and zero-seam invariants.
    """
    bundle = getattr(state, "_multi_tile_bundle")
    plan: TilePlan = bundle["plan"]
    return build_tiling_stats(
        TilingStatsInputs(
            native_width=grid.canvas_w,
            native_height=grid.canvas_h,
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
            stitched_nets=stitched_nets,
            resize_scale=grid.resize_scale,
            grid_scale=grid.grid_scale,
            dense_tile_frac=plan.dense_tile_frac,
            workers=n_workers,
            sheet_ocr_mode="unified",
            t_plan=plan.plan_time_s,
            t_tiles=t_tiles,
            t_assemble=prep.t_assemble_s,
            t_global_trace=sheet_out.t_trace_s,
            t_global_route=sheet_out.t_route_s,
            t_post=time.perf_counter() - label_aux["t_post0"],
            runtime_total=time.perf_counter() - t0_total,
            tile_stats=bundle["tile_stats"],
        )
    )


def _finish_sheet(
    ctx: StageContext,
    state: SheetState,
    bgr: np.ndarray,
    filename: str,
    *,
    cropped: bool = False,
    detector: Optional[Any] = None,
    n_workers: int = 1,
    t0_total: float = 0.0,
    t_tiles: float = 0.0,
    t_assemble_start: float = 0.0,
) -> RecognitionResult:
    """Finalize a perceived/stitched sheet through Stages 4–8 into a complete ``RecognitionResult``.

    Algorithm stage: Stage 4–Stage 8 (Outlines -> Wire Tracing -> Grid Layout -> Semantic Labeling -> Reporting).
    Inputs: ``StageContext``, ``SheetState``, decoded ``bgr`` image, ``filename``, and optional tiling/timing metadata.
    Outputs: Complete ``RecognitionResult`` containing ``schematic``, ``meta``, ``ocr_tokens``, ``previews``, ``vector_summary``, and ``vector_svg``.
    """
    grid = _resolve_sheet_grid(ctx, state)

    components_init, comp_elements_init, ext_port_start_idx = s6_layout.build_line_layer_components(
        state.elements,
        state.external_ports,
        px_to_sch=grid.px_to_sch,
        grid_scale=grid.grid_scale,
        offset_x=grid.offset,
        offset_y=grid.offset,
        resize_scale=grid.resize_scale,
    )

    prep = (
        _prepare_multi_tile_finish_inputs(ctx, state, grid, comp_elements_init, t_assemble_start=t_assemble_start)
        if state.is_tiled
        else _prepare_single_tile_finish_inputs(state)
    )

    sheet_out = _run_sheet_wire_and_layout(
        ctx,
        state,
        prep,
        components=components_init,
        comp_elements=comp_elements_init,
        ext_port_start_idx=ext_port_start_idx,
        px_to_sch=grid.px_to_sch,
    )
    state.trace_result = sheet_out.trace
    state.wires = sheet_out.wires
    state.schematic_junctions = sheet_out.junctions

    label_aux = _run_sheet_labeling(ctx, state, grid, sheet_out)

    stitched_nets = 0
    with ctx.stage("report"):
        schematic = build_schematic_model(
            filename=filename,
            components=state.components,
            wires=state.wires,
            junctions=state.schematic_junctions,
            labels=state.labels,
            notes=state.notes,
            canvas_width=grid.canvas_w,
            canvas_height=grid.canvas_h,
            grid_scale=grid.sch_grid_scale,
            resize_scale=grid.sch_resize_scale,
            offset_x=grid.offset,
            offset_y=grid.offset,
            orig_width=grid.img_meta.get("orig_width", grid.canvas_w),
            orig_height=grid.img_meta.get("orig_height", grid.canvas_h),
        )
        if state.is_tiled:
            ocr_tokens, previews, vector_summary, vector_svg, meta_kwargs, stitched_nets = _finalize_multi_tile_report(
                state, grid, bgr, schematic, prep, label_aux, detector=detector
            )
        else:
            ocr_tokens, previews, vector_summary, vector_svg, meta_kwargs = _finalize_single_tile_report(
                state, grid, bgr, label_aux, cropped=cropped
            )

    if state.is_tiled:
        meta_kwargs["tiling_stats"] = _build_multi_tile_tiling_stats(
            state, grid, sheet_out, prep, label_aux,
            stitched_nets=stitched_nets, n_workers=n_workers, t0_total=t0_total, t_tiles=t_tiles,
        )

    meta = build_recognition_meta(
        RecognitionMetaInputs(
            img_meta=grid.img_meta,
            work_width=grid.canvas_w,
            work_height=grid.canvas_h,
            components_detected=len(state.components),
            ocr_tokens_detected=len(ocr_tokens),
            config=ctx.config,
            degraded=ctx.degraded,
            stage_timings_s=ctx.timings_s,
            **meta_kwargs,
        )
    )
    return RecognitionResult(
        schematic=schematic, meta=meta, ocr_tokens=ocr_tokens,
        previews=previews, vector_summary=vector_summary, vector_svg=vector_svg,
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
    """Run the unified single-tile or multi-tile recognition pipeline on an already-decoded BGR sheet image.

    Algorithm stage: Stage 0–Stage 8 (End-to-End Orchestrator on Decoded BGR).
    Inputs: ``bgr`` uint8 image (``orig_px``), ``img_meta``, ``filename``, optional ``CVOptions``/``PipelineConfig``/``StageContext``, and tiling/worker overrides.
    Outputs: Complete ``RecognitionResult`` with routed ``SchematicModel``, ``meta``, ``ocr_tokens``, diagnostic ``previews``, and SVG/summary.
    """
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
            run_ctx, plan, bgr, max_workers=max_workers, get_detector_fn=get_detector_fn
        )

        t_assemble_start = time.perf_counter()
        with run_ctx.stage("stitch_tiles"):
            state = stitch_tiles(run_ctx, tile_results, plan=plan, bgr=bgr, img_meta=img_meta)

        return _finish_sheet(
            run_ctx,
            state,
            bgr,
            filename,
            cropped=cropped,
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
    """Run end-to-end schematic recognition from raw encoded image bytes to a typed ``RecognitionResult``.

    Algorithm stage: Stage 0–Stage 8 (Primary Public Pipeline Entrypoint).
    Inputs: Raw ``image_bytes``, source ``filename``, optional ``CVOptions``/``PipelineConfig``, and ``max_workers`` cap.
    Outputs: Complete ``RecognitionResult`` after Stage 1 scan conditioning and Stages 0–8 sheet recognition.
    """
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


__all__ = [
    "recognize",
    "recognize_sheet_bgr",
]
