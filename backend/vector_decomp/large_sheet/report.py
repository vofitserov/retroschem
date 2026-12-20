"""Step D reporting: layers catalog, tiling stats and the final result/meta dictionaries."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple

from ..graph_tracer import GraphTraceResult
from ..schema import AnnotatedTextToken
from .context import LargeSheetContext
from .project_stage import Projection
from .trace_stage import TracingResult


def _normalize_token_directions(ocr_tokens: Sequence[AnnotatedTextToken]) -> Tuple[Counter, Counter]:
    """Fill in token direction/angle/category in place; return category and direction counts."""
    from ..ocr_annotator import classify_token_category

    cat_counts: Counter = Counter()
    dir_counts: Counter = Counter()
    for tk in ocr_tokens:
        if tk.direction not in ("H", "V", "V_DOWN"):
            tk.direction = "V" if tk.bbox[3] > tk.bbox[2] * 1.45 else "H"
        tk.angle_deg = 90.0 if tk.direction == "V" else (270.0 if tk.direction == "V_DOWN" else 0.0)
        if not tk.category:
            tk.category = classify_token_category(tk)
        cat_counts[tk.category] += 1
        dir_counts[tk.direction] += 1
    return cat_counts, dir_counts


def _junction_dicts(trace: GraphTraceResult) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    dots = [
        {"x": j.x, "y": j.y, "kind": "dot", "confidence": 0.9, "source": j.source or "fused"}
        for j in trace.traced_junctions
        if j.degree >= 4 or j.source != "tee"
    ]
    tees = [
        {"x": j.x, "y": j.y, "kind": "tee", "confidence": 0.9, "source": j.source or "tee"}
        for j in trace.traced_junctions
        if j.degree == 3 and j.source == "tee"
    ]
    crosses = [
        {"x": c.x, "y": c.y, "kind": "crossing", "confidence": 0.9, "source": c.source or "fused"}
        for c in trace.traced_crossings
    ]
    return dots, tees, crosses


def _background_items(non_circuit_blocks: Any, dotted_tracks: Sequence[Tuple[str, float, float, float]]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for idx_blk, (bx0, by0, bx1, by1) in enumerate(non_circuit_blocks, start=1):
        bw_blk = max(1, int(bx1 - bx0))
        bh_blk = max(1, int(by1 - by0))
        items.append(
            {
                "kind": "excluded_block",
                "subtype": "non_circuit_block",
                "orient": "block",
                "bbox": [int(bx0), int(by0), bw_blk, bh_blk],
                "length": round(float(max(bw_blk, bh_blk)), 1),
                "label": f"Excluded non-circuit block #{idx_blk} ({bw_blk}x{bh_blk}px)",
            }
        )
    for idx_tr, (orient_t, coord_t, s0_t, s1_t) in enumerate(dotted_tracks, start=1):
        span_t = round(abs(float(s1_t) - float(s0_t)), 1)
        if orient_t == "H":
            bbox_tr = [int(round(min(s0_t, s1_t))), int(round(coord_t)) - 2, max(1, int(round(span_t))), 4]
        else:
            bbox_tr = [int(round(coord_t)) - 2, int(round(min(s0_t, s1_t))), 4, max(1, int(round(span_t)))]
        items.append(
            {
                "kind": "dotted_track",
                "subtype": "dotted",
                "orient": str(orient_t),
                "bbox": bbox_tr,
                "length": span_t,
                "label": f"{orient_t} dotted track #{idx_tr} ({int(round(span_t))}px)",
            }
        )
    return items


def build_layers_meta(ctx: LargeSheetContext, tracing: TracingResult, proj: Projection) -> Dict[str, Any]:
    """5-stage layered summary (background, text, components, lines, labeling) plus catalog."""
    from ..layers import build_layers_catalog

    ocr_tokens = ctx.ocr_tokens
    tile_outputs = tracing.tile_outputs
    components = proj.components
    trace = proj.trace
    cat_counts, dir_counts = _normalize_token_directions(ocr_tokens)

    comp_by_type = dict(Counter(c.type for c in components))
    gnd_count = sum(1 for e in ctx.elements if e.comp_type == "gnd")
    dot_juncs, tee_juncs, cross_dicts = _junction_dicts(trace)
    bg_items = _background_items(ctx.non_circuit_blocks, tracing.dotted_tracks)

    bg_summary = {
        "dotted_pixels_masked": sum(int(to.dotted_pixels_masked) for to in tile_outputs),
        "dotted_tracks": len(tracing.dotted_tracks),
        "border_segments": 0,
        "excluded_blocks": len(ctx.non_circuit_blocks),
        "counts_by_kind": dict(tracing.dotted_counts),
        "healed_intersections": sum(int(to.bg_healed_intersections) for to in tile_outputs),
        "stroke_width": 2.4,
    }
    txt_summary = {
        "token_count": len(ocr_tokens),
        "text_pixels_masked": sum(int(to.text_pixels_masked) for to in tile_outputs),
        "healed_intersections": sum(int(to.text_healed_intersections) for to in tile_outputs),
        "counts_by_category": dict(cat_counts),
        "counts_by_direction": dict(dir_counts),
    }
    comp_summary = {
        "component_count": len(components),
        "ground_count": gnd_count,
        "components_by_type": comp_by_type,
        "varres": int(comp_by_type.get("varres", 0)),
        "varcap": int(comp_by_type.get("varcap", 0)),
        "cap_plus_marks": len(ctx.plus_marks),
        "plus_junctions_suppressed": int(ctx.plus_junctions_suppressed),
        "dot_junctions": len(dot_juncs),
        "t_junctions": len(tee_juncs),
        "plain_crossings": len(trace.traced_crossings),
        "external_ports": len(tracing.external_ports),
        "vision_active": True,
    }
    lines_summary = {
        "wire_count": len(proj.wires),
        "traced_segments": len(trace.traced_segments),
        "traced_junctions": len(trace.traced_junctions),
        "traced_crossings": len(trace.traced_crossings),
        "schematic_junctions": len(proj.junctions),
        "net_count": int(proj.net_count),
        "dangling_tips_remaining": int(tracing.repair_stats.get("dangling_tips_remaining", 0)),
        "floating_segments_dropped": int(tracing.repair_stats.get("floating_segments_dropped", 0)),
    }
    lbl_summary = {
        "refdes_assigned": proj.refdes_assigned,
        "labeled_refdes": proj.refdes_assigned,
        "unlabeled_refdes": max(0, len(components) - proj.refdes_assigned),
        "values_assigned": proj.values_assigned,
        "tokens_used": sum(1 for t in ocr_tokens if t.assigned_element_id is not None),
        "tokens_total": len(ocr_tokens),
        "part_numbers_assigned": sum(1 for c in components if c.part_number),
        "notes_emitted": len(proj.notes),
    }
    catalog = build_layers_catalog(
        bg_summary=bg_summary,
        bg_items=bg_items,
        text_summary=txt_summary,
        ocr_tokens=ocr_tokens,
        comp_summary=comp_summary,
        components=components,
        comp_elements=proj.comp_elements,
        plus_marks=ctx.plus_marks,
        dot_junctions=dot_juncs,
        t_junctions=tee_juncs,
        plain_crossings=cross_dicts,
        external_ports=tracing.external_ports,
        lines_summary=lines_summary,
        trace_result=trace,
        labeling_summary=lbl_summary,
        notes=proj.notes,
    )
    return {
        "architecture": "5_stage_layered_tiled_v1",
        "background": bg_summary,
        "text": txt_summary,
        "components": comp_summary,
        "lines": lines_summary,
        "labeling": lbl_summary,
        "catalog": catalog,
    }


def build_vector_summary(ctx: LargeSheetContext, trace: GraphTraceResult) -> Dict[str, Any]:
    return {
        "width": ctx.orig_w,
        "height": ctx.orig_h,
        "total_segments": len(trace.traced_segments),
        "wire_segments": len(trace.traced_segments),
        "symbol_segments": 0,
        "polylines": 0,
        "arcs": 0,
        "circles": 0,
        "rects": len(ctx.elements),
        "triangles": 0,
        "junctions": len(trace.traced_junctions),
        "avg_stroke_width": 2.4,
        "is_dense_sheet": False,
        "large_sheet_tiled": True,
    }


def build_tiling_stats(
    ctx: LargeSheetContext, tracing: TracingResult, proj: Projection, elapsed_ms: float
) -> Dict[str, Any]:
    tile_plan = ctx.tile_plan
    tile_outputs = tracing.tile_outputs
    return {
        "native_size": [ctx.orig_w, ctx.orig_h],
        "tile_size": int(tile_plan.tile_size),
        "overlap": round(float(tile_plan.overlap), 3),
        "estimated_symbol_px": round(float(tile_plan.estimated_symbol_px), 1),
        "rows": int(tile_plan.rows),
        "cols": int(tile_plan.cols),
        "total_tiles": len(tile_plan.windows),
        "active_tiles": int(tile_plan.active_count),
        "skipped_tiles": int(tile_plan.skipped_count),
        "traced_tiles": len(tile_outputs),
        "corridor_tiles": sum(1 for to in tile_outputs if to.corridor_only),
        "non_circuit_blocks": len(ctx.non_circuit_blocks),
        "stitched_nets": int(proj.net_count),
        "portal_stitches": int(tracing.stitched.portal_stitches),
        "pin_overlap_stitches": int(tracing.stitched.pin_overlap_stitches),
        "elapsed_ms": round(elapsed_ms, 1),
    }


def build_result(
    ctx: LargeSheetContext,
    img_meta: Dict[str, Any],
    tracing: TracingResult,
    proj: Projection,
    *,
    tiling_stats: Dict[str, Any],
    detected_modules: List[Dict[str, Any]],
    layers_meta: Dict[str, Any],
    previews: Dict[str, str],
    vector_summary: Dict[str, Any],
    vector_svg: str,
) -> Dict[str, Any]:
    vision_res = ctx.vision_res
    trace = proj.trace
    ext_ports = tracing.external_ports
    ocr_tokens = ctx.ocr_tokens
    return {
        "schematic": proj.schematic,
        "meta": {
            **img_meta,
            "work_width": ctx.orig_w,
            "work_height": ctx.orig_h,
            "skew_corrected_deg": 0.0,
            "dense_sheet_mode": False,
            "large_sheet_tiled": True,
            "tiling_stats": tiling_stats,
            "detected_modules": detected_modules,
            "non_circuit_blocks": [list(b) for b in ctx.non_circuit_blocks],
            "wire_segments_detected": len(trace.traced_segments),
            "junctions_detected": len(trace.traced_junctions),
            "components_detected": len(proj.components),
            "ocr_tokens_detected": len(ocr_tokens),
            "vector_primitives_detected": len(trace.traced_segments) + len(ctx.elements),
            "vision_model_active": True,
            "vision_model_name": getattr(vision_res, "model_name", None),
            "vision_detections": len(getattr(vision_res, "detections", []) or []),
            "vision_junctions": len(getattr(vision_res, "junctions", []) or []),
            "vision_crossings": len(getattr(vision_res, "crossings", []) or []),
            "traced_junctions": len(trace.traced_junctions),
            "traced_crossings": len(trace.traced_crossings),
            "external_ports_detected": len(ext_ports),
            "external_ports": [
                {
                    "name": p.label_name,
                    "pin_number": p.pin_number,
                    "edge_side": p.edge_side,
                    "kind": p.kind,
                    "x": p.x,
                    "y": p.y,
                    "confidence": p.confidence,
                }
                for p in ext_ports
            ],
            "wire_repair_stats": dict(tracing.repair_stats),
            "dotted_outlines_suppressed": dict(tracing.dotted_counts),
            "layers": layers_meta,
            "quality_warning": None,
        },
        "ocr_tokens": [
            {
                "text": t.text,
                "kind": t.role,
                "category": t.category,
                "direction": t.direction,
                "angle_deg": t.angle_deg,
                "bbox": list(t.bbox),
                "score": round(t.score, 2),
                "used": bool(t.assigned_element_id),
                "comp_hint": t.comp_hint,
            }
            for t in ocr_tokens
        ],
        "previews": previews,
        "vector_summary": vector_summary,
        "vector_svg": vector_svg,
    }
