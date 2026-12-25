"""Per-tile perception (`s1_scan`, `s2_ocr`, `s3_components`, tile `s4_outlines` probs).

Stage: Stage 0 (Tiling/Planning — Per-Tile Perception Execution).
Layer 1 of ``backend/recognition/tiling/`` (imports ``TilePlan`` from ``.planner`` only):
  - ``perceive_tile``
  - ``perceive_tiles``
  - ``_crop_core_mask``
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.common.scale import (
    context_stroke_width,
    median_text_height,
    param as _sp,
    update_scale,
    use_scale,
)
from backend.ocr.engine import _get_ocr_worker_engines, use_ocr_engine
from backend.recognition.core import Junction, StageContext, TileMasks, TileResult, TileSpec
from backend.recognition.stages import s1_scan, s2_ocr, s3_components, s4_outlines, s5_wires
from backend.recognition.wires.repair import estimate_wire_stroke_width
from backend.vision_model.scale_norm import detector_input_rescale

from .planner import TilePlan


def _crop_core_mask(
    mask: Optional[np.ndarray],
    ly0: int,
    lx0: int,
    ch: int,
    cw: int,
) -> Optional[np.ndarray]:
    """Slice a tile-local binary mask to its exact core rectangle, returning `None` if empty.

    Stage: Stage 0 (Tiling/Planning — Core Mask Slicing).
    Inputs: Optional 2D `mask` in `tile_px` and core slice origin/size `(ly0, lx0, ch, cw)`.
    Outputs: Contiguous cropped `np.ndarray` slice, or `None` if `mask` is `None` or all-zero.
    """
    if mask is None or ch <= 0 or cw <= 0:
        return None
    sub = mask[ly0 : ly0 + ch, lx0 : lx0 + cw]
    if sub.size == 0 or not np.any(sub):
        return None
    return np.ascontiguousarray(sub)


def _run_single_tile_stages(
    ctx: StageContext,
    tile_bgr: np.ndarray,
    get_detector_fn: Optional[Callable[[], Any]],
) -> Dict[str, Any]:
    """Execute Stages 1–3 perception for a non-tiled full-sheet image.

    Stage: Stage 0 (Tiling/Planning — Single-Tile Perception Runner).
    Inputs: `ctx` (`StageContext`), full-sheet `tile_bgr` `(H, W, 3)` uint8 array in `orig_px`, and optional `get_detector_fn`.
    Outputs: Dict bundle of `bg_layer`, `text_layer`, `comp_layer`, pre-wire OCR counts, preprocessed rasters, scale, and skew metadata.
    """
    cfg = ctx.config
    with ctx.stage("s1_scan"):
        sym_norm = s1_scan.compute_symbol_normalization(
            tile_bgr, cfg, get_detector_fn=get_detector_fn, ctx=ctx
        )
        pre_info: Dict[str, Any] = {}
        gray, binary, resize_scale, skew_deg, is_dense_sheet = s1_scan.preprocess_vintage_image(
            tile_bgr,
            cfg,
            scale_override=(sym_norm["factor"] if (sym_norm and sym_norm["applied"]) else None),
            info_out=pre_info,
        )
        nn_rescale = 1.0
        if sym_norm and sym_norm["applied"] and bool(_sp("symbol_norm_nn_native")):
            nn_rescale = float(pre_info.get("policy_scale", 1.0)) / max(1e-6, float(resize_scale))
            sym_norm["nn_rescale"] = round(nn_rescale, 4)
        h, w = binary.shape
        bgr_work = s1_scan.align_bgr_work(tile_bgr, (h, w), resize_scale, skew_deg)
        update_scale(stroke_w=context_stroke_width(binary))

    with detector_input_rescale(nn_rescale):
        with ctx.stage("s2_ocr"):
            bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
            sw = estimate_wire_stroke_width(bin_u8)
            text_layer = s2_ocr.extract_text_layer(
                gray,
                bin_u8,
                bgr=bgr_work,
                stroke_w=sw,
                enable_ocr=bool(cfg.enable_ocr),
                is_dense_sheet=is_dense_sheet,
                min_wire_length=cfg.min_wire_length,
                ctx=ctx,
            )
            update_scale(text_h=median_text_height(text_layer.tokens))

        with ctx.stage("s3_components"):
            bg_layer = s4_outlines.BackgroundLayer(
                orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr_work, stroke_width=sw
            )
            comp_layer = s3_components.extract_components_layer(
                bg_layer,
                text_layer,
                is_dense_sheet=is_dense_sheet,
                use_vision_model=bool(cfg.use_vision_model),
                enable_local_ocr=bool(cfg.enable_ocr),
                is_tiled_crop=False,
                seam_edges=None,
                ctx=ctx,
                get_detector_fn=get_detector_fn,
            )
            # Component-anchored OCR rescues + lightweight pre-wire type reconciliation
            # (full OCR value/RefDes association runs ONCE globally in Stage 7 `s7_values`).
            pre_annotated_counts: Optional[Tuple[int, int]] = None
            if cfg.enable_ocr and comp_layer.elements:
                ordered_for_ocr = sorted(
                    [el for el in comp_layer.elements if el.comp_type != "ext_port"],
                    key=lambda e: (int(e.cy // 40), int(e.cx)),
                )
                pre_annotated_counts = s3_components.reconcile_pre_wire_ocr_types(
                    bg_layer,
                    text_layer,
                    comp_layer,
                    ordered_for_ocr,
                    is_dense_sheet=is_dense_sheet,
                    ctx=ctx,
                )

    return {
        "bg_layer": bg_layer,
        "text_layer": text_layer,
        "comp_layer": comp_layer,
        "pre_annotated_counts": pre_annotated_counts,
        "skew_deg": skew_deg,
        "sym_norm": sym_norm,
        "orig_gray": gray,
        "orig_binary": binary,
        "bgr_work": bgr_work,
        "resize_scale": resize_scale,
        "is_dense_sheet": is_dense_sheet,
        "w": w,
        "h": h,
    }


def _perceive_single_tile(
    ctx: StageContext,
    tile_spec: TileSpec,
    tile_bgr: np.ndarray,
    *,
    get_detector_fn: Optional[Callable[[], Any]],
    t0: float,
) -> TileResult:
    """Run single-tile perception and package outputs into a `TileResult` with passthrough bundle.

    Stage: Stage 0 (Tiling/Planning — Single-Tile Perception).
    Inputs: `ctx`, single `tile_spec`, sheet `tile_bgr` `(H, W, 3)` in `orig_px`, optional `get_detector_fn`, and start timestamp `t0`.
    Outputs: `TileResult` in `work_px` with `_single_tile_bundle` attached for zero-copy stitching.
    """
    out = _run_single_tile_stages(ctx, tile_bgr, get_detector_fn)
    bg_layer = out["bg_layer"]
    text_layer = out["text_layer"]
    comp_layer = out["comp_layer"]
    vres = comp_layer.vision_res

    res = TileResult(
        idx=tile_spec.idx,
        tile_id=tile_spec.tile_id,
        is_ic_tile=False,
        elements=list(comp_layer.elements),
        grounds=list(comp_layer.grounds),
        external_ports=list(comp_layer.external_ports),
        junctions=[
            Junction(x=j.x, y=j.y, kind=j.kind, confidence=j.confidence, source=j.source)
            for j in (list(comp_layer.dot_junctions) + list(comp_layer.t_junctions))
        ],
        crossings=[
            Junction(x=c.x, y=c.y, kind="crossing", confidence=c.confidence, source=c.source)
            for c in comp_layer.plain_crossings
        ],
        tokens=list(text_layer.tokens),
        masks=TileMasks(
            core_paste_xywh=(0, 0, out["w"], out["h"]),
            no_text_core=text_layer.no_text_binary,
            dotted_core=bg_layer.dotted_mask,
            probs_core=bg_layer.neural_probs_u8,
        ),
        neural_outlines_used=bool(bg_layer.neural_outlines_used),
        resize_scale=float(out["resize_scale"]),
        dense=bool(out["is_dense_sheet"]),
        vision_detections=len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        vision_junctions=len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        vision_crossings=len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        plus_marks=[dict(pm) for pm in (comp_layer.plus_marks or ())],
        plus_junctions_suppressed=int((comp_layer.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
        dotted_pixels_masked=int(np.count_nonzero(bg_layer.dotted_mask)),
        dotted_tracks=list(bg_layer.dotted_tracks or ()),
        dotted_counts=dict(bg_layer.counts_by_kind or {}),
        bg_healed=int(bg_layer.healed_intersections),
        text_pixels_masked=int(np.count_nonzero(text_layer.text_mask)),
        text_healed=int(text_layer.healed_intersections),
        stroke_width=float(bg_layer.stroke_width),
        vg_stroke_width=float(comp_layer.vector_graph.avg_stroke_width),
        runtime_s=round(time.perf_counter() - t0, 2),
    )
    # Non-field zero-copy passthrough bundle for single-tile stitch_tiles
    res._single_tile_bundle = {  # type: ignore[attr-defined]
        "bg_layer": bg_layer,
        "text_layer": text_layer,
        "comp_layer": comp_layer,
        "pre_annotated_counts": out["pre_annotated_counts"],
        "skew_deg": out["skew_deg"],
        "sym_norm": out["sym_norm"],
        "orig_gray": out["orig_gray"],
        "orig_binary": out["orig_binary"],
        "bgr_work": out["bgr_work"],
    }
    return res


def _compute_tile_core_slice(
    tile_spec: TileSpec,
    R_eff: float,
    W_w: int,
    H_w: int,
    w: int,
    h: int,
) -> Tuple[int, int, int, int, int, int]:
    """Compute global paste origin and tile-local crop bounds for one tile's core region.

    Stage: Stage 0 (Tiling/Planning — Core Coordinate Projection).
    Inputs: `tile_spec` (`core_px`, `x0`, `y0` in `orig_px`), sheet scale `R_eff`, global canvas `(W_w, H_w)`, and tile work size `(w, h)`.
    Outputs: 6-tuple `(gx0, gy0, lx0, ly0, cw, ch)` in `work_px` / `tile_px`.
    """
    cx0, cy0, cx1, cy1 = tile_spec.core_px
    gx0 = max(0, min(W_w, int(round(cx0 * R_eff))))
    gy0 = max(0, min(H_w, int(round(cy0 * R_eff))))
    gx1 = max(gx0, min(W_w, int(round(cx1 * R_eff))))
    gy1 = max(gy0, min(H_w, int(round(cy1 * R_eff))))
    x0_w = int(round(tile_spec.x0 * R_eff))
    y0_w = int(round(tile_spec.y0 * R_eff))
    lx0 = max(0, min(w, gx0 - x0_w))
    ly0 = max(0, min(h, gy0 - y0_w))
    cw = max(0, min(gx1 - gx0, w - lx0))
    ch = max(0, min(gy1 - gy0, h - ly0))
    return gx0, gy0, lx0, ly0, cw, ch


def _project_tile_annotations_to_global(
    tile_spec: TileSpec,
    rs: float,
    comp: Any,
    bg: Any,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, float, float, float]]]:
    """Project tile-local capacitor plus marks and dotted outline tracks into sheet `orig_px`.

    Stage: Stage 0 (Tiling/Planning — Annotation Projection).
    Inputs: `tile_spec` (`x0`, `y0`), tile resize scale `rs`, `comp` layer (`plus_marks`), and `bg` layer (`dotted_tracks`) in `tile_px`.
    Outputs: Tuple `(plus_marks_global, dotted_tracks_global)` expressed in sheet-native `orig_px`.
    """
    plus_marks_global: List[Dict[str, Any]] = []
    for pm in comp.plus_marks or ():
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            gp = dict(pm)
            gp["x"] = round(tile_spec.x0 + float(pm["x"]) / rs, 1)
            gp["y"] = round(tile_spec.y0 + float(pm["y"]) / rs, 1)
            plus_marks_global.append(gp)

    dotted_tracks_global: List[Tuple[str, float, float, float]] = []
    for orient, coord, s0, s1 in bg.dotted_tracks or ():
        if orient == "H":
            dotted_tracks_global.append(
                ("H", tile_spec.y0 + float(coord) / rs, tile_spec.x0 + float(s0) / rs, tile_spec.x0 + float(s1) / rs)
            )
        else:
            dotted_tracks_global.append(
                ("V", tile_spec.x0 + float(coord) / rs, tile_spec.y0 + float(s0) / rs, tile_spec.y0 + float(s1) / rs)
            )
    return plus_marks_global, dotted_tracks_global


def _extract_tile_core_masks(
    wire_no_text_bin: np.ndarray,
    bg: Any,
    gx0: int,
    gy0: int,
    lx0: int,
    ly0: int,
    cw: int,
    ch: int,
    w: int,
    h: int,
) -> TileMasks:
    """Slice tile-local wire/dotted masks and 6-ch neural outline probs to the tile's core box.

    Stage: Stage 0 (Tiling/Planning — Core Raster Extraction).
    Inputs: `wire_no_text_bin`, `bg` layer, global paste origin `(gx0, gy0)`, local core `(lx0, ly0, cw, ch)`, and tile dims `(w, h)`.
    Outputs: `TileMasks` with core slices; clears `bg.neural_probs_u8` in place to free memory.
    """
    no_text_core = (
        np.ascontiguousarray(wire_no_text_bin[ly0 : ly0 + ch, lx0 : lx0 + cw])
        if (ch > 0 and cw > 0)
        else None
    )
    dotted_core = _crop_core_mask(bg.dotted_mask, ly0, lx0, ch, cw)

    probs_core: Optional[np.ndarray] = None
    if bg.neural_probs_u8 is not None and ch > 0 and cw > 0 and h > 0 and w > 0:
        _, ph_t, pw_t = bg.neural_probs_u8.shape
        py0_c = max(0, min(ph_t - 1, int(round(ly0 * (float(ph_t) / float(h))))))
        py1_c = max(py0_c + 1, min(ph_t, int(round((ly0 + ch) * (float(ph_t) / float(h))))))
        px0_c = max(0, min(pw_t - 1, int(round(lx0 * (float(pw_t) / float(w))))))
        px1_c = max(px0_c + 1, min(pw_t, int(round((lx0 + cw) * (float(pw_t) / float(w))))))
        probs_core = np.ascontiguousarray(bg.neural_probs_u8[:, py0_c:py1_c, px0_c:px1_c])
    bg.neural_probs_u8 = None

    return TileMasks(
        core_paste_xywh=(gx0, gy0, cw, ch),
        no_text_core=no_text_core,
        dotted_core=dotted_core,
        core_bar_core=None,
        probs_core=probs_core,
    )


def _run_multi_tile_stages(
    child_ctx: StageContext,
    tile_spec: TileSpec,
    tile_bgr: np.ndarray,
    *,
    R_eff: float,
    W_w: int,
    H_w: int,
    ocr_engine: Any,
    get_detector_fn: Optional[Callable[[], Any]],
) -> Tuple[Any, Any, Any, np.ndarray, float, bool, int, int, Tuple[int, int, int, int, int, int]]:
    """Run Stages 1–3 perception and red-ink stripping on one tile inside an isolated worker context.

    Stage: Stage 0 (Tiling/Planning — Multi-Tile Worker Stages).
    Inputs: Tile `child_ctx`, `tile_spec`, `tile_bgr` crop in `orig_px`, scale `R_eff`, global `(W_w, H_w)`, thread-local `ocr_engine`, and `get_detector_fn`.
    Outputs: 9-tuple `(bg, text, comp, wire_no_text_bin, rs, dense, w, h, core_slice)` in `tile_px`.
    """
    tile_cfg = child_ctx.config
    with use_scale(), use_ocr_engine(ocr_engine):
        with child_ctx.stage("s1_scan"):
            gray, binary, rs, skew, dense = s1_scan.preprocess_vintage_image(
                tile_bgr, tile_cfg, scale_override=R_eff
            )
            h, w = binary.shape
            bgr_work = s1_scan.align_bgr_work(tile_bgr, (h, w), rs, skew)
            update_scale(stroke_w=context_stroke_width(binary))

        with child_ctx.stage("s2_ocr"):
            bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
            sw = estimate_wire_stroke_width(bin_u8)
            text = s2_ocr.extract_text_layer(
                gray,
                bin_u8,
                bgr=bgr_work,
                stroke_w=sw,
                enable_ocr=bool(tile_cfg.enable_ocr),
                is_dense_sheet=dense,
                min_wire_length=tile_cfg.min_wire_length,
                ctx=child_ctx,
            )
            update_scale(text_h=median_text_height(text.tokens))

        with child_ctx.stage("s3_components"):
            bg = s4_outlines.BackgroundLayer(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr_work, stroke_width=sw)
            comp = s3_components.extract_components_layer(
                bg,
                text,
                is_dense_sheet=dense,
                use_vision_model=bool(tile_cfg.use_vision_model),
                enable_local_ocr=bool(tile_cfg.enable_ocr),
                is_tiled_crop=True,
                seam_edges=tile_spec.seam_edges,
                ctx=child_ctx,
                get_detector_fn=get_detector_fn,
            )
            core_slice = _compute_tile_core_slice(tile_spec, R_eff, W_w, H_w, w, h)
            _, _, lx0, ly0, cw, ch = core_slice

            # Tile-local component-anchored OCR rescues + lightweight pre-wire type check
            # (full global RefDes/value association runs ONCE on the stitched sheet in s7_values).
            if tile_cfg.enable_ocr and comp.elements:
                circuit_els = [el for el in comp.elements if el.comp_type != "ext_port"]
                s3_components.reconcile_pre_wire_ocr_types(
                    bg,
                    text,
                    comp,
                    circuit_els,
                    is_dense_sheet=dense,
                    core_bbox_px=(lx0, ly0, lx0 + cw, ly0 + ch),
                    ctx=child_ctx,
                )

        # Strip single-hue colored annotations (magnetic grouping runs ONCE globally in s5_wires)
        wire_no_text_bin = s5_wires.strip_red_annotation_ink(text.no_text_binary, bg.orig_bgr, bg.stroke_width)

    return bg, text, comp, wire_no_text_bin, rs, dense, w, h, core_slice


def _perceive_multi_tile_worker(
    ctx: StageContext,
    tile_spec: TileSpec,
    tile_bgr: np.ndarray,
    *,
    R_eff: float,
    W_work: Optional[int],
    H_work: Optional[int],
    ocr_engine: Any,
    get_detector_fn: Optional[Callable[[], Any]],
    t0: float,
) -> TileResult:
    """Execute per-tile perception on one overlapping crop and assemble a core-sliced `TileResult`.

    Stage: Stage 0 (Tiling/Planning — Multi-Tile Worker).
    Inputs: Parent or child `ctx`, `tile_spec`, `tile_bgr` crop, scale `R_eff`, global `(W_work, H_work)`, `ocr_engine`, `get_detector_fn`, and `t0`.
    Outputs: `TileResult` containing detections, tokens, projected annotations, core `TileMasks`, and attached `_child_ctx`.
    """
    child_ctx = ctx if ctx.tile_spec is tile_spec else ctx.for_tile(tile_spec)
    W_w = int(W_work) if W_work is not None else max(1, int(round(tile_spec.x1 * R_eff)))
    H_w = int(H_work) if H_work is not None else max(1, int(round(tile_spec.y1 * R_eff)))

    bg, text, comp, wire_no_text_bin, rs, dense, w, h, core_slice = _run_multi_tile_stages(
        child_ctx,
        tile_spec,
        tile_bgr,
        R_eff=R_eff,
        W_w=W_w,
        H_w=H_w,
        ocr_engine=ocr_engine,
        get_detector_fn=get_detector_fn,
    )
    gx0, gy0, lx0, ly0, cw, ch = core_slice
    vres = comp.vision_res
    plus_marks_global, dotted_tracks_global = _project_tile_annotations_to_global(tile_spec, rs, comp, bg)
    masks = _extract_tile_core_masks(wire_no_text_bin, bg, gx0, gy0, lx0, ly0, cw, ch, w, h)

    tile_res = TileResult(
        idx=tile_spec.idx,
        tile_id=tile_spec.tile_id,
        is_ic_tile=tile_spec.is_ic_tile,
        elements=list(comp.elements),
        grounds=list(comp.grounds),
        external_ports=list(comp.external_ports),
        junctions=[Junction.from_tuple(jt, kind="dot", source="fused") for jt in comp.junction_tuples],
        crossings=[Junction.from_tuple(ct, kind="crossing", source="fused") for ct in comp.crossing_tuples],
        tokens=list(text.tokens),
        masks=masks,
        neural_outlines_used=bool(bg.neural_outlines_used),
        resize_scale=float(rs),
        dense=bool(dense),
        vision_detections=len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        vision_junctions=len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        vision_crossings=len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        plus_marks=plus_marks_global,
        plus_junctions_suppressed=int((comp.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
        dotted_pixels_masked=int(np.count_nonzero(bg.dotted_mask)),
        dotted_tracks=dotted_tracks_global,
        dotted_counts=dict(bg.counts_by_kind or {}),
        bg_healed=int(bg.healed_intersections),
        text_pixels_masked=int(np.count_nonzero(text.text_mask)),
        text_healed=int(text.healed_intersections),
        stroke_width=float(bg.stroke_width),
        vg_stroke_width=float(comp.vector_graph.avg_stroke_width),
        runtime_s=round(time.perf_counter() - t0, 2),
    )
    tile_res._child_ctx = child_ctx  # type: ignore[attr-defined]
    return tile_res


def perceive_tile(
    ctx: StageContext,
    tile_spec: TileSpec,
    tile_bgr: np.ndarray,
    *,
    is_tiled: bool = False,
    R_eff: float = 1.0,
    W_work: Optional[int] = None,
    H_work: Optional[int] = None,
    ocr_engine: Any = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> TileResult:
    """Execute perception stages `s1..s3` (+ tile `s4_outlines` probs) on one tile.

    Stage: Stage 0 (Tiling/Planning — Tile Perception Entrypoint).
    Inputs:
        ctx: `StageContext` for the sheet or tile.
        tile_spec: `TileSpec` defining crop bounds and core box in `orig_px`.
        tile_bgr: `(H, W, 3)` uint8 BGR image for the tile.
        is_tiled, R_eff, W_work, H_work, ocr_engine, get_detector_fn: Multi-tile scaling and worker handles.
    Outputs:
        Typed `TileResult` (attaching `_single_tile_bundle` for non-tiled passthrough).
    """
    t0 = time.perf_counter()
    if not is_tiled:
        return _perceive_single_tile(ctx, tile_spec, tile_bgr, get_detector_fn=get_detector_fn, t0=t0)
    return _perceive_multi_tile_worker(
        ctx,
        tile_spec,
        tile_bgr,
        R_eff=R_eff,
        W_work=W_work,
        H_work=H_work,
        ocr_engine=ocr_engine,
        get_detector_fn=get_detector_fn,
        t0=t0,
    )


def perceive_tiles(
    ctx: StageContext,
    plan: TilePlan,
    bgr: np.ndarray,
    *,
    max_workers: Optional[int] = None,
    get_detector_fn: Optional[Callable[[], Any]] = None,
) -> Tuple[List[TileResult], int, float]:
    """Execute perception across all planned tiles directly or via a bounded thread pool.

    Stage: Stage 0 (Tiling/Planning — Parallel Tile Perception Dispatcher).
    Inputs:
        ctx: Sheet `StageContext` (receives merged child timings, counts, warnings, and degradations).
        plan: `TilePlan` produced by `plan_tiles`.
        bgr: Full-sheet `(H, W, 3)` uint8 image in `orig_px`.
        max_workers, get_detector_fn: Optional worker concurrency cap and detector factory.
    Outputs:
        Tuple `(tile_results, n_workers_used, wall_time_s)`; mutates `ctx` with merged child telemetry.
    """
    t0 = time.perf_counter()
    if not plan.is_tiled:
        assert len(plan.tiles) == 1
        res = perceive_tile(
            ctx,
            plan.tiles[0],
            bgr,
            is_tiled=False,
            get_detector_fn=get_detector_fn,
        )
        return [res], 1, time.perf_counter() - t0

    cfg = ctx.config
    n_workers = (
        max_workers
        or int(cfg.tiled_workers or 0)
        or min(6, max(1, (os.cpu_count() or 2) // 2))
    )
    ocr_workers = _get_ocr_worker_engines(min(3, max(1, n_workers))) if cfg.enable_ocr else [None]

    R_eff = plan.resize_scale
    W_work = plan.work_w
    H_work = plan.work_h
    tile_crops: List[Optional[np.ndarray]] = [
        np.ascontiguousarray(bgr[ts.y0 : ts.y1, ts.x0 : ts.x1]) for ts in plan.tiles
    ]

    def _run_job(idx: int) -> TileResult:
        """Run multi-tile perception for tile index `idx` and immediately release its crop buffer.

        Stage: Stage 0 (Tiling/Planning — Worker Job Closure).
        Inputs: `idx` integer index into `plan.tiles` and `tile_crops`.
        Outputs: `TileResult` for `plan.tiles[idx]`; clears `tile_crops[idx]` in place.
        """
        ts = plan.tiles[idx]
        crop = tile_crops[idx]
        tile_crops[idx] = None  # Free crop ref immediately once handed to worker
        assert crop is not None
        return perceive_tile(
            ctx,
            ts,
            crop,
            is_tiled=True,
            R_eff=R_eff,
            W_work=W_work,
            H_work=H_work,
            ocr_engine=ocr_workers[ts.idx % len(ocr_workers)],
            get_detector_fn=get_detector_fn,
        )

    prev_cv_threads = cv2.getNumThreads()
    try:
        if n_workers > 1 and len(plan.tiles) > 1:
            cv2.setNumThreads(1)
            with ThreadPoolExecutor(max_workers=min(n_workers, len(plan.tiles))) as ex:
                results = list(ex.map(_run_job, range(len(plan.tiles))))
        else:
            results = [_run_job(i) for i in range(len(plan.tiles))]
    finally:
        cv2.setNumThreads(prev_cv_threads)

    for tr in results:
        child_ctx = getattr(tr, "_child_ctx", None)
        if child_ctx is not None and child_ctx is not ctx:
            ctx.merge_child(child_ctx)
            tr._child_ctx = None  # type: ignore[attr-defined]

    return results, int(n_workers), time.perf_counter() - t0


__all__ = [
    "_crop_core_mask",
    "perceive_tile",
    "perceive_tiles",
]
