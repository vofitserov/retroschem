"""Step C: tile selection, parallel tile-local tracing, aggregation and global net stitching."""

from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

from ...common.scale import propagate
from ..external_ports import ExternalPort
from ..graph_tracer import GraphTraceResult
from ..schema import AnnotatedTextToken, DetectedElement
from .common import StitchedGlobalTrace, TileTraceOutput, _is_large_sheet_global_rail
from .context import LargeSheetContext, plus_mark_junction_suppressor
from .stitching import stitch_tile_traces
from .tile_trace import trace_tile_local

_Rect = Tuple[int, int, int, int]
_DottedTrack = Tuple[str, float, float, float]


@dataclass
class TracingResult:
    """Everything Step C produces for projection and reporting."""

    tile_outputs: List[TileTraceOutput]
    stitched: StitchedGlobalTrace
    global_trace: GraphTraceResult
    external_ports: List[ExternalPort]
    dotted_tracks: List[_DottedTrack]
    repair_stats: Dict[str, int] = field(default_factory=dict)
    dotted_counts: Dict[str, int] = field(default_factory=dict)


@dataclass
class _TileBuckets:
    """Per-tile spatial assignment of global inputs, keyed by tile_id."""

    elements: Dict[str, List[DetectedElement]] = field(default_factory=lambda: defaultdict(list))
    junctions: Dict[str, List[Tuple[float, float, float]]] = field(default_factory=lambda: defaultdict(list))
    crossings: Dict[str, List[Tuple[float, float, float]]] = field(default_factory=lambda: defaultdict(list))
    plus_marks: Dict[str, List[Dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    tokens: Dict[str, List[AnnotatedTextToken]] = field(default_factory=lambda: defaultdict(list))
    flags: Dict[str, List[Dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))


def _rect_overlaps(a: _Rect, b: _Rect, pad: int = 0) -> bool:
    return not (
        a[2] + pad < b[0]
        or a[0] - pad > b[2]
        or a[3] + pad < b[1]
        or a[1] - pad > b[3]
    )


class _TileIndex:
    """O(1) (row, col) lookup of tile windows overlapping a box."""

    def __init__(self, tile_plan: Any, windows: List[Any]) -> None:
        self.plan = tile_plan
        self.win_by_rc: Dict[Tuple[int, int], Any] = {(tw.row, tw.col): tw for tw in windows}
        self.stride = max(1, int(round(tile_plan.tile_size * (1.0 - tile_plan.overlap))))

    def tiles_for_box(self, bx0: float, by0: float, bx1: float, by1: float) -> List[Any]:
        plan, stride = self.plan, self.stride
        c0 = max(0, int((bx0 - plan.tile_size) // stride))
        c1 = min(plan.cols - 1, int(bx1 // stride) + 1)
        r0 = max(0, int((by0 - plan.tile_size) // stride))
        r1 = min(plan.rows - 1, int(by1 // stride) + 1)
        out = []
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                tw = self.win_by_rc.get((r, c))
                if tw is not None and _rect_overlaps((tw.x0, tw.y0, tw.x1, tw.y1), (int(bx0), int(by0), int(bx1), int(by1)), pad=0):
                    out.append(tw)
        return out


def _circuit_bbox(ctx: LargeSheetContext) -> _Rect:
    """Bounding box of all elements padded by one tile (used to pick corridor tiles)."""
    els, ts = ctx.elements, ctx.tile_plan.tile_size
    if not els:
        return 0, 0, ctx.orig_w, ctx.orig_h
    return (
        max(0, min(el.bbox[0] for el in els) - ts),
        max(0, min(el.bbox[1] for el in els) - ts),
        min(ctx.orig_w, max(el.bbox[0] + el.bbox[2] for el in els) + ts),
        min(ctx.orig_h, max(el.bbox[1] + el.bbox[3] for el in els) + ts),
    )


def _tile_in_non_circuit_block(tw: Any, non_circuit_blocks: Any) -> bool:
    t_area = float(max(1, (tw.x1 - tw.x0) * (tw.y1 - tw.y0)))
    for bx0, by0, bx1, by1 in non_circuit_blocks:
        ix0, iy0 = max(tw.x0, bx0), max(tw.y0, by0)
        ix1, iy1 = min(tw.x1, bx1), min(tw.y1, by1)
        if ix1 > ix0 and iy1 > iy0:
            if ((ix1 - ix0) * (iy1 - iy0)) / t_area >= 0.60:
                return True
    return False


def _assign_to_tiles(ctx: LargeSheetContext, index: _TileIndex) -> _TileBuckets:
    """Spatially assign elements, junctions, crossings, '+' marks, tokens and flags to tiles."""
    b = _TileBuckets()
    for el in ctx.elements:
        ex, ey, ew, eh = el.bbox
        for tw in index.tiles_for_box(ex, ey, ex + ew, ey + eh):
            b.elements[tw.tile_id].append(el)

    for jx, jy, jc in ctx.yolo_junctions:
        for tw in index.tiles_for_box(jx, jy, jx, jy):
            if tw.x0 <= jx <= tw.x1 and tw.y0 <= jy <= tw.y1:
                b.junctions[tw.tile_id].append((jx, jy, jc))

    for cx_p, cy_p, cc in ctx.yolo_crossings:
        for tw in index.tiles_for_box(cx_p, cy_p, cx_p, cy_p):
            if tw.x0 <= cx_p <= tw.x1 and tw.y0 <= cy_p <= tw.y1:
                b.crossings[tw.tile_id].append((cx_p, cy_p, cc))

    for pm in ctx.plus_marks:
        px_m, py_m = float(pm["x"]), float(pm["y"])
        for tw in index.tiles_for_box(px_m - 12.0, py_m - 12.0, px_m + 12.0, py_m + 12.0):
            if tw.x0 - 16 <= px_m <= tw.x1 + 16 and tw.y0 - 16 <= py_m <= tw.y1 + 16:
                b.plus_marks[tw.tile_id].append(pm)

    for tok in ctx.ocr_tokens:
        tx, ty, tw_b, th_b = tok.bbox
        for tw in index.tiles_for_box(tx, ty, tx + tw_b, ty + th_b):
            b.tokens[tw.tile_id].append(tok)

    for nf in ctx.net_flags:
        fx, fy = float(nf["cx"]), float(nf["cy"])
        for tw in index.tiles_for_box(fx, fy, fx, fy):
            if tw.x0 <= fx <= tw.x1 and tw.y0 <= fy <= tw.y1:
                b.flags[tw.tile_id].append(nf)
    return b


def _select_trace_jobs(ctx: LargeSheetContext, windows: List[Any], buckets: _TileBuckets) -> List[Tuple[Any, bool]]:
    """Active circuit tiles plus non-blank inter-module corridor tiles, as (window, corridor_only)."""
    el_tile_rcs: Set[Tuple[int, int]] = set()
    for tw in windows:
        els_in_tw = buckets.elements.get(tw.tile_id, ())
        if els_in_tw and (
            getattr(tw, "active", True)
            or any(tw.core_x0 <= el.cx <= tw.core_x1 and tw.core_y0 <= el.cy <= tw.core_y1 for el in els_in_tw)
        ):
            el_tile_rcs.add((tw.row, tw.col))

    circ_box = _circuit_bbox(ctx)
    trace_jobs: List[Tuple[Any, bool]] = []
    for tw in windows:
        if (tw.row, tw.col) in el_tile_rcs:
            trace_jobs.append((tw, False))
            continue
        if float(getattr(tw, "ink_density", 0.0)) < 0.0015:
            continue
        if not _rect_overlaps((tw.x0, tw.y0, tw.x1, tw.y1), circ_box):
            continue
        has_adj_circuit = any(
            (tw.row + dr, tw.col + dc) in el_tile_rcs
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )
        if _tile_in_non_circuit_block(tw, ctx.non_circuit_blocks):
            continue
        if getattr(tw, "active", False) or has_adj_circuit:
            trace_jobs.append((tw, True))
    return trace_jobs


def _run_tile_traces(
    ctx: LargeSheetContext, trace_jobs: List[Tuple[Any, bool]], buckets: _TileBuckets
) -> List[TileTraceOutput]:
    vision_res = ctx.vision_res
    global_vis_ext_ports = (
        list(vision_res.ext_ports)
        if (vision_res is not None and hasattr(vision_res, "ext_ports"))
        else []
    )

    def _run_one_tile(job: Tuple[Any, bool]) -> TileTraceOutput:
        tw, is_corr = job
        crop = ctx.gray[tw.y0 : tw.y1, tw.x0 : tw.x1]
        return trace_tile_local(
            crop,
            tile_id=tw.tile_id,
            x0=tw.x0,
            y0=tw.y0,
            x1=tw.x1,
            y1=tw.y1,
            core_x0=tw.core_x0,
            core_y0=tw.core_y0,
            core_x1=tw.core_x1,
            core_y1=tw.core_y1,
            global_elements=buckets.elements.get(tw.tile_id, ()),
            global_junctions=buckets.junctions.get(tw.tile_id, ()),
            global_crossings=buckets.crossings.get(tw.tile_id, ()),
            global_ocr_tokens=buckets.tokens.get(tw.tile_id, ()),
            global_net_flags=buckets.flags.get(tw.tile_id, ()),
            opts=ctx.opts,
            corridor_only=is_corr,
            global_plus_marks=buckets.plus_marks.get(tw.tile_id, ()),
            global_vision_ext_ports=global_vis_ext_ports,
        )

    if not trace_jobs:
        return []
    if ctx.max_workers > 1 and len(trace_jobs) >= 4:
        with ThreadPoolExecutor(max_workers=min(ctx.max_workers, len(trace_jobs))) as pool:
            return list(pool.map(propagate(_run_one_tile), trace_jobs))
    return [_run_one_tile(job) for job in trace_jobs]


def _dedup_dotted_tracks(raw_tracks: List[_DottedTrack]) -> List[_DottedTrack]:
    """Keep up to 150 longest non-overlapping dotted tracks."""
    raw_tracks.sort(key=lambda t: abs(t[3] - t[2]), reverse=True)
    global_dotted_tracks: List[_DottedTrack] = []
    for orient_t, coord_t, s0_t, s1_t in raw_tracks:
        if len(global_dotted_tracks) >= 150:
            break
        lo_t, hi_t = min(s0_t, s1_t), max(s0_t, s1_t)
        dup_t = any(
            o2 == orient_t
            and abs(c2 - coord_t) <= 8.0
            and (min(hi_t, max(a2, b2)) - max(lo_t, min(a2, b2))) >= 0.5 * max(1.0, hi_t - lo_t)
            for o2, c2, a2, b2 in global_dotted_tracks
        )
        if not dup_t:
            global_dotted_tracks.append((orient_t, coord_t, lo_t, hi_t))
    return global_dotted_tracks


def _dedup_external_ports(raw_ports: List[ExternalPort]) -> List[ExternalPort]:
    """Spatially deduplicate ports (best confidence first) and make non-rail names unique."""
    global_ext_ports: List[ExternalPort] = []
    raw_ports.sort(key=lambda p: (-float(p.confidence), int(p.y // 32), int(p.x)))
    for p in raw_ports:
        if any(math.hypot(p.x - q.x, p.y - q.y) <= 24.0 for q in global_ext_ports):
            continue
        global_ext_ports.append(p)
    if global_ext_ports:
        p_counts: Dict[str, int] = defaultdict(int)
        for p in global_ext_ports:
            if not _is_large_sheet_global_rail(p.label_name, p.label_name.upper() in ("0", "GND", "EARTH")):
                p_counts[p.label_name.upper()] += 1
        p_seen: Dict[str, int] = defaultdict(int)
        for p in global_ext_ports:
            k_up = p.label_name.upper()
            if p_counts.get(k_up, 0) > 1:
                p_seen[k_up] += 1
                p.label_name = f"{p.label_name}_{p_seen[k_up]}"
    return global_ext_ports


def _merge_ext_port_flags(net_flags: List[Dict[str, Any]], ports: List[ExternalPort]) -> List[Dict[str, Any]]:
    """Replace non-ground net flags within 32px of an external port by the port's own flag."""
    ext_dicts = [p.to_net_flag_dict() for p in ports]
    merged_flags_ls: List[Dict[str, Any]] = []
    for nf in net_flags:
        nx, ny = float(nf["cx"]), float(nf["cy"])
        is_gnd_nf = bool(nf.get("is_ground"))
        if any((not is_gnd_nf) and math.hypot(nx - ed["cx"], ny - ed["cy"]) <= 32.0 for ed in ext_dicts):
            continue
        merged_flags_ls.append(nf)
    merged_flags_ls.extend(ext_dicts)
    return merged_flags_ls


def trace_and_stitch(ctx: LargeSheetContext) -> TracingResult:
    """Trace selected tiles in parallel and stitch them into one global connectivity graph."""
    windows = list(ctx.tile_plan.windows)
    index = _TileIndex(ctx.tile_plan, windows)
    buckets = _assign_to_tiles(ctx, index)
    trace_jobs = _select_trace_jobs(ctx, windows, buckets)
    tile_outputs = _run_tile_traces(ctx, trace_jobs, buckets)

    # Aggregate external ports, dotted tracks and repair stats across traced tiles
    raw_ext_ports: List[ExternalPort] = []
    raw_dotted_tracks: List[_DottedTrack] = []
    agg_repair_stats: Dict[str, int] = defaultdict(int)
    agg_dotted_counts: Dict[str, int] = defaultdict(int)
    for to in tile_outputs:
        raw_ext_ports.extend(to.external_ports)
        raw_dotted_tracks.extend(to.dotted_tracks)
        ctx.plus_junctions_suppressed += int(to.plus_junctions_suppressed)
        for k, v in (getattr(to.trace, "repair_stats", None) or {}).items():
            agg_repair_stats[k] += int(v)
        for k, v in (getattr(to.trace, "dotted_counts", None) or {}).items():
            agg_dotted_counts[k] += int(v)

    dotted_tracks = _dedup_dotted_tracks(raw_dotted_tracks)
    ext_ports = _dedup_external_ports(raw_ext_ports)
    if ext_ports:
        ctx.net_flags = _merge_ext_port_flags(ctx.net_flags, ext_ports)

    stitched = stitch_tile_traces(
        tile_outputs=tile_outputs,
        global_elements=ctx.elements,
        net_flags=ctx.net_flags,
    )
    global_trace = stitched.trace

    # Suppress any remaining stitched junctions/crossings sitting on capacitor '+' marks
    suppress = plus_mark_junction_suppressor()
    if ctx.plus_marks and suppress is not None:
        gj_filt, gc_filt, sup_st = suppress(
            ctx.plus_marks,
            junctions=global_trace.traced_junctions,
            crossings=global_trace.traced_crossings,
        )
        global_trace.traced_junctions = gj_filt
        global_trace.traced_crossings = gc_filt
        ctx.plus_junctions_suppressed += int(sup_st)

    return TracingResult(
        tile_outputs=tile_outputs,
        stitched=stitched,
        global_trace=global_trace,
        external_ports=ext_ports,
        dotted_tracks=dotted_tracks,
        repair_stats=agg_repair_stats,
        dotted_counts=agg_dotted_counts,
    )
