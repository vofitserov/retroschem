"""Unified tiled-layered extraction pipeline for large schematics (> LARGE_SHEET_MIN_PX).

Runs the EXACT SAME 5-stage layered decomposition (`layers.py`) used for single-tile
schematics across symbol-calibrated overlapping tiles + dedicated whole-IC tiles,
then stitches components, wires, junctions, labels, and OCR seamlessly across keep-core seams.

Per sheet:
  1. Tile plan (`vision_model.tiler.estimate_symbol_scale_and_plan_tiles`, ink-gated)
     + fast coarse YOLOv11n-Pose pre-scan (`detect_large_schematic_tiled`) to:
       a) identify non-circuit legend/package blocks up front so 0-component non-circuit
          tiles can be skipped;
       b) merge split collinear ICs/op-amps (`merge_collinear_ic_detections`) and carve out
          dedicated whole-IC tile windows + disjoint rectangular keep-cores so NO IC or
          op-amp is ever chopped in half by a tile seam.
  2. ONE sheet-level working resize R and grid scale S (so every tile projects with the
     same affine map px -> 16-unit schematic grid and composes by pure grid translation).
  3. Every active regular tile and dedicated IC tile runs `layers.py` (Layers 1-4 + core
     local OCR rescues) concurrently in an in-process `ThreadPoolExecutor` (sharing the
     thread-safe ONNX detector + 3-worker `SchematicOCREngine` pool, with `cv2.setNumThreads(1)`
     to avoid CPU oversubscription and `is_tiled_crop=True` + `seam_edges` to skip redundant
     inner YOLO sub-tiling and bogus interior-seam port OCR).
  4. Exact geometric partition stitch in sheet schematic coordinates:
       - Dedicated IC tiles own their disjoint `ic_core_rects`; regular tiles own
         `core_rect \\ union(ic_core_rects)`.
       - Wires are clipped with exact 1D interval subtraction, emitting opposing cut-ends
         along both regular seams and IC-core edges; cut-ends pair across every boundary,
         unmatched tips near seams heal onto nearby wires/pins, overlapping cross-seam
         components deduplicate cleanly, strict connectivity pruning removes any dead
         stubs, and clean degree>=3 junctions are rebuilt.
  5. Sheet-level OCR association (`ocr.large_sheet.annotate_large_sheet_elements`) runs
     globally across stitched components and deduplicated tokens (plus downscaled interior
     OCR for giant shaded ICs >=350px), followed by 5-stage `meta["layers"]` catalog parity,
     compact `vector_svg`, module clustering, and diagnostic previews.
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..models import (
    CVOptions,
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)

logger = logging.getLogger(__name__)

GRID = 16
OFFSET = 48.0  # schematic offset (same as layers.extract_line_layer)
TILE_MIN_PX = int(os.environ.get("RETROSCHEM_TILED_MIN", "1024"))
TILE_MAX_PX = int(os.environ.get("RETROSCHEM_TILED_MAX", "1344"))
OVERLAP = 0.28
JOIN_TOL = 32  # schematic units (2 grid steps): max along-boundary offset to pair cut wire ends of two tiles
HEAL_TOL = 32  # schematic units: max dangling-tip -> pin gap healed near core boundaries
NEAR_TOL = 64  # schematic units: second-chance reach of an unpaired cut end to another tile's wire end / a pin

_AUTO_NET_NAME = re.compile(r"^(PIN_|EXT_|NET\d|N\d{3,}$)", re.I)
_MODEL_FROM_PART_TYPES = frozenset(
    {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"}
)

SEAM_KEEP = os.environ.get("RETROSCHEM_TILED_SEAM_KEEP", "1") == "1"
SHEET_OCR_MODE = os.environ.get("RETROSCHEM_TILED_OCR", "full").strip().lower()  # full | fill | off
ENFORCE_CONNECTED = os.environ.get("RETROSCHEM_TILED_ENFORCE", "1") == "1"
NEAR_JOIN = os.environ.get("RETROSCHEM_TILED_NEARJOIN", "1") == "1"
UNIQ_AUTO_LABELS = os.environ.get("RETROSCHEM_TILED_UNIQ", "1") == "1"


def _snap(v: float) -> int:
    return int(round(v / GRID) * GRID)


@dataclass
class _TileJob:
    idx: int
    tile_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    core_px: Tuple[int, int, int, int]
    is_ic_tile: bool
    seam_margins_px: Optional[Tuple[int, int, int, int]]
    seam_edges: Tuple[bool, bool, bool, bool]
    tile_bgr: np.ndarray


# --------------------------------------------------------------------------- per-tile worker
def _auto_grid_scale(comp_layer: Any, w: int) -> float:
    """Same formula as layers.extract_line_layer (so `grid_scale_mult` can pin grid_scale to S)."""
    spans = [
        max(el.bbox[2], el.bbox[3])
        for el in comp_layer.elements
        if el.comp_type in ("res", "varres", "ind", "npn", "pnp", "voltage")
    ]
    if spans:
        return float(np.clip(80.0 / max(24.0, float(np.median(spans))), 0.75, 2.2))
    return float(np.clip(800.0 / max(320.0, float(w)), 0.75, 2.0))


def _run_one_tile(
    job: _TileJob,
    R: float,
    S: float,
    tile_opts: CVOptions,
    *,
    ocr_engine: Any,
    skip_global_assign: bool,
) -> Dict[str, Any]:
    from ..common.scale import context_stroke_width, median_text_height, update_scale, use_scale
    from ..cv_pipeline import _preprocess_vintage_image
    from ..ocr.engine import use_ocr_engine
    from . import layers as L

    t0 = time.perf_counter()
    tile_bgr = job.tile_bgr
    with use_scale(), use_ocr_engine(ocr_engine):
        gray, binary, rs, skew, dense = _preprocess_vintage_image(tile_bgr, tile_opts, scale_override=R)
        h, w = binary.shape
        bgr_work = None
        if abs(skew) < 0.05:
            if tile_bgr.shape[:2] == binary.shape[:2]:
                bgr_work = tile_bgr
            else:
                interp = cv2.INTER_CUBIC if rs > 1.0 else cv2.INTER_AREA
                bgr_work = cv2.resize(tile_bgr, (w, h), interpolation=interp)
        update_scale(stroke_w=context_stroke_width(binary))
        bg = L.extract_background_layer(gray, binary, bgr=bgr_work)
        text = L.extract_text_layer(
            bg,
            enable_ocr=bool(tile_opts.enable_ocr),
            is_dense_sheet=dense,
            min_wire_length=tile_opts.min_wire_length,
        )
        update_scale(text_h=median_text_height(text.tokens))
        comp = L.extract_components_layer(
            bg,
            text,
            is_dense_sheet=dense,
            use_vision_model=bool(tile_opts.use_vision_model),
            enable_local_ocr=bool(tile_opts.enable_ocr),
            is_tiled_crop=True,
            seam_edges=job.seam_edges,
        )
        auto = _auto_grid_scale(comp, w)
        RS = R * S
        Tx_tile, Ty_tile = _snap(job.x0 * RS), _snap(job.y0 * RS)
        line = L.extract_line_layer(
            bg,
            text,
            comp,
            resize_scale=rs,
            grid_scale_mult=S / auto,
            seam_margins_px=job.seam_margins_px,
            grid_phase_offset=(float(job.x0 * RS - Tx_tile), float(job.y0 * RS - Ty_tile)),
        )
        cx0_l = max(0, int(round((job.core_px[0] - job.x0) * rs)))
        cy0_l = max(0, int(round((job.core_px[1] - job.y0) * rs)))
        cx1_l = min(w, int(round((job.core_px[2] - job.x0) * rs)))
        cy1_l = min(h, int(round((job.core_px[3] - job.y0) * rs)))
        comps, labels, notes, _stats = L.label_circuit_from_layers(
            bg,
            text,
            comp,
            line,
            enable_ocr=bool(tile_opts.enable_ocr),
            is_dense_sheet=dense,
            core_bbox_px=(cx0_l, cy0_l, cx1_l, cy1_l),
            skip_global_assign=skip_global_assign,
        )

    vres = comp.vision_res
    plus_marks_global = []
    for pm in comp.plus_marks or ():
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            gp = dict(pm)
            gp["x"] = round(job.x0 + float(pm["x"]) / rs, 1)
            gp["y"] = round(job.y0 + float(pm["y"]) / rs, 1)
            plus_marks_global.append(gp)

    dotted_tracks_global = []
    for orient, coord, s0, s1 in bg.dotted_tracks or ():
        if orient == "H":
            dotted_tracks_global.append(("H", job.y0 + float(coord) / rs, job.x0 + float(s0) / rs, job.x0 + float(s1) / rs))
        else:
            dotted_tracks_global.append(("V", job.x0 + float(coord) / rs, job.y0 + float(s0) / rs, job.y0 + float(s1) / rs))

    return {
        "idx": job.idx,
        "tile_id": job.tile_id,
        "is_ic_tile": job.is_ic_tile,
        "components": comps,
        "wires": [(int(x.x1), int(x.y1), int(x.x2), int(x.y2)) for x in line.wires],
        "junctions": [(int(j.x), int(j.y)) for j in line.junctions],
        "labels": labels,
        "notes": notes,
        "tokens": text.tokens,
        "grid_scale": float(line.grid_scale),
        "resize_scale": float(rs),
        "dense": bool(dense),
        "vision_detections": len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        "vision_junctions": len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        "vision_crossings": len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        "external_ports": len(comp.external_ports),
        "ground_count": len(comp.grounds),
        "plus_marks": plus_marks_global,
        "plus_junctions_suppressed": int((comp.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
        "dotted_pixels_masked": int(np.count_nonzero(bg.dotted_mask)),
        "dotted_tracks": dotted_tracks_global,
        "dotted_counts": dict(bg.counts_by_kind or {}),
        "bg_healed": int(bg.healed_intersections),
        "text_pixels_masked": int(np.count_nonzero(text.text_mask)),
        "text_healed": int(text.healed_intersections),
        "traced_crossings": len(line.trace_result.traced_crossings),
        "stroke_width": float(bg.stroke_width),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- tiling & IC carve-out
def _partition(starts: Sequence[int], size: int, total: int) -> List[Tuple[int, int]]:
    """Exact core partition [c0, c1) per start: cuts at the middle of each overlap band."""
    out = []
    for i, s in enumerate(starts):
        c0 = 0 if i == 0 else (min(total, starts[i - 1] + size) + s) // 2
        c1 = total if i == len(starts) - 1 else (min(total, s + size) + starts[i + 1]) // 2
        out.append((c0, c1))
    return out


def _sheet_resize(bgr: np.ndarray, windows: Sequence[Any], tile: int, est_sym_px: float) -> Tuple[float, float]:
    """Sheet-level working resize: keep native R=1.0 whenever symbols are already >=34px;
    only upscale low-DPI dense sheets whose symbols are tiny (<34px)."""
    if est_sym_px >= 34.0 or tile >= 1500:
        return 1.0, 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = (cv2.Canny(gray, 60, 160) > 0).astype(np.uint8)
    ii = cv2.integral(edges)
    dens = []
    for win in windows:
        a = (win.x1 - win.x0) * (win.y1 - win.y0)
        s = ii[win.y1, win.x1] - ii[win.y0, win.x1] - ii[win.y1, win.x0] + ii[win.y0, win.x0]
        dens.append(float(s) / max(1, a))
    frac = float(np.mean([d > 0.105 for d in dens])) if dens else 0.0
    R = min(1.85, 1850.0 / tile) if (frac > 0.5 and tile < 1500) else 1.0
    return R, frac


def _merge_disjoint_rects(rects: Sequence[Tuple[int, int, int, int]], pad_merge: int = 24) -> List[Tuple[int, int, int, int]]:
    """Iteratively merge overlapping or nearly touching (<= pad_merge) rects until pairwise disjoint."""
    cur = list(rects)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        nxt: List[Tuple[int, int, int, int]] = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            x0, y0, x1, y1 = cur[i]
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                ox0, oy0, ox1, oy1 = cur[j]
                if x0 - pad_merge <= ox1 and ox0 - pad_merge <= x1 and y0 - pad_merge <= oy1 and oy0 - pad_merge <= y1:
                    x0, y0 = min(x0, ox0), min(y0, oy0)
                    x1, y1 = max(x1, ox1), max(y1, oy1)
                    used[j] = True
                    changed = True
            nxt.append((x0, y0, x1, y1))
        cur = nxt
    return cur


def _plan_dedicated_ic_cores(
    coarse_vr: Any,
    coarse_ncb: Sequence[Tuple[int, int, int, int]],
    inner_bx_px: Sequence[int],
    inner_by_px: Sequence[int],
    tile_size: int,
    est_sym: float,
    W: int,
    H: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Find merged IC/op-amp detections that cross an internal grid core cut or are
    oversized (>= 45% of tile_size) and return pairwise-disjoint pixel core rects
    so each such IC is processed whole inside one dedicated IC tile.
    """
    if coarse_vr is None:
        return []
    from ..vision_model.tiler import merge_collinear_ic_detections

    raw_ics = [
        d
        for d in (getattr(coarse_vr, "detections", None) or ())
        if d.comp_type in ("ic", "opamp")
        and float(d.confidence) >= 0.55
        and not any(x0 <= d.cx <= x1 and y0 <= d.cy <= y1 for x0, y0, x1, y1 in coarse_ncb)
    ]
    if not raw_ics:
        return []

    merged = merge_collinear_ic_detections(raw_ics, 0, 0)
    # Also ensure every IC has at least one nearby non-IC circuit component so isolated
    # left-margin 3D package drawings never spawn dedicated IC tiles.
    other_pts = [
        (float(d.cx), float(d.cy))
        for d in (getattr(coarse_vr, "detections", None) or ())
        if d.comp_type not in ("ic", "opamp", "ext_port")
        and float(d.confidence) >= 0.35
        and not any(x0 <= d.cx <= x1 and y0 <= d.cy <= y1 for x0, y0, x1, y1 in coarse_ncb)
    ]

    cpad = max(56, int(round(0.75 * max(40.0, est_sym))))
    seam_guard = max(48, int(round(0.65 * max(40.0, est_sym))))
    raw_cores: List[Tuple[int, int, int, int]] = []
    for d in merged:
        bx, by, bw, bh = d.bbox
        ix0, iy0, ix1, iy1 = bx, by, bx + bw, by + bh
        if other_pts:
            near_r = max(480.0, 4.5 * max(bw, bh, est_sym))
            if not any(abs(ox - d.cx) <= near_r and abs(oy - d.cy) <= near_r for ox, oy in other_pts):
                continue
        crosses_x = any(ix0 - seam_guard < b < ix1 + seam_guard for b in inner_bx_px)
        crosses_y = any(iy0 - seam_guard < b < iy1 + seam_guard for b in inner_by_px)
        is_large = max(bw, bh) >= int(round(0.45 * tile_size))
        if crosses_x or crosses_y or is_large:
            raw_cores.append((max(0, ix0 - cpad), max(0, iy0 - cpad), min(W, ix1 + cpad), min(H, iy1 + cpad)))

    if not raw_cores:
        return []
    return _merge_disjoint_rects(raw_cores, pad_merge=max(32, int(round(0.5 * est_sym))))


# --------------------------------------------------------------------------- stitching helpers
def _in_half_open(v: float, lo: float, hi: float, last: bool) -> bool:
    return lo <= v < hi or (last and v == hi)


def _pt_in_rect(x: float, y: float, r: Tuple[int, int, int, int], max_x: int, max_y: int) -> bool:
    return _in_half_open(x, r[0], r[2], r[2] >= max_x) and _in_half_open(y, r[1], r[3], r[3] >= max_y)


def _clip_wire(
    w: Tuple[int, int, int, int], rect: Tuple[int, int, int, int], last_x: bool, last_y: bool
) -> Optional[Tuple[Tuple[int, int, int, int], List[Tuple[str, int, int, int]]]]:
    """Clip to core rect (X0, Y0, X1, Y1). Returns the clipped wire and its cut ends as
    (axis, boundary, along, side) where side=0 means this tile lies AFTER boundary and
    side=1 means this tile lies BEFORE boundary."""
    X0, Y0, X1, Y1 = rect
    x1, y1, x2, y2 = w
    cuts: List[Tuple[str, int, int, int]] = []
    if y1 == y2 and x1 != x2:
        if not _in_half_open(y1, Y0, Y1, last_y):
            return None
        lo, hi = min(x1, x2), max(x1, x2)
        clo, chi = max(lo, X0), min(hi, X1)
        if chi <= clo:
            return None
        if lo < X0:
            cuts.append(("x", X0, y1, 0))
        if hi > X1:
            cuts.append(("x", X1, y1, 1))
        return (clo, y1, chi, y1), cuts
    if x1 == x2 and y1 != y2:
        if not _in_half_open(x1, X0, X1, last_x):
            return None
        lo, hi = min(y1, y2), max(y1, y2)
        clo, chi = max(lo, Y0), min(hi, Y1)
        if chi <= clo:
            return None
        if lo < Y0:
            cuts.append(("y", Y0, x1, 0))
        if hi > Y1:
            cuts.append(("y", Y1, x1, 1))
        return (x1, clo, x1, chi), cuts
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if _in_half_open(mx, X0, X1, last_x) and _in_half_open(my, Y0, Y1, last_y):
        return w, []
    return None


def _clip_wire_excluding(
    w: Tuple[int, int, int, int],
    rect: Tuple[int, int, int, int],
    last_x: bool,
    last_y: bool,
    excl_rects: Sequence[Tuple[int, int, int, int]],
    sheet_x_max: int,
    sheet_y_max: int,
) -> List[Tuple[Tuple[int, int, int, int], List[Tuple[str, int, int, int]]]]:
    """Clip `w` to `rect \\ union(excl_rects)`, returning surviving pieces + exact cut-ends."""
    base = _clip_wire(w, rect, last_x, last_y)
    if base is None:
        return []
    if not excl_rects:
        return [base]
    cw, base_cuts = base
    x1, y1, x2, y2 = cw

    if y1 == y2 and x1 != x2:
        y = y1
        lo, hi = min(x1, x2), max(x1, x2)
        has_lo_cut = any(c[0] == "x" and c[1] == lo and c[3] == 0 for c in base_cuts)
        has_hi_cut = any(c[0] == "x" and c[1] == hi and c[3] == 1 for c in base_cuts)
        holes = sorted(
            (r[0], r[2])
            for r in excl_rects
            if _in_half_open(y, r[1], r[3], r[3] >= sheet_y_max) and r[0] < hi and r[2] > lo
        )
        if not holes:
            return [base]
        out: List[Tuple[Tuple[int, int, int, int], List[Tuple[str, int, int, int]]]] = []
        cur = lo
        cur_from_hole = False
        for a, b in holes:
            if a > cur:
                cuts: List[Tuple[str, int, int, int]] = []
                if cur_from_hole:
                    cuts.append(("x", cur, y, 0))
                elif cur == lo and has_lo_cut:
                    cuts.append(("x", lo, y, 0))
                cuts.append(("x", a, y, 1))
                out.append(((cur, y, a, y), cuts))
            if b > cur:
                cur = b
                cur_from_hole = True
        if cur < hi:
            cuts = []
            if cur_from_hole:
                cuts.append(("x", cur, y, 0))
            elif cur == lo and has_lo_cut:
                cuts.append(("x", lo, y, 0))
            if has_hi_cut:
                cuts.append(("x", hi, y, 1))
            out.append(((cur, y, hi, y), cuts))
        return out

    if x1 == x2 and y1 != y2:
        x = x1
        lo, hi = min(y1, y2), max(y1, y2)
        has_lo_cut = any(c[0] == "y" and c[1] == lo and c[3] == 0 for c in base_cuts)
        has_hi_cut = any(c[0] == "y" and c[1] == hi and c[3] == 1 for c in base_cuts)
        holes = sorted(
            (r[1], r[3])
            for r in excl_rects
            if _in_half_open(x, r[0], r[2], r[2] >= sheet_x_max) and r[1] < hi and r[3] > lo
        )
        if not holes:
            return [base]
        out = []
        cur = lo
        cur_from_hole = False
        for a, b in holes:
            if a > cur:
                cuts = []
                if cur_from_hole:
                    cuts.append(("y", cur, x, 0))
                elif cur == lo and has_lo_cut:
                    cuts.append(("y", lo, x, 0))
                cuts.append(("y", a, x, 1))
                out.append(((x, cur, x, a), cuts))
            if b > cur:
                cur = b
                cur_from_hole = True
        if cur < hi:
            cuts = []
            if cur_from_hole:
                cuts.append(("y", cur, x, 0))
            elif cur == lo and has_lo_cut:
                cuts.append(("y", lo, x, 0))
            if has_hi_cut:
                cuts.append(("y", hi, x, 1))
            out.append(((x, cur, x, hi), cuts))
        return out

    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if any(_pt_in_rect(mx, my, r, sheet_x_max, sheet_y_max) for r in excl_rects):
        return []
    return [base]


def _dedupe_cross_seam_components(
    components: List[ComponentModel],
    comp_owner_tile: List[int],
    comp_is_ic_tile: List[bool],
) -> List[ComponentModel]:
    """Drop duplicate components emitted by adjacent tiles when a wide symbol's center
    shifts slightly across a core boundary (preferring IC-tile, more pins, higher conf)."""
    if len(components) < 2:
        return components
    from ..vision_model.fusion import TYPE_FAMILY

    order = sorted(
        range(len(components)),
        key=lambda i: (
            1 if comp_is_ic_tile[i] else 0,
            len(components[i].custom_pins or ()),
            float(components[i].confidence or 0.0),
        ),
        reverse=True,
    )
    cell = 128
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        c = components[i]
        sb = c.source_bbox
        if not sb or len(sb) != 4:
            kept_indices.append(i)
            continue
        bx, by, bw, bh = int(sb[0]), int(sb[1]), int(sb[2]), int(sb[3])
        area_i = float(max(1, bw * bh))
        fam_i = TYPE_FAMILY.get(c.type, c.type)
        ti = comp_owner_tile[i]
        dup = False
        for gy in range(by // cell - 1, (by + bh) // cell + 2):
            for gx in range(bx // cell - 1, (bx + bw) // cell + 2):
                for j in grid.get((gx, gy), ()):
                    if comp_owner_tile[j] == ti:
                        continue
                    oc = components[j]
                    osb = oc.source_bbox
                    if not osb or len(osb) != 4:
                        continue
                    ox, oy, ow, oh = int(osb[0]), int(osb[1]), int(osb[2]), int(osb[3])
                    ix0, iy0 = max(bx, ox), max(by, oy)
                    ix1, iy1 = min(bx + bw, ox + ow), min(by + bh, oy + oh)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    area_j = float(max(1, ow * oh))
                    iou = inter / max(1.0, area_i + area_j - inter)
                    cov = inter / max(1.0, min(area_i, area_j))
                    fam_j = TYPE_FAMILY.get(oc.type, oc.type)
                    if fam_i == fam_j and (iou >= 0.42 or cov >= 0.68):
                        dup = True
                        break
                    if fam_i != fam_j and iou >= 0.65:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            for gy in range(by // cell, (by + bh) // cell + 1):
                for gx in range(bx // cell, (bx + bw) // cell + 1):
                    grid[(gx, gy)].append(i)
    kept_indices.sort()
    return [components[i] for i in kept_indices]


def _pin_points(comps: Sequence[ComponentModel]) -> List[Tuple[int, int]]:
    from ..vintage_library import get_component_world_pins

    pts = []
    for c in comps:
        try:
            for p in get_component_world_pins(c):
                if p.get("connected") is False:
                    continue
                pts.append((int(p["x"]), int(p["y"])))
        except Exception:
            logger.warning(
                "tiled_layered._pin_points: failed to get world pins for %s",
                getattr(c, "id", c),
                exc_info=True,
            )
            continue
    return pts


class _SeamWireGuard:
    """Spatial conflict guard for seam wire stitching backed by ``_GridWireIndex``.

    Computes current wire/pin/junction/label net connected components and checks
    candidate straight or L-shaped seam bridges against foreign-net wires,
    foreign pins/junctions/labels, 2-pin component bodies, and IC/op-amp interior
    obstacle boxes before any segment is appended.
    """

    def __init__(
        self,
        wires: Sequence[Tuple[int, int, int, int]],
        comps: Sequence[ComponentModel],
        junctions: Sequence[Tuple[int, int]] = (),
        labels: Sequence[Tuple[int, int]] = (),
    ) -> None:
        from ..vintage_library import get_component_world_pins
        from .graph_tracer import _GridWireIndex, _get_ic_world_boxes

        self._parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._group_members: Dict[Tuple[int, int], Set[str]] = {}
        self._groups_ready: bool = False

        # 1. Union connected wire endpoints and index H/V spans for point-on-wire unioning
        horiz_by_y: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)
        vert_by_x: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)
        wire_endpoints: Set[Tuple[int, int]] = set()
        for x1, y1, x2, y2 in wires:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            if p1 == p2:
                continue
            self._union_pts(p1, p2)
            wire_endpoints.add(p1)
            wire_endpoints.add(p2)
            if p1[1] == p2[1]:
                lo, hi = (p1[0], p2[0]) if p1[0] <= p2[0] else (p2[0], p1[0])
                horiz_by_y[p1[1]].append((lo, hi, p1))
            elif p1[0] == p2[0]:
                lo, hi = (p1[1], p2[1]) if p1[1] <= p2[1] else (p2[1], p1[1])
                vert_by_x[p1[0]].append((lo, hi, p1))

        # 2. Collect component pins & 2-pin body spans
        pin_pts: List[Tuple[int, int]] = []
        h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for comp in comps:
            try:
                wpins = get_component_world_pins(comp)
            except Exception:
                logger.warning(
                    "tiled_layered._SeamWireGuard: failed to get world pins for %s",
                    getattr(comp, "id", comp),
                    exc_info=True,
                )
                continue
            if len(wpins) == 2 or (comp.type in ("ind", "ind_tapped") and len(wpins) >= 2):
                p1_w = next((p for p in wpins if str(p.get("name")) == "1"), wpins[0])
                p2_w = next((p for p in wpins if str(p.get("name")) == "2"), wpins[1])
                px1, py1 = int(p1_w["x"]), int(p1_w["y"])
                px2, py2 = int(p2_w["x"]), int(p2_w["y"])
                if py1 == py2 and abs(px2 - px1) > 4:
                    h_bodies_by_y[py1].append((min(px1, px2), max(px1, px2)))
                elif px1 == px2 and abs(py2 - py1) > 4:
                    v_bodies_by_x[px1].append((min(py1, py2), max(py1, py2)))
            for p in wpins:
                if p.get("connected") is False:
                    continue
                pt = (int(p["x"]), int(p["y"]))
                pin_pts.append(pt)
                self._ensure(pt)

        junc_pts = [(int(x), int(y)) for x, y in junctions]
        lbl_pts = [(int(x), int(y)) for x, y in labels]
        for pt in junc_pts:
            self._ensure(pt)
        for pt in lbl_pts:
            self._ensure(pt)

        # 3. Union every special point with any H/V wire it lies on (tol=2, matching extract_topology)
        special_pts: Set[Tuple[int, int]] = wire_endpoints | set(pin_pts) | set(junc_pts) | set(lbl_pts)
        for pt in special_pts:
            px, py = pt
            for yy in (py - 2, py - 1, py, py + 1, py + 2):
                for lo, hi, wp1 in horiz_by_y.get(yy, ()):
                    if lo - 2 <= px <= hi + 2:
                        self._union_pts(pt, wp1)
            for xx in (px - 2, px - 1, px, px + 1, px + 2):
                for lo, hi, wp1 in vert_by_x.get(xx, ()):
                    if lo - 2 <= py <= hi + 2:
                        self._union_pts(pt, wp1)

        # 4. Snapshot initial net ids and populate _GridWireIndex
        for pt in list(self._parent.keys()):
            r = self._find(pt)
            self._group_members.setdefault(r, {self._net_id(r)})
        self._groups_ready = True

        pins_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        pins_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for pt in set(pin_pts) | set(junc_pts) | set(lbl_pts):
            net_s = self._net_id(self._find(pt))
            pins_by_y[pt[1]].append((pt[0], net_s))
            pins_by_x[pt[0]].append((pt[1], net_s))

        ic_world_boxes = _get_ic_world_boxes(comps)
        self.wire_idx = _GridWireIndex(
            pins_by_y=pins_by_y,
            pins_by_x=pins_by_x,
            ic_world_boxes=ic_world_boxes,
            h_bodies_by_y=h_bodies_by_y,
            v_bodies_by_x=v_bodies_by_x,
        )
        for x1, y1, x2, y2 in wires:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            if p1 == p2 or (p1[0] != p2[0] and p1[1] != p2[1]):
                continue
            net_s = self._net_id(self._find(p1))
            self.wire_idx.index_existing(p1[0], p1[1], p2[0], p2[1], net_s)

    @staticmethod
    def _net_id(root: Tuple[int, int]) -> str:
        return f"S{root[0]}_{root[1]}"

    def _ensure(self, pt: Tuple[int, int]) -> None:
        if pt not in self._parent:
            self._parent[pt] = pt

    def _find(self, pt: Tuple[int, int]) -> Tuple[int, int]:
        self._ensure(pt)
        root = pt
        while self._parent[root] != root:
            root = self._parent[root]
        cur = pt
        while self._parent[cur] != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def _union_pts(self, a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
        ra, rb = self._find(a), self._find(b)
        if ra == rb:
            return ra
        if rb < ra:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._groups_ready:
            ma = self._group_members.get(ra, {self._net_id(ra)})
            mb = self._group_members.pop(rb, {self._net_id(rb)})
            self._group_members[ra] = ma | mb
        return ra

    def try_bridge(
        self,
        p: Tuple[int, int],
        q: Tuple[int, int],
        *,
        prefer_hv: bool = True,
    ) -> Optional[List[Tuple[int, int, int, int]]]:
        """Try direct or L-shaped (`H->V` and `V->H`) orthogonal bridge from `p` to `q`.

        Returns accepted segments (already registered in the index) or `None` if every
        candidate path would short across a foreign net or intrude into an IC/component body.
        """
        px, py = int(p[0]), int(p[1])
        qx, qy = int(q[0]), int(q[1])
        if px == qx and py == qy:
            return None
        if px == qx or py == qy:
            candidate_paths: List[List[Tuple[int, int, int, int]]] = [[(px, py, qx, qy)]]
        else:
            hv = [(px, py, qx, py), (qx, py, qx, qy)]
            vh = [(px, py, px, qy), (px, qy, qx, qy)]
            candidate_paths = [hv, vh] if prefer_hv else [vh, hv]

        rp, rq = self._find((px, py)), self._find((qx, qy))
        net_p = self._net_id(rp)
        allowed = self._group_members.get(rp, {net_p}) | self._group_members.get(rq, {self._net_id(rq)})

        for segs in candidate_paths:
            if any(
                self.wire_idx.conflicts(sx1, sy1, sx2, sy2, net_p, allowed_nets=allowed)
                for sx1, sy1, sx2, sy2 in segs
            ):
                continue
            new_root = self._union_pts((px, py), (qx, qy))
            self._group_members.setdefault(new_root, {self._net_id(new_root)}).add(net_p)
            for sx1, sy1, sx2, sy2 in segs:
                self.wire_idx.index_existing(sx1, sy1, sx2, sy2, net_p)
            return segs
        return None


def _heal_dangling_tips(
    wires: List[Tuple[int, int, int, int]],
    comps: Sequence[ComponentModel],
    junctions: Sequence[Tuple[int, int]],
    labels: Sequence[Tuple[int, int]],
    bounds_x: Sequence[int],
    bounds_y: Sequence[int],
    band: float,
) -> int:
    """Dangling wire tips within `band` of an internal core boundary are joined to the
    nearest kept pin within HEAL_TOL (trying both L-elbows, skipping any foreign-net short
    or IC/component body crossing)."""
    pins = _pin_points(comps)
    pin_set = set(pins)
    ep_count: Dict[Tuple[int, int], int] = defaultdict(int)
    horiz: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    vert: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2 in wires:
        ep_count[(x1, y1)] += 1
        ep_count[(x2, y2)] += 1
        if y1 == y2:
            horiz[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            vert[x1].append((min(y1, y2), max(y1, y2)))
    special = pin_set | set(junctions) | set(labels)

    def on_other_wire(px: int, py: int) -> bool:
        for yy in range(py - 2, py + 3):
            for lo, hi in horiz.get(yy, ()):
                if lo + 2 < px < hi - 2:
                    return True
        for xx in range(px - 2, px + 3):
            for lo, hi in vert.get(xx, ()):
                if lo + 2 < py < hi - 2:
                    return True
        return False

    guard = _SeamWireGuard(wires, comps, junctions=junctions, labels=labels)
    pin_grid: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for p in pins:
        pin_grid[(p[0] // 64, p[1] // 64)].append(p)
    added = 0
    new_wires: List[Tuple[int, int, int, int]] = []
    for pt, n in list(ep_count.items()):
        if n != 1 or pt in special:
            continue
        px, py = pt
        near_b = any(abs(px - b) <= band for b in bounds_x) or any(abs(py - b) <= band for b in bounds_y)
        if not near_b or on_other_wire(px, py):
            continue
        best = None
        gx, gy = px // 64, py // 64
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in pin_grid.get((gx + dx, gy + dy), ()):
                    d = abs(q[0] - px) + abs(q[1] - py)
                    if 0 < d <= HEAL_TOL and (best is None or d < best[0]):
                        best = (d, q)
        if best is None:
            continue
        segs = guard.try_bridge((px, py), best[1], prefer_hv=True)
        if segs is None:
            continue
        new_wires.extend(segs)
        added += 1
    wires.extend(new_wires)
    return added


def _join_unmatched_cut_ends(
    unmatched: Sequence[Tuple[str, int, int, int, int, Optional[int]]],
    wires: List[Tuple[int, int, int, int]],
    wire_tile: Sequence[int],
    comps: Sequence[ComponentModel],
    *,
    junctions: Sequence[Tuple[int, int]] = (),
    labels: Sequence[Tuple[int, int]] = (),
) -> int:
    """An unpaired cut end is joined (trying both L-elbows) to the nearest wire end of ANOTHER
    tile or pin within NEAR_TOL, strictly skipping any bridge that would short a foreign net
    or cross an IC/op-amp/component obstacle."""
    if not unmatched:
        return 0
    guard = _SeamWireGuard(wires, comps, junctions=junctions, labels=labels)
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = defaultdict(list)
    for wi, (x1, y1, x2, y2) in enumerate(wires):
        t = wire_tile[wi] if wi < len(wire_tile) else -1
        for x, y in ((x1, y1), (x2, y2)):
            grid[(x // 128, y // 128)].append((x, y, t))
    for x, y in _pin_points(comps):
        grid[(x // 128, y // 128)].append((x, y, -2))
    added = 0
    for axis, b, along, ti, _side, _nearest in unmatched:
        px, py = (b, along) if axis == "x" else (along, b)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for qx, qy, t in grid.get((px // 128 + dx, py // 128 + dy), ()):
                    if t == ti or (qx == px and qy == py):
                        continue
                    d = float(np.hypot(qx - px, qy - py))
                    if d <= NEAR_TOL and (best is None or d < best[0]):
                        best = (d, qx, qy)
        if best is None:
            continue
        _, qx, qy = best
        segs = guard.try_bridge((px, py), (qx, qy), prefer_hv=(axis == "x"))
        if segs is None:
            continue
        wires.extend(segs)
        added += 1
    return added


def _merge_collinear_at_crossings(
    wires: Sequence[Tuple[int, int, int, int]],
    seed_junctions: Sequence[Tuple[int, int]] = (),
    protected_pts: Sequence[Tuple[int, int]] = (),
) -> List[Tuple[int, int, int, int]]:
    """Merge touching collinear wire segments at non-junction points that are either:
      1. crossed by a perpendicular wire's interior (so a tile seam sitting on a dotless '+'
         crossing never leaves two collinear endpoints on the crossing wire, which would falsely
         short the insulated crossing in topology extraction), OR
      2. pure degree-2 collinear seam splits with no perpendicular wire endpoint, pin, or label
         at the shared point (eliminating fragmented collinear seam segments cleanly)."""
    if not wires:
        return []
    jset = {(int(x), int(y)) for x, y in seed_junctions}
    pset = {(int(x), int(y)) for x, y in protected_pts}
    h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    other: List[Tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in wires:
        if y1 == y2 and x1 != x2:
            h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2 and y1 != y2:
            v_by_x[x1].append((min(y1, y2), max(y1, y2)))
        elif x1 != x2 or y1 != y2:
            other.append((x1, y1, x2, y2))

    def _merge_axis(
        by_coord: Dict[int, List[Tuple[int, int]]],
        perp_by_coord: Dict[int, List[Tuple[int, int]]],
        horiz: bool,
    ) -> List[Tuple[int, int, int, int]]:
        out: List[Tuple[int, int, int, int]] = []
        for coord, segs in by_coord.items():
            segs.sort()
            cur_a, cur_b = segs[0]
            for a, b in segs[1:]:
                pt = (cur_b, coord) if horiz else (coord, cur_b)
                if a == cur_b and pt not in jset:
                    perp_segs = perp_by_coord.get(cur_b, ())
                    crossed_interior = any(p0 < coord < p1 for p0, p1 in perp_segs)
                    has_perp_end = any(p0 == coord or p1 == coord for p0, p1 in perp_segs)
                    if crossed_interior or (pt not in pset and not has_perp_end):
                        cur_b = max(cur_b, b)
                        continue
                out.append((cur_a, coord, cur_b, coord) if horiz else (coord, cur_a, coord, cur_b))
                cur_a, cur_b = a, b
            out.append((cur_a, coord, cur_b, coord) if horiz else (coord, cur_a, coord, cur_b))
        return out

    merged = _merge_axis(h_by_y, v_by_x, True) + _merge_axis(v_by_x, h_by_y, False) + other
    return merged


def _straighten_seam_jogs(
    wires: List[Tuple[int, int, int, int]],
    jog_specs: Sequence[Tuple[str, int, int, int]],
    comps: Sequence[ComponentModel],
    junctions: Sequence[Tuple[int, int]],
    labels: List[NetLabelModel],
) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """
    Straighten unnecessary 1-2 grid step (<=32u) seam jog wires added during boundary
    stitching whenever one attached seam-crossing segment ends in a pure degree-1
    NetLabelModel (e.g. GND '0') OR turns cleanly into a perpendicular wire at a
    plain corner — strictly verifying zero conflicts with all other wires, pins,
    junctions, labels, and IC bodies!
    """
    if not jog_specs or not wires:
        return wires, 0
    pins = set(_pin_points(comps))
    jset = {(int(x), int(y)) for x, y in junctions}
    lbl_by_pt: Dict[Tuple[int, int], List[NetLabelModel]] = defaultdict(list)
    for lb in labels:
        lbl_by_pt[(int(lb.x), int(lb.y))].append(lb)

    # Build quick IC world boxes so shifted segments never cross an IC interior
    ic_boxes: List[Tuple[int, int, int, int]] = []
    for c in comps:
        if c.type in ("ic", "opamp", "opamp2") and c.custom_bbox and len(c.custom_bbox) == 4:
            bx0, by0, bx1, by1 = c.custom_bbox
            ic_boxes.append((int(c.x + bx0), int(c.y + by0), int(c.x + bx1), int(c.y + by1)))

    # Normalize wire list into mutable list of canonical (x1, y1, x2, y2) with p1 <= p2
    cur: List[Optional[Tuple[int, int, int, int]]] = []
    for x1, y1, x2, y2 in wires:
        if (x1, y1) == (x2, y2):
            continue
        cur.append((x1, y1, x2, y2) if (x1, y1) <= (x2, y2) else (x2, y2, x1, y1))

    def _seg_conflicts(
        a: Tuple[int, int],
        b: Tuple[int, int],
        ignore_idxs: set[int],
        allow_end: Optional[Tuple[int, int]] = None,
    ) -> bool:
        x1, y1 = a
        x2, y2 = b
        if a == b or (x1 != x2 and y1 != y2):
            return True
        lo_x, hi_x = min(x1, x2), max(x1, x2)
        lo_y, hi_y = min(y1, y2), max(y1, y2)
        for ix0, iy0, ix1, iy1 in ic_boxes:
            if y1 == y2 and iy0 < y1 < iy1 and lo_x < ix1 and hi_x > ix0:
                return True
            if x1 == x2 and ix0 < x1 < ix1 and lo_y < iy1 and hi_y > iy0:
                return True
        for pt in pins:
            if pt == allow_end:
                continue
            if y1 == y2 and pt[1] == y1 and lo_x <= pt[0] <= hi_x:
                return True
            if x1 == x2 and pt[0] == x1 and lo_y <= pt[1] <= hi_y:
                return True
        for pt, lbs in lbl_by_pt.items():
            if not lbs or pt == allow_end:
                continue
            if y1 == y2 and pt[1] == y1 and lo_x <= pt[0] <= hi_x:
                return True
            if x1 == x2 and pt[0] == x1 and lo_y <= pt[1] <= hi_y:
                return True
        for wi, w in enumerate(cur):
            if w is None or wi in ignore_idxs:
                continue
            wx1, wy1, wx2, wy2 = w
            if y1 == y2:
                if wy1 == wy2 == y1:
                    ov_lo, ov_hi = max(lo_x, wx1), min(hi_x, wx2)
                    if ov_hi > ov_lo:
                        return True
                    if ov_hi == ov_lo and (ov_lo, y1) != allow_end:
                        return True
                if wx1 == wx2 and lo_x <= wx1 <= hi_x and wy1 <= y1 <= wy2:
                    # Reject landing an endpoint directly on a foreign perpendicular wire
                    if (wx1, y1) in (a, b) and (wx1, y1) != allow_end:
                        return True
                    # Reject hitting an endpoint of a perpendicular wire along our span
                    if y1 in (wy1, wy2) and (wx1, y1) != allow_end:
                        return True
            else:
                if wx1 == wx2 == x1:
                    ov_lo, ov_hi = max(lo_y, wy1), min(hi_y, wy2)
                    if ov_hi > ov_lo:
                        return True
                    if ov_hi == ov_lo and (x1, ov_lo) != allow_end:
                        return True
                if wy1 == wy2 and lo_y <= wy1 <= hi_y and wx1 <= x1 <= wx2:
                    if (x1, wy1) in (a, b) and (x1, wy1) != allow_end:
                        return True
                    if x1 in (wx1, wx2) and (x1, wy1) != allow_end:
                        return True
        return False

    def _find_incident(pt: Tuple[int, int]) -> List[int]:
        out = []
        for wi, w in enumerate(cur):
            if w is not None and ((w[0], w[1]) == pt or (w[2], w[3]) == pt):
                out.append(wi)
        return out

    def _has_interior_touch(w_idx: int) -> bool:
        w = cur[w_idx]
        if w is None:
            return True
        wx1, wy1, wx2, wy2 = w
        for pt in pins | jset:
            if wy1 == wy2 and pt[1] == wy1 and wx1 < pt[0] < wx2:
                return True
            if wx1 == wx2 and pt[0] == wx1 and wy1 < pt[1] < wy2:
                return True
        for pt, lbs in lbl_by_pt.items():
            if not lbs:
                continue
            if wy1 == wy2 and pt[1] == wy1 and wx1 < pt[0] < wx2:
                return True
            if wx1 == wx2 and pt[0] == wx1 and wy1 < pt[1] < wy2:
                return True
        for oi, ow in enumerate(cur):
            if ow is None or oi == w_idx:
                continue
            ox1, oy1, ox2, oy2 = ow
            for ep in ((ox1, oy1), (ox2, oy2)):
                if wy1 == wy2 and ep[1] == wy1 and wx1 < ep[0] < wx2:
                    return True
                if wx1 == wx2 and ep[0] == wx1 and wy1 < ep[1] < wy2:
                    return True
        return False

    fixed = 0
    for axis, b, a0, a1 in jog_specs:
        if abs(a1 - a0) > 32 or a0 == a1:
            continue
        p0 = (b, a0) if axis == "x" else (a0, b)
        p1 = (b, a1) if axis == "x" else (a1, b)
        jog_key = (p0[0], p0[1], p1[0], p1[1]) if p0 <= p1 else (p1[0], p1[1], p0[0], p0[1])
        jog_idx = next((wi for wi, w in enumerate(cur) if w == jog_key), None)
        if jog_idx is None:
            continue

        # Try shifting either side (p0 -> p1 or p1 -> p0) onto the opposite side's track!
        for src_p, dst_p in ((p0, p1), (p1, p0)):
            if src_p in pins or src_p in jset or lbl_by_pt.get(src_p):
                continue
            inc = [wi for wi in _find_incident(src_p) if wi != jog_idx]
            if len(inc) != 1:
                continue
            seg_idx = inc[0]
            sw = cur[seg_idx]
            if sw is None:
                continue
            # Must be perpendicular to the jog (i.e. crossing the seam)
            if axis == "x" and sw[1] != sw[3]:
                continue
            if axis == "y" and sw[0] != sw[2]:
                continue
            if _has_interior_touch(seg_idx):
                continue
            far_p = (sw[2], sw[3]) if (sw[0], sw[1]) == src_p else (sw[0], sw[1])
            far_new = (far_p[0], dst_p[1]) if axis == "x" else (dst_p[0], far_p[1])
            far_inc = [wi for wi in _find_incident(far_p) if wi != seg_idx]

            # Case 1: far_p is a pure degree-1 NetLabelModel (e.g. GND '0'!)
            if not far_inc and far_p not in pins and far_p not in jset and lbl_by_pt.get(far_p):
                if far_new in pins or far_new in jset or lbl_by_pt.get(far_new):
                    continue
                if _seg_conflicts(dst_p, far_new, {jog_idx, seg_idx}, allow_end=dst_p):
                    continue
                cur[jog_idx] = None
                cur[seg_idx] = (dst_p[0], dst_p[1], far_new[0], far_new[1]) if dst_p <= far_new else (far_new[0], far_new[1], dst_p[0], dst_p[1])
                moved_lbs = lbl_by_pt.pop(far_p, [])
                for lb in moved_lbs:
                    lb.x, lb.y = int(far_new[0]), int(far_new[1])
                lbl_by_pt[far_new].extend(moved_lbs)
                fixed += 1
                break

            # Case 2: far_p is a plain 90° L-corner meeting ONE perpendicular segment -> adjust corner to far_new
            if len(far_inc) == 1 and far_p not in pins and far_p not in jset and not lbl_by_pt.get(far_p):
                perp_idx = far_inc[0]
                pw = cur[perp_idx]
                if pw is None:
                    continue
                # pw must run along the jog axis (perpendicular to seg_idx)
                if axis == "x" and pw[0] != pw[2]:
                    continue
                if axis == "y" and pw[1] != pw[3]:
                    continue
                other_p = (pw[2], pw[3]) if (pw[0], pw[1]) == far_p else (pw[0], pw[1])
                if other_p == far_new:
                    continue
                # Don't shrink pw across any pin/label/endpoint sitting between far_p and far_new
                if _has_interior_touch(perp_idx):
                    continue
                if _seg_conflicts(dst_p, far_new, {jog_idx, seg_idx, perp_idx}, allow_end=dst_p):
                    continue
                if _seg_conflicts(other_p, far_new, {jog_idx, seg_idx, perp_idx}, allow_end=other_p):
                    continue
                cur[jog_idx] = None
                cur[seg_idx] = (dst_p[0], dst_p[1], far_new[0], far_new[1]) if dst_p <= far_new else (far_new[0], far_new[1], dst_p[0], dst_p[1])
                cur[perp_idx] = (other_p[0], other_p[1], far_new[0], far_new[1]) if other_p <= far_new else (far_new[0], far_new[1], other_p[0], other_p[1])
                fixed += 1
                break

    return [w for w in cur if w is not None], fixed


def _enforce_connected(
    wires: List[Tuple[int, int, int, int]],
    comps: Sequence[ComponentModel],
    junctions: Sequence[Tuple[int, int]],
    labels: List[NetLabelModel],
) -> Tuple[List[Tuple[int, int, int, int]], List[NetLabelModel]]:
    """Re-apply the layered path's zero-dangling / component-anchored wire invariant on the stitched sheet."""
    from ..netlist import extract_topology
    from .graph_tracer import enforce_strictly_connected_wires

    tmp = SchematicModel(
        components=list(comps),
        wires=[WireModel(id=f"w{i}", x1=a, y1=b, x2=c, y2=d) for i, (a, b, c, d) in enumerate(wires)],
        junctions=[JunctionModel(x=x, y=y) for x, y in junctions],
        labels=list(labels),
    )
    topo = extract_topology(tmp)
    w5 = [(a, b, c, d, topo.point_to_net.get((a, b), f"_n{i}")) for i, (a, b, c, d) in enumerate(wires)]
    pins = set(_pin_points(comps))
    kept, kept_labels = enforce_strictly_connected_wires(w5, comp_pin_points=pins, labels=labels)
    return [(int(a), int(b), int(c), int(d)) for a, b, c, d, _n in kept], list(kept_labels)


def _rebuild_clean_junctions(
    wire_models: Sequence[WireModel],
    comps: Sequence[ComponentModel],
    labels: Sequence[NetLabelModel],
    seed_junctions: Sequence[Tuple[int, int]] = (),
) -> Tuple[List[JunctionModel], Any]:
    """Emit junctions strictly at degree >= 3 same-net intersections while preserving 4-way dot junctions."""
    from ..netlist import extract_topology
    from ..vintage_library import get_component_world_pins
    from .graph_tracer import _emit_clean_same_net_junctions

    seed_j = [JunctionModel(x=x, y=y) for x, y in sorted(set(seed_junctions))]
    tmp = SchematicModel(components=list(comps), wires=list(wire_models), junctions=seed_j, labels=list(labels))
    topo = extract_topology(tmp)
    accepted = [
        (int(w.x1), int(w.y1), int(w.x2), int(w.y2), topo.point_to_net.get((int(w.x1), int(w.y1)), f"_w{i}"))
        for i, w in enumerate(wire_models)
    ]
    pin_coord_to_tnet: Dict[Tuple[int, int], str] = {}
    for c in comps:
        pnets = topo.component_pin_nets.get(c.id, {})
        try:
            for p in get_component_world_pins(c):
                pt = (int(p["x"]), int(p["y"]))
                tn = pnets.get(p["name"])
                if tn:
                    pin_coord_to_tnet[pt] = tn
        except Exception:
            logger.warning(
                "tiled_layered._rebuild_clean_junctions: failed to get world pins for %s",
                getattr(c, "id", c),
                exc_info=True,
            )
            continue
    juncs = _emit_clean_same_net_junctions(accepted, pin_coord_to_tnet)
    return juncs, topo


# --------------------------------------------------------------------------- sheet-level OCR & metadata
def _detect_sheet_non_circuit_blocks(plan: Any, comps: Sequence[ComponentModel]) -> List[Tuple[int, int, int, int]]:
    from ..vision_model.schema import VisionDetection, VisionResult
    from ..vision_model.tiler import detect_non_circuit_blocks

    dets = []
    for c in comps:
        if c.type == "ext_port" or not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = [int(v) for v in c.source_bbox]
        dets.append(
            VisionDetection(
                class_id=0,
                comp_type=c.type,
                confidence=float(c.confidence or 0.8),
                bbox=(bx, by, bw, bh),
                cx=bx + 0.5 * bw,
                cy=by + 0.5 * bh,
                rotation=c.rotation,
            )
        )
    return detect_non_circuit_blocks(plan, VisionResult(detections=dets))


def _dedupe_sheet_tokens(
    outs: Sequence[Dict[str, Any]],
    jobs: Sequence[_TileJob],
    W: int,
    H: int,
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    extra_tokens: Sequence[Any] = (),
) -> List[Any]:
    """Merge OCR tokens from all tiles in sheet coords, preferring untruncated exact-known semantic tokens."""
    from ..ocr.parts import _KNOWN_PART_HINTS
    from .schema import AnnotatedTextToken

    cands: List[Tuple[Tuple[int, int, int, int, float, float], AnnotatedTextToken]] = []

    def _add_tok(tok: AnnotatedTextToken, edge_margin: float) -> None:
        # Keep part_number / multi_refdes callouts near NCB edges (inset 120px) so shared
        # stage legends adjacent to circuit blocks are never dropped, while deep 3D package
        # drawings and title banners stay excluded.
        ncb_inset = 120.0 if tok.role in ("part_number", "multi_refdes") else 0.0
        if any(
            (x0 + ncb_inset) <= tok.cx <= (x1 - ncb_inset)
            and (y0 + ncb_inset) <= tok.cy <= (y1 - ncb_inset)
            for x0, y0, x1, y1 in non_circuit_blocks
        ):
            return
        not_clipped = 1 if edge_margin >= 14.0 else 0
        role = str(tok.role or "other")
        is_sem = 1 if role != "other" else 0
        txt = str(tok.text or "")
        is_known_pn = 1 if (role == "part_number" and txt.strip().upper() in _KNOWN_PART_HINTS) else 0
        sc = float(tok.score or 0.0)
        prio = (not_clipped, is_sem, is_known_pn, len(txt), sc, min(edge_margin, 200.0))
        cands.append((prio, tok))

    for tok in extra_tokens:
        _add_tok(tok, 200.0)

    for out in outs:
        job = jobs[out["idx"]]
        rs = float(out.get("resize_scale") or 1.0)
        for tk in out["tokens"]:
            bx0, by0, bw0, bh0 = tk.bbox
            gx0 = job.x0 + bx0 / rs
            gy0 = job.y0 + by0 / rs
            gw = max(1.0, bw0 / rs)
            gh = max(1.0, bh0 / rs)
            gcx = job.x0 + float(tk.cx) / rs
            gcy = job.y0 + float(tk.cy) / rs
            d_edges = []
            if job.x0 > 0:
                d_edges.append(gx0 - job.x0)
            if job.x1 < W:
                d_edges.append(job.x1 - (gx0 + gw))
            if job.y0 > 0:
                d_edges.append(gy0 - job.y0)
            if job.y1 < H:
                d_edges.append(job.y1 - (gy0 + gh))
            edge_margin = min(d_edges) if d_edges else 999.0
            tok = AnnotatedTextToken(
                text=str(tk.text or ""),
                raw_text=str(tk.raw_text or tk.text or ""),
                cx=round(gcx, 2),
                cy=round(gcy, 2),
                bbox=(int(round(gx0)), int(round(gy0)), max(1, int(round(gw))), max(1, int(round(gh)))),
                score=float(tk.score or 0.0),
                role=str(tk.role or "other"),
                comp_hint=tk.comp_hint,
                parsed_value=tk.parsed_value,
                refdes_list=list(tk.refdes_list or []),
                assigned_element_id=None,
                direction=str(tk.direction or "H"),
                angle_deg=float(tk.angle_deg or 0.0),
                category=str(tk.category or ""),
            )
            tk_extra = getattr(tk, "extra", None)
            if tk_extra:
                tok.extra = dict(tk_extra)  # type: ignore[attr-defined]
            _add_tok(tok, edge_margin)

    cands.sort(key=lambda it: it[0], reverse=True)
    cell = 64
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept: List[AnnotatedTextToken] = []
    for _, tok in cands:
        x0, y0, bw, bh = tok.bbox
        x1, y1 = x0 + bw, y0 + bh
        a1 = float(max(1, bw * bh))
        gx0, gx1 = x0 // cell - 1, x1 // cell + 1
        gy0, gy1 = y0 // cell - 1, y1 // cell + 1
        dup = False
        t_up = tok.text.strip().upper()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                for ki in grid.get((gx, gy), ()):
                    ot = kept[ki]
                    ox0, oy0, obw, obh = ot.bbox
                    ox1, oy1 = ox0 + obw, oy0 + obh
                    ix0, iy0 = max(x0, ox0), max(y0, oy0)
                    ix1, iy1 = min(x1, ox1), min(y1, oy1)
                    if ix1 > ix0 and iy1 > iy0:
                        inter = float((ix1 - ix0) * (iy1 - iy0))
                        a2 = float(max(1, obw * obh))
                        iou = inter / max(1.0, a1 + a2 - inter)
                        cov = inter / max(1.0, min(a1, a2))
                        if iou >= 0.38 or cov >= 0.62:
                            dup = True
                            break
                    if math.hypot(tok.cx - ot.cx, tok.cy - ot.cy) <= 18.0:
                        o_up = ot.text.strip().upper()
                        if t_up == o_up or (t_up and o_up and (t_up in o_up or o_up in t_up)):
                            dup = True
                            break
                if dup:
                    break
            if dup:
                break
        if not dup:
            ki = len(kept)
            kept.append(tok)
            for gy in range(y0 // cell, y1 // cell + 1):
                for gx in range(x0 // cell, x1 // cell + 1):
                    grid[(gx, gy)].append(ki)
    return kept


def _associate_sheet_ocr(
    components: List[ComponentModel],
    wire_models: List[WireModel],
    sheet_tokens: List[Any],
    RS: float,
    mode: str,
) -> Tuple[List[Any], List[TextNoteModel]]:
    """Run sheet-level OCR association (`annotate_large_sheet_elements`) on stitched components & tokens."""
    from ..ocr.large_sheet import annotate_large_sheet_elements, reconcile_polcap_diode_spatial
    from ..vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS, is_inline_transistor, normalize_vintage_value
    from ..vision_model.fusion import _reconcile_borderline_classes_with_ocr
    from .layers import _merge_element_annotations, _update_component_type_preserving_pins
    from .schema import DetectedElement
    from .subscript_refdes import assign_collision_free_refdes
    from .transistor_pins import TRANSISTOR_TYPES, rotation_preserving_roles

    if not sheet_tokens or mode == "off":
        return sheet_tokens, []

    circuit_indices: List[int] = []
    elements: List[DetectedElement] = []
    for idx, comp in enumerate(components):
        if comp.type == "ext_port" or not comp.source_bbox or len(comp.source_bbox) != 4:
            continue
        bx, by, bw, bh = [int(v) for v in comp.source_bbox]
        ann = dict(comp.annotations or {})
        if mode == "full":
            for k in ("token_roles", "shared_legend", "ocr_confidence", "orig_refdes"):
                ann.pop(k, None)
        el = DetectedElement(
            id=comp.id,
            comp_type=comp.type,
            bbox=(bx, by, bw, bh),
            cx=bx + 0.5 * bw,
            cy=by + 0.5 * bh,
            rotation=comp.rotation,
            confidence=float(comp.confidence or 0.8),
            annotations=ann,
        )
        circuit_indices.append(idx)
        elements.append(el)

    if not elements:
        return sheet_tokens, []

    reconcile_polcap_diode_spatial(elements, sheet_tokens)
    elements, sheet_tokens, _net_flags = annotate_large_sheet_elements(elements, sheet_tokens)
    _reconcile_borderline_classes_with_ocr(elements)

    if mode == "fill":
        for idx, el in zip(circuit_indices, elements):
            comp = components[idx]
            if comp.refdes and (comp.annotations or {}).get("refdes_source") == "ocr":
                el.refdes = comp.refdes
            if comp.part_number and not el.part_number:
                el.part_number = comp.part_number
            if comp.value and (comp.annotations or {}).get("value_source") == "ocr" and not el.value:
                if not comp.part_number or comp.value != comp.part_number:
                    el.value = comp.value

    valid_pairs = []
    for idx, el in zip(circuit_indices, elements):
        comp = components[idx]
        if mode == "full":
            new_rot = el.rotation
            if comp.type in TRANSISTOR_TYPES and el.comp_type in TRANSISTOR_TYPES and (not comp.custom_pins or is_inline_transistor(comp)):
                new_rot = rotation_preserving_roles(comp.type, comp.rotation, el.comp_type)
            if el.comp_type != comp.type or new_rot != comp.rotation:
                _update_component_type_preserving_pins(comp, el.comp_type, new_rot, wires=wire_models)
                el.comp_type = comp.type
                el.rotation = comp.rotation
        sym = SYMBOL_LIBRARY.get(comp.type)
        if sym is not None:
            valid_pairs.append((comp, el, sym))

    resolved_refs = assign_collision_free_refdes([(el, sym.prefix) for _, el, sym in valid_pairs])
    for (comp, el, _sym), (refdes, refdes_source, dup_orig) in zip(valid_pairs, resolved_refs):
        if refdes_source == "ocr" and refdes and refdes.strip():
            final_refdes = refdes.strip()
            final_source = "ocr"
        else:
            final_refdes = ""
            final_source = "none"
            dup_orig = None
        comp.refdes = final_refdes

        part_number = el.part_number.strip() if el.part_number else None
        merged_ann = dict(comp.annotations or {})
        merged_ann.update(_merge_element_annotations(el))
        merged_ann["refdes_source"] = final_source
        if dup_orig:
            merged_ann.setdefault("orig_refdes", dup_orig)

        model_name: Optional[str] = merged_ann.get("spice_model")
        if not model_name and part_number:
            if part_number in VINTAGE_MODELS or comp.type in _MODEL_FROM_PART_TYPES:
                model_name = part_number

        if el.value:
            value = normalize_vintage_value(el.value, comp.type)
            if comp.type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", value):
                value = f"{value}u"
            merged_ann["value_source"] = "ocr"
        elif part_number:
            value = part_number
            merged_ann["value_source"] = "ocr"
        else:
            value = ""
            merged_ann["value_source"] = "none"

        comp.value = value
        comp.model = model_name
        comp.part_number = part_number
        comp.annotations = merged_ann

    notes: List[TextNoteModel] = []
    for tok in sheet_tokens:
        if tok.assigned_element_id is not None:
            continue
        if tok.role in ("refdes", "value", "part_number", "multi_refdes"):
            lx, ly = _snap(tok.cx * RS + OFFSET), _snap(tok.cy * RS + OFFSET)
            notes.append(TextNoteModel(id=f"n{len(notes) + 1}", text=tok.text, x=lx, y=ly, is_spice=False))
    return sheet_tokens, notes


def _sync_ic_pin_nets(components: Sequence[ComponentModel], topo: Any) -> None:
    """Propagate final stitched net names onto each IC/op-amp's `annotations['ic_pins']`."""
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


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _build_compact_vector_svg(
    orig_w: int,
    orig_h: int,
    wires: Sequence[WireModel],
    components: Sequence[ComponentModel],
    junctions: Sequence[JunctionModel],
    RS: float,
) -> str:
    """Emit compact native-coordinate SVG matching `fullres_previews._parse_vector_svg`."""
    inv_rs = 1.0 / max(1e-6, RS)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}" style="background:#0d131a">'
    ]
    for w in wires:
        x1 = (w.x1 - OFFSET) * inv_rs
        y1 = (w.y1 - OFFSET) * inv_rs
        x2 = (w.x2 - OFFSET) * inv_rs
        y2 = (w.y2 - OFFSET) * inv_rs
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/>'
        )
    for c in components:
        sb = c.source_bbox
        if sb and len(sb) == 4:
            parts.append(
                f'<rect x="{int(sb[0])}" y="{int(sb[1])}" width="{int(sb[2])}" height="{int(sb[3])}" '
                f'fill="none" stroke="#fbbf24" stroke-width="2.0"/>'
            )
    for j in junctions:
        jx = (j.x - OFFSET) * inv_rs
        jy = (j.y - OFFSET) * inv_rs
        parts.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="4.5" fill="#22c55e"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _build_sheet_previews(
    bgr: np.ndarray,
    comps: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    junctions: Sequence[JunctionModel],
    sheet_tokens: Sequence[Any],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    RS: float,
    max_side: int = 1600,
) -> Dict[str, str]:
    """Fast scaled PNG previews covering all 10 standard + 5-layer preview keys."""
    H, W = bgr.shape[:2]
    sc = min(1.0, float(max_side) / max(1, max(H, W)))
    pw, ph = max(1, int(round(W * sc))), max(1, int(round(H * sc)))
    small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, bin_small = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)

    prep_vis = np.full((ph, pw, 3), (20, 26, 33), dtype=np.uint8)
    prep_vis[bin_small > 0] = (145, 240, 200)
    for bx0, by0, bx1, by1 in non_circuit_blocks:
        cv2.rectangle(prep_vis, (int(bx0 * sc), int(by0 * sc)), (int(bx1 * sc), int(by1 * sc)), (75, 85, 110), 1)

    det_img = small.copy()
    for c in comps:
        if not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = c.source_bbox
        cv2.rectangle(
            det_img,
            (int(round(bx * sc)), int(round(by * sc))),
            (int(round((bx + bw) * sc)), int(round((by + bh) * sc))),
            (235, 130, 30),
            1,
        )

    wire_img = np.full((ph, pw, 3), (18, 22, 28), dtype=np.uint8)
    wire_img[bin_small > 0] = (62, 74, 86)
    inv_rs = sc / max(1e-6, RS)
    for w in wires:
        p1 = (int(round((w.x1 - OFFSET) * inv_rs)), int(round((w.y1 - OFFSET) * inv_rs)))
        p2 = (int(round((w.x2 - OFFSET) * inv_rs)), int(round((w.y2 - OFFSET) * inv_rs)))
        cv2.line(wire_img, p1, p2, (80, 220, 255), 1, cv2.LINE_AA)
    for j in junctions:
        cv2.circle(
            wire_img,
            (int(round((j.x - OFFSET) * inv_rs)), int(round((j.y - OFFSET) * inv_rs))),
            3,
            (80, 255, 130),
            -1,
        )

    txt_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for tk in sheet_tokens:
        tx, ty, tw_t, th_t = tk.bbox
        cv2.rectangle(
            txt_img,
            (int(round(tx * sc)), int(round(ty * sc))),
            (int(round((tx + tw_t) * sc)), int(round((ty + th_t) * sc))),
            (235, 130, 30),
            1,
        )

    txt_rem = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for tk in sheet_tokens:
        tx, ty, tw_t, th_t = tk.bbox
        cv2.rectangle(
            txt_rem,
            (int(round(tx * sc)), int(round(ty * sc))),
            (int(round((tx + tw_t) * sc)), int(round((ty + th_t) * sc))),
            (250, 250, 250),
            -1,
        )

    prep_b64 = _encode_png_b64(prep_vis)
    wire_b64 = _encode_png_b64(wire_img)
    det_b64 = _encode_png_b64(det_img)
    return {
        "original": _encode_png_b64(small),
        "preprocessed": prep_b64,
        "vectors": wire_b64,
        "wires": wire_b64,
        "detections": det_b64,
        "layer_background": prep_b64,
        "layer_text": _encode_png_b64(txt_img),
        "layer_text_removed": _encode_png_b64(txt_rem),
        "layer_components": det_b64,
        "layer_lines": wire_b64,
    }


def _build_detected_modules(comps: Sequence[ComponentModel], W: int, H: int, est_sym_px: float) -> List[Dict[str, Any]]:
    from .modules import cluster_detected_modules
    from .schema import DetectedElement

    els = []
    for c in comps:
        if c.type == "ext_port" or not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = [int(v) for v in c.source_bbox]
        els.append(
            DetectedElement(
                id=c.id,
                comp_type=c.type,
                bbox=(bx, by, bw, bh),
                cx=bx + 0.5 * bw,
                cy=by + 0.5 * bh,
                rotation=c.rotation,
                confidence=float(c.confidence or 0.8),
                refdes=c.refdes or None,
                part_number=c.part_number,
                value=c.value or None,
            )
        )
    return cluster_detected_modules(els, W, H, estimated_symbol_px=est_sym_px)


def _build_layers_meta(
    outs: Sequence[Dict[str, Any]],
    components: Sequence[ComponentModel],
    wire_models: Sequence[WireModel],
    junction_models: Sequence[JunctionModel],
    sheet_tokens: Sequence[Any],
    notes: Sequence[TextNoteModel],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    topo_final: Any,
    RS: float,
) -> Dict[str, Any]:
    """Build exact 5-stage `meta['layers']` catalog matching single-tile `layers.py`."""
    from .external_ports import ExternalPort
    from .graph_tracer import GraphTraceResult, TraceSegment, TracedJunction
    from .layers import build_layers_catalog
    from .ocr_annotator import classify_token_category

    cat_counts: Counter = Counter()
    dir_counts: Counter = Counter()
    for tk in sheet_tokens:
        if tk.direction not in ("H", "V", "V_DOWN"):
            tk.direction = "V" if tk.bbox[3] > tk.bbox[2] * 1.45 else "H"
        tk.angle_deg = 90.0 if tk.direction == "V" else (270.0 if tk.direction == "V_DOWN" else 0.0)
        if not tk.category:
            tk.category = classify_token_category(tk)
        cat_counts[tk.category] += 1
        dir_counts[tk.direction] += 1

    dotted_counts: Counter = Counter()
    dotted_tracks: List[Tuple[str, float, float, float]] = []
    plus_marks: List[Dict[str, Any]] = []
    for o in outs:
        for k, v in (o.get("dotted_counts") or {}).items():
            dotted_counts[k] += int(v)
        dotted_tracks.extend(o.get("dotted_tracks") or ())
        plus_marks.extend(o.get("plus_marks") or ())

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
    for idx_tr, (orient_t, coord_t, s0_t, s1_t) in enumerate(dotted_tracks[:400], start=1):
        span_t = round(abs(float(s1_t) - float(s0_t)), 1)
        if orient_t == "H":
            bbox_tr = [int(round(min(s0_t, s1_t))), int(round(coord_t)) - 2, max(1, int(round(span_t))), 4]
        else:
            bbox_tr = [int(round(coord_t)) - 2, int(round(min(s0_t, s1_t))), 4, max(1, int(round(span_t)))]
        bg_items.append(
            {
                "kind": "dotted_track",
                "subtype": "dotted",
                "orient": str(orient_t),
                "bbox": bbox_tr,
                "length": span_t,
                "label": f"{orient_t} dotted track #{idx_tr} ({int(round(span_t))}px)",
            }
        )

    inv_rs = 1.0 / max(1e-6, RS)
    traced_segs = [
        TraceSegment(
            id=i,
            orient=("H" if w.y1 == w.y2 else "V"),
            x1=(w.x1 - OFFSET) * inv_rs,
            y1=(w.y1 - OFFSET) * inv_rs,
            x2=(w.x2 - OFFSET) * inv_rs,
            y2=(w.y2 - OFFSET) * inv_rs,
            hw=1.2,
            net_name=topo_final.point_to_net.get((w.x1, w.y1), ""),
        )
        for i, w in enumerate(wire_models)
    ]
    traced_juncs = [
        TracedJunction(x=(j.x - OFFSET) * inv_rs, y=(j.y - OFFSET) * inv_rs, degree=3, source="fused")
        for j in junction_models
    ]
    trace_proxy = GraphTraceResult(traced_segments=traced_segs, traced_junctions=traced_juncs)

    dot_juncs = [{"x": j.x, "y": j.y, "kind": "dot", "confidence": 0.9, "source": "fused"} for j in traced_juncs]
    ext_ports = [
        ExternalPort(
            x=float(c.source_bbox[0] + c.source_bbox[2] // 2) if c.source_bbox else float(c.x),
            y=float(c.source_bbox[1] + c.source_bbox[3] // 2) if c.source_bbox else float(c.y),
            pin_number=(c.annotations or {}).get("pin_number"),
            label_name=c.refdes or c.value or (c.annotations or {}).get("port_label") or "",
            edge_side=str((c.annotations or {}).get("edge_side") or "BOARD"),
            wire_dir="R",
            confidence=float(c.confidence or 0.8),
            kind=str((c.annotations or {}).get("kind") or "ext_port"),
        )
        for c in components
        if c.type == "ext_port"
    ]

    comp_by_type = dict(Counter(c.type for c in components))
    sws = [float(o.get("stroke_width") or 2.0) for o in outs if o.get("stroke_width")]
    avg_sw = round(float(np.median(sws)), 2) if sws else 2.2
    refdes_assigned = sum(1 for c in components if (c.refdes or "").strip())
    values_assigned = sum(1 for c in components if (c.value or "").strip())
    traced_crossings_n = sum(int(o.get("traced_crossings", 0)) for o in outs)

    bg_summary = {
        "dotted_pixels_masked": sum(int(o.get("dotted_pixels_masked", 0)) for o in outs),
        "dotted_tracks": len(dotted_tracks),
        "border_segments": 0,
        "excluded_blocks": len(non_circuit_blocks),
        "counts_by_kind": dict(dotted_counts),
        "healed_intersections": sum(int(o.get("bg_healed", 0)) for o in outs),
        "stroke_width": avg_sw,
    }
    txt_summary = {
        "token_count": len(sheet_tokens),
        "text_pixels_masked": sum(int(o.get("text_pixels_masked", 0)) for o in outs),
        "healed_intersections": sum(int(o.get("text_healed", 0)) for o in outs),
        "counts_by_category": dict(cat_counts),
        "counts_by_direction": dict(dir_counts),
    }
    comp_summary = {
        "component_count": len(components),
        "ground_count": sum(int(o.get("ground_count", 0)) for o in outs),
        "components_by_type": comp_by_type,
        "varres": int(comp_by_type.get("varres", 0)),
        "varcap": int(comp_by_type.get("varcap", 0)),
        "cap_plus_marks": len(plus_marks),
        "plus_junctions_suppressed": sum(int(o.get("plus_junctions_suppressed", 0)) for o in outs),
        "dot_junctions": len(dot_juncs),
        "t_junctions": 0,
        "plain_crossings": traced_crossings_n,
        "external_ports": len(ext_ports),
        "vision_active": True,
    }
    lines_summary = {
        "wire_count": len(wire_models),
        "traced_segments": len(wire_models),
        "traced_junctions": len(junction_models),
        "traced_crossings": traced_crossings_n,
        "schematic_junctions": len(junction_models),
        "net_count": len(topo_final.nets),
        "dangling_tips_remaining": 0,
        "floating_segments_dropped": 0,
    }
    lbl_summary = {
        "refdes_assigned": refdes_assigned,
        "labeled_refdes": refdes_assigned,
        "unlabeled_refdes": max(0, len(components) - refdes_assigned),
        "values_assigned": values_assigned,
        "tokens_used": sum(1 for t in sheet_tokens if t.assigned_element_id is not None),
        "tokens_total": len(sheet_tokens),
        "part_numbers_assigned": sum(1 for c in components if c.part_number),
        "notes_emitted": len(notes),
    }
    catalog = build_layers_catalog(
        bg_summary=bg_summary,
        bg_items=bg_items,
        text_summary=txt_summary,
        ocr_tokens=sheet_tokens,
        comp_summary=comp_summary,
        components=components,
        comp_elements=[],
        plus_marks=plus_marks,
        dot_junctions=dot_juncs,
        t_junctions=[],
        plain_crossings=[],
        external_ports=ext_ports,
        lines_summary=lines_summary,
        trace_result=trace_proxy,
        labeling_summary=lbl_summary,
        notes=notes,
    )
    return {
        "architecture": "5_stage_layered_unified_v1",
        "background": bg_summary,
        "text": txt_summary,
        "components": comp_summary,
        "lines": lines_summary,
        "labeling": lbl_summary,
        "catalog": catalog,
    }


# --------------------------------------------------------------------------- main entry
def extract_tiled_layered(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    from ..ocr.engine import _get_ocr_worker_engines
    from ..vision_model.tiler import (
        detect_large_schematic_tiled,
        detect_non_circuit_blocks,
        estimate_symbol_scale_and_plan_tiles,
    )
    from .layers import ocr_oversized_ic_tokens

    t0 = time.perf_counter()
    H, W = bgr.shape[:2]
    detector = None
    if opts.use_vision_model:
        try:
            from ..vision_model.detector import get_detector

            detector = get_detector()
            if detector is not None and not detector.is_available:
                detector = None
        except Exception:
            logger.warning("tiled_layered: failed to load vision detector", exc_info=True)
            detector = None

    tile_min_px = int(os.environ.get("RETROSCHEM_TILED_MIN", str(TILE_MIN_PX)))
    tile_max_px = int(os.environ.get("RETROSCHEM_TILED_MAX", str(TILE_MAX_PX)))
    seam_keep = os.environ.get("RETROSCHEM_TILED_SEAM_KEEP", "1" if SEAM_KEEP else "0") == "1"
    sheet_ocr_mode = os.environ.get("RETROSCHEM_TILED_OCR", SHEET_OCR_MODE).strip().lower()
    enforce_conn = os.environ.get("RETROSCHEM_TILED_ENFORCE", "1" if ENFORCE_CONNECTED else "0") == "1"

    plan = estimate_symbol_scale_and_plan_tiles(
        bgr, detector, overlap=OVERLAP, min_tile_px=tile_min_px, max_tile_px=tile_max_px
    )
    xs = sorted({w.x0 for w in plan.windows})
    ys = sorted({w.y0 for w in plan.windows})
    tw = min(plan.tile_size, W)
    th = min(plan.tile_size, H)
    core_x = dict(zip(xs, _partition(xs, tw, W)))
    core_y = dict(zip(ys, _partition(ys, th, H)))
    inner_bx_px = sorted({c0 for c0, _ in core_x.values() if 0 < c0 < W} | {c1 for _, c1 in core_x.values() if 0 < c1 < W})
    inner_by_px = sorted({c0 for c0, _ in core_y.values() if 0 < c0 < H} | {c1 for _, c1 in core_y.values() if 0 < c1 < H})

    active = [w for w in plan.windows if w.active]
    est_sym = float(plan.estimated_symbol_px or 80.0)
    R, dense_frac = _sheet_resize(bgr, active, plan.tile_size, est_sym)
    est_work = est_sym * R
    S = float(np.clip(80.0 / max(24.0, est_work), 0.75, 2.2))
    RS = R * S

    # Fast coarse YOLO pre-scan (~0.8-1.5s): identifies non-circuit blocks AND seam-spanning/huge ICs
    coarse_vr = None
    coarse_ncb: List[Tuple[int, int, int, int]] = []
    ic_cores_px: List[Tuple[int, int, int, int]] = []
    if detector is not None and len(active) > 1:
        coarse_vr, plan = detect_large_schematic_tiled(bgr, detector, plan=plan)
        coarse_ncb = detect_non_circuit_blocks(plan, coarse_vr)
        ic_cores_px = _plan_dedicated_ic_cores(
            coarse_vr, coarse_ncb, inner_bx_px, inner_by_px, plan.tile_size, est_sym, W, H
        )
    t_plan = time.perf_counter() - t0

    ic_cores_sch: List[Tuple[int, int, int, int]] = [
        (_snap(cx0 * RS + OFFSET), _snap(cy0 * RS + OFFSET), _snap(cx1 * RS + OFFSET), _snap(cy1 * RS + OFFSET))
        for cx0, cy0, cx1, cy1 in ic_cores_px
    ]

    tile_opts_dict = opts.model_dump()
    tile_opts_dict.update(
        unified_tiling=False,
        auto_deskew=False,
        crop_x=None,
        crop_y=None,
        crop_w=None,
        crop_h=None,
        normalize_symbol_scale=False,
    )
    tile_opts = CVOptions(**tile_opts_dict)
    skip_tile_global_ocr = bool(opts.enable_ocr and sheet_ocr_mode == "full")

    # Build regular tile jobs (skipping any tile completely inside a coarse non-circuit block)
    jobs: List[_TileJob] = []
    skipped_ncb = 0
    for w in active:
        cx0, cx1 = core_x[w.x0]
        cy0, cy1 = core_y[w.y0]
        if coarse_ncb and any(
            bx0 <= w.x0 and by0 <= w.y0 and w.x1 <= bx1 and w.y1 <= by1 for bx0, by0, bx1, by1 in coarse_ncb
        ):
            skipped_ncb += 1
            continue
        # Also skip regular tile if its entire core is covered by a single IC core
        if any(ix0 <= cx0 and iy0 <= cy0 and cx1 <= ix1 and cy1 <= iy1 for ix0, iy0, ix1, iy1 in ic_cores_px):
            continue
        seam_edges = (w.x0 > 0, w.y0 > 0, w.x1 < W, w.y1 < H)
        seam_margins: Optional[Tuple[int, int, int, int]] = None
        if seam_keep:
            ov_x = int(round(OVERLAP * (w.x1 - w.x0) * R))
            ov_y = int(round(OVERLAP * (w.y1 - w.y0) * R))
            seam_margins = (
                ov_x if w.x0 > 0 else 0,
                ov_y if w.y0 > 0 else 0,
                ov_x if w.x1 < W else 0,
                ov_y if w.y1 < H else 0,
            )
        jobs.append(
            _TileJob(
                idx=len(jobs),
                tile_id=w.tile_id,
                x0=w.x0,
                y0=w.y0,
                x1=w.x1,
                y1=w.y1,
                core_px=(cx0, cy0, cx1, cy1),
                is_ic_tile=False,
                seam_margins_px=seam_margins,
                seam_edges=seam_edges,
                tile_bgr=np.ascontiguousarray(bgr[w.y0 : w.y1, w.x0 : w.x1]),
            )
        )

    # Build dedicated whole-IC tile jobs (one per disjoint carved-out IC core)
    ic_pad = max(240, int(round(3.2 * est_sym)))
    for k, (cx0, cy0, cx1, cy1) in enumerate(ic_cores_px):
        pad_x = min(ic_pad, max(160, (2120 - (cx1 - cx0)) // 2)) if (cx1 - cx0) < 2120 else 120
        pad_y = min(ic_pad, max(160, (2120 - (cy1 - cy0)) // 2)) if (cy1 - cy0) < 2120 else 120
        wx0, wy0 = max(0, cx0 - pad_x), max(0, cy0 - pad_y)
        wx1, wy1 = min(W, cx1 + pad_x), min(H, cy1 + pad_y)
        seam_edges = (wx0 > 0, wy0 > 0, wx1 < W, wy1 < H)
        seam_margins = None
        if seam_keep:
            seam_margins = (
                int(round((cx0 - wx0) * R)) if wx0 > 0 else 0,
                int(round((cy0 - wy0) * R)) if wy0 > 0 else 0,
                int(round((wx1 - cx1) * R)) if wx1 < W else 0,
                int(round((wy1 - cy1) * R)) if wy1 < H else 0,
            )
        jobs.append(
            _TileJob(
                idx=len(jobs),
                tile_id=f"ic_tile_{k:02d}",
                x0=wx0,
                y0=wy0,
                x1=wx1,
                y1=wy1,
                core_px=(cx0, cy0, cx1, cy1),
                is_ic_tile=True,
                seam_margins_px=seam_margins,
                seam_edges=seam_edges,
                tile_bgr=np.ascontiguousarray(bgr[wy0:wy1, wx0:wx1]),
            )
        )

    n_workers = (
        max_workers
        or int(os.environ.get("RETROSCHEM_TILED_WORKERS", "0") or 0)
        or min(6, max(1, (os.cpu_count() or 2) // 2))
    )
    ocr_workers = _get_ocr_worker_engines(min(3, max(1, n_workers))) if opts.enable_ocr else [None]

    t1 = time.perf_counter()
    prev_cv_threads = cv2.getNumThreads()
    try:
        if n_workers > 1 and len(jobs) > 1:
            cv2.setNumThreads(1)
            with ThreadPoolExecutor(max_workers=min(n_workers, len(jobs))) as ex:
                outs = list(
                    ex.map(
                        lambda j: _run_one_tile(
                            j,
                            R,
                            S,
                            tile_opts,
                            ocr_engine=ocr_workers[j.idx % len(ocr_workers)],
                            skip_global_assign=skip_tile_global_ocr,
                        ),
                        jobs,
                    )
                )
        else:
            outs = [
                _run_one_tile(
                    j,
                    R,
                    S,
                    tile_opts,
                    ocr_engine=ocr_workers[j.idx % len(ocr_workers)],
                    skip_global_assign=skip_tile_global_ocr,
                )
                for j in jobs
            ]
    finally:
        cv2.setNumThreads(prev_cv_threads)
    t_tiles = time.perf_counter() - t1

    # ------------------------------------------------------------------ stitch
    t2 = time.perf_counter()
    sheet_x_max = _snap(W * RS + OFFSET)
    sheet_y_max = _snap(H * RS + OFFSET)
    sheet_x_min = _snap(OFFSET)
    sheet_y_min = _snap(OFFSET)
    bx_set = {_snap(c0 * RS + OFFSET) for c0, _ in core_x.values()} | {_snap(c1 * RS + OFFSET) for _, c1 in core_x.values()}
    by_set = {_snap(c0 * RS + OFFSET) for c0, _ in core_y.values()} | {_snap(c1 * RS + OFFSET) for _, c1 in core_y.values()}
    for ix0, iy0, ix1, iy1 in ic_cores_sch:
        bx_set.update((ix0, ix1))
        by_set.update((iy0, iy1))
    inner_bx = sorted(b for b in bx_set if b not in (sheet_x_min, sheet_x_max))
    inner_by = sorted(b for b in by_set if b not in (sheet_y_min, sheet_y_max))

    components: List[ComponentModel] = []
    comp_owner_tile: List[int] = []
    comp_is_ic_tile: List[bool] = []
    wires: List[Tuple[int, int, int, int]] = []
    junctions: List[Tuple[int, int]] = []
    labels: List[NetLabelModel] = []
    notes: List[TextNoteModel] = []
    cut_ends: Dict[Tuple[str, int], List[Tuple[int, int, int, int]]] = defaultdict(list)
    tile_stats = []
    wire_tile: List[int] = []

    for out in outs:
        job = jobs[out["idx"]]
        cx0, cy0, cx1, cy1 = job.core_px
        last_x, last_y = cx1 >= W, cy1 >= H
        Tx, Ty = _snap(job.x0 * RS), _snap(job.y0 * RS)
        rect = (_snap(cx0 * RS + OFFSET), _snap(cy0 * RS + OFFSET), _snap(cx1 * RS + OFFSET), _snap(cy1 * RS + OFFSET))
        excl_px = () if job.is_ic_tile else ic_cores_px
        excl_sch = () if job.is_ic_tile else ic_cores_sch

        n_kept = 0
        for comp in out["components"]:
            sb = comp.source_bbox
            if sb and len(sb) == 4:
                gx, gy = job.x0 + sb[0] + sb[2] / 2.0, job.y0 + sb[1] + sb[3] / 2.0
            else:
                gx, gy = ((comp.x + Tx - OFFSET) / RS, (comp.y + Ty - OFFSET) / RS)
            if not (_in_half_open(gx, cx0, cx1, last_x) and _in_half_open(gy, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx, gy, r, W, H) for r in excl_px):
                continue
            cd = comp.model_dump()
            cd["id"] = f"t{out['idx']}_{cd['id']}"
            cd["x"] = int(cd["x"]) + Tx
            cd["y"] = int(cd["y"]) + Ty
            if sb and len(sb) == 4:
                cd["source_bbox"] = [int(sb[0] + job.x0), int(sb[1] + job.y0), int(sb[2]), int(sb[3])]
            # Shift IC pin & coil tap pixel coordinates into global sheet coords, and namespace magnetic groups per tile
            ann_c = cd.get("annotations")
            if isinstance(ann_c, dict) and (ann_c.get("ic_pins") or ann_c.get("magnetic_group_id") or ann_c.get("coil_taps")):
                ann_c = dict(ann_c)
                if ann_c.get("ic_pins"):
                    shifted_pins = []
                    for ip in ann_c["ic_pins"]:
                        gp = dict(ip)
                        if "x" in gp:
                            gp["x"] = round(float(gp["x"]) + job.x0, 1)
                        if "y" in gp:
                            gp["y"] = round(float(gp["y"]) + job.y0, 1)
                        if "port_x" in gp:
                            gp["port_x"] = round(float(gp["port_x"]) + job.x0, 1)
                        if "port_y" in gp:
                            gp["port_y"] = round(float(gp["port_y"]) + job.y0, 1)
                        shifted_pins.append(gp)
                    ann_c["ic_pins"] = shifted_pins
                if ann_c.get("coil_taps"):
                    shifted_taps = []
                    for tp in ann_c["coil_taps"]:
                        gtp = dict(tp)
                        if "x" in gtp:
                            gtp["x"] = round(float(gtp["x"]) + job.x0, 1)
                        if "y" in gtp:
                            gtp["y"] = round(float(gtp["y"]) + job.y0, 1)
                        shifted_taps.append(gtp)
                    ann_c["coil_taps"] = shifted_taps
                if ann_c.get("magnetic_group_id"):
                    ann_c["magnetic_group_id"] = f"T{out['idx']}_{ann_c['magnetic_group_id']}"
                cd["annotations"] = ann_c
            components.append(ComponentModel(**cd))
            comp_owner_tile.append(out["idx"])
            comp_is_ic_tile.append(job.is_ic_tile)
            n_kept += 1

        for w in out["wires"]:
            g = (w[0] + Tx, w[1] + Ty, w[2] + Tx, w[3] + Ty)
            pieces = _clip_wire_excluding(g, rect, last_x, last_y, excl_sch, sheet_x_max, sheet_y_max)
            for cw, cuts in pieces:
                wi = len(wires)
                wires.append(cw)
                wire_tile.append(out["idx"])
                for axis, b, along, side in cuts:
                    cut_ends[(axis, b)].append((along, out["idx"], wi, side))

        for jx, jy in out["junctions"]:
            gx, gy = jx + Tx, jy + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                if not (excl_sch and any(_pt_in_rect(gx, gy, r, sheet_x_max, sheet_y_max) for r in excl_sch)):
                    junctions.append((gx, gy))

        for lb in out["labels"]:
            gx, gy = int(lb.x) + Tx, int(lb.y) + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                if excl_sch and any(_pt_in_rect(gx, gy, r, sheet_x_max, sheet_y_max) for r in excl_sch):
                    continue
                name = str(lb.name or "")
                if UNIQ_AUTO_LABELS and _AUTO_NET_NAME.match(name):
                    name = f"{name}_T{out['idx']}"
                labels.append(NetLabelModel(id=f"t{out['idx']}_{lb.id}", name=name, x=gx, y=gy))

        for nd in out["notes"]:
            gx, gy = int(nd.x) + Tx, int(nd.y) + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                if not (excl_sch and any(_pt_in_rect(gx, gy, r, sheet_x_max, sheet_y_max) for r in excl_sch)):
                    notes.append(TextNoteModel(id=f"t{out['idx']}_{nd.id}", text=nd.text, x=gx, y=gy, is_spice=nd.is_spice))

        tile_stats.append(
            {
                "tile": job.tile_id,
                "idx": out["idx"],
                "is_ic_tile": job.is_ic_tile,
                "x0": job.x0,
                "y0": job.y0,
                "Tx": Tx,
                "Ty": Ty,
                "runtime_s": out["runtime_s"],
                "components": len(out["components"]),
                "kept": n_kept,
                "wires": len(out["wires"]),
                "grid_scale": round(out["grid_scale"], 4),
                "dense": out["dense"],
            }
        )

    components = _dedupe_cross_seam_components(components, comp_owner_tile, comp_is_ic_tile)

    # Pair cut ends across every shared boundary (regular grid seams AND IC-core edges)
    joined = jogs = 0
    jog_specs: List[Tuple[str, int, int, int]] = []
    unmatched: List[Tuple[str, int, int, int, int, Optional[int]]] = []
    for (axis, b), ends in cut_ends.items():
        before = sorted((e for e in ends if e[3] == 1), key=lambda e: e[0])
        after = sorted((e for e in ends if e[3] == 0), key=lambda e: e[0])
        used = set()
        for e in before:
            best = None
            for k, f in enumerate(after):
                if k in used or f[1] == e[1]:
                    continue
                d = abs(f[0] - e[0])
                if d <= JOIN_TOL and (best is None or d < best[0]):
                    best = (d, k, f)
            if best is None:
                others = [abs(f[0] - e[0]) for f in after if f[1] != e[1]]
                unmatched.append((axis, b, e[0], e[1], 1, min(others) if others else None))
                continue
            used.add(best[1])
            joined += 1
            if best[0] != 0:
                a0, a1 = e[0], best[2][0]
                wires.append((b, a0, b, a1) if axis == "x" else (a0, b, a1, b))
                jog_specs.append((axis, b, a0, a1))
                jogs += 1
        for k, f in enumerate(after):
            if k not in used:
                others = [abs(e[0] - f[0]) for e in before if e[1] != f[1]]
                unmatched.append((axis, b, f[0], f[1], 0, min(others) if others else None))

    label_pts = [(int(lb.x), int(lb.y)) for lb in labels]
    near_joined = (
        _join_unmatched_cut_ends(unmatched, wires, wire_tile, components, junctions=junctions, labels=label_pts)
        if NEAR_JOIN
        else 0
    )
    band = 0.5 * OVERLAP * plan.tile_size * RS
    healed = _heal_dangling_tips(wires, components, junctions, label_pts, inner_bx, inner_by, band)
    wires, jogs_straightened = _straighten_seam_jogs(wires, jog_specs, components, junctions, labels)

    prot_pts = list(_pin_points(components)) + [(int(lb.x), int(lb.y)) for lb in labels]
    wires = _merge_collinear_at_crossings(wires, seed_junctions=junctions, protected_pts=prot_pts)

    pruned = 0
    if enforce_conn:
        n0 = len(wires)
        wires, labels = _enforce_connected(wires, components, junctions, labels)
        pruned = n0 - len(wires)

    seen = set()
    wire_models: List[WireModel] = []
    for x1, y1, x2, y2 in wires:
        key = (x1, y1, x2, y2) if (x1, y1) <= (x2, y2) else (x2, y2, x1, y1)
        if key in seen or (x1 == x2 and y1 == y2):
            continue
        seen.add(key)
        wire_models.append(WireModel(id=f"w{len(wire_models) + 1}", x1=key[0], y1=key[1], x2=key[2], y2=key[3]))
    junction_models, _topo_pre = _rebuild_clean_junctions(wire_models, components, labels, seed_junctions=junctions)
    t_stitch = time.perf_counter() - t2

    # ------------------------------------------------------------------ sheet-level OCR & reporting
    t3 = time.perf_counter()
    non_circuit_blocks = _detect_sheet_non_circuit_blocks(plan, components)
    if coarse_ncb:
        # Preserve coarse non-circuit blocks that still contain 0 kept circuit components
        comp_pts = [
            (c.source_bbox[0] + 0.5 * c.source_bbox[2], c.source_bbox[1] + 0.5 * c.source_bbox[3])
            for c in components
            if c.type != "ext_port" and c.source_bbox and len(c.source_bbox) == 4
        ]
        for blk in coarse_ncb:
            bx0, by0, bx1, by1 = blk
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in comp_pts):
                if blk not in non_circuit_blocks:
                    non_circuit_blocks.append(blk)

    sheet_tokens = _dedupe_sheet_tokens(outs, jobs, W, H, non_circuit_blocks)
    # Run downscaled interior OCR for any giant shaded IC/op-amp (>=350px) missing an interior part_number
    if opts.enable_ocr:
        big_ic_boxes = [
            tuple(int(v) for v in c.source_bbox)
            for c in components
            if c.type in ("ic", "opamp", "opamp2")
            and c.source_bbox
            and len(c.source_bbox) == 4
            and max(c.source_bbox[2], c.source_bbox[3]) >= 350
        ]
        if big_ic_boxes:
            gray_sheet = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            extra_ic_toks = ocr_oversized_ic_tokens(gray_sheet, bgr, big_ic_boxes, sheet_tokens)
            if extra_ic_toks:
                sheet_tokens = _dedupe_sheet_tokens(outs, jobs, W, H, non_circuit_blocks, extra_tokens=extra_ic_toks)

    if opts.enable_ocr and sheet_ocr_mode != "off":
        sheet_tokens, sheet_notes = _associate_sheet_ocr(components, wire_models, sheet_tokens, RS, sheet_ocr_mode)
        notes = sheet_notes

    sheet_w = max(880, _snap(W * RS + OFFSET * 2 + 80))
    sheet_h = max(680, _snap(H * RS + OFFSET * 2 + 80))
    clean_title = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip().title()
    schematic = SchematicModel(
        title=clean_title or "Vintage Circuit Diagram",
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        components=components,
        wires=wire_models,
        junctions=junction_models,
        labels=labels,
        notes=notes,
        image_transform={
            "scale": round(RS, 4),
            "offset_x": OFFSET,
            "offset_y": OFFSET,
            "img_width": img_meta.get("orig_width", W),
            "img_height": img_meta.get("orig_height", H),
        },
    )

    from ..netlist import extract_topology

    topo_final = extract_topology(schematic)
    _sync_ic_pin_nets(components, topo_final)

    detected_modules = _build_detected_modules(components, W, H, est_sym)
    layers_meta = _build_layers_meta(
        outs, components, wire_models, junction_models, sheet_tokens, notes, non_circuit_blocks, topo_final, RS
    )
    previews = _build_sheet_previews(bgr, components, wire_models, junction_models, sheet_tokens, non_circuit_blocks, RS)
    vector_svg = _build_compact_vector_svg(W, H, wire_models, components, junction_models, RS)
    t_post = time.perf_counter() - t3

    tokens_out = [
        {
            "text": t.text,
            "kind": t.role,
            "category": t.category,
            "direction": t.direction,
            "angle_deg": t.angle_deg,
            "bbox": list(t.bbox),
            "score": round(float(t.score), 2),
            "used": bool(t.assigned_element_id),
            "comp_hint": t.comp_hint,
        }
        for t in sheet_tokens
    ]
    ext_port_list = [
        {
            "name": c.refdes or c.value or (c.annotations or {}).get("port_label") or "",
            "pin_number": (c.annotations or {}).get("pin_number"),
            "edge_side": (c.annotations or {}).get("edge_side"),
            "kind": (c.annotations or {}).get("kind", "ext_port"),
            "x": int(c.source_bbox[0] + c.source_bbox[2] // 2) if c.source_bbox else c.x,
            "y": int(c.source_bbox[1] + c.source_bbox[3] // 2) if c.source_bbox else c.y,
            "confidence": c.confidence,
        }
        for c in components
        if c.type == "ext_port"
    ]

    runtime = time.perf_counter() - t0
    n_cut_ends = sum(len(v) for v in cut_ends.values())
    n_raw_unpaired = len(unmatched)
    n_final_unpaired = max(0, n_raw_unpaired - near_joined)
    tiling_stats = {
        "native_size": [W, H],
        "tile_size": int(plan.tile_size),
        "overlap": round(float(plan.overlap), 3),
        "estimated_symbol_px": round(float(plan.estimated_symbol_px), 1),
        "rows": int(plan.rows),
        "cols": int(plan.cols),
        "total_tiles": int(plan.total_tiles),
        "active_tiles": len(active),
        "skipped_tiles": int(plan.skipped_count),
        "skipped_ncb_tiles": int(skipped_ncb),
        "ic_tiles": len(ic_cores_px),
        "traced_tiles": len(jobs),
        "non_circuit_blocks": len(non_circuit_blocks),
        "stitched_nets": len(topo_final.nets),
        "portal_stitches": int(joined + near_joined),
        "resize_scale": R,
        "grid_scale": round(S, 4),
        "dense_tile_frac": round(dense_frac, 3),
        "workers": n_workers,
        "seam_keep": seam_keep,
        "sheet_ocr_mode": sheet_ocr_mode,
        "cut_ends": n_cut_ends,
        "cut_pairs_joined": joined,
        "raw_unpaired_cut_ends": n_raw_unpaired,
        "raw_unpaired_cut_pct": round(100.0 * n_raw_unpaired / max(1, n_cut_ends), 1),
        "near_joined_cut_ends": near_joined,
        "unpaired_cut_ends": unmatched if os.environ.get("RETROSCHEM_TILED_DEBUG") else n_final_unpaired,
        "unpaired_cut_pct": round(100.0 * n_final_unpaired / max(1, n_cut_ends), 1),
        "jog_wires": jogs,
        "jogs_straightened": jogs_straightened,
        "healed_tips": healed,
        "pruned_wires": pruned,
        "elapsed_ms": round(runtime * 1000.0, 1),
        "runtime_s": {
            "plan": round(t_plan, 1),
            "tiles": round(t_tiles, 1),
            "stitch": round(t_stitch, 1),
            "post": round(t_post, 1),
            "total": round(runtime, 1),
        },
        "tiles": tile_stats,
    }
    meta = {
        **img_meta,
        "work_width": W,
        "work_height": H,
        "skew_corrected_deg": 0.0,
        "dense_sheet_mode": False,
        "large_sheet_tiled": True,
        "unified_tiling": True,
        "tiling_stats": tiling_stats,
        "detected_modules": detected_modules,
        "non_circuit_blocks": [list(b) for b in non_circuit_blocks],
        "wire_segments_detected": len(wire_models),
        "junctions_detected": len(junction_models),
        "components_detected": len(components),
        "ocr_tokens_detected": len(tokens_out),
        "vector_primitives_detected": len(wire_models) + len(components),
        "vision_model_active": detector is not None,
        "vision_model_name": getattr(detector, "model_name", None) if detector is not None else None,
        "vision_detections": sum(o["vision_detections"] for o in outs),
        "vision_junctions": sum(o.get("vision_junctions", 0) for o in outs),
        "vision_crossings": sum(o.get("vision_crossings", 0) for o in outs),
        "traced_junctions": len(junction_models),
        "traced_crossings": sum(int(o.get("traced_crossings", 0)) for o in outs),
        "external_ports_detected": len(ext_port_list),
        "external_ports": ext_port_list,
        "layers": layers_meta,
        "quality_warning": None,
    }
    vector_summary = {
        "width": W,
        "height": H,
        "total_segments": len(wire_models),
        "wire_segments": len(wire_models),
        "symbol_segments": 0,
        "polylines": 0,
        "arcs": 0,
        "circles": 0,
        "rects": len(components),
        "triangles": 0,
        "junctions": len(junction_models),
        "avg_stroke_width": layers_meta["background"]["stroke_width"],
        "is_dense_sheet": False,
        "large_sheet_tiled": True,
    }
    return {
        "schematic": schematic,
        "meta": meta,
        "ocr_tokens": tokens_out,
        "previews": previews,
        "vector_summary": vector_summary,
        "vector_svg": vector_svg,
    }
