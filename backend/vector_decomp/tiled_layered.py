"""Full-sheet tiled perception + global wire tracing & CAD routing for large schematics (> LARGE_SHEET_MIN_PX).

Architecture (Plan Section 3.5 — Full-Sheet Global Wire Tracing):
  1. Tile plan (`vision_model.tiler.estimate_symbol_scale_and_plan_tiles`, ink-gated)
     + fast coarse YOLOv11n-Pose pre-scan (`detect_large_schematic_tiled`) to:
       a) identify non-circuit legend/package blocks up front so 0-component non-circuit
          tiles can be skipped;
       b) merge split collinear ICs/op-amps (`merge_collinear_ic_detections`) and carve out
          dedicated whole-IC tile windows + disjoint rectangular keep-cores so NO IC or
          op-amp is ever chopped in half by a tile seam.
  2. Tiled Perception ONLY (Layers 1, 2, 3 via `layers.run_layered_decomposition(..., skip_layer4=True)`):
       - Layer 1: background / dotted outlines (`dotted_mask`, `stroke_w`)
       - Layer 2: YOLO-Text + ElectronicsCRNN OCR + text removal (`tokens`, `no_text_binary`)
       - Layer 3: YOLO-Pose components + IC/op-amp/coil/port/transistor refinement
                  (`DetectedElement`s [components + GNDs], `dot_junctions`, `t_junctions`,
                  `plain_crossings`, `external_ports`) + per-tile local OCR rescues and
                  magnetic core-bar grouping (`core_bar_mask`).
       - Per-tile wire tracing and per-tile grid routing are COMPLETELY SKIPPED.
  3. Sheet-Global Perception Assembly (in working coordinates `(W_work, H_work)` at scale `R`):
       - Filter by exact tile keep-core ownership (dedicated IC tiles own `ic_cores_px`;
         regular tiles own `core_px \\ union(ic_cores_px)`), shift EVERY coordinate field
         into global working coordinates, and deduplicate cross-seam components, grounds,
         external ports, junctions, crossings, and OCR tokens.
       - Stitch per-tile core slices of `no_text_bin`, `dotted_mask`, and `core_bar_mask`
         into ONE seamless global `(H_work, W_work)` `uint8` canvas, paired with a
         lightweight global `VectorGraph(width=W_work, height=H_work, avg_stroke_width=...)`.
  4. ONE Global Complete-Circuit `wire_tracer` + ONE Global `grid_router`:
       - `trace_pin_connectivity(...)` runs ONCE across the complete schematic (using
         `WireFieldPredictor.predict_full_image(...)` Hann-feathered tiling + hybrid
         neural/analytical `WireCostField` + single-call SciPy C Dijkstra).
       - `project_trace_to_schematic_grid(...)` routes the complete schematic ONCE on
         the 16-unit CAD grid with ZERO tile seams, ZERO cut ends, and ZERO seam jogs.
  5. Sheet-global OCR association (`_associate_sheet_ocr`), topology extraction
     (`extract_topology`), IC pin net sync (`_sync_ic_pin_nets`), 5-stage `meta["layers"]`
     catalog parity, compact `vector_svg`, module clustering, and diagnostic previews.
"""

from __future__ import annotations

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

from ..common.geometry import (
    auto_grid_scale,
    encode_png_b64,
    iou_cover_xywh,
)
from ..models import (
    CVOptions,
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from .grid_router import project_trace_to_schematic_grid
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_schema import GraphTraceResult, TraceSegment, TracedCrossing, TracedJunction
from .wire_tracer import trace_pin_connectivity

logger = logging.getLogger(__name__)

GRID = 16
OFFSET = 48.0  # schematic offset (same as layers.extract_line_layer)
TILE_MIN_PX = int(os.environ.get("RETROSCHEM_TILED_MIN", "1024"))
TILE_MAX_PX = int(os.environ.get("RETROSCHEM_TILED_MAX", "1344"))
OVERLAP = 0.28

_MODEL_FROM_PART_TYPES = frozenset(
    {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"}
)

SHEET_OCR_MODE = os.environ.get("RETROSCHEM_TILED_OCR", "full").strip().lower()  # full | fill | off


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
    seam_edges: Tuple[bool, bool, bool, bool]
    tile_bgr: Optional[np.ndarray]


# --------------------------------------------------------------------------- per-tile perception worker
def _auto_grid_scale(comp_layer: Any, w: int) -> float:
    """Same formula as layers.extract_line_layer."""
    return auto_grid_scale(comp_layer.elements, w)


def _crop_core_mask(
    mask: Optional[np.ndarray],
    ly0: int,
    lx0: int,
    ch: int,
    cw: int,
) -> Optional[np.ndarray]:
    """Slice a tile mask to its exact core region; return None if empty."""
    if mask is None or ch <= 0 or cw <= 0:
        return None
    sub = mask[ly0 : ly0 + ch, lx0 : lx0 + cw]
    if sub.size == 0 or not np.any(sub):
        return None
    return np.ascontiguousarray(sub)


def _run_one_tile(
    job: _TileJob,
    R_eff: float,
    W_work: int,
    H_work: int,
    tile_opts: CVOptions,
    *,
    ocr_engine: Any,
    skip_global_assign: bool,
) -> Dict[str, Any]:
    """Run Layers 1-3 perception ONLY on one tile (ZERO per-tile wire tracing / routing)."""
    from ..common.scale import use_scale
    from ..cv_pipeline import _preprocess_vintage_image
    from ..ocr.engine import use_ocr_engine
    from . import layers as L
    from .magnetic_grouping import detect_and_annotate_magnetic_groups

    t0 = time.perf_counter()
    tile_bgr = job.tile_bgr
    assert tile_bgr is not None
    # Release reference on job immediately so tile BGR memory is freed once worker returns
    job.tile_bgr = None

    with use_scale(), use_ocr_engine(ocr_engine):
        gray, binary, rs, skew, dense = _preprocess_vintage_image(tile_bgr, tile_opts, scale_override=R_eff)
        h, w = binary.shape
        bgr_work = None
        if abs(skew) < 0.05:
            if tile_bgr.shape[:2] == binary.shape[:2]:
                bgr_work = tile_bgr
            else:
                interp = cv2.INTER_CUBIC if rs > 1.0 else cv2.INTER_AREA
                bgr_work = cv2.resize(tile_bgr, (w, h), interpolation=interp)

        decomp = L.run_layered_decomposition(
            gray,
            binary,
            bgr=bgr_work,
            enable_ocr=bool(tile_opts.enable_ocr),
            use_vision_model=bool(tile_opts.use_vision_model),
            is_dense_sheet=dense,
            min_wire_length=tile_opts.min_wire_length,
            resize_scale=rs,
            skip_layer4=True,
            is_tiled_crop=True,
            seam_edges=job.seam_edges,
        )
        bg = decomp.background
        text = decomp.text
        comp = decomp.components

        # Compute exact global & tile-local working core slice coordinates
        cx0, cy0, cx1, cy1 = job.core_px
        gx0 = max(0, min(W_work, int(round(cx0 * R_eff))))
        gy0 = max(0, min(H_work, int(round(cy0 * R_eff))))
        gx1 = max(gx0, min(W_work, int(round(cx1 * R_eff))))
        gy1 = max(gy0, min(H_work, int(round(cy1 * R_eff))))
        x0_w = int(round(job.x0 * R_eff))
        y0_w = int(round(job.y0 * R_eff))
        lx0 = max(0, min(w, gx0 - x0_w))
        ly0 = max(0, min(h, gy0 - y0_w))
        cw = max(0, min(gx1 - gx0, w - lx0))
        ch = max(0, min(gy1 - gy0, h - ly0))

        # Tile-local component-anchored OCR rescues (vertical flanking strips, subscript RefDes, oversized IC)
        if tile_opts.enable_ocr and comp.elements:
            circuit_els = [el for el in comp.elements if el.comp_type != "ext_port"]
            L._annotate_component_elements_with_ocr(
                bg,
                text,
                comp,
                circuit_els,
                is_dense_sheet=dense,
                core_bbox_px=(lx0, ly0, lx0 + cw, ly0 + ch),
                skip_global_assign=skip_global_assign,
            )

        # Strip single-hue colored annotations (e.g. red voltage callouts on Yamaha/Toshiba)
        wire_no_text_bin = L._strip_red_annotation_ink(text.no_text_binary, bg)

        # Per-tile magnetic winding grouping & core-bar pixel detection
        core_bar_mask: Optional[np.ndarray] = None
        if sum(1 for el in comp.elements if el.comp_type in ("ind", "ind_tapped")) >= 2:
            core_ink_bin = bg.orig_binary
            if (
                text.text_mask is not None
                and text.text_mask.shape == core_ink_bin.shape
                and np.any(text.text_mask)
            ):
                core_ink_bin = core_ink_bin.copy()
                core_ink_bin[text.text_mask > 0] = 0
            mag_grouping = detect_and_annotate_magnetic_groups(
                comp.elements,
                binary=core_ink_bin,
                dotted_mask=bg.dotted_mask,
                dotted_tracks=bg.dotted_tracks,
                ocr_tokens=text.tokens,
                bgr=bg.orig_bgr,
                stroke_w=bg.stroke_width,
            )
            core_bar_mask = mag_grouping.core_bar_mask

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
            dotted_tracks_global.append(
                ("H", job.y0 + float(coord) / rs, job.x0 + float(s0) / rs, job.x0 + float(s1) / rs)
            )
        else:
            dotted_tracks_global.append(
                ("V", job.x0 + float(coord) / rs, job.y0 + float(s0) / rs, job.y0 + float(s1) / rs)
            )

    no_text_core = (
        np.ascontiguousarray(wire_no_text_bin[ly0 : ly0 + ch, lx0 : lx0 + cw])
        if (ch > 0 and cw > 0)
        else None
    )
    dotted_core = _crop_core_mask(bg.dotted_mask, ly0, lx0, ch, cw)
    core_bar_core = _crop_core_mask(core_bar_mask, ly0, lx0, ch, cw)

    probs_core: Optional[np.ndarray] = None
    if bg.neural_probs_u8 is not None and ch > 0 and cw > 0 and h > 0 and w > 0:
        _, ph_t, pw_t = bg.neural_probs_u8.shape
        py0_c = max(0, min(ph_t - 1, int(round(ly0 * (float(ph_t) / float(h))))))
        py1_c = max(py0_c + 1, min(ph_t, int(round((ly0 + ch) * (float(ph_t) / float(h))))))
        px0_c = max(0, min(pw_t - 1, int(round(lx0 * (float(pw_t) / float(w))))))
        px1_c = max(px0_c + 1, min(pw_t, int(round((lx0 + cw) * (float(pw_t) / float(w))))))
        probs_core = np.ascontiguousarray(bg.neural_probs_u8[:, py0_c:py1_c, px0_c:px1_c])
    bg.neural_probs_u8 = None

    return {
        "idx": job.idx,
        "tile_id": job.tile_id,
        "is_ic_tile": job.is_ic_tile,
        "elements": comp.elements,
        "grounds": comp.grounds,
        "external_ports": comp.external_ports,
        "junction_tuples": comp.junction_tuples,
        "crossing_tuples": comp.crossing_tuples,
        "tokens": text.tokens,
        "core_paste_xywh": (gx0, gy0, cw, ch),
        "no_text_core": no_text_core,
        "dotted_core": dotted_core,
        "core_bar_core": core_bar_core,
        "probs_core": probs_core,
        "neural_outlines_used": bool(bg.neural_outlines_used),
        "resize_scale": float(rs),
        "dense": bool(dense),
        "vision_detections": len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        "vision_junctions": len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        "vision_crossings": len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        "plus_marks": plus_marks_global,
        "plus_junctions_suppressed": int((comp.fusion_stats or {}).get("plus_junctions_suppressed", 0)),
        "dotted_pixels_masked": int(np.count_nonzero(bg.dotted_mask)),
        "dotted_tracks": dotted_tracks_global,
        "dotted_counts": dict(bg.counts_by_kind or {}),
        "bg_healed": int(bg.healed_intersections),
        "text_pixels_masked": int(np.count_nonzero(text.text_mask)),
        "text_healed": int(text.healed_intersections),
        "stroke_width": float(bg.stroke_width),
        "vg_stroke_width": float(comp.vector_graph.avg_stroke_width),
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


# --------------------------------------------------------------------------- global perception assembly
def _in_half_open(v: float, lo: float, hi: float, last: bool) -> bool:
    return lo <= v < hi or (last and v == hi)


def _pt_in_rect(x: float, y: float, r: Tuple[int, int, int, int], max_x: int, max_y: int) -> bool:
    return _in_half_open(x, r[0], r[2], r[2] >= max_x) and _in_half_open(y, r[1], r[3], r[3] >= max_y)


def _shift_port_dict(p: Dict[str, Any], dx: float, dy: float, sc: float) -> Dict[str, Any]:
    gp = dict(p)
    for kx in ("x", "port_x", "badge_x"):
        if kx in gp and gp[kx] is not None:
            gp[kx] = round(dx + float(gp[kx]) * sc, 2)
    for ky in ("y", "port_y", "badge_y"):
        if ky in gp and gp[ky] is not None:
            gp[ky] = round(dy + float(gp[ky]) * sc, 2)
    return gp


def _shift_element_to_global_work(
    el: DetectedElement,
    tile_idx: int,
    dx_w: float,
    dy_w: float,
    sc_w: float,
    W_work: int,
    H_work: int,
) -> DetectedElement:
    """Copy `el` and shift ALL pixel coordinates (bbox, center, ports, IC pins, coil taps,
    tri_vertices, body_ring, plus_mark, arrow_anchors) cleanly into global working coords."""
    bx, by, bw, bh = el.bbox
    gbbox = (
        int(round(dx_w + bx * sc_w)),
        int(round(dy_w + by * sc_w)),
        max(1, int(round(bw * sc_w))),
        max(1, int(round(bh * sc_w))),
    )
    gcx = dx_w + float(el.cx) * sc_w
    gcy = dy_w + float(el.cy) * sc_w
    gports = [_shift_port_dict(p, dx_w, dy_w, sc_w) for p in (el.ports or ())]

    ann = dict(el.annotations or {})
    if ann.get("ic_pins"):
        ann["ic_pins"] = [_shift_port_dict(ip, dx_w, dy_w, sc_w) for ip in ann["ic_pins"]]
    if ann.get("coil_taps"):
        ann["coil_taps"] = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in ann["coil_taps"]]
    if ann.get("ports"):
        ann["ports"] = [_shift_port_dict(pt, dx_w, dy_w, sc_w) for pt in ann["ports"]]
    if ann.get("tri_vertices"):
        ann["tri_vertices"] = [
            [round(dx_w + float(v[0]) * sc_w, 1), round(dy_w + float(v[1]) * sc_w, 1)]
            for v in ann["tri_vertices"]
            if isinstance(v, (list, tuple)) and len(v) >= 2
        ]
    if ann.get("body_ring") and len(ann["body_ring"]) >= 3:
        br = ann["body_ring"]
        shifted_br = [
            round(dx_w + float(br[0]) * sc_w, 1),
            round(dy_w + float(br[1]) * sc_w, 1),
            round(float(br[2]) * sc_w, 1),
        ]
        if len(br) > 3:
            shifted_br.extend(br[3:])
        ann["body_ring"] = shifted_br
    if isinstance(ann.get("plus_mark"), dict) and "x" in ann["plus_mark"] and "y" in ann["plus_mark"]:
        pm = dict(ann["plus_mark"])
        pm["x"] = round(dx_w + float(pm["x"]) * sc_w, 1)
        pm["y"] = round(dy_w + float(pm["y"]) * sc_w, 1)
        ann["plus_mark"] = pm
    if isinstance(ann.get("arrow_anchors"), list) and len(ann["arrow_anchors"]) >= 3:
        aa = ann["arrow_anchors"]
        new_aa = list(aa)
        if isinstance(aa[0], (list, tuple)) and len(aa[0]) == 4:
            new_aa[0] = [
                int(round(dx_w + float(aa[0][0]) * sc_w)),
                int(round(dy_w + float(aa[0][1]) * sc_w)),
                max(1, int(round(float(aa[0][2]) * sc_w))),
                max(1, int(round(float(aa[0][3]) * sc_w))),
            ]
        for k_pt in (1, 2):
            if isinstance(aa[k_pt], (list, tuple)) and len(aa[k_pt]) >= 2:
                new_aa[k_pt] = [
                    round(dx_w + float(aa[k_pt][0]) * sc_w, 2),
                    round(dy_w + float(aa[k_pt][1]) * sc_w, 2),
                ]
        if len(new_aa) >= 4:
            new_aa[3] = [int(W_work), int(H_work)]
        ann["arrow_anchors"] = new_aa
    if ann.get("magnetic_group_id"):
        ann["magnetic_group_id"] = f"T{tile_idx}_{ann['magnetic_group_id']}"

    ev = dict(el.vector_evidence or {})
    if ev.get("coil_taps"):
        ev["coil_taps"] = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in ev["coil_taps"]]
    if ev.get("magnetic_group_id"):
        ev["magnetic_group_id"] = f"T{tile_idx}_{ev['magnetic_group_id']}"

    return DetectedElement(
        id=f"t{tile_idx}_{el.id}",
        comp_type=el.comp_type,
        bbox=gbbox,
        cx=gcx,
        cy=gcy,
        rotation=el.rotation,
        confidence=float(el.confidence),
        ports=gports,
        vector_evidence=ev,
        refdes=el.refdes,
        value=el.value,
        part_number=el.part_number,
        annotations=ann,
    )


def _dedupe_cross_seam_elements(
    elements: List[DetectedElement],
    owner_tile: List[int],
    is_ic_tile: List[bool],
) -> List[DetectedElement]:
    """Drop duplicate DetectedElements emitted by adjacent tiles when a wide symbol's center
    shifts slightly across a core boundary (preferring IC-tile, more IC pins/ports, higher conf)."""
    if len(elements) < 2:
        return elements
    from ..vision_model.fusion import TYPE_FAMILY

    order = sorted(
        range(len(elements)),
        key=lambda i: (
            1 if is_ic_tile[i] else 0,
            len((elements[i].annotations or {}).get("ic_pins") or ()),
            len(elements[i].ports or ()),
            float(elements[i].confidence or 0.0),
        ),
        reverse=True,
    )
    cell = 128
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        el = elements[i]
        bx, by, bw, bh = el.bbox
        area_i = float(max(1, bw * bh))
        fam_i = TYPE_FAMILY.get(el.comp_type, el.comp_type)
        ti = owner_tile[i]
        dup = False
        for gy in range(by // cell - 1, (by + bh) // cell + 2):
            for gx in range(bx // cell - 1, (bx + bw) // cell + 2):
                for j in grid.get((gx, gy), ()):
                    if owner_tile[j] == ti:
                        continue
                    oe = elements[j]
                    ox, oy, ow, oh = oe.bbox
                    ix0, iy0 = max(bx, ox), max(by, oy)
                    ix1, iy1 = min(bx + bw, ox + ow), min(by + bh, oy + oh)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    area_j = float(max(1, ow * oh))
                    iou = inter / max(1.0, area_i + area_j - inter)
                    cov = inter / max(1.0, min(area_i, area_j))
                    fam_j = TYPE_FAMILY.get(oe.comp_type, oe.comp_type)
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
    return [elements[i] for i in kept_indices]


def _dedupe_cross_seam_grounds(
    grounds: List[DetectedElement],
    owner_tile: List[int],
    is_ic_tile: List[bool],
    min_dist: float = 24.0,
) -> List[DetectedElement]:
    """Deduplicate ground symbols shifted slightly across a tile seam."""
    if len(grounds) < 2:
        return grounds
    order = sorted(
        range(len(grounds)),
        key=lambda i: (1 if is_ic_tile[i] else 0, float(grounds[i].confidence or 0.0)),
        reverse=True,
    )
    cell = 64
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        g = grounds[i]
        gx0, gy0 = int(g.cx) // cell, int(g.cy) // cell
        ti = owner_tile[i]
        dup = False
        for ny in range(gy0 - 1, gy0 + 2):
            for nx in range(gx0 - 1, gx0 + 2):
                for j in grid.get((nx, ny), ()):
                    if owner_tile[j] == ti:
                        continue
                    og = grounds[j]
                    if math.hypot(g.cx - og.cx, g.cy - og.cy) <= min_dist:
                        dup = True
                        break
                    iou, cov_a, cov_b = iou_cover_xywh(g.bbox, og.bbox)
                    if iou >= 0.35 or max(cov_a, cov_b) >= 0.60:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            grid[(gx0, gy0)].append(i)
    kept_indices.sort()
    return [grounds[i] for i in kept_indices]


def _dedupe_external_ports(
    ports: List[Any],
    owner_tile: List[int],
    is_ic_tile: List[bool],
    min_dist: float = 24.0,
) -> List[Any]:
    """Deduplicate ExternalPorts across adjacent tiles, preferring IC-tile / labeled / higher conf."""
    if len(ports) < 2:
        return ports
    order = sorted(
        range(len(ports)),
        key=lambda i: (
            1 if is_ic_tile[i] else 0,
            1 if (ports[i].pin_number or (ports[i].raw_text or "").strip()) else 0,
            float(ports[i].confidence or 0.0),
        ),
        reverse=True,
    )
    cell = max(32, int(math.ceil(min_dist * 2.0)))
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_indices: List[int] = []
    for i in order:
        p = ports[i]
        gx, gy = int(p.x) // cell, int(p.y) // cell
        ti = owner_tile[i]
        dup = False
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for j in grid.get((nx, ny), ()):
                    if owner_tile[j] == ti:
                        continue
                    op = ports[j]
                    if math.hypot(float(p.x) - float(op.x), float(p.y) - float(op.y)) <= min_dist:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept_indices.append(i)
            grid[(gx, gy)].append(i)
    kept_indices.sort()
    return [ports[i] for i in kept_indices]


def _dedupe_xyc_points(
    pts: Sequence[Tuple[float, float, float]],
    radius: float,
) -> List[Tuple[float, float, float]]:
    """Spatially deduplicate `(x, y, conf)` junction/crossing priors, keeping highest confidence."""
    if len(pts) < 2:
        return list(pts)
    ordered = sorted(pts, key=lambda t: float(t[2]), reverse=True)
    cell = max(16, int(math.ceil(radius)))
    r2 = float(radius) * float(radius)
    grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    kept: List[Tuple[float, float, float]] = []
    for x, y, c in ordered:
        gx, gy = int(x) // cell, int(y) // cell
        dup = False
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for ox, oy in grid.get((nx, ny), ()):
                    dx, dy = x - ox, y - oy
                    if dx * dx + dy * dy <= r2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept.append((round(float(x), 2), round(float(y), 2), round(float(c), 4)))
            grid[(gx, gy)].append((x, y))
    return kept


def _scale_tokens_to_work(
    sheet_tokens: Sequence[AnnotatedTextToken],
    R_eff: float,
) -> List[AnnotatedTextToken]:
    """Project native-coordinate `sheet_tokens` into working coordinates `(W_work, H_work)`."""
    out: List[AnnotatedTextToken] = []
    for tk in sheet_tokens:
        bx, by, bw, bh = tk.bbox
        if R_eff == 1.0:
            wbbox = (int(bx), int(by), int(bw), int(bh))
            wcx, wcy = float(tk.cx), float(tk.cy)
        else:
            wbbox = (
                int(round(bx * R_eff)),
                int(round(by * R_eff)),
                max(1, int(round(bw * R_eff))),
                max(1, int(round(bh * R_eff))),
            )
            wcx, wcy = float(tk.cx) * R_eff, float(tk.cy) * R_eff
        out.append(
            AnnotatedTextToken(
                text=tk.text,
                raw_text=tk.raw_text,
                cx=wcx,
                cy=wcy,
                bbox=wbbox,
                score=float(tk.score),
                role=tk.role,
                comp_hint=tk.comp_hint,
                parsed_value=tk.parsed_value,
                refdes_list=list(tk.refdes_list or []),
                assigned_element_id=None,
                direction=tk.direction,
                angle_deg=float(tk.angle_deg),
                category=tk.category,
            )
        )
    return out


def _build_global_net_flags(
    tokens_work: Sequence[AnnotatedTextToken],
    external_ports: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Build global Layer-4 rail/ground/external-port flags (matching `layers._build_layer4_rail_and_port_flags`)."""
    flags: List[Dict[str, Any]] = []
    for tok in tokens_work:
        if tok.role != "net":
            continue
        name = tok.text.strip()
        if not name:
            continue
        flags.append(
            {
                "name": name,
                "cx": float(tok.cx),
                "cy": float(tok.cy),
                "is_ground": name.upper() in ("0", "GND", "EARTH"),
                "category": tok.category or "net_label",
            }
        )

    if external_ports:
        ext_dicts = [p.to_net_flag_dict() for p in external_ports]
        # Spatial hash for O(1) dedup of non-GND text flags within 32px of external ports
        ext_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
        for ed in ext_dicts:
            ex, ey = float(ed["cx"]), float(ed["cy"])
            ext_grid[(int(ex) // 64, int(ey) // 64)].append((ex, ey))
        merged: List[Dict[str, Any]] = []
        for nf in flags:
            if nf.get("is_ground"):
                merged.append(nf)
                continue
            nx, ny = float(nf["cx"]), float(nf["cy"])
            gx, gy = int(nx) // 64, int(ny) // 64
            dup_ext = False
            for dyy in (-1, 0, 1):
                for dxx in (-1, 0, 1):
                    for ex, ey in ext_grid.get((gx + dxx, gy + dyy), ()):
                        if math.hypot(nx - ex, ny - ey) <= 32.0:
                            dup_ext = True
                            break
                    if dup_ext:
                        break
                if dup_ext:
                    break
            if not dup_ext:
                merged.append(nf)
        merged.extend(ext_dicts)
        return merged

    return flags


def _filter_disconnected_ext_ports(
    components: List[ComponentModel],
    comp_elements: List[DetectedElement],
    ext_port_start_idx: int,
    wire_models: Sequence[WireModel],
    trace_result: GraphTraceResult,
) -> Tuple[List[ComponentModel], List[DetectedElement]]:
    """Drop orphan `ext_port` components whose pin did not connect to any routed wire (O(N+M))."""
    if ext_port_start_idx >= len(components) or not wire_models:
        return components, comp_elements

    h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for w in wire_models:
        if w.y1 == w.y2:
            h_by_y[int(w.y1)].append((min(int(w.x1), int(w.x2)), max(int(w.x1), int(w.x2))))
        elif w.x1 == w.x2:
            v_by_x[int(w.x1)].append((min(int(w.y1), int(w.y2)), max(int(w.y1), int(w.y2))))

    def _touches_wire(px: int, py: int) -> bool:
        for yy in range(py - 2, py + 3):
            for lo, hi in h_by_y.get(yy, ()):
                if lo - 2 <= px <= hi + 2:
                    return True
        for xx in range(px - 2, px + 3):
            for lo, hi in v_by_x.get(xx, ()):
                if lo - 2 <= py <= hi + 2:
                    return True
        return False

    kept_comps: List[ComponentModel] = []
    kept_els: List[DetectedElement] = []
    idx_remap: Dict[int, int] = {}
    for old_i, (c_it, el_it) in enumerate(zip(components, comp_elements)):
        if c_it.type == "ext_port" and not _touches_wire(int(c_it.x), int(c_it.y)):
            continue
        idx_remap[old_i] = len(kept_comps)
        kept_comps.append(c_it)
        kept_els.append(el_it)

    if len(kept_comps) != len(components):
        trace_result.comp_touches = {
            idx_remap[k]: v for k, v in (trace_result.comp_touches or {}).items() if k in idx_remap
        }
        trace_result.net_to_comp_indices = {
            n: {idx_remap[i] for i in idxs if i in idx_remap}
            for n, idxs in (trace_result.net_to_comp_indices or {}).items()
        }
    return kept_comps, kept_els


# --------------------------------------------------------------------------- sheet-level OCR & metadata
def _detect_sheet_non_circuit_blocks(
    plan: Any,
    elements_or_comps: Sequence[Any],
    R_eff: float = 1.0,
) -> List[Tuple[int, int, int, int]]:
    from ..vision_model.schema import VisionDetection, VisionResult
    from ..vision_model.tiler import detect_non_circuit_blocks

    inv_r = 1.0 / max(1e-6, R_eff)
    dets = []
    for item in elements_or_comps:
        if isinstance(item, DetectedElement):
            ctype = item.comp_type
            if ctype == "ext_port" or not item.bbox or len(item.bbox) != 4:
                continue
            bx, by, bw, bh = (
                int(round(item.bbox[0] * inv_r)),
                int(round(item.bbox[1] * inv_r)),
                max(1, int(round(item.bbox[2] * inv_r))),
                max(1, int(round(item.bbox[3] * inv_r))),
            )
            conf = float(item.confidence or 0.8)
            rot = item.rotation
        else:
            ctype = item.type
            if ctype == "ext_port" or not item.source_bbox or len(item.source_bbox) != 4:
                continue
            bx, by, bw, bh = [int(v) for v in item.source_bbox]
            conf = float(item.confidence or 0.8)
            rot = item.rotation
        dets.append(
            VisionDetection(
                class_id=0,
                comp_type=ctype,
                confidence=conf,
                bbox=(bx, by, bw, bh),
                cx=bx + 0.5 * bw,
                cy=by + 0.5 * bh,
                rotation=rot,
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
) -> List[AnnotatedTextToken]:
    """Merge OCR tokens from all tiles in sheet native coords, preferring untruncated exact-known semantic tokens."""
    from ..ocr.parts import _KNOWN_PART_HINTS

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
        gx0, gx1 = x0 // cell - 1, x1 // cell + 1
        gy0, gy1 = y0 // cell - 1, y1 // cell + 1
        dup = False
        t_up = tok.text.strip().upper()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                for ki in grid.get((gx, gy), ()):
                    ot = kept[ki]
                    iou, cov_a, cov_b = iou_cover_xywh(tok.bbox, ot.bbox)
                    if iou >= 0.38 or max(cov_a, cov_b) >= 0.62:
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
    """Run sheet-level OCR association (`annotate_large_sheet_elements`) on global components & tokens."""
    from ..ocr.large_sheet import annotate_large_sheet_elements, reconcile_polcap_diode_spatial
    from ..vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS, is_inline_transistor, normalize_vintage_value
    from ..vision_model.fusion import _reconcile_borderline_classes_with_ocr
    from .layers import _merge_element_annotations, _update_component_type_preserving_pins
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


_encode_png_b64 = encode_png_b64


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
    dotted_preview_mask: Optional[np.ndarray] = None,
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

    bg_vis = prep_vis
    if dotted_preview_mask is not None and dotted_preview_mask.size > 0 and np.any(dotted_preview_mask):
        dm_s = (
            dotted_preview_mask
            if dotted_preview_mask.shape[:2] == (ph, pw)
            else cv2.resize(dotted_preview_mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
        )
        bg_vis = prep_vis.copy()
        bg_vis[dm_s > 0] = (45, 145, 255)  # BGR amber-orange matching layers.render_layer_previews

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
    bg_b64 = prep_b64 if bg_vis is prep_vis else _encode_png_b64(bg_vis)
    wire_b64 = _encode_png_b64(wire_img)
    det_b64 = _encode_png_b64(det_img)
    return {
        "original": _encode_png_b64(small),
        "preprocessed": prep_b64,
        "vectors": wire_b64,
        "wires": wire_b64,
        "detections": det_b64,
        "layer_background": bg_b64,
        "layer_text": _encode_png_b64(txt_img),
        "layer_text_removed": _encode_png_b64(txt_rem),
        "layer_components": det_b64,
        "layer_lines": wire_b64,
    }


def _build_detected_modules(comps: Sequence[ComponentModel], W: int, H: int, est_sym_px: float) -> List[Dict[str, Any]]:
    from .modules import cluster_detected_modules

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
    global_trace: GraphTraceResult,
    RS: float,
    R_eff: float,
    dotted_pixels_total: int,
    *,
    global_dotted_tracks_native: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    global_border_segments_count: int = 0,
    global_dotted_counts_override: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Build exact 5-stage `meta['layers']` catalog matching single-tile `layers.py`."""
    from .external_ports import ExternalPort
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
    is_neural_tracks = bool("neural_outline" in dotted_counts) or any(
        bool(o.get("neural_outlines_used")) for o in outs
    )
    for idx_tr, (orient_t, coord_t, s0_t, s1_t) in enumerate(dotted_tracks[:400], start=1):
        span_t = round(abs(float(s1_t) - float(s0_t)), 1)
        if orient_t == "H":
            bbox_tr = [int(round(min(s0_t, s1_t))), int(round(coord_t)) - 2, max(1, int(round(span_t))), 4]
        else:
            bbox_tr = [int(round(coord_t)) - 2, int(round(min(s0_t, s1_t))), 4, max(1, int(round(span_t)))]
        sub_t = "neural_outline" if is_neural_tracks else "outline"
        lbl_t = "neural outline" if is_neural_tracks else "outline track"
        bg_items.append(
            {
                "kind": "dotted_track",
                "subtype": sub_t,
                "orient": str(orient_t),
                "bbox": bbox_tr,
                "length": span_t,
                "label": f"{orient_t} {lbl_t} #{idx_tr} ({int(round(span_t))}px)",
            }
        )

    inv_rs = 1.0 / max(1e-6, RS)
    inv_r = 1.0 / max(1e-6, R_eff)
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
    traced_crossings_n = len(global_trace.traced_crossings or ())

    bg_summary = {
        "dotted_pixels_masked": int(dotted_pixels_total),
        "dotted_tracks": len(dotted_tracks),
        "border_segments": int(global_border_segments_count),
        "excluded_blocks": len(non_circuit_blocks),
        "counts_by_kind": dict(dotted_counts),
        "healed_intersections": sum(int(o.get("bg_healed", 0)) for o in outs),
        "stroke_width": avg_sw,
        "neural_outlines_used": is_neural_tracks,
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
        "ground_count": len(global_trace.valid_gnd_elements or ()),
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
        "traced_segments": len(global_trace.traced_segments or ()),
        "traced_junctions": len(global_trace.traced_junctions or ()),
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
        plain_crossings=[{"x": c.x, "y": c.y, "kind": "crossing", "confidence": 0.9, "source": c.source} for c in traced_cross],
        external_ports=ext_ports,
        lines_summary=lines_summary,
        trace_result=trace_proxy,
        labeling_summary=lbl_summary,
        notes=notes,
    )
    return {
        "architecture": "5_stage_layered_global",
        "pipeline_order": [
            "original",
            "layer_text",
            "layer_components",
            "layer_background",
            "layer_lines",
            "detections",
        ],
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
    from .external_ports import ExternalPort
    from .ic_pin_extractor import bind_traced_nets_to_ic_pins
    from .layers import build_line_layer_components, ocr_oversized_ic_tokens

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
    sheet_ocr_mode = os.environ.get("RETROSCHEM_TILED_OCR", SHEET_OCR_MODE).strip().lower()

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
    R_eff = R if abs(R - 1.0) > 0.02 else 1.0
    W_work = W if R_eff == 1.0 else max(1, int(round(W * R_eff)))
    H_work = H if R_eff == 1.0 else max(1, int(round(H * R_eff)))
    est_work = est_sym * R_eff
    S = float(np.clip(80.0 / max(24.0, est_work), 0.75, 2.2))
    RS = R_eff * S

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

    # Build regular tile jobs (skipping any tile completely inside a coarse non-circuit block or IC core)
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
        if any(ix0 <= cx0 and iy0 <= cy0 and cx1 <= ix1 and cy1 <= iy1 for ix0, iy0, ix1, iy1 in ic_cores_px):
            continue
        seam_edges = (w.x0 > 0, w.y0 > 0, w.x1 < W, w.y1 < H)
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

    # ------------------------------------------------------------------ 1. Tiled perception (Layers 1-3 ONLY)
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
                            R_eff,
                            W_work,
                            H_work,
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
                    R_eff,
                    W_work,
                    H_work,
                    tile_opts,
                    ocr_engine=ocr_workers[j.idx % len(ocr_workers)],
                    skip_global_assign=skip_tile_global_ocr,
                )
                for j in jobs
            ]
    finally:
        cv2.setNumThreads(prev_cv_threads)
    t_tiles = time.perf_counter() - t1

    # ------------------------------------------------------------------ 2. Global perception assembly
    t2 = time.perf_counter()
    raw_elements: List[DetectedElement] = []
    el_owner_tile: List[int] = []
    el_is_ic_tile: List[bool] = []

    raw_grounds: List[DetectedElement] = []
    gnd_owner_tile: List[int] = []
    gnd_is_ic_tile: List[bool] = []

    raw_ext_ports: List[ExternalPort] = []
    ep_owner_tile: List[int] = []
    ep_is_ic_tile: List[bool] = []

    raw_yolo_junctions: List[Tuple[float, float, float]] = []
    raw_yolo_crossings: List[Tuple[float, float, float]] = []

    global_no_text_bin = np.zeros((H_work, W_work), dtype=np.uint8)
    global_dotted_mask = np.zeros((H_work, W_work), dtype=np.uint8)
    global_core_bar_mask = np.zeros((H_work, W_work), dtype=np.uint8)
    has_dotted_mask = False
    has_core_bar_mask = False
    global_dotted_counts: Dict[str, int] = defaultdict(int)
    tile_stats: List[Dict[str, Any]] = []

    # Paint regular tiles first, then dedicated IC tiles on top so IC cores take precedence cleanly
    paste_order = [o for o in outs if not o["is_ic_tile"]] + [o for o in outs if o["is_ic_tile"]]
    for out in paste_order:
        gx0, gy0, cw, ch = out["core_paste_xywh"]
        if cw > 0 and ch > 0:
            nt_c = out["no_text_core"]
            if nt_c is not None:
                global_no_text_bin[gy0 : gy0 + ch, gx0 : gx0 + cw] = nt_c
            dt_c = out["dotted_core"]
            if dt_c is not None:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = dt_c
                has_dotted_mask = True
            elif out["is_ic_tile"]:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = 0
            cb_c = out["core_bar_core"]
            if cb_c is not None:
                global_core_bar_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = cb_c
                has_core_bar_mask = True
            elif out["is_ic_tile"]:
                global_core_bar_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = 0
        # Drop per-tile mask refs as soon as copied into global canvas
        out["no_text_core"] = None
        out["dotted_core"] = None
        out["core_bar_core"] = None

    for out in outs:
        job = jobs[out["idx"]]
        cx0, cy0, cx1, cy1 = job.core_px
        last_x, last_y = cx1 >= W, cy1 >= H
        excl_px = () if job.is_ic_tile else ic_cores_px
        rs = float(out.get("resize_scale") or R_eff)
        sc_w = R_eff / max(1e-6, rs)
        dx_w = float(job.x0) * R_eff
        dy_w = float(job.y0) * R_eff
        Tx, Ty = _snap(job.x0 * RS), _snap(job.y0 * RS)

        for k_dc, v_dc in (out.get("dotted_counts") or {}).items():
            global_dotted_counts[str(k_dc)] += int(v_dc)

        n_kept = 0
        for el in out["elements"]:
            gx_nat = job.x0 + float(el.cx) / rs
            gy_nat = job.y0 + float(el.cy) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            shifted_el = _shift_element_to_global_work(el, out["idx"], dx_w, dy_w, sc_w, W_work, H_work)
            raw_elements.append(shifted_el)
            el_owner_tile.append(out["idx"])
            el_is_ic_tile.append(job.is_ic_tile)
            n_kept += 1

        for gnd in out["grounds"]:
            gx_nat = job.x0 + float(gnd.cx) / rs
            gy_nat = job.y0 + float(gnd.cy) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            raw_grounds.append(_shift_element_to_global_work(gnd, out["idx"], dx_w, dy_w, sc_w, W_work, H_work))
            gnd_owner_tile.append(out["idx"])
            gnd_is_ic_tile.append(job.is_ic_tile)

        for ep in out["external_ports"]:
            gx_nat = job.x0 + float(ep.x) / rs
            gy_nat = job.y0 + float(ep.y) / rs
            if not (_in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y)):
                continue
            if excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px):
                continue
            raw_ext_ports.append(
                ExternalPort(
                    x=dx_w + float(ep.x) * sc_w,
                    y=dy_w + float(ep.y) * sc_w,
                    pin_number=ep.pin_number,
                    label_name=ep.label_name,
                    edge_side=ep.edge_side,
                    wire_dir=ep.wire_dir,
                    confidence=float(ep.confidence),
                    kind=ep.kind,
                    raw_text=ep.raw_text,
                    center_x=(dx_w + float(ep.center_x) * sc_w) if ep.center_x > 0.0 else 0.0,
                    center_y=(dy_w + float(ep.center_y) * sc_w) if ep.center_y > 0.0 else 0.0,
                    radius=float(ep.radius) * sc_w,
                    source=ep.source,
                    base_label=ep.base_label,
                )
            )
            ep_owner_tile.append(out["idx"])
            ep_is_ic_tile.append(job.is_ic_tile)

        for jx, jy, jc in out["junction_tuples"]:
            gx_nat = job.x0 + float(jx) / rs
            gy_nat = job.y0 + float(jy) / rs
            if _in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y):
                if not (excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px)):
                    raw_yolo_junctions.append((dx_w + float(jx) * sc_w, dy_w + float(jy) * sc_w, float(jc)))

        for kx, ky, kc in out["crossing_tuples"]:
            gx_nat = job.x0 + float(kx) / rs
            gy_nat = job.y0 + float(ky) / rs
            if _in_half_open(gx_nat, cx0, cx1, last_x) and _in_half_open(gy_nat, cy0, cy1, last_y):
                if not (excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px)):
                    raw_yolo_crossings.append((dx_w + float(kx) * sc_w, dy_w + float(ky) * sc_w, float(kc)))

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
                "components": len(out["elements"]),
                "kept": n_kept,
                "wires": 0,
                "grid_scale": round(S, 4),
                "dense": out["dense"],
            }
        )

    sws = [float(o.get("stroke_width") or 2.0) for o in outs if o.get("stroke_width")]
    median_stroke_w = round(float(np.median(sws)), 2) if sws else 2.2
    comp_vg_sws = [
        (float(o["vg_stroke_width"]), int(ts_row["kept"]))
        for o, ts_row in zip(outs, tile_stats)
        if o.get("vg_stroke_width") and int(ts_row["kept"]) > 0
    ]
    if comp_vg_sws:
        tot_wt = sum(wt for _, wt in comp_vg_sws)
        median_vg_stroke_w = round(sum(v * wt for v, wt in comp_vg_sws) / float(tot_wt), 2)
    else:
        vg_sws = [float(o.get("vg_stroke_width") or 0.0) for o in outs if o.get("vg_stroke_width")]
        median_vg_stroke_w = round(float(np.median(vg_sws)), 2) if vg_sws else median_stroke_w

    global_elements = _dedupe_cross_seam_elements(raw_elements, el_owner_tile, el_is_ic_tile)
    global_grounds = _dedupe_cross_seam_grounds(raw_grounds, gnd_owner_tile, gnd_is_ic_tile, min_dist=24.0 * R_eff)
    global_external_ports = _dedupe_external_ports(raw_ext_ports, ep_owner_tile, ep_is_ic_tile, min_dist=24.0 * R_eff)
    dedup_pt_r = max(8.0, median_vg_stroke_w * 3.0)
    global_yolo_junctions = _dedupe_xyc_points(raw_yolo_junctions, radius=dedup_pt_r)
    global_yolo_crossings = _dedupe_xyc_points(raw_yolo_crossings, radius=dedup_pt_r)

    # Identify final non-circuit blocks & deduplicate sheet OCR tokens ahead of global wire tracing
    non_circuit_blocks = _detect_sheet_non_circuit_blocks(plan, global_elements, R_eff=R_eff)
    if coarse_ncb:
        inv_r = 1.0 / max(1e-6, R_eff)
        comp_pts = [(el.cx * inv_r, el.cy * inv_r) for el in global_elements if el.comp_type != "ext_port"]
        for blk in coarse_ncb:
            bx0, by0, bx1, by1 = blk
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in comp_pts):
                if blk not in non_circuit_blocks:
                    non_circuit_blocks.append(blk)

    sheet_tokens = _dedupe_sheet_tokens(outs, jobs, W, H, non_circuit_blocks)

    # Build global working BGR & grayscale images (reused for oversized IC OCR and global wire tracer)
    if W_work == W and H_work == H:
        work_bgr = bgr
    else:
        interp_w = cv2.INTER_CUBIC if R_eff > 1.0 else cv2.INTER_AREA
        work_bgr = cv2.resize(bgr, (W_work, H_work), interpolation=interp_w)
    work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(work_gray[:: max(1, H_work // 256), :: max(1, W_work // 256)])) < 115.0:
        work_gray = 255 - work_gray

    # Downscaled interior OCR for giant shaded ICs/op-amps (>=350px) missing an interior part_number
    if opts.enable_ocr:
        inv_r = 1.0 / max(1e-6, R_eff)
        big_ic_boxes = [
            (
                int(round(el.bbox[0] * inv_r)),
                int(round(el.bbox[1] * inv_r)),
                max(1, int(round(el.bbox[2] * inv_r))),
                max(1, int(round(el.bbox[3] * inv_r))),
            )
            for el in global_elements
            if el.comp_type in ("ic", "opamp", "opamp2")
            and max(el.bbox[2] * inv_r, el.bbox[3] * inv_r) >= 350.0
        ]
        if big_ic_boxes:
            gray_native = work_gray if (W_work == W and H_work == H) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            extra_ic_toks = ocr_oversized_ic_tokens(gray_native, bgr, big_ic_boxes, sheet_tokens)
            if extra_ic_toks:
                sheet_tokens = _dedupe_sheet_tokens(outs, jobs, W, H, non_circuit_blocks, extra_tokens=extra_ic_toks)

    global_tokens_work = _scale_tokens_to_work(sheet_tokens, R_eff)
    global_net_flags = _build_global_net_flags(global_tokens_work, global_external_ports)

    # Lightweight global VectorGraph (zero full-sheet Hough/skeletonization!)
    # Uses median `comp.vector_graph.avg_stroke_width` (matching single-tile `layers.py` exact parity)
    global_vg = VectorGraph(
        width=W_work,
        height=H_work,
        avg_stroke_width=median_vg_stroke_w,
        is_dense_sheet=bool(dense_frac > 0.5),
    )

    from ..common.scale import median_symbol_span, median_text_height, update_scale

    update_scale(
        stroke_w=median_vg_stroke_w,
        symbol_px=median_symbol_span(global_elements) or est_work,
        text_h=median_text_height(global_tokens_work),
    )

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return _snap(px * S + OFFSET), _snap(py * S + OFFSET)

    components, comp_elements, ext_port_start_idx = build_line_layer_components(
        global_elements,
        global_external_ports,
        px_to_sch=px_to_sch,
        grid_scale=S,
        offset_x=OFFSET,
        offset_y=OFFSET,
        resize_scale=R_eff,
    )
    # Preserve per-tile OCR labels when running in `fill` or `off` sheet OCR mode
    if opts.enable_ocr and sheet_ocr_mode != "full":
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

    # Phase 3A: Seamless Full-Sheet 6-Channel Neural Outline Stitching, Global Tracks/Shield Boxes
    # & Cached WireCostField (ZERO redundant ONNX forward passes when per-tile 6-ch probs stitched!)
    global_dotted_tracks: List[Tuple[str, float, float, float]] = []
    global_dotted_tracks_native: Optional[List[Tuple[str, float, float, float]]] = None
    global_border_segments_count = 0
    global_dotted_counts_override: Optional[Dict[str, int]] = None
    global_cost_field: Optional[Any] = None

    use_global_neural_outlines = False
    if opts.use_vision_model:
        try:
            from ..vision_model.wire_field import (
                build_neural_wire_cost_field,
                extract_neural_outline_tracks_and_mask,
                get_wire_field_predictor,
                is_neural_outlines_enabled,
            )

            any_tile_6ch = any(
                o.get("probs_core") is not None and o["probs_core"].ndim == 3 and o["probs_core"].shape[0] >= 6
                for o in outs
            )
            use_global_neural_outlines = bool(any_tile_6ch or is_neural_outlines_enabled())
        except Exception:
            logger.warning("tiled_layered: neural outline check failed", exc_info=True)
            use_global_neural_outlines = False

    if use_global_neural_outlines:
        try:
            from .magnetic_grouping import detect_and_annotate_magnetic_groups
            from .wire_schema import (
                _build_component_body_masks,
                _fill_small_pinholes,
                _is_valid_gnd_element,
                compute_lattice_stride,
            )

            lat_stride_glob = compute_lattice_stride(median_vg_stroke_w)
            lh_glob = (H_work + lat_stride_glob - 1) // lat_stride_glob
            lw_glob = (W_work + lat_stride_glob - 1) // lat_stride_glob

            # Build global component body mask once (used both for optional fallback inference and cached cost field)
            solid_glob = _fill_small_pinholes(global_no_text_bin, max_area=10)
            valid_gnds_glob = [g for g in global_grounds if _is_valid_gnd_element(g, solid_glob, comp_elements)]
            cb_glob, el_masks_glob, _ = _build_component_body_masks(
                H_work, W_work, comp_elements, valid_gnds_glob, global_vg, solid_glob, median_vg_stroke_w
            )

            nonempty_tiles = [o for o in paste_order if o["core_paste_xywh"][2] > 0 and o["core_paste_xywh"][3] > 0]
            all_have_6ch = bool(nonempty_tiles) and all(
                o.get("probs_core") is not None and o["probs_core"].ndim == 3 and o["probs_core"].shape[0] >= 6
                for o in nonempty_tiles
            )

            global_probs_u8: Optional[np.ndarray] = None
            if all_have_6ch:
                global_probs_u8 = np.zeros((6, lh_glob, lw_glob), dtype=np.uint8)
                for o in nonempty_tiles:
                    gx0, gy0, cw, ch = o["core_paste_xywh"]
                    pc = o["probs_core"]
                    gy0_l = max(0, min(lh_glob - 1, int(round(gy0 * (float(lh_glob) / float(H_work))))))
                    gy1_l = max(gy0_l + 1, min(lh_glob, int(round((gy0 + ch) * (float(lh_glob) / float(H_work))))))
                    gx0_l = max(0, min(lw_glob - 1, int(round(gx0 * (float(lw_glob) / float(W_work))))))
                    gx1_l = max(gx0_l + 1, min(lw_glob, int(round((gx0 + cw) * (float(lw_glob) / float(W_work))))))
                    th_l = gy1_l - gy0_l
                    tw_l = gx1_l - gx0_l
                    if pc.shape[1] == th_l and pc.shape[2] == tw_l:
                        global_probs_u8[:, gy0_l:gy1_l, gx0_l:gx1_l] = pc[:6]
                    else:
                        interp_p = (
                            cv2.INTER_AREA if (th_l < pc.shape[1] or tw_l < pc.shape[2]) else cv2.INTER_LINEAR
                        )
                        for ch_i in range(6):
                            global_probs_u8[ch_i, gy0_l:gy1_l, gx0_l:gx1_l] = cv2.resize(
                                pc[ch_i], (tw_l, th_l), interpolation=interp_p
                            )
            else:
                pred_glob = get_wire_field_predictor()
                if pred_glob.is_available() and pred_glob.has_outline_channel:
                    global_probs_u8 = pred_glob.predict_full_image(
                        work_bgr, cb_glob, out_stride=lat_stride_glob
                    )

            for o in outs:
                o["probs_core"] = None

            if global_probs_u8 is not None and global_probs_u8.shape[0] >= 6:
                p_h_g = global_probs_u8[0].astype(np.float32) * (1.0 / 255.0)
                p_v_g = global_probs_u8[1].astype(np.float32) * (1.0 / 255.0)
                p_d_g = global_probs_u8[2].astype(np.float32) * (1.0 / 255.0)
                p_wmax_g = np.maximum(np.maximum(p_h_g, p_v_g), p_d_g)
                p_out_g = global_probs_u8[5].astype(np.float32) * (1.0 / 255.0)

                global_dotted_mask, global_dotted_tracks, global_border_segments = (
                    extract_neural_outline_tracks_and_mask(
                        p_out_g,
                        global_no_text_bin,
                        stride=lat_stride_glob,
                        stroke_w=median_stroke_w,
                        p_wire_max_lat=p_wmax_g,
                        p_h_lat=p_h_g,
                        p_v_lat=p_v_g,
                    )
                )
                has_dotted_mask = bool(np.any(global_dotted_mask))
                global_vg.border_segments = list(global_border_segments)
                global_border_segments_count = len(global_border_segments)
                global_dotted_counts_override = {
                    "dotted": 0,
                    "dashed": 0,
                    "dash_dot": 0,
                    "neural_outline": len(global_dotted_tracks),
                }
                inv_r_tr = 1.0 / max(1e-6, R_eff)
                global_dotted_tracks_native = [
                    (orient_t, coord_t * inv_r_tr, s0_t * inv_r_tr, s1_t * inv_r_tr)
                    for orient_t, coord_t, s0_t, s1_t in global_dotted_tracks
                ]

                # Full-sheet magnetic grouping consuming seamless global neural shield boxes!
                if sum(1 for el in comp_elements if el.comp_type in ("ind", "ind_tapped")) >= 2:
                    mag_global = detect_and_annotate_magnetic_groups(
                        comp_elements,
                        binary=global_no_text_bin,
                        dotted_mask=global_dotted_mask,
                        dotted_tracks=global_dotted_tracks,
                        ocr_tokens=global_tokens_work,
                        bgr=work_bgr,
                        stroke_w=median_stroke_w,
                    )
                    if mag_global.core_bar_mask is not None and mag_global.core_bar_mask.shape == (H_work, W_work) and np.any(mag_global.core_bar_mask):
                        global_core_bar_mask = cv2.bitwise_or(global_core_bar_mask, mag_global.core_bar_mask)
                        has_core_bar_mask = True
                    if mag_global.groups:
                        from ..vintage_library import build_tapped_ind_custom_pins

                        for grp in mag_global.groups:
                            for m_idx in grp.member_indices:
                                if 0 <= m_idx < len(components):
                                    el_m = comp_elements[m_idx]
                                    comp_m = components[m_idx]
                                    if comp_m.annotations is None:
                                        comp_m.annotations = {}
                                    for mk in ("magnetic_group_id", "core_type", "magnetic_axis", "coupling_k"):
                                        if mk in (el_m.annotations or {}):
                                            comp_m.annotations[mk] = el_m.annotations[mk]
                                    if comp_m.type == "ind" and (el_m.annotations or {}).get("coil_taps"):
                                        taps_m = el_m.annotations["coil_taps"]
                                        cpins_m, cbbox_m = build_tapped_ind_custom_pins(taps_m)
                                        comp_m.custom_pins = cpins_m
                                        comp_m.custom_bbox = cbbox_m
                                        comp_m.annotations["is_tapped_coil"] = True
                                        comp_m.annotations["coil_taps"] = [dict(t) for t in taps_m]

                # Build cached global WireCostField from stitched 6-ch probs (ZERO extra ONNX calls!)
                global_cost_field = build_neural_wire_cost_field(
                    bgr=work_bgr,
                    gray=work_gray,
                    no_text_bin=global_no_text_bin,
                    elements=comp_elements,
                    el_masks=el_masks_glob,
                    probs_u8=global_probs_u8,
                    stroke_w=median_vg_stroke_w,
                    comp_body_mask=cb_glob,
                    ocr_tokens=global_tokens_work,
                    yolo_junctions=global_yolo_junctions,
                    yolo_crossings=global_yolo_crossings,
                    core_bar_mask=(global_core_bar_mask if has_core_bar_mask else None),
                    dotted_mask=(global_dotted_mask if has_dotted_mask else None),
                )
                del global_probs_u8
        except Exception:
            logger.warning("tiled_layered: global 6-ch neural outline assembly failed; falling back cleanly", exc_info=True)
            global_cost_field = None
            global_dotted_tracks = []
            global_dotted_tracks_native = None
            global_border_segments_count = 0
            global_dotted_counts_override = None
            for o in outs:
                o["probs_core"] = None
    else:
        for o in outs:
            o["probs_core"] = None

    dotted_pixels_total = int(np.count_nonzero(global_dotted_mask)) if has_dotted_mask else 0
    # Downscale dotted outline mask for `layer_background` preview BEFORE freeing full-res buffers
    dotted_preview_mask: Optional[np.ndarray] = None
    if has_dotted_mask:
        sc_prev = min(1.0, 1600.0 / max(1, max(H, W)))
        pw_p = max(1, int(round(W * sc_prev)))
        ph_p = max(1, int(round(H * sc_prev)))
        dotted_preview_mask = cv2.resize(global_dotted_mask, (pw_p, ph_p), interpolation=cv2.INTER_NEAREST)
    t_assemble = time.perf_counter() - t2

    # ------------------------------------------------------------------ 3. ONE Global Wire Trace
    t_tr0 = time.perf_counter()
    global_trace = trace_pin_connectivity(
        no_text_bin=global_no_text_bin,
        vg=global_vg,
        elements=list(comp_elements) + list(global_grounds),
        yolo_junctions=global_yolo_junctions,
        yolo_crossings=global_yolo_crossings,
        net_flags=global_net_flags,
        ocr_tokens=global_tokens_work,
        gray=work_gray,
        bgr=work_bgr,
        external_ports=global_external_ports,
        promote_boundary_ports=True,
        prune_unanchored_segments=True,
        seam_margins_px=None,
        core_bar_mask=(global_core_bar_mask if has_core_bar_mask else None),
        dotted_mask=(global_dotted_mask if has_dotted_mask else None),
        dotted_tracks=global_dotted_tracks,
        dotted_counts=dict(global_dotted_counts_override if global_dotted_counts_override is not None else global_dotted_counts),
        cost_field=global_cost_field,
    )
    t_global_trace = time.perf_counter() - t_tr0

    # Release large pixel buffers immediately before CAD grid routing
    del global_no_text_bin, global_dotted_mask, global_core_bar_mask, work_gray, global_cost_field

    # ------------------------------------------------------------------ 4. ONE Global CAD Grid Route
    t_rt0 = time.perf_counter()
    wire_models, junction_models, labels = project_trace_to_schematic_grid(
        trace=global_trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=global_net_flags,
        ocr_tokens=global_tokens_work,
        px_to_sch=px_to_sch,
        seam_sch_bounds=None,
    )
    components, comp_elements = _filter_disconnected_ext_ports(
        components, comp_elements, ext_port_start_idx, wire_models, global_trace
    )
    bind_traced_nets_to_ic_pins(comp_elements, components, global_trace)
    t_global_route = time.perf_counter() - t_rt0

    # Scale IC pin / coil tap coordinates back to native pixels if working scale R_eff != 1.0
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

    # ------------------------------------------------------------------ 5. Sheet-global OCR & reporting
    t3 = time.perf_counter()
    notes: List[TextNoteModel] = []
    if opts.enable_ocr and sheet_ocr_mode != "off":
        sheet_tokens, notes = _associate_sheet_ocr(components, wire_models, sheet_tokens, RS, sheet_ocr_mode)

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
        outs,
        components,
        wire_models,
        junction_models,
        sheet_tokens,
        notes,
        non_circuit_blocks,
        topo_final,
        global_trace,
        RS,
        R_eff,
        dotted_pixels_total,
        global_dotted_tracks_native=global_dotted_tracks_native,
        global_border_segments_count=global_border_segments_count,
        global_dotted_counts_override=global_dotted_counts_override,
    )
    previews = _build_sheet_previews(
        bgr,
        components,
        wire_models,
        junction_models,
        sheet_tokens,
        non_circuit_blocks,
        RS,
        dotted_preview_mask=dotted_preview_mask,
    )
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
        "global_wire_tracing": True,
        "portal_stitches": 0,
        "resize_scale": R_eff,
        "grid_scale": round(S, 4),
        "dense_tile_frac": round(dense_frac, 3),
        "workers": n_workers,
        "seam_keep": False,
        "sheet_ocr_mode": sheet_ocr_mode,
        "cut_ends": 0,
        "cut_pairs_joined": 0,
        "raw_unpaired_cut_ends": 0,
        "raw_unpaired_cut_pct": 0.0,
        "near_joined_cut_ends": 0,
        "unpaired_cut_ends": 0,
        "unpaired_cut_pct": 0.0,
        "jog_wires": 0,
        "jogs_straightened": 0,
        "healed_tips": 0,
        "pruned_wires": 0,
        "global_trace_s": round(t_global_trace, 2),
        "global_route_s": round(t_global_route, 2),
        "elapsed_ms": round(runtime * 1000.0, 1),
        "runtime_s": {
            "plan": round(t_plan, 1),
            "tiles": round(t_tiles, 1),
            "assemble": round(t_assemble, 1),
            "global_trace": round(t_global_trace, 1),
            "global_route": round(t_global_route, 1),
            "stitch": round(t_assemble + t_global_trace + t_global_route, 1),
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
        "traced_crossings": len(global_trace.traced_crossings or ()),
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
