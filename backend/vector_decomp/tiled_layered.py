"""Experimental unified large-sheet path: the proven layered pipeline on overlapping tiles + stitch.

Enabled by `CVOptions.unified_tiling` (env `RETROSCHEM_UNIFIED_TILING=1`); off by default, in which case
`cv_pipeline` keeps routing > LARGE_SHEET_MIN_PX sheets to `large_sheet/`.

Per sheet:
  1. Tile plan (`vision_model.tiler.estimate_symbol_scale_and_plan_tiles`, ink-gated) -> overlapping windows.
     The Keep-Core regions are rebuilt as an exact partition (cuts at the middle of each overlap band).
  2. ONE sheet-level working resize R and grid scale S (so every tile projects with the same affine
     map px -> schematic units and tiles compose by a pure 16-unit-grid translation).
  3. Every active tile runs the layered decomposition (`layers.py` Layers 1-4 + Stage 5) in a process pool,
     with anchor/stub pruning disabled within ~1 tile-overlap of non-sheet borders so seam wires survive.
  4. Stitch in sheet schematic coordinates: components / labels / notes are kept by the tile whose core
     contains them; wires are clipped to the core, cut ends on each shared seam are paired across tiles,
     dangling tips near seams are healed onto kept pins, and clean same-net junctions are emitted.
  5. Sheet-level OCR association (`ocr.large_sheet.annotate_large_sheet_elements`) runs across all stitched
     components and deduplicated sheet-wide OCR tokens to recover cross-seam & shared-legend part numbers
     and sheet-wide collision-free RefDes without disturbing Layer 4 pin positions.
"""

from __future__ import annotations

import base64
import math
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..models import CVOptions, ComponentModel, JunctionModel, NetLabelModel, SchematicModel, TextNoteModel, WireModel

GRID = 16
OFFSET = 48.0  # schematic offset (same as layers.extract_line_layer)
# Symbol-calibrated tile size (`18 * est_sym`, clamped to [1000, 1344]):
# 1000px on Pioneer/Yamaha avoids inner YOLO medium re-tiling (>1100px) and wins transistor net3OK (96.2%) + PNs (139),
# while 1344px on Toshiba keeps large 255px transistors inside YOLO's training scale (100% recall vs 16.7% at 1000px).
TILE_MIN_PX = int(os.environ.get("RETROSCHEM_TILED_MIN", "1000"))
TILE_MAX_PX = int(os.environ.get("RETROSCHEM_TILED_MAX", "1344"))
OVERLAP = 0.28
JOIN_TOL = 24  # schematic units: max along-boundary offset to pair cut wire ends of two tiles
HEAL_TOL = 24  # schematic units: max dangling-tip -> pin gap healed near core boundaries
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


def _process_tile(
    job: Tuple[int, np.ndarray, float, float, Dict[str, Any], Optional[Tuple[int, int, int, int]]]
) -> Dict[str, Any]:
    idx, tile_bgr, R, S, opt_dict, seam_margins_px = job
    from ..common.scale import context_stroke_width, median_text_height, update_scale, use_scale
    from ..cv_pipeline import _preprocess_vintage_image
    from . import layers as L

    t0 = time.perf_counter()
    opts = CVOptions(**opt_dict)
    with use_scale():
        gray, binary, rs, skew, dense = _preprocess_vintage_image(tile_bgr, opts, scale_override=R)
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
            bg, enable_ocr=bool(opts.enable_ocr), is_dense_sheet=dense, min_wire_length=opts.min_wire_length
        )
        update_scale(text_h=median_text_height(text.tokens))
        comp = L.extract_components_layer(
            bg,
            text,
            min_wire_length=opts.min_wire_length,
            gap_bridge=opts.gap_bridge,
            is_dense_sheet=dense,
            use_vision_model=bool(opts.use_vision_model),
            enable_local_ocr=bool(opts.enable_ocr),
        )
        auto = _auto_grid_scale(comp, w)
        line = L.extract_line_layer(
            bg,
            text,
            comp,
            resize_scale=rs,
            grid_scale_mult=S / auto,
            seam_margins_px=seam_margins_px,
        )
        comps, labels, notes, _stats = L.label_circuit_from_layers(
            bg, text, comp, line, enable_ocr=bool(opts.enable_ocr), is_dense_sheet=dense
        )
    vres = comp.vision_res
    return {
        "idx": idx,
        "components": [c.model_dump() for c in comps],
        "wires": [(int(x.x1), int(x.y1), int(x.x2), int(x.y2)) for x in line.wires],
        "junctions": [(int(j.x), int(j.y)) for j in line.junctions],
        "labels": [lb.model_dump() for lb in labels],
        "notes": [n.model_dump() for n in notes],
        "tokens": [
            {
                "text": t.text,
                "raw_text": t.raw_text,
                "cx": float(t.cx),
                "cy": float(t.cy),
                "kind": t.role,
                "role": t.role,
                "category": t.category,
                "direction": t.direction,
                "angle_deg": float(t.angle_deg),
                "bbox": [int(v) for v in t.bbox],
                "score": round(float(t.score), 3),
                "used": bool(t.assigned_element_id),
                "comp_hint": t.comp_hint,
                "parsed_value": t.parsed_value,
                "refdes_list": list(t.refdes_list or []),
            }
            for t in text.tokens
        ],
        "grid_scale": float(line.grid_scale),
        "resize_scale": float(rs),
        "dense": bool(dense),
        "vision_detections": len(getattr(vres, "detections", []) or []) if vres is not None else 0,
        "vision_junctions": len(getattr(vres, "junctions", []) or []) if vres is not None else 0,
        "vision_crossings": len(getattr(vres, "crossings", []) or []) if vres is not None else 0,
        "external_ports": len(comp.external_ports),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- tiling
def _partition(starts: Sequence[int], size: int, total: int) -> List[Tuple[int, int]]:
    """Exact core partition [c0, c1) per start: cuts at the middle of each overlap band."""
    out = []
    for i, s in enumerate(starts):
        c0 = 0 if i == 0 else (min(total, starts[i - 1] + size) + s) // 2
        c1 = total if i == len(starts) - 1 else (min(total, s + size) + starts[i + 1]) // 2
        out.append((c0, c1))
    return out


def _sheet_resize(bgr: np.ndarray, windows: Sequence[Any], tile: int) -> Tuple[float, float]:
    """Sheet-level working resize: the layered path upscales dense < 1500 px images by 1850/max(h, w);
    use that for every tile when most active tiles are dense (edge density > 0.105), else 1.0."""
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


# --------------------------------------------------------------------------- stitching helpers
def _in_half_open(v: float, lo: float, hi: float, last: bool) -> bool:
    return lo <= v < hi or (last and v == hi)


def _clip_wire(
    w: Tuple[int, int, int, int], rect: Tuple[int, int, int, int], last_x: bool, last_y: bool
) -> Optional[Tuple[Tuple[int, int, int, int], List[Tuple[str, int, int, int]]]]:
    """Clip to core rect (X0, Y0, X1, Y1). Returns the clipped wire and its cut ends as
    (axis, boundary, along, end) with axis 'x' for a vertical cut line x=boundary."""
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
            continue
    return pts


def _heal_dangling_tips(
    wires: List[Tuple[int, int, int, int]],
    comps: Sequence[ComponentModel],
    junctions: Sequence[Tuple[int, int]],
    labels: Sequence[Tuple[int, int]],
    bounds_x: Sequence[int],
    bounds_y: Sequence[int],
    band: float,
) -> int:
    """Dangling wire tips within `band` of an internal core boundary (where a neighbour tile's dropped
    copy of a component sat) are joined to the nearest kept pin within HEAL_TOL (L-shaped if needed)."""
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
        qx, qy = best[1]
        if qx != px and qy != py:
            new_wires.append((px, py, qx, py))
            new_wires.append((qx, py, qx, qy))
        else:
            new_wires.append((px, py, qx, qy))
        added += 1
    wires.extend(new_wires)
    return added


def _join_unmatched_cut_ends(
    unmatched: Sequence[Tuple[str, int, int, int, int, Optional[int]]],
    wires: List[Tuple[int, int, int, int]],
    wire_tile: Sequence[int],
    comps: Sequence[ComponentModel],
) -> int:
    """An unpaired cut end (neighbour wire stops short of the cut, e.g. at its dropped copy of a symbol)
    is joined (L-shaped) to the nearest wire end of ANOTHER tile or pin within NEAR_TOL."""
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
        if axis == "x":  # horizontal wire cut by a vertical line: run horizontally first
            segs = [(px, py, qx, py), (qx, py, qx, qy)]
        else:
            segs = [(px, py, px, qy), (px, qy, qx, qy)]
        wires.extend(s for s in segs if (s[0], s[1]) != (s[2], s[3]))
        added += 1
    return added


def _enforce_connected(
    wires: List[Tuple[int, int, int, int]],
    comps: Sequence[ComponentModel],
    junctions: Sequence[Tuple[int, int]],
    labels: List[NetLabelModel],
) -> Tuple[List[Tuple[int, int, int, int]], List[NetLabelModel]]:
    """Re-apply the layered path's zero-dangling / component-anchored wire invariant on the stitched
    sheet (removes cut stubs that found no partner and floating fragments)."""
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
    """Emit junctions strictly at degree >= 3 same-net intersections (0 bogus L-corner dots) while
    preserving true 4-way dot junctions from `seed_junctions`, and return topology."""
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
    active: Sequence[Any],
    W: int,
    H: int,
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
) -> List[Any]:
    """Merge OCR tokens from all tiles in sheet coords, preferring untruncated interior semantic tokens."""
    from .schema import AnnotatedTextToken

    cands: List[Tuple[Tuple[int, int, int, float, float], AnnotatedTextToken]] = []
    for out in outs:
        win = active[out["idx"]]
        rs = float(out.get("resize_scale") or 1.0)
        for tk in out["tokens"]:
            bx0, by0, bw0, bh0 = tk["bbox"]
            gx0 = win.x0 + bx0 / rs
            gy0 = win.y0 + by0 / rs
            gw = max(1.0, bw0 / rs)
            gh = max(1.0, bh0 / rs)
            gcx = win.x0 + float(tk.get("cx", bx0 + 0.5 * bw0)) / rs
            gcy = win.y0 + float(tk.get("cy", by0 + 0.5 * bh0)) / rs
            if any(x0 <= gcx <= x1 and y0 <= gcy <= y1 for x0, y0, x1, y1 in non_circuit_blocks):
                continue
            # Distance from any non-sheet edge of this tile
            d_edges = []
            if win.x0 > 0:
                d_edges.append(gx0 - win.x0)
            if win.x1 < W:
                d_edges.append(win.x1 - (gx0 + gw))
            if win.y0 > 0:
                d_edges.append(gy0 - win.y0)
            if win.y1 < H:
                d_edges.append(win.y1 - (gy0 + gh))
            edge_margin = min(d_edges) if d_edges else 999.0
            not_clipped = 1 if edge_margin >= 14.0 else 0
            role = str(tk.get("role") or tk.get("kind") or "other")
            is_sem = 1 if role != "other" else 0
            txt = str(tk.get("text") or "")
            sc = float(tk.get("score") or 0.0)
            tok = AnnotatedTextToken(
                text=txt,
                raw_text=str(tk.get("raw_text") or txt),
                cx=round(gcx, 2),
                cy=round(gcy, 2),
                bbox=(int(round(gx0)), int(round(gy0)), max(1, int(round(gw))), max(1, int(round(gh)))),
                score=sc,
                role=role,
                comp_hint=tk.get("comp_hint"),
                parsed_value=tk.get("parsed_value"),
                refdes_list=list(tk.get("refdes_list") or []),
                assigned_element_id=None,
                direction=str(tk.get("direction") or "H"),
                angle_deg=float(tk.get("angle_deg") or 0.0),
                category=str(tk.get("category") or ""),
            )
            prio = (not_clipped, is_sem, len(txt), sc, min(edge_margin, 200.0))
            cands.append((prio, tok))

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
    from ..ocr.large_sheet import annotate_large_sheet_elements
    from ..vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS, normalize_vintage_value
    from ..vision_model.fusion import _reconcile_borderline_classes_with_ocr
    from .large_sheet.detections import _reconcile_polcap_diode_spatial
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

    _reconcile_polcap_diode_spatial(elements, sheet_tokens)
    elements, sheet_tokens, _net_flags = annotate_large_sheet_elements(elements, sheet_tokens)
    _reconcile_borderline_classes_with_ocr(elements)

    # In "fill" mode, preserve tile-level refdes/value/part_number where already present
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
            if comp.type in TRANSISTOR_TYPES and el.comp_type in TRANSISTOR_TYPES and not comp.custom_pins:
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


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _build_lightweight_previews(
    bgr: np.ndarray,
    comps: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    RS: float,
    max_side: int = 1200,
) -> Dict[str, str]:
    """Fast scaled PNG previews matching the 5 standard preview keys."""
    H, W = bgr.shape[:2]
    sc = min(1.0, float(max_side) / max(1, max(H, W)))
    pw, ph = max(1, int(round(W * sc))), max(1, int(round(H * sc)))
    small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    det_img = small.copy()
    for c in comps:
        if not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = c.source_bbox
        x0, y0 = int(round(bx * sc)), int(round(by * sc))
        x1, y1 = int(round((bx + bw) * sc)), int(round((by + bh) * sc))
        cv2.rectangle(det_img, (x0, y0), (x1, y1), (0, 180, 0), 1)
    wire_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    inv_rs = sc / max(1e-6, RS)
    for w in wires:
        p1 = (int(round((w.x1 - OFFSET) * inv_rs)), int(round((w.y1 - OFFSET) * inv_rs)))
        p2 = (int(round((w.x2 - OFFSET) * inv_rs)), int(round((w.y2 - OFFSET) * inv_rs)))
        cv2.line(wire_img, p1, p2, (220, 80, 0), 1)
    wire_b64 = _encode_png_b64(wire_img)
    return {
        "original": _encode_png_b64(small),
        "preprocessed": _encode_png_b64(gray),
        "vectors": wire_b64,
        "wires": wire_b64,
        "detections": _encode_png_b64(det_img),
    }


def _build_detected_modules(comps: Sequence[ComponentModel], W: int, H: int, est_sym_px: float) -> List[Dict[str, Any]]:
    from .large_sheet.modules import cluster_detected_modules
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


# --------------------------------------------------------------------------- main entry
def extract_tiled_layered(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    from ..vision_model.tiler import estimate_symbol_scale_and_plan_tiles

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
    active = [w for w in plan.windows if w.active]
    R, dense_frac = _sheet_resize(bgr, active, plan.tile_size)
    est_work = float(plan.estimated_symbol_px or 80.0) * R
    S = float(np.clip(80.0 / max(24.0, est_work), 0.75, 2.2))
    RS = R * S
    t_plan = time.perf_counter() - t0

    tile_opts = opts.model_dump()
    tile_opts.update(
        unified_tiling=False, auto_deskew=False, crop_x=None, crop_y=None, crop_w=None, crop_h=None,
        normalize_symbol_scale=False,
    )
    jobs = []
    for i, w in enumerate(active):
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
        jobs.append((i, np.ascontiguousarray(bgr[w.y0:w.y1, w.x0:w.x1]), R, S, tile_opts, seam_margins))

    n_workers = (
        max_workers
        or int(os.environ.get("RETROSCHEM_TILED_WORKERS", "0") or 0)
        or min(8, max(1, (os.cpu_count() or 2) - 2))
    )
    t1 = time.perf_counter()
    cache = os.environ.get("RETROSCHEM_TILED_CACHE")  # debug: reuse per-tile outputs when re-tuning the stitch
    if cache and os.path.exists(cache):
        import pickle

        with open(cache, "rb") as fh:
            outs = pickle.load(fh)
    elif n_workers <= 1 or len(jobs) <= 1:
        outs = [_process_tile(j) for j in jobs]
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            outs = list(ex.map(_process_tile, jobs, chunksize=1))
    if cache and not os.path.exists(cache):
        import pickle

        with open(cache, "wb") as fh:
            pickle.dump(outs, fh)
    t_tiles = time.perf_counter() - t1

    # ------------------------------------------------------------------ stitch
    t2 = time.perf_counter()
    bx = sorted({_snap(c0 * RS + OFFSET) for c0, _ in core_x.values()} | {_snap(c1 * RS + OFFSET) for _, c1 in core_x.values()})
    by = sorted({_snap(c0 * RS + OFFSET) for c0, _ in core_y.values()} | {_snap(c1 * RS + OFFSET) for _, c1 in core_y.values()})
    inner_bx = [b for b in bx if b not in (_snap(OFFSET), _snap(W * RS + OFFSET))]
    inner_by = [b for b in by if b not in (_snap(OFFSET), _snap(H * RS + OFFSET))]

    components: List[ComponentModel] = []
    wires: List[Tuple[int, int, int, int]] = []
    junctions: List[Tuple[int, int]] = []
    labels: List[NetLabelModel] = []
    notes: List[TextNoteModel] = []
    cut_ends: Dict[Tuple[str, int], List[Tuple[int, int, int, int]]] = defaultdict(list)  # -> (along, tile, wire_i, side)
    tile_stats = []
    wire_tile: List[int] = []
    for out in outs:
        win = active[out["idx"]]
        cx0, cx1 = core_x[win.x0]
        cy0, cy1 = core_y[win.y0]
        last_x, last_y = cx1 >= W, cy1 >= H
        Tx, Ty = _snap(win.x0 * RS), _snap(win.y0 * RS)
        rect = (_snap(cx0 * RS + OFFSET), _snap(cy0 * RS + OFFSET), _snap(cx1 * RS + OFFSET), _snap(cy1 * RS + OFFSET))
        n_kept = 0
        for cd in out["components"]:
            sb = cd.get("source_bbox")
            if sb:
                gx, gy = win.x0 + sb[0] + sb[2] / 2.0, win.y0 + sb[1] + sb[3] / 2.0
            else:
                gx, gy = ((cd["x"] - OFFSET) / RS + win.x0, (cd["y"] - OFFSET) / RS + win.y0)
            if not (_in_half_open(gx, cx0, cx1, last_x) and _in_half_open(gy, cy0, cy1, last_y)):
                continue
            cd = dict(cd)
            cd["id"] = f"t{out['idx']}_{cd['id']}"
            cd["x"] = int(cd["x"]) + Tx
            cd["y"] = int(cd["y"]) + Ty
            if sb:
                cd["source_bbox"] = [int(sb[0] + win.x0), int(sb[1] + win.y0), int(sb[2]), int(sb[3])]
            components.append(ComponentModel(**cd))
            n_kept += 1
        for w in out["wires"]:
            g = (w[0] + Tx, w[1] + Ty, w[2] + Tx, w[3] + Ty)
            res = _clip_wire(g, rect, last_x, last_y)
            if res is None:
                continue
            cw, cuts = res
            wi = len(wires)
            wires.append(cw)
            wire_tile.append(out["idx"])
            for axis, b, along, _end in cuts:
                side = 0 if b == (rect[0] if axis == "x" else rect[1]) else 1  # 0: tile is after the line
                cut_ends[(axis, b)].append((along, out["idx"], wi, side))
        for jx, jy in out["junctions"]:
            gx, gy = jx + Tx, jy + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                junctions.append((gx, gy))
        for ld in out["labels"]:
            gx, gy = int(ld["x"]) + Tx, int(ld["y"]) + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                name = str(ld.get("name", ""))
                if UNIQ_AUTO_LABELS and _AUTO_NET_NAME.match(name):
                    name = f"{name}_T{out['idx']}"
                labels.append(NetLabelModel(**{**ld, "name": name, "id": f"t{out['idx']}_{ld['id']}", "x": gx, "y": gy}))
        for nd in out["notes"]:
            gx, gy = int(nd["x"]) + Tx, int(nd["y"]) + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                notes.append(TextNoteModel(**{**nd, "id": f"t{out['idx']}_{nd['id']}", "x": gx, "y": gy}))
        tile_stats.append({
            "tile": win.tile_id, "idx": out["idx"], "x0": win.x0, "y0": win.y0, "Tx": Tx, "Ty": Ty,
            "runtime_s": out["runtime_s"], "components": len(out["components"]),
            "kept": n_kept, "wires": len(out["wires"]), "grid_scale": round(out["grid_scale"], 4), "dense": out["dense"],
        })

    # pair cut ends across each shared core boundary
    joined = jogs = 0
    unmatched: List[Tuple[str, int, int, int, int, Optional[int]]] = []
    for (axis, b), ends in cut_ends.items():
        before = sorted((e for e in ends if e[3] == 1), key=lambda e: e[0])  # tile lies before the line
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
                jogs += 1
        for k, f in enumerate(after):
            if k not in used:
                others = [abs(e[0] - f[0]) for e in before if e[1] != f[1]]
                unmatched.append((axis, b, f[0], f[1], 0, min(others) if others else None))

    near_joined = _join_unmatched_cut_ends(unmatched, wires, wire_tile, components) if NEAR_JOIN else 0
    band = 0.5 * OVERLAP * plan.tile_size * RS
    healed = _heal_dangling_tips(wires, components, junctions, [(lb.x, lb.y) for lb in labels], inner_bx, inner_by, band)

    pruned = 0
    if enforce_conn:
        n0 = len(wires)
        wires, labels = _enforce_connected(wires, components, junctions, labels)
        pruned = n0 - len(wires)

    # dedupe identical wires and rebuild clean degree>=3 junctions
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
    sheet_tokens = _dedupe_sheet_tokens(outs, active, W, H, non_circuit_blocks)
    if opts.enable_ocr and sheet_ocr_mode != "off":
        sheet_tokens, sheet_notes = _associate_sheet_ocr(components, wire_models, sheet_tokens, RS, sheet_ocr_mode)
        notes = sheet_notes
    detected_modules = _build_detected_modules(components, W, H, float(plan.estimated_symbol_px or 85.0))
    previews = _build_lightweight_previews(bgr, components, wire_models, RS)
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
        "traced_tiles": len(active),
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
        "traced_crossings": 0,
        "external_ports_detected": len(ext_port_list),
        "external_ports": ext_port_list,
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
        "avg_stroke_width": 2.4,
        "is_dense_sheet": False,
        "large_sheet_tiled": True,
    }
    return {
        "schematic": schematic,
        "meta": meta,
        "ocr_tokens": tokens_out,
        "previews": previews,
        "vector_summary": vector_summary,
        "vector_svg": "",
    }
