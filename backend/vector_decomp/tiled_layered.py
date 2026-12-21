"""Experimental unified large-sheet path: the proven layered pipeline on overlapping tiles + stitch.

Enabled by `CVOptions.unified_tiling` (env `RETROSCHEM_UNIFIED_TILING=1`); off by default, in which case
`cv_pipeline` keeps routing > LARGE_SHEET_MIN_PX sheets to `large_sheet/`.

Per sheet:
  1. Tile plan (`vision_model.tiler.estimate_symbol_scale_and_plan_tiles`, ink-gated) -> overlapping windows.
     The Keep-Core regions are rebuilt as an exact partition (cuts at the middle of each overlap band).
  2. ONE sheet-level working resize R and grid scale S (so every tile projects with the same affine
     map px -> schematic units and tiles compose by a pure 16-unit-grid translation).
  3. Every active tile runs the layered decomposition (`layers.py` Layers 1-4 + Stage 5) in a process pool.
  4. Stitch in sheet schematic coordinates: components / junctions / labels / notes / OCR tokens are kept by
     the tile whose core contains them (most-interior copy); wires are clipped to the core, the cut ends on
     each shared core boundary are paired across tiles (jog wire for a <= 1.5-grid offset), and dangling
     wire tips near core boundaries are healed onto a kept component pin within tolerance.
"""

from __future__ import annotations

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
# 1344..1600 px tiles (the tiles_1000 base tile size) scored best on the regional golden eval of
# pioneer_sx550 vs 1000..1600 / 1600..2000 / 2000..2176 (fewer seams vs. layered-path sweet spot).
TILE_MIN_PX = int(os.environ.get("RETROSCHEM_TILED_MIN", "1344"))
TILE_MAX_PX = int(os.environ.get("RETROSCHEM_TILED_MAX", "1600"))
OVERLAP = 0.28
JOIN_TOL = 24  # schematic units: max along-boundary offset to pair cut wire ends of two tiles
HEAL_TOL = 24  # schematic units: max dangling-tip -> pin gap healed near core boundaries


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


def _process_tile(job: Tuple[int, np.ndarray, float, float, Dict[str, Any]]) -> Dict[str, Any]:
    idx, tile_bgr, R, S, opt_dict = job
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
        line = L.extract_line_layer(bg, text, comp, resize_scale=rs, grid_scale_mult=S / auto)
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
                "kind": t.role,
                "category": t.category,
                "direction": t.direction,
                "angle_deg": t.angle_deg,
                "bbox": [int(v) for v in t.bbox],
                "score": round(float(t.score), 2),
                "used": bool(t.assigned_element_id),
                "comp_hint": t.comp_hint,
            }
            for t in text.tokens
        ],
        "grid_scale": float(line.grid_scale),
        "resize_scale": float(rs),
        "dense": bool(dense),
        "vision_detections": len(getattr(vres, "detections", []) or []) if vres is not None else 0,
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


_AUTO_NET_NAME = re.compile(r"^(PIN_|EXT_|NET\d|N\d{3,}$)", re.I)
NEAR_TOL = 64  # schematic units: second-chance reach of an unpaired cut end to another tile's wire end / a pin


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


# Off by default: re-pruning stubs costs transistor-bench pin-net accuracy (yamaha netOK 93.4 -> 91.7).
ENFORCE_CONNECTED = os.environ.get("RETROSCHEM_TILED_ENFORCE", "0") == "1"
NEAR_JOIN = os.environ.get("RETROSCHEM_TILED_NEARJOIN", "1") == "1"
UNIQ_AUTO_LABELS = os.environ.get("RETROSCHEM_TILED_UNIQ", "1") == "1"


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
    plan = estimate_symbol_scale_and_plan_tiles(
        bgr, detector, overlap=OVERLAP, min_tile_px=TILE_MIN_PX, max_tile_px=TILE_MAX_PX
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
    jobs = [(i, np.ascontiguousarray(bgr[w.y0:w.y1, w.x0:w.x1]), R, S, tile_opts) for i, w in enumerate(active)]
    n_workers = max_workers or int(os.environ.get("RETROSCHEM_TILED_WORKERS", "0") or 0) or min(8, max(1, (os.cpu_count() or 2) - 2))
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
    tokens: List[Dict[str, Any]] = []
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
                if UNIQ_AUTO_LABELS and _AUTO_NET_NAME.match(name):  # tile-local auto names must not merge nets across tiles
                    name = f"{name}_T{out['idx']}"
                labels.append(NetLabelModel(**{**ld, "name": name, "id": f"t{out['idx']}_{ld['id']}", "x": gx, "y": gy}))
        for nd in out["notes"]:
            gx, gy = int(nd["x"]) + Tx, int(nd["y"]) + Ty
            if _in_half_open(gx, rect[0], rect[2], last_x) and _in_half_open(gy, rect[1], rect[3], last_y):
                notes.append(TextNoteModel(**{**nd, "id": f"t{out['idx']}_{nd['id']}", "x": gx, "y": gy}))
        rs = out["resize_scale"] or 1.0
        for tk in out["tokens"]:
            bx0, by0, bw0, bh0 = tk["bbox"]
            gx0, gy0 = bx0 / rs + win.x0, by0 / rs + win.y0
            gcx, gcy = gx0 + bw0 / rs / 2.0, gy0 + bh0 / rs / 2.0
            if _in_half_open(gcx, cx0, cx1, last_x) and _in_half_open(gcy, cy0, cy1, last_y):
                tokens.append({**tk, "bbox": [int(round(gx0)), int(round(gy0)), int(round(bw0 / rs)), int(round(bh0 / rs))]})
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
    if ENFORCE_CONNECTED:
        n0 = len(wires)
        wires, labels = _enforce_connected(wires, components, junctions, labels)
        pruned = n0 - len(wires)

    # dedupe identical wires / junctions
    seen = set()
    wire_models: List[WireModel] = []
    for x1, y1, x2, y2 in wires:
        key = (x1, y1, x2, y2) if (x1, y1) <= (x2, y2) else (x2, y2, x1, y1)
        if key in seen or (x1 == x2 and y1 == y2):
            continue
        seen.add(key)
        wire_models.append(WireModel(id=f"w{len(wire_models) + 1}", x1=key[0], y1=key[1], x2=key[2], y2=key[3]))
    junction_models = [JunctionModel(x=x, y=y) for x, y in sorted(set(junctions))]
    t_stitch = time.perf_counter() - t2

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
    runtime = time.perf_counter() - t0
    meta = {
        **img_meta,
        "work_width": W,
        "work_height": H,
        "large_sheet_tiled": True,
        "unified_tiling": True,
        "components_detected": len(components),
        "ocr_tokens_detected": len(tokens),
        "vision_model_active": detector is not None,
        "vision_detections": sum(o["vision_detections"] for o in outs),
        "external_ports_detected": sum(1 for c in components if c.type == "ext_port"),
        "tiling_stats": {
            "tile_size": plan.tile_size,
            "overlap": plan.overlap,
            "estimated_symbol_px": plan.estimated_symbol_px,
            "total_tiles": plan.total_tiles,
            "active_tiles": len(active),
            "resize_scale": R,
            "grid_scale": round(S, 4),
            "dense_tile_frac": round(dense_frac, 3),
            "workers": n_workers,
            "cut_ends": sum(len(v) for v in cut_ends.values()),
            "cut_pairs_joined": joined,
            "jog_wires": jogs,
            "healed_tips": healed,
            "near_joined_cut_ends": near_joined,
            "pruned_wires": pruned,
            "unmatched_cut_ends": unmatched if os.environ.get("RETROSCHEM_TILED_DEBUG") else len(unmatched),
            "runtime_s": {"plan": round(t_plan, 1), "tiles": round(t_tiles, 1), "stitch": round(t_stitch, 1), "total": round(runtime, 1)},
            "tiles": tile_stats,
        },
    }
    return {
        "schematic": schematic,
        "meta": meta,
        "ocr_tokens": tokens,
        "previews": {},
        "vector_summary": {},
        "vector_svg": "",
    }
