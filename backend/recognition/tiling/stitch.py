"""Sheet assembly, coordinate shifting, and cross-seam deduplication.

Layer 1 of ``backend/recognition/tiling/`` (imports ``TilePlan`` from ``.planner`` only):
  - ``stitch_tiles``
  - ``_shift_element_to_global_work``, ``_shift_pin``, ``_shift_port_dict``, ``_snap``
  - Cross-seam deduplicators: ``_dedupe_cross_seam_elements``, ``_dedupe_cross_seam_grounds``,
    ``_dedupe_external_ports``, ``_dedupe_xyc_points``, ``_dedupe_sheet_tokens``
  - ``_scale_tokens_to_work``, ``_detect_sheet_non_circuit_blocks``, ``_in_half_open``, ``_pt_in_rect``
"""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.geometry import iou_cover_xywh
from backend.common.scale import median_symbol_span, median_text_height, update_scale
from backend.common.part_registry import KNOWN_PART_HINTS as _KNOWN_PART_HINTS
from backend.recognition.core import (
    CoordFrames,
    Element,
    Junction,
    Pin,
    SheetState,
    StageContext,
    TileResult,
    TileSpec,
)
from backend.recognition.ports import ExternalPort
from backend.recognition.ports.switch_pins import label_switch_pin_clusters
from backend.recognition.stages import s3_components, s5_wires
from backend.recognition.stages.fusion import TYPE_FAMILY
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.vintage_library import GRID_SIZE
from backend.vision_model import tiler as _tiler_mod
from backend.vision_model.schema import VisionDetection, VisionResult

from .planner import TilePlan


def _snap(v: float, grid_step: int = GRID_SIZE) -> int:
    """Snap a scalar schematic coordinate to the nearest `grid_step` multiple.

    Stage: Stage 0 (Adaptive Tiling — Tile Telemetry Projection).
    Inputs: Float coordinate `v` and integer `grid_step` (default `GRID_SIZE` = 16u).
    Outputs: Nearest integer multiple of `grid_step`.
    """
    return int(round(v / grid_step) * grid_step)


def _in_half_open(v: float, lo: float, hi: float, last: bool) -> bool:
    """Test membership in a half-open interval `[lo, hi)`, closed on the right when `last` is True.

    Stage: Stage 0 (Adaptive Tiling — Tile Core Ownership).
    Inputs: Coordinate `v`, bounds `lo`/`hi`, and boolean `last` marking sheet-boundary intervals.
    Outputs: `True` if `v` belongs to the interval, else `False`.
    """
    return lo <= v < hi or (last and v == hi)


def _pt_in_rect(x: float, y: float, r: Tuple[int, int, int, int], max_x: int, max_y: int) -> bool:
    """Test whether native sheet point `(x, y)` lies in half-open rectangle `r`.

    Stage: Stage 0 (Adaptive Tiling — Tile Core Ownership).
    Inputs: Native sheet point `(x, y)`, rectangle `r` `(x0, y0, x1, y1)`, and sheet size `(max_x, max_y)`.
    Outputs: `True` if `(x, y)` falls inside `r` using boundary-inclusive right/bottom edges.
    """
    return _in_half_open(x, r[0], r[2], r[2] >= max_x) and _in_half_open(y, r[1], r[3], r[3] >= max_y)


def _shift_port_dict(p: Dict[str, Any], dx: float, dy: float, sc: float) -> Dict[str, Any]:
    """Copy a port/tap dictionary and shift its pixel coordinates into global `work_px`.

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: Port dict `p` (`tile_px`), global origin offset `(dx, dy)`, and scale factor `sc`.
    Outputs: New dict with `x`/`port_x`/`badge_x` and `y`/`port_y`/`badge_y` shifted and rounded.
    """
    gp = dict(p)
    for kx in ("x", "port_x", "badge_x"):
        if kx in gp and gp[kx] is not None:
            gp[kx] = round(dx + float(gp[kx]) * sc, 2)
    for ky in ("y", "port_y", "badge_y"):
        if ky in gp and gp[ky] is not None:
            gp[ky] = round(dy + float(gp[ky]) * sc, 2)
    return gp


def _shift_pin(p: Pin, dx: float, dy: float, sc: float) -> Pin:
    """Deep-copy a typed `Pin` and shift its coordinates into global `work_px`.

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: `p` (`Pin` in `tile_px`), global origin offset `(dx, dy)`, and scale factor `sc`.
    Outputs: Deep-copied `Pin` with `x`, `y`, `port_x`, `port_y`, and extra coord keys shifted.
    """
    gp = copy.deepcopy(p)
    if gp.x is not None:
        gp.x = round(dx + float(gp.x) * sc, 2)
    if gp.y is not None:
        gp.y = round(dy + float(gp.y) * sc, 2)
    if gp.port_x is not None:
        gp.port_x = round(dx + float(gp.port_x) * sc, 2)
    if gp.port_y is not None:
        gp.port_y = round(dy + float(gp.port_y) * sc, 2)
    if gp.extras:
        for kx in ("x", "port_x", "badge_x"):
            if kx in gp.extras and gp.extras[kx] is not None:
                gp.extras[kx] = round(dx + float(gp.extras[kx]) * sc, 2)
        for ky in ("y", "port_y", "badge_y"):
            if ky in gp.extras and gp.extras[ky] is not None:
                gp.extras[ky] = round(dy + float(gp.extras[ky]) * sc, 2)
    return gp


def _shift_ic_and_coil(
    el: Element,
    tile_idx: int,
    dx_w: float,
    dy_w: float,
    sc_w: float,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Deep-copy and shift optional `ic` and `coil` sub-records into global `work_px`.

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: `el` (`Element` in `tile_px`), `tile_idx` namespace prefix for magnetic group IDs,
        global origin `(dx_w, dy_w)`, and scale factor `sc_w`.
    Outputs: Tuple `(shifted_ic_info, shifted_coil_info)` (either may be `None`).
    """
    ic = copy.deepcopy(el.ic) if el.ic is not None else None
    if ic is not None:
        if ic.ic_pins:
            ic.ic_pins = [
                _shift_pin(ip, dx_w, dy_w, sc_w) if isinstance(ip, Pin) else _shift_pin(Pin.from_dict(ip), dx_w, dy_w, sc_w)
                for ip in ic.ic_pins
            ]
        if ic.tri_vertices:
            ic.tri_vertices = [
                [round(dx_w + float(v[0]) * sc_w, 1), round(dy_w + float(v[1]) * sc_w, 1)]
                for v in ic.tri_vertices
                if isinstance(v, (list, tuple)) and len(v) >= 2
            ]

    coil = copy.deepcopy(el.coil) if el.coil is not None else None
    if coil is not None:
        if coil.coil_taps:
            coil.coil_taps = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in coil.coil_taps]
        if coil.magnetic_group_id:
            coil.magnetic_group_id = f"T{tile_idx}_{coil.magnetic_group_id}"
    return ic, coil


def _shift_polarity(
    polarity_in: Optional[Any],
    dx_w: float,
    dy_w: float,
    sc_w: float,
    W_work: int,
    H_work: int,
) -> Optional[Any]:
    """Deep-copy and shift optional `polarity` coordinates (`body_ring`, `plus_mark`, `arrow_anchors`).

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: Optional `polarity_in` (`PolarityInfo` in `tile_px`), global origin `(dx_w, dy_w)`,
        scale `sc_w`, and global working canvas dimensions `(W_work, H_work)`.
    Outputs: Shifted `PolarityInfo` copy in `work_px`, or `None`.
    """
    polarity = copy.deepcopy(polarity_in) if polarity_in is not None else None
    if polarity is None:
        return None
    if polarity.body_ring and len(polarity.body_ring) >= 3:
        br = polarity.body_ring
        shifted_br = [
            round(dx_w + float(br[0]) * sc_w, 1),
            round(dy_w + float(br[1]) * sc_w, 1),
            round(float(br[2]) * sc_w, 1),
        ]
        if len(br) > 3:
            shifted_br.extend(br[3:])
        polarity.body_ring = shifted_br
    if isinstance(polarity.plus_mark, dict) and "x" in polarity.plus_mark and "y" in polarity.plus_mark:
        pm = dict(polarity.plus_mark)
        pm["x"] = round(dx_w + float(pm["x"]) * sc_w, 1)
        pm["y"] = round(dy_w + float(pm["y"]) * sc_w, 1)
        polarity.plus_mark = pm
    if isinstance(polarity.arrow_anchors, list) and len(polarity.arrow_anchors) >= 3:
        aa = polarity.arrow_anchors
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
        polarity.arrow_anchors = new_aa
    return polarity


def _shift_element_to_global_work(
    el: Element,
    tile_idx: int,
    dx_w: float,
    dy_w: float,
    sc_w: float,
    W_work: int,
    H_work: int,
) -> Element:
    """Copy a tile-local `Element` and transform every coordinate field into global `work_px`.

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: `el` (`Element` in `tile_px`), owning `tile_idx`, global offset `(dx_w, dy_w)`,
        scale `sc_w`, and global working canvas `(W_work, H_work)`.
    Outputs: New `Element` with tile-namespaced ID and all geometry/sub-records in `work_px`.
    """
    bx, by, bw, bh = el.bbox
    gbbox = (
        int(round(dx_w + bx * sc_w)),
        int(round(dy_w + by * sc_w)),
        max(1, int(round(bw * sc_w))),
        max(1, int(round(bh * sc_w))),
    )
    gcx = dx_w + float(el.cx) * sc_w
    gcy = dy_w + float(el.cy) * sc_w
    gpins = [_shift_pin(p, dx_w, dy_w, sc_w) for p in (el.pins or ())]

    ic, coil = _shift_ic_and_coil(el, tile_idx, dx_w, dy_w, sc_w)
    polarity = _shift_polarity(el.polarity, dx_w, dy_w, sc_w, W_work, H_work)
    labels = copy.deepcopy(el.labels) if el.labels is not None else None
    extras = copy.deepcopy(el.extras) if el.extras else {}
    if extras.get("ports"):
        extras["ports"] = [
            _shift_port_dict(pt, dx_w, dy_w, sc_w) if isinstance(pt, dict) else _shift_pin(pt, dx_w, dy_w, sc_w)
            for pt in extras["ports"]
        ]

    ev = copy.deepcopy(el.vector_evidence) if el.vector_evidence else {}
    if ev.get("coil_taps"):
        ev["coil_taps"] = [_shift_port_dict(tp, dx_w, dy_w, sc_w) for tp in ev["coil_taps"]]
    if ev.get("magnetic_group_id"):
        ev["magnetic_group_id"] = f"T{tile_idx}_{ev['magnetic_group_id']}"

    return Element(
        id=f"t{tile_idx}_{el.id}",
        comp_type=el.comp_type,
        bbox=gbbox,
        cx=gcx,
        cy=gcy,
        rotation=el.rotation,
        confidence=float(el.confidence),
        pins=gpins,
        vector_evidence=ev,
        refdes=el.refdes,
        value=el.value,
        part_number=el.part_number,
        crystal_terminals=el.crystal_terminals,
        vision_type=el.vision_type,
        vision_conf=el.vision_conf,
        vision_alt_class=el.vision_alt_class,
        vision_alt_conf=el.vision_alt_conf,
        variable_symbol=el.variable_symbol,
        ic=ic,
        coil=coil,
        polarity=polarity,
        labels=labels,
        extras=extras,
    )


def _dedupe_cross_seam_elements(
    elements: List[Element],
    owner_tile: List[int],
    is_ic_tile: List[bool],
) -> List[Element]:
    """Remove duplicate component elements emitted by neighboring tiles across a core seam.

    Stage: Stage 0 (Adaptive Tiling — Cross-Seam Deduplication).
    Inputs: Global-`work_px` `elements`, parallel `owner_tile` indices, and `is_ic_tile` flags.
    Outputs: Deduplicated `List[Element]` preserving original relative order and prioritizing
        IC tiles, richer pin counts, and higher detection confidence.
    """
    if len(elements) < 2:
        return elements

    order = sorted(
        range(len(elements)),
        key=lambda i: (
            1 if is_ic_tile[i] else 0,
            len((elements[i].ic.ic_pins if elements[i].ic is not None else None) or ()),
            len(elements[i].pins or ()),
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
    grounds: List[Element],
    owner_tile: List[int],
    is_ic_tile: List[bool],
    min_dist: float = 24.0,
) -> List[Element]:
    """Deduplicate ground symbols detected on both sides of a tile boundary seam.

    Stage: Stage 0 (Adaptive Tiling — Cross-Seam Deduplication).
    Inputs: Global-`work_px` `grounds`, parallel `owner_tile` and `is_ic_tile` lists, and
        center distance threshold `min_dist` in px.
    Outputs: Deduplicated list of ground `Element`s in original index order.
    """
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
    """Deduplicate `ExternalPort` detections across adjacent tiles, preferring labeled/IC hits.

    Stage: Stage 0 (Adaptive Tiling — Cross-Seam Deduplication).
    Inputs: Global-`work_px` `ports`, parallel `owner_tile` and `is_ic_tile` lists, and
        radius `min_dist` in px.
    Outputs: Deduplicated list of `ExternalPort`s in original relative order.
    """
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
    """Spatially deduplicate `(x, y, conf)` junction or crossing priors, retaining highest confidence.

    Stage: Stage 0 (Adaptive Tiling — Cross-Seam Deduplication).
    Inputs: Sequence `pts` of `(x, y, confidence)` tuples in `work_px` and merge `radius` in px.
    Outputs: Deduplicated list of rounded `(x, y, confidence)` tuples.
    """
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
    """Project native-resolution sheet OCR tokens into global working pixel coordinates.

    Stage: Stage 0 (Adaptive Tiling — Token Projection).
    Inputs: `sheet_tokens` in native `orig_px` and effective sheet resize factor `R_eff`.
    Outputs: New list of `AnnotatedTextToken`s scaled to global `work_px`.
    """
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


def _detect_sheet_non_circuit_blocks(
    raw_tiler_plan: Any,
    elements_or_comps: Sequence[Any],
    R_eff: float = 1.0,
    external_ports: Sequence[Any] = (),
) -> List[Tuple[int, int, int, int]]:
    """Identify legend/title non-circuit block rectangles on the full sheet from stitched components.

    Stage: Stage 0 (Adaptive Tiling — Non-Circuit Block Detection).
    Inputs: `raw_tiler_plan` (`LargeSheetTilePlan` or `None`), stitched `Element` or
        `ComponentModel` sequence, working scale factor `R_eff`, and optional `external_ports`.
    Outputs: List of non-circuit `(x0, y0, x1, y1)` rectangles in native `orig_px`.
    """
    if raw_tiler_plan is None:
        return []

    inv_r = 1.0 / max(1e-6, R_eff)
    dets = []
    for item in elements_or_comps:
        if isinstance(item, Element):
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
            bx, by, bw, bh = (int(v) for v in item.source_bbox)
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
    sw_dets = []
    for ep in external_ports:
        if getattr(ep, "kind", "") not in ("switch_pin", "terminal_post", "square_pad"):
            continue
        ecx = float(getattr(ep, "center_x", 0.0) or getattr(ep, "x", 0.0)) * inv_r
        ecy = float(getattr(ep, "center_y", 0.0) or getattr(ep, "y", 0.0)) * inv_r
        er = max(8.0, float(getattr(ep, "radius", 12.0) or 12.0)) * inv_r
        sw_dets.append(
            VisionDetection(
                class_id=26,
                comp_type="switch_pin",
                confidence=float(getattr(ep, "confidence", 0.8) or 0.8),
                bbox=(int(round(ecx - er)), int(round(ecy - er)), max(4, int(round(2.0 * er))), max(4, int(round(2.0 * er)))),
                cx=ecx,
                cy=ecy,
                rotation="R0",
            )
        )
    return _tiler_mod.detect_non_circuit_blocks(raw_tiler_plan, VisionResult(detections=dets, switch_pins=sw_dets))


def _collect_sheet_token_candidates(
    tile_results: Sequence[TileResult],
    tile_specs: Sequence[TileSpec],
    W: int,
    H: int,
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    extra_tokens: Sequence[Any],
) -> List[Tuple[Tuple[int, int, int, int, float, float], AnnotatedTextToken]]:
    """Project tile-local and extra OCR tokens into native `orig_px` with dedup priority keys.

    Stage: Stage 0 (Adaptive Tiling — Sheet Token Stitching).
    Inputs: `tile_results`, `tile_specs`, native sheet size `(W, H)`, `non_circuit_blocks`,
        and sheet-level `extra_tokens`.
    Outputs: List of `(priority_tuple, native_token)` candidates filtered against non-circuit blocks.
    """
    cands: List[Tuple[Tuple[int, int, int, int, float, float], AnnotatedTextToken]] = []

    def _add_tok(tok: AnnotatedTextToken, edge_margin: float) -> None:
        """Filter one native token against non-circuit blocks and append it with its dedup priority.

        Stage: Stage 0 (Adaptive Tiling — Sheet Token Stitching).
        Inputs: `tok` (`AnnotatedTextToken` in `orig_px`) and distance `edge_margin` from tile borders.
        Outputs: None (appends `(priority_tuple, tok)` to enclosing `cands` list when kept).
        """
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

    for tr in tile_results:
        spec = tile_specs[tr.idx]
        rs = float(tr.resize_scale or 1.0)
        for tk in tr.tokens:
            bx0, by0, bw0, bh0 = tk.bbox
            gx0 = spec.x0 + bx0 / rs
            gy0 = spec.y0 + by0 / rs
            gw = max(1.0, bw0 / rs)
            gh = max(1.0, bh0 / rs)
            gcx = spec.x0 + float(tk.cx) / rs
            gcy = spec.y0 + float(tk.cy) / rs
            d_edges: List[float] = []
            if spec.x0 > 0:
                d_edges.append(gx0 - spec.x0)
            if spec.x1 < W:
                d_edges.append(spec.x1 - (gx0 + gw))
            if spec.y0 > 0:
                d_edges.append(gy0 - spec.y0)
            if spec.y1 < H:
                d_edges.append(spec.y1 - (gy0 + gh))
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
    return cands


def _dedupe_sheet_tokens(
    tile_results: Sequence[TileResult],
    tile_specs: Sequence[TileSpec],
    W: int,
    H: int,
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    extra_tokens: Sequence[Any] = (),
) -> List[AnnotatedTextToken]:
    """Merge and spatially deduplicate OCR tokens across all tiles in native `orig_px`.

    Stage: Stage 0 (Adaptive Tiling — Sheet Token Stitching).
    Inputs: `tile_results`, `tile_specs`, native dimensions `(W, H)`, `non_circuit_blocks`,
        and optional `extra_tokens`.
    Outputs: Deduplicated list of native-sheet `AnnotatedTextToken`s preferring unclipped semantic hits.
    """
    cands = _collect_sheet_token_candidates(tile_results, tile_specs, W, H, non_circuit_blocks, extra_tokens)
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


@dataclass
class _CollectedSheetEntities:
    """Raw global-coordinate entities gathered from all tile cores prior to cross-seam dedup."""

    elements: List[Element] = field(default_factory=list)
    el_owner: List[int] = field(default_factory=list)
    el_is_ic: List[bool] = field(default_factory=list)
    grounds: List[Element] = field(default_factory=list)
    gnd_owner: List[int] = field(default_factory=list)
    gnd_is_ic: List[bool] = field(default_factory=list)
    ext_ports: List[ExternalPort] = field(default_factory=list)
    ep_owner: List[int] = field(default_factory=list)
    ep_is_ic: List[bool] = field(default_factory=list)
    yolo_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    yolo_crossings: List[Tuple[float, float, float]] = field(default_factory=list)
    dotted_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    tile_stats: List[Dict[str, Any]] = field(default_factory=list)


def _stitch_single_tile_passthrough(
    ctx: StageContext,
    tr: TileResult,
    plan: Optional[TilePlan],
    meta_dict: Dict[str, Any],
) -> SheetState:
    """Assemble a single-tile `TileResult` directly into `SheetState` with zero canvas copying.

    Stage: Stage 0 (Adaptive Tiling — Single-Tile Passthrough).
    Inputs: `ctx` (`StageContext`), single `tr` (`TileResult`), optional `plan` (`TilePlan`),
        and image metadata dict `meta_dict`.
    Outputs: Populated `SheetState` (with `ctx.frames` set when `_single_tile_bundle` is present).
    """
    bundle = getattr(tr, "_single_tile_bundle", None)
    if bundle is not None:
        bg_layer = bundle["bg_layer"]
        text_layer = bundle["text_layer"]
        comp_layer = bundle["comp_layer"]
        h_w, w_w = text_layer.no_text_binary.shape[:2]
        nat_w = plan.native_w if plan is not None else int(meta_dict.get("orig_width", w_w))
        nat_h = plan.native_h if plan is not None else int(meta_dict.get("orig_height", h_w))
        frames = CoordFrames.from_config(
            nat_w,
            nat_h,
            ctx.config,
            resize_scale=float(tr.resize_scale),
            grid_scale=ctx.config.grid_scale,
            work_w=w_w,
            work_h=h_w,
            page_rotation_deg=int(meta_dict.get("page_rotation_deg", 0)),
        )
        ctx.frames = frames
        state = SheetState(
            frames=frames,
            elements=tr.elements,
            grounds=tr.grounds,
            external_ports=tr.external_ports,
            junctions=tr.junctions,
            crossings=tr.crossings,
            tokens=text_layer.tokens,
            tokens_work=text_layer.tokens,
            plus_marks=tr.plus_marks,
            dotted_tracks=list(bg_layer.dotted_tracks),
            dotted_counts=dict(bg_layer.counts_by_kind),
            vector_graph=comp_layer.vector_graph,
            no_text_bin=text_layer.no_text_binary,
            dotted_mask=bg_layer.dotted_mask,
            work_bgr=bundle["bgr_work"],
            work_gray=bundle["orig_gray"],
            stroke_width=float(tr.stroke_width),
            vg_stroke_width=float(tr.vg_stroke_width),
            is_dense_sheet=bool(tr.dense),
            is_tiled=False,
            tile_specs=list(plan.tiles) if plan is not None else [],
            tile_results=[tr],
            img_meta=meta_dict,
        )
        state._single_tile_bundle = bundle  # type: ignore[attr-defined]
        return state

    # Synthetic 1-tile passthrough (e.g. unit test calling stitch_tiles with a bare TileResult)
    w_w = tr.masks.core_paste_xywh[2] if tr.masks.core_paste_xywh[2] > 0 else (plan.native_w if plan else 0)
    h_w = tr.masks.core_paste_xywh[3] if tr.masks.core_paste_xywh[3] > 0 else (plan.native_h if plan else 0)
    frames = (
        ctx.frames
        if ctx.frames is not None
        else CoordFrames.from_config(
            w_w,
            h_w,
            ctx.config,
            resize_scale=float(tr.resize_scale),
            work_w=w_w,
            work_h=h_w,
        )
    )
    return SheetState(
        frames=frames,
        elements=list(tr.elements),
        grounds=list(tr.grounds),
        external_ports=list(tr.external_ports),
        junctions=list(tr.junctions),
        crossings=list(tr.crossings),
        tokens=list(tr.tokens),
        tokens_work=list(tr.tokens),
        plus_marks=list(tr.plus_marks),
        dotted_tracks=list(tr.dotted_tracks),
        dotted_counts=dict(tr.dotted_counts),
        no_text_bin=tr.masks.no_text_core,
        dotted_mask=tr.masks.dotted_core,
        core_bar_mask=tr.masks.core_bar_core,
        stroke_width=float(tr.stroke_width),
        vg_stroke_width=float(tr.vg_stroke_width),
        is_dense_sheet=bool(tr.dense),
        is_tiled=False,
        tile_specs=list(plan.tiles) if plan is not None else [],
        tile_results=[tr],
        img_meta=meta_dict,
    )


def _paste_tile_core_rasters(
    tile_results: Sequence[TileResult],
    H_work: int,
    W_work: int,
) -> Tuple[List[TileResult], np.ndarray, np.ndarray, bool]:
    """Composite per-tile core `no_text_bin` and `dotted_mask` rasters onto the global canvas.

    Stage: Stage 0 (Adaptive Tiling — Raster Stitching).
    Inputs: `tile_results` sequence and global working canvas dimensions `(H_work, W_work)`.
    Outputs: Tuple `(paste_order, global_no_text_bin, global_dotted_mask, has_dotted_mask)`;
        releases per-tile mask refs on `tr.masks` after pasting (IC tiles paste on top).
    """
    global_no_text_bin = np.zeros((H_work, W_work), dtype=np.uint8)
    global_dotted_mask = np.zeros((H_work, W_work), dtype=np.uint8)
    has_dotted_mask = False

    paste_order = [tr for tr in tile_results if not tr.is_ic_tile] + [tr for tr in tile_results if tr.is_ic_tile]
    for tr in paste_order:
        gx0, gy0, cw, ch = tr.masks.core_paste_xywh
        if cw > 0 and ch > 0:
            nt_c = tr.masks.no_text_core
            if nt_c is not None:
                global_no_text_bin[gy0 : gy0 + ch, gx0 : gx0 + cw] = nt_c
            dt_c = tr.masks.dotted_core
            if dt_c is not None:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = dt_c
                has_dotted_mask = True
            elif tr.is_ic_tile:
                global_dotted_mask[gy0 : gy0 + ch, gx0 : gx0 + cw] = 0
        # Drop per-tile raster refs immediately (keep `probs_core` for s4_outlines.stitch_sheet_outlines)
        tr.masks.no_text_core = None
        tr.masks.dotted_core = None
        tr.masks.core_bar_core = None
    return paste_order, global_no_text_bin, global_dotted_mask, has_dotted_mask


def _in_tile_core(
    gx_nat: float,
    gy_nat: float,
    core_px: Tuple[int, int, int, int],
    excl_px: Sequence[Tuple[int, int, int, int]],
    W: int,
    H: int,
) -> bool:
    """Check whether a native-sheet point falls inside a tile's core and outside excluded IC cores.

    Stage: Stage 0 (Adaptive Tiling — Tile Core Ownership).
    Inputs: Native point `(gx_nat, gy_nat)`, tile `core_px` `(x0, y0, x1, y1)`, excluded
        rectangles `excl_px`, and sheet dimensions `(W, H)`.
    Outputs: `True` if owned by this tile core, else `False`.
    """
    cx0, cy0, cx1, cy1 = core_px
    if not (_in_half_open(gx_nat, cx0, cx1, cx1 >= W) and _in_half_open(gy_nat, cy0, cy1, cy1 >= H)):
        return False
    return not (excl_px and any(_pt_in_rect(gx_nat, gy_nat, r, W, H) for r in excl_px))


def _shift_external_port(ep: ExternalPort, dx_w: float, dy_w: float, sc_w: float) -> ExternalPort:
    """Shift a tile-local `ExternalPort` into global working pixel coordinates.

    Stage: Stage 0 (Adaptive Tiling — Coordinate Stitching).
    Inputs: `ep` (`ExternalPort` in `tile_px`), global offset `(dx_w, dy_w)`, and scale `sc_w`.
    Outputs: New `ExternalPort` positioned in global `work_px`.
    """
    return ExternalPort(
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


def _collect_tile_entities(
    tile_results: Sequence[TileResult],
    plan: TilePlan,
) -> _CollectedSheetEntities:
    """Filter per-tile elements, grounds, ports, junctions, and crossings to cores and shift to `work_px`.

    Stage: Stage 0 (Adaptive Tiling — Entity Collection).
    Inputs: `tile_results` sequence and multi-tile `plan` (`TilePlan`).
    Outputs: `_CollectedSheetEntities` holding shifted raw entities, owner metadata, and `tile_stats`.
    """
    W, H = plan.native_w, plan.native_h
    R_eff = plan.resize_scale
    W_work, H_work = plan.work_w, plan.work_h
    S = plan.grid_scale
    RS = R_eff * S
    out = _CollectedSheetEntities()

    for tr in tile_results:
        spec = plan.tiles[tr.idx]
        excl_px = () if spec.is_ic_tile else plan.ic_cores_px
        rs = float(tr.resize_scale or R_eff)
        sc_w = R_eff / max(1e-6, rs)
        dx_w = float(spec.x0) * R_eff
        dy_w = float(spec.y0) * R_eff

        for k_dc, v_dc in (tr.dotted_counts or {}).items():
            out.dotted_counts[str(k_dc)] += int(v_dc)

        n_kept = 0
        for el in tr.elements:
            if not _in_tile_core(spec.x0 + float(el.cx) / rs, spec.y0 + float(el.cy) / rs, spec.core_px, excl_px, W, H):
                continue
            out.elements.append(_shift_element_to_global_work(el, tr.idx, dx_w, dy_w, sc_w, W_work, H_work))
            out.el_owner.append(tr.idx)
            out.el_is_ic.append(spec.is_ic_tile)
            n_kept += 1

        for gnd in tr.grounds:
            if not _in_tile_core(spec.x0 + float(gnd.cx) / rs, spec.y0 + float(gnd.cy) / rs, spec.core_px, excl_px, W, H):
                continue
            out.grounds.append(_shift_element_to_global_work(gnd, tr.idx, dx_w, dy_w, sc_w, W_work, H_work))
            out.gnd_owner.append(tr.idx)
            out.gnd_is_ic.append(spec.is_ic_tile)

        for ep in tr.external_ports:
            gpx_ep, gpy_ep = spec.x0 + float(ep.x) / rs, spec.y0 + float(ep.y) / rs
            if not _in_tile_core(gpx_ep, gpy_ep, spec.core_px, excl_px, W, H):
                # Rescue seam-straddling switch/rotary pins whose center falls in a skipped (non-core) tile
                if not (
                    getattr(ep, "kind", "") == "switch_pin"
                    and not any(_in_tile_core(gpx_ep, gpy_ep, ts.core_px, (), W, H) for ts in plan.tiles)
                ):
                    continue
            out.ext_ports.append(_shift_external_port(ep, dx_w, dy_w, sc_w))
            out.ep_owner.append(tr.idx)
            out.ep_is_ic.append(spec.is_ic_tile)

        for jx, jy, jc in tr.junction_tuples:
            if _in_tile_core(spec.x0 + float(jx) / rs, spec.y0 + float(jy) / rs, spec.core_px, excl_px, W, H):
                out.yolo_junctions.append((dx_w + float(jx) * sc_w, dy_w + float(jy) * sc_w, float(jc)))

        for kx, ky, kc in tr.crossing_tuples:
            if _in_tile_core(spec.x0 + float(kx) / rs, spec.y0 + float(ky) / rs, spec.core_px, excl_px, W, H):
                out.yolo_crossings.append((dx_w + float(kx) * sc_w, dy_w + float(ky) * sc_w, float(kc)))

        out.tile_stats.append(
            {
                "tile": spec.tile_id,
                "idx": tr.idx,
                "is_ic_tile": spec.is_ic_tile,
                "x0": spec.x0,
                "y0": spec.y0,
                "Tx": _snap(spec.x0 * RS),
                "Ty": _snap(spec.y0 * RS),
                "runtime_s": tr.runtime_s,
                "components": len(tr.elements),
                "kept": n_kept,
                "wires": 0,
                "grid_scale": round(S, 4),
                "dense": tr.dense,
            }
        )
    return out


def _compute_median_stroke_widths(
    tile_results: Sequence[TileResult],
    tile_stats: Sequence[Dict[str, Any]],
) -> Tuple[float, float]:
    """Aggregate sheet-level median stroke width and component-weighted `VectorGraph` stroke width.

    Stage: Stage 0 (Adaptive Tiling — Global Scale Aggregation).
    Inputs: `tile_results` sequence and per-tile `tile_stats` rows containing `kept` counts.
    Outputs: Tuple `(median_stroke_w, median_vg_stroke_w)` in `work_px`.
    """
    sws = [float(tr.stroke_width or 2.0) for tr in tile_results if tr.stroke_width]
    median_stroke_w = round(float(np.median(sws)), 2) if sws else 2.2
    comp_vg_sws = [
        (float(tr.vg_stroke_width), int(ts_row["kept"]))
        for tr, ts_row in zip(tile_results, tile_stats)
        if tr.vg_stroke_width and int(ts_row["kept"]) > 0
    ]
    if comp_vg_sws:
        tot_wt = sum(wt for _, wt in comp_vg_sws)
        median_vg_stroke_w = round(sum(v * wt for v, wt in comp_vg_sws) / float(tot_wt), 2)
    else:
        vg_sws = [float(tr.vg_stroke_width or 0.0) for tr in tile_results if tr.vg_stroke_width]
        median_vg_stroke_w = round(float(np.median(vg_sws)), 2) if vg_sws else median_stroke_w
    return median_stroke_w, median_vg_stroke_w


def _resolve_non_circuit_blocks(
    plan: TilePlan,
    global_elements: Sequence[Element],
    global_external_ports: Sequence[Any] = (),
) -> List[Tuple[int, int, int, int]]:
    """Combine stitched-component non-circuit blocks with component-free coarse NCB regions.

    Stage: Stage 0 (Adaptive Tiling — Non-Circuit Block Resolution).
    Inputs: `plan` (`TilePlan` with `raw_tiler_plan` and `coarse_ncb`), stitched `global_elements`,
        and stitched `global_external_ports` (`work_px`).
    Outputs: List of native-`orig_px` `(x0, y0, x1, y1)` non-circuit rectangles.
    """
    R_eff = plan.resize_scale
    non_circuit_blocks = _detect_sheet_non_circuit_blocks(
        plan.raw_tiler_plan, global_elements, R_eff=R_eff, external_ports=global_external_ports
    )
    if plan.coarse_ncb:
        inv_r = 1.0 / max(1e-6, R_eff)
        comp_pts = [(el.cx * inv_r, el.cy * inv_r) for el in global_elements if el.comp_type != "ext_port"]
        for ep in global_external_ports:
            if getattr(ep, "kind", "") in ("switch_pin", "terminal_post", "square_pad"):
                comp_pts.append((float(ep.x) * inv_r, float(ep.y) * inv_r))
        for blk in plan.coarse_ncb:
            bx0, by0, bx1, by1 = blk
            if not any(bx0 <= px <= bx1 and by0 <= py <= by1 for px, py in comp_pts):
                if blk not in non_circuit_blocks:
                    non_circuit_blocks.append(blk)
    return non_circuit_blocks


def _build_work_rasters_and_ic_ocr(
    ctx: StageContext,
    bgr: Optional[np.ndarray],
    plan: TilePlan,
    global_elements: Sequence[Element],
    tile_results: Sequence[TileResult],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    sheet_tokens: List[AnnotatedTextToken],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[AnnotatedTextToken]]:
    """Construct full-sheet working BGR/gray rasters and run sheet-level oversized-IC OCR rescue.

    Stage: Stage 0 & Stage 3 (Adaptive Tiling — Global Raster & Oversized IC OCR).
    Inputs: `ctx`, optional native `bgr` scan, `plan`, stitched `global_elements` (`work_px`),
        `tile_results`, `non_circuit_blocks`, and deduplicated native `sheet_tokens`.
    Outputs: Tuple `(work_bgr, work_gray, updated_sheet_tokens)`.
    """
    if bgr is None:
        return None, None, sheet_tokens

    W, H = plan.native_w, plan.native_h
    R_eff = plan.resize_scale
    W_work, H_work = plan.work_w, plan.work_h
    if W_work == W and H_work == H:
        work_bgr = bgr
    else:
        interp_w = cv2.INTER_CUBIC if R_eff > 1.0 else cv2.INTER_AREA
        work_bgr = cv2.resize(bgr, (W_work, H_work), interpolation=interp_w)
    work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(work_gray[:: max(1, H_work // 256), :: max(1, W_work // 256)])) < 115.0:
        work_gray = 255 - work_gray

    if ctx.config.enable_ocr:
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
            try:
                gray_native = work_gray if (W_work == W and H_work == H) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                extra_ic_toks = s3_components.ocr_oversized_ic_tokens(
                    gray_native, bgr, big_ic_boxes, sheet_tokens, ctx=ctx
                )
                if extra_ic_toks:
                    sheet_tokens = _dedupe_sheet_tokens(
                        tile_results, plan.tiles, W, H, non_circuit_blocks, extra_tokens=extra_ic_toks
                    )
            except Exception as exc:
                ctx.degrade("stitch_tiles", "global oversized IC OCR failed", exc=exc)

    return work_bgr, work_gray, sheet_tokens


@dataclass(frozen=True)
class SheetAssemblyInputs:
    """Typed parameter bundle for assembling a stitched multi-tile `SheetState`."""

    ctx: StageContext
    plan: TilePlan
    tile_results: Sequence[TileResult]
    meta_dict: Dict[str, Any]
    global_elements: List[Element]
    global_grounds: List[Element]
    global_external_ports: List[ExternalPort]
    global_yolo_junctions: List[Tuple[float, float, float]]
    global_yolo_crossings: List[Tuple[float, float, float]]
    sheet_tokens: List[AnnotatedTextToken]
    non_circuit_blocks: List[Tuple[int, int, int, int]]
    work_bgr: Optional[np.ndarray]
    work_gray: Optional[np.ndarray]
    global_no_text_bin: np.ndarray
    global_dotted_mask: np.ndarray
    median_stroke_w: float
    median_vg_stroke_w: float
    collected: _CollectedSheetEntities
    paste_order: List[TileResult]
    has_dotted_mask: bool


def _assemble_multi_tile_sheet_state(inputs: SheetAssemblyInputs) -> SheetState:
    """Finalize global scale, `CoordFrames`, `SheetState`, and `_multi_tile_bundle`.

    Stage: Stage 0 (Adaptive Tiling — Multi-Tile Sheet State Assembly).
    Inputs: `inputs` (`SheetAssemblyInputs` bundling `ctx`, `plan`, deduplicated global
        entities/priors in `work_px`, native `sheet_tokens`, global rasters, and tile telemetry).
    Outputs: Populated multi-tile `SheetState` with `ctx.frames` and `_multi_tile_bundle` attached.
    """
    ctx = inputs.ctx
    plan = inputs.plan
    tile_results = inputs.tile_results
    meta_dict = inputs.meta_dict
    global_elements = inputs.global_elements
    global_grounds = inputs.global_grounds
    global_external_ports = inputs.global_external_ports
    global_yolo_junctions = inputs.global_yolo_junctions
    global_yolo_crossings = inputs.global_yolo_crossings
    sheet_tokens = inputs.sheet_tokens
    non_circuit_blocks = inputs.non_circuit_blocks
    work_bgr = inputs.work_bgr
    work_gray = inputs.work_gray
    global_no_text_bin = inputs.global_no_text_bin
    global_dotted_mask = inputs.global_dotted_mask
    median_stroke_w = inputs.median_stroke_w
    median_vg_stroke_w = inputs.median_vg_stroke_w
    collected = inputs.collected
    paste_order = inputs.paste_order
    has_dotted_mask = inputs.has_dotted_mask

    W, H = plan.native_w, plan.native_h
    R_eff = plan.resize_scale
    W_work, H_work = plan.work_w, plan.work_h

    global_tokens_work = _scale_tokens_to_work(sheet_tokens, R_eff)
    sym_px_sheet = median_symbol_span(global_elements) or (plan.estimated_symbol_px * R_eff)
    sw_ports_global = [p for p in global_external_ports if p.kind == "switch_pin"]
    if sw_ports_global:
        non_sw_labels = {p.label_name for p in global_external_ports if p.kind != "switch_pin"}
        label_switch_pin_clusters(
            sw_ports_global,
            global_tokens_work,
            sym_px=float(sym_px_sheet or 68.0),
            existing_labels=non_sw_labels,
        )
    global_net_flags = s5_wires.build_rail_and_port_flags(global_tokens_work, global_external_ports)
    global_vg = VectorGraph(
        width=W_work,
        height=H_work,
        avg_stroke_width=median_vg_stroke_w,
        is_dense_sheet=bool(plan.dense_tile_frac > 0.5),
    )
    update_scale(
        stroke_w=median_vg_stroke_w,
        symbol_px=sym_px_sheet,
        text_h=median_text_height(global_tokens_work),
    )

    frames = CoordFrames.from_config(
        W,
        H,
        ctx.config,
        resize_scale=R_eff,
        grid_scale=plan.grid_scale,
        work_w=W_work,
        work_h=H_work,
        page_rotation_deg=int(meta_dict.get("page_rotation_deg", 0)),
    )
    ctx.frames = frames

    plus_marks_all: List[Dict[str, Any]] = []
    for tr in tile_results:
        plus_marks_all.extend(tr.plus_marks or ())

    state = SheetState(
        frames=frames,
        elements=list(global_elements),
        grounds=list(global_grounds),
        external_ports=list(global_external_ports),
        junctions=[Junction.from_tuple(pt, kind="dot", source="fused") for pt in global_yolo_junctions],
        crossings=[Junction.from_tuple(pt, kind="crossing", source="fused") for pt in global_yolo_crossings],
        tokens=sheet_tokens,
        tokens_work=global_tokens_work,
        net_flags=global_net_flags,
        plus_marks=plus_marks_all,
        dotted_counts=dict(collected.dotted_counts),
        non_circuit_blocks=non_circuit_blocks,
        vector_graph=global_vg,
        no_text_bin=global_no_text_bin,
        dotted_mask=global_dotted_mask,
        core_bar_mask=None,
        work_bgr=work_bgr,
        work_gray=work_gray,
        stroke_width=float(median_stroke_w),
        vg_stroke_width=float(median_vg_stroke_w),
        is_dense_sheet=bool(plan.dense_tile_frac > 0.5),
        is_tiled=True,
        tile_specs=list(plan.tiles),
        tile_results=list(tile_results),
        img_meta=meta_dict,
    )
    state._multi_tile_bundle = {  # type: ignore[attr-defined]
        "global_elements": global_elements,
        "global_grounds": global_grounds,
        "global_yolo_junctions": global_yolo_junctions,
        "global_yolo_crossings": global_yolo_crossings,
        "paste_order": paste_order,
        "has_dotted_mask": has_dotted_mask,
        "tile_stats": collected.tile_stats,
        "plan": plan,
    }
    return state


def stitch_tiles(
    ctx: StageContext,
    tile_results: Sequence[TileResult],
    *,
    plan: Optional[TilePlan] = None,
    bgr: Optional[np.ndarray] = None,
    img_meta: Optional[Dict[str, Any]] = None,
) -> SheetState:
    """Stitch perceived single-tile or multi-tile results into a unified `SheetState`.

    Stage: Stage 0 (Adaptive Tiling — Global Sheet Stitcher).
    Inputs: `ctx` (`StageContext`), `tile_results` sequence, `plan` (`TilePlan`), optional
        native `bgr` scan image, and optional `img_meta` dictionary.
    Outputs: Unified `SheetState` ready for Stage 4 outlines, Stage 5 global wire tracing,
        Stage 6 schematic layout, and Stage 7 global OCR labeling.
    """
    meta_dict = dict(img_meta or {})
    is_tiled = bool(plan.is_tiled) if plan is not None else (len(tile_results) > 1)

    if not is_tiled and len(tile_results) == 1:
        return _stitch_single_tile_passthrough(ctx, tile_results[0], plan, meta_dict)

    assert plan is not None, "stitch_tiles requires `plan` for multi-tile stitching"
    R_eff = plan.resize_scale

    paste_order, global_no_text_bin, global_dotted_mask, has_dotted_mask = _paste_tile_core_rasters(
        tile_results, plan.work_h, plan.work_w
    )
    collected = _collect_tile_entities(tile_results, plan)
    median_stroke_w, median_vg_stroke_w = _compute_median_stroke_widths(tile_results, collected.tile_stats)

    global_elements = _dedupe_cross_seam_elements(collected.elements, collected.el_owner, collected.el_is_ic)
    global_grounds = _dedupe_cross_seam_grounds(
        collected.grounds, collected.gnd_owner, collected.gnd_is_ic, min_dist=24.0 * R_eff
    )
    global_external_ports = _dedupe_external_ports(
        collected.ext_ports, collected.ep_owner, collected.ep_is_ic, min_dist=24.0 * R_eff
    )
    dedup_pt_r = max(8.0, median_vg_stroke_w * 3.0)
    global_yolo_junctions = _dedupe_xyc_points(collected.yolo_junctions, radius=dedup_pt_r)
    global_yolo_crossings = _dedupe_xyc_points(collected.yolo_crossings, radius=dedup_pt_r)

    non_circuit_blocks = _resolve_non_circuit_blocks(plan, global_elements, global_external_ports)
    sheet_tokens = _dedupe_sheet_tokens(tile_results, plan.tiles, plan.native_w, plan.native_h, non_circuit_blocks)
    work_bgr, work_gray, sheet_tokens = _build_work_rasters_and_ic_ocr(
        ctx, bgr, plan, global_elements, tile_results, non_circuit_blocks, sheet_tokens
    )

    return _assemble_multi_tile_sheet_state(
        SheetAssemblyInputs(
            ctx=ctx,
            plan=plan,
            tile_results=tile_results,
            meta_dict=meta_dict,
            global_elements=global_elements,
            global_grounds=global_grounds,
            global_external_ports=global_external_ports,
            global_yolo_junctions=global_yolo_junctions,
            global_yolo_crossings=global_yolo_crossings,
            sheet_tokens=sheet_tokens,
            non_circuit_blocks=non_circuit_blocks,
            work_bgr=work_bgr,
            work_gray=work_gray,
            global_no_text_bin=global_no_text_bin,
            global_dotted_mask=global_dotted_mask,
            median_stroke_w=median_stroke_w,
            median_vg_stroke_w=median_vg_stroke_w,
            collected=collected,
            paste_order=paste_order,
            has_dotted_mask=has_dotted_mask,
        )
    )


__all__ = [
    "SheetAssemblyInputs",
    "_dedupe_cross_seam_elements",
    "_dedupe_cross_seam_grounds",
    "_dedupe_external_ports",
    "_dedupe_sheet_tokens",
    "_dedupe_xyc_points",
    "_detect_sheet_non_circuit_blocks",
    "_in_half_open",
    "_pt_in_rect",
    "_scale_tokens_to_work",
    "_shift_element_to_global_work",
    "_shift_pin",
    "_shift_port_dict",
    "_snap",
    "stitch_tiles",
]
