"""
Strategies 3 & 4: Native-Resolution Large-Schematic Pipeline — Tile-Local
Crossing-Aware Wire Tracing + Boundary-Portal Global Net Stitching + Spatial
Subcircuit Module Clustering & Crisp Scalable Diagnostic Previews.

Triggered automatically by `cv_pipeline.py` when `max(h, w) > 2200` and
`opts.use_vision_model` is enabled, keeping small/medium images (<= 2200px)
100% untouched.

Stages:
  Step A : Auto-scaled overlapping tiled YOLOv11n-pose detection at FULL native
           resolution (`vision_model.tiler.detect_large_schematic_tiled`) plus
           non-circuit title/legend block exclusion (`detect_non_circuit_blocks`).
  Step B : Detect-first local OCR around detected circuit elements
           (`ocr_annotator.extract_local_ocr_for_elements`) and spatially
           partitioned O(N) annotation (`annotate_large_sheet_elements`).
  Step C : Parallel tile-local binarization, halftone stipple cleanup, safe
           symbol-preserving OCR text masking, crossing-aware `trace_pin_connectivity`
           on active + inter-module corridor tiles, boundary-portal extraction,
           and O(N) Union-Find Global Net Stitching (shared overlapping pins +
           orientation-matched boundary portals + overlap-band collinear wires +
           unambiguous global ground/rail flags).
  Step D : Spatially-indexed O(N) LTspice 16-unit grid projection
           (`graph_tracer.project_trace_to_schematic_grid`), DBSCAN/cKDTree
           subcircuit module discovery (`meta["detected_modules"]`), tiling stats
           (`meta["tiling_stats"]`), and crisp <= 2400px diagnostic previews.
"""

from __future__ import annotations

import base64
import copy
import math
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..models import (
    CVOptions,
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from ..vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    get_world_pins,
    normalize_vintage_value,
    snap_to_grid,
    transform_point,
)
from .external_ports import ExternalPort, detect_external_edge_ports
from .graph_tracer import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    build_grid_aligned_ic_geometry,
    is_global_rail_flag_name,
    project_trace_to_schematic_grid,
    trace_pin_connectivity,
)
from .schema import (
    AnnotatedTextToken,
    DetectedElement,
    VecCircle,
    VecTriangle,
    VectorGraph,
)

# ---------------------------------------------------------------------------
# Public Dataclasses for Tile-Local Tracing & Boundary-Portal Stitching
# ---------------------------------------------------------------------------

@dataclass
class BoundaryPortal:
    """Wire crossing point sampled at a tile's outer edge or core seam (global coords)."""
    tile_id: str
    edge: str           # "L" | "R" | "T" | "B" | "CL" | "CR" | "CT" | "CB"
    x: float            # Global X coordinate in full native image
    y: float            # Global Y coordinate in full native image
    local_net: str      # Tile-local net name assigned by trace_pin_connectivity
    orient: str         # "H" | "V" (matching orientation prevents crossing shorts!)
    hw: float = 1.0


@dataclass
class TileTraceOutput:
    """Complete globalized wire/pin trace result for one tile window."""
    tile_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    trace: GraphTraceResult
    element_id_by_local_idx: List[str] = field(default_factory=list)
    portals: List[BoundaryPortal] = field(default_factory=list)
    corridor_only: bool = False
    external_ports: List[ExternalPort] = field(default_factory=list)


@dataclass
class StitchedGlobalTrace:
    """Unified full-sheet electrical connectivity result stitched from tile traces."""
    trace: GraphTraceResult
    stitched_net_count: int = 0
    portal_stitches: int = 0
    pin_overlap_stitches: int = 0
    corridor_segments: int = 0


# ---------------------------------------------------------------------------
# Internal Union-Find & Geometry Helpers
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        self.add(x)
        r = x
        while self.parent[r] != r:
            r = self.parent[r]
        c = x
        while c != r:
            nxt = self.parent[c]
            self.parent[c] = r
            c = nxt
        return r

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def _is_large_sheet_global_rail(name: str, is_ground: bool) -> bool:
    """Check whether a net flag is an unambiguous global power or ground rail."""
    if is_global_rail_flag_name(name, is_ground):
        return True
    s = name.strip().upper()
    if s in {"+B", "-B", "B+", "B-", "+VCC", "-VCC", "+VEE", "-VEE", "CHASSIS"}:
        return True
    return False


def _bbox_metrics(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    inter = float(max(0, ix1 - ix0) * max(0, iy1 - iy0))
    a1 = float(max(1, w1 * h1))
    a2 = float(max(1, w2 * h2))
    iou = inter / max(1.0, a1 + a2 - inter)
    contain = inter / max(1.0, min(a1, a2))
    cdist = math.hypot((x1 + 0.5 * w1) - (x2 + 0.5 * w2), (y1 + 0.5 * h1) - (y2 + 0.5 * h2))
    return iou, contain, cdist


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _point_in_any_comp_body(
    x: float,
    y: float,
    comp_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    cell: int = 128,
    shrink: int = 3,
) -> bool:
    """Return True if global point (x, y) lies strictly inside any non-ground component bbox."""
    gx, gy = int(x // cell), int(y // cell)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            for bx, by, bw, bh in comp_grid.get((gx + dx, gy + dy), ()):
                s = min(shrink, max(0, min(bw, bh) // 4))
                if (bx + s) <= x <= (bx + bw - s) and (by + s) <= y <= (by + bh - s):
                    return True
    return False


def _build_comp_body_grid(
    elements: Sequence[DetectedElement], cell: int = 128
) -> Dict[Tuple[int, int], List[Tuple[int, int, int, int]]]:
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = defaultdict(list)
    for el in elements:
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        gx0, gx1 = int(bx // cell), int((bx + bw) // cell)
        gy0, gy1 = int(by // cell), int((by + bh) // cell)
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                grid[(gx, gy)].append((bx, by, bw, bh))
    return grid


# ---------------------------------------------------------------------------
# Step A Helpers: VisionResult -> Clean Deduplicated Global DetectedElements
# ---------------------------------------------------------------------------

def _vision_result_to_global_elements(
    vision_res: Any,
    *,
    vision_conf_thresh: float = 0.28,
) -> Tuple[List[DetectedElement], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """
    Convert global stitched VisionResult into cross-class-NMS'd DetectedElements
    plus spatially deduplicated (x, y, conf) junctions and crossings in O(N) time.
    """
    from ..vision_model.fusion import TYPE_FAMILY
    from ..vision_model.tiler import merge_collinear_ic_detections

    raw_dets = list(getattr(vision_res, "detections", []) or [])
    filtered = []
    for det in raw_dets:
        thr = vision_conf_thresh
        if det.comp_type in ("gnd", "antenna"):
            thr = max(vision_conf_thresh + 0.08, 0.36)
        elif det.comp_type == "ic":
            thr = max(vision_conf_thresh + 0.17, 0.45)
        if det.confidence >= thr:
            filtered.append(det)

    filtered = merge_collinear_ic_detections(filtered, 0, 0)

    # Prioritize unified transformers & ICs over fragments, then descending confidence
    filtered.sort(
        key=lambda d: (1 if d.comp_type in ("transformer", "ic") and d.confidence >= 0.35 else 0, d.confidence),
        reverse=True,
    )

    cell = 128
    kept_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_dets: List[Any] = []
    alt_classes: List[Optional[Tuple[str, float]]] = []

    for det in filtered:
        dfam = TYPE_FAMILY.get(det.comp_type, det.comp_type)
        bx, by, bw, bh = det.bbox
        gx0, gx1 = int(bx // cell) - 1, int((bx + bw) // cell) + 1
        gy0, gy1 = int(by // cell) - 1, int((by + bh) // cell) + 1
        cand_idxs: Set[int] = set()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                cand_idxs.update(kept_grid.get((gx, gy), ()))

        suppressed = False
        for idx in cand_idxs:
            prev = kept_dets[idx]
            iou, contain, cdist = _bbox_metrics(det.bbox, prev.bbox)
            pfam = TYPE_FAMILY.get(prev.comp_type, prev.comp_type)
            max_dim = float(max(bw, bh, prev.bbox[2], prev.bbox[3], 1))

            if prev.comp_type == "transformer" and det.comp_type == "ind" and (contain >= 0.42 or iou >= 0.25):
                suppressed = True
                break

            if dfam == pfam and (iou >= 0.45 or contain >= 0.68 or cdist <= 0.32 * max_dim):
                if det.comp_type != prev.comp_type and alt_classes[idx] is None:
                    alt_classes[idx] = (det.comp_type, float(det.confidence))
                suppressed = True
                break

            if dfam != pfam:
                if det.confidence >= 0.58:
                    dup_cross = iou >= 0.80 and cdist <= 0.18 * max_dim
                else:
                    dup_cross = iou >= 0.58 or (contain >= 0.78 and cdist <= 0.30 * max_dim)
                if dup_cross:
                    if alt_classes[idx] is None:
                        alt_classes[idx] = (det.comp_type, float(det.confidence))
                    suppressed = True
                    break

        if not suppressed:
            new_idx = len(kept_dets)
            kept_dets.append(det)
            alt_classes.append(None)
            for gy in range(int(by // cell), int((by + bh) // cell) + 1):
                for gx in range(int(bx // cell), int((bx + bw) // cell) + 1):
                    kept_grid[(gx, gy)].append(new_idx)

    elements: List[DetectedElement] = []
    for i, (det, alt) in enumerate(zip(kept_dets, alt_classes), start=1):
        ports = det.to_ports(min_conf=0.20)
        ev: Dict[str, Any] = {
            "source": "vision",
            "vision_class": det.comp_type,
            "vision_conf": round(float(det.confidence), 4),
            "keypoint_count": len(getattr(det, "keypoints", []) or []),
            "vision_port_count": len(ports),
        }
        ann: Dict[str, Any] = {
            "source": "vision",
            "vision_conf": round(float(det.confidence), 4),
            "ports": [dict(p) for p in ports],
        }
        if alt is not None:
            ann["vision_alt_class"] = alt[0]
            ann["vision_alt_conf"] = round(float(alt[1]), 4)
        elements.append(
            DetectedElement(
                id=f"vis_{i}",
                comp_type=det.comp_type,
                bbox=tuple(int(v) for v in det.bbox),  # type: ignore[arg-type]
                cx=float(det.cx),
                cy=float(det.cy),
                rotation=det.rotation or "R0",
                confidence=float(det.confidence),
                ports=ports,
                vector_evidence=ev,
                annotations=ann,
            )
        )

    def _dedup_points(raw_pts: Sequence[Any], min_conf: float, r_merge: float = 12.0) -> List[Tuple[float, float, float]]:
        pts = sorted(
            [
                (float(p.x), float(p.y), float(getattr(p, "confidence", 1.0)))
                for p in (raw_pts or [])
                if float(getattr(p, "confidence", 1.0)) >= min_conf
            ],
            key=lambda t: t[2],
            reverse=True,
        )
        grid: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = defaultdict(list)
        out: List[Tuple[float, float, float]] = []
        r2 = r_merge * r_merge
        csize = max(12.0, r_merge)
        for px, py, conf in pts:
            gx, gy = int(px // csize), int(py // csize)
            dup = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for ox, oy, _ in grid.get((gx + dx, gy + dy), ()):
                        if (px - ox) ** 2 + (py - oy) ** 2 <= r2:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            if not dup:
                out.append((round(px, 2), round(py, 2), round(conf, 4)))
                grid[(gx, gy)].append((px, py, conf))
        return out

    juncs = _dedup_points(getattr(vision_res, "junctions", []) or [], min_conf=0.28, r_merge=12.0)
    crosses = _dedup_points(getattr(vision_res, "crossings", []) or [], min_conf=0.28, r_merge=12.0)
    return elements, juncs, crosses


# ---------------------------------------------------------------------------
# Step B Helpers: Spatial OCR Ghost Filtering & Diode/Polcap Disambiguation
# ---------------------------------------------------------------------------

def _filter_ocr_text_ghosts_spatial(
    elements: List[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> Tuple[List[DetectedElement], int]:
    """
    O(N) suppression of vision-only `ind`/`antenna` false positives sitting directly
    on bold OCR part numbers / values (mirrors fusion._is_ocr_text_ghost_vision_fp).
    """
    if not elements or not ocr_tokens:
        return elements, 0

    cell = 128
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tok in ocr_tokens:
        if tok.score < 0.42:
            continue
        tx, ty, tw, th = tok.bbox
        for gy in range(int(ty // cell), int((ty + th) // cell) + 1):
            for gx in range(int(tx // cell), int((tx + tw) // cell) + 1):
                tok_grid[(gx, gy)].append(tok)

    kept: List[DetectedElement] = []
    suppressed = 0
    for el in elements:
        if el.comp_type not in ("ind", "antenna"):
            kept.append(el)
            continue
        ex, ey, ew, eh = el.bbox
        el_area = float(max(1, ew * eh))
        is_ghost = False
        seen_toks: Set[int] = set()
        for gy in range(int(ey // cell), int((ey + eh) // cell) + 1):
            for gx in range(int(ex // cell), int((ex + ew) // cell) + 1):
                for tok in tok_grid.get((gx, gy), ()):
                    tid = id(tok)
                    if tid in seen_toks:
                        continue
                    seen_toks.add(tid)
                    tx, ty, tw, th = tok.bbox
                    ix0, iy0 = max(ex, tx), max(ey, ty)
                    ix1, iy1 = min(ex + ew, tx + tw), min(ey + eh, ty + th)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    tok_area = float(max(1, tw * th))
                    det_cov = inter / el_area
                    min_cov = inter / min(el_area, tok_area)
                    tok_in = (ex - 4) <= tok.cx <= (ex + ew + 4) and (ey - 4) <= tok.cy <= (ey + eh + 4)
                    if el.comp_type == "ind":
                        if (det_cov >= 0.65 and tok.score >= 0.45) or (
                            el.confidence < 0.68 and tok.score >= 0.50 and ((min_cov >= 0.55 and det_cov >= 0.45) or (tok_in and min_cov >= 0.50 and det_cov >= 0.38))
                        ):
                            is_ghost = True
                            break
                    else:
                        if el.confidence < 0.75 and tok.score >= 0.50 and ((min_cov >= 0.55 and det_cov >= 0.35) or (tok_in and min_cov >= 0.48)):
                            is_ghost = True
                            break
                if is_ghost:
                    break
            if is_ghost:
                break
        if is_ghost:
            suppressed += 1
        else:
            kept.append(el)

    return kept, suppressed


def _reconcile_polcap_diode_spatial(
    elements: List[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> None:
    """
    Spatially indexed O(N) version of fusion._reconcile_polcap_diode_with_ocr_before_assign
    to break ambiguity between compact hatched polcaps and solid diodes using nearby OCR.
    """
    if not elements or not ocr_tokens:
        return
    from .ocr_annotator import classify_text_token

    def _el_tok_dist(el: DetectedElement, tok: AnnotatedTextToken) -> float:
        ex, ey, ew, eh = el.bbox
        dx = max(0.0, ex - tok.cx, tok.cx - (ex + ew))
        dy = max(0.0, ey - tok.cy, tok.cy - (ey + eh))
        return math.hypot(dx, dy)

    cell = 128
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)

    for tok in ocr_tokens:
        if tok.score < 0.45:
            continue
        info = classify_text_token(tok.raw_text or tok.text)
        extra = info.get("extra") or {}
        key = (int(tok.cx // cell), int(tok.cy // cell))
        if (tok.role == "value" and (tok.comp_hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit"))) or (
            tok.role == "refdes" and tok.comp_hint == "cap"
        ):
            polcap_grid[key].append(tok)
        elif tok.comp_hint in ("diode", "zener") and tok.role in ("refdes", "part_number"):
            diode_grid[key].append(tok)

    cap_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    dio_el_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, el in enumerate(elements):
        k = (int(el.cx // cell), int(el.cy // cell))
        if el.comp_type in ("cap", "polcap"):
            cap_grid[k].append(idx)
        elif el.comp_type in ("diode", "zener"):
            dio_el_grid[k].append(idx)

    def _nearby(grid: Dict[Tuple[int, int], List[Any]], x: float, y: float) -> List[Any]:
        gx, gy = int(x // cell), int(y // cell)
        res = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                res.extend(grid.get((gx + dx, gy + dy), ()))
        return res

    for idx, el in enumerate(elements):
        vis_conf = float(el.annotations.get("vision_conf", el.confidence))
        if vis_conf >= 0.90:
            continue
        if el.comp_type in ("diode", "zener"):
            near_d_toks = _nearby(diode_grid, el.cx, el.cy)
            if min((_el_tok_dist(el, t) for t in near_d_toks), default=1e9) <= 52.0:
                continue
            near_p_toks = _nearby(polcap_grid, el.cx, el.cy)
            near_caps = [ci for ci in _nearby(cap_grid, el.cx, el.cy) if ci != idx]
            best_pol = None
            best_d = 64.0
            for t in near_p_toks:
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                other_cap_d = min((_el_tok_dist(elements[ci], t) for ci in near_caps), default=1e9)
                if d + 6.0 < other_cap_d:
                    best_d = d
                    best_pol = t
            if best_pol is not None:
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "polcap"
                cap_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)
        elif el.comp_type == "polcap":
            near_p_toks = _nearby(polcap_grid, el.cx, el.cy)
            if min((_el_tok_dist(el, t) for t in near_p_toks), default=1e9) <= 48.0:
                continue
            near_d_toks = _nearby(diode_grid, el.cx, el.cy)
            near_dios = [di for di in _nearby(dio_el_grid, el.cx, el.cy) if di != idx]
            best_dt = None
            best_d = 95.0 if vis_conf < 0.72 else 60.0
            for t in near_d_toks:
                if t.role != "part_number" and _el_tok_dist(el, t) >= 60.0:
                    continue
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                other_d_d = min((_el_tok_dist(elements[di], t) for di in near_dios), default=1e9)
                if d + 6.0 < other_d_d:
                    best_d = d
                    best_dt = t
            if best_dt is not None:
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "zener" if best_dt.comp_hint == "zener" else "diode"
                dio_el_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)


# ---------------------------------------------------------------------------
# Step C1: Fast Tile-Local Preprocessing, Stipple Removal, OCR Masking & Tracing
# ---------------------------------------------------------------------------

def _remove_halftone_stipple_tile(
    gray_norm: np.ndarray, binary: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Strip periodic 2D halftone stipple shading bands cleanly on a local tile."""
    cand_bin = ((binary > 0) | (gray_norm < 222)).astype(np.uint8) * 255
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    if n_lbl <= 35:
        return gray_norm, binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    bws = stats[1:, cv2.CC_STAT_WIDTH]
    bhs = stats[1:, cv2.CC_STAT_HEIGHT]
    max_d = np.maximum(bws, bhs)
    min_d = np.minimum(bws, bhs)
    mask_cand = (areas >= 1) & (areas <= 14) & (max_d <= 5) & ~((max_d >= 4) & (min_d == 1))
    cand_indices = np.nonzero(mask_cand)[0] + 1
    if cand_indices.size < 35:
        return gray_norm, binary

    pts = centroids[cand_indices].astype(np.float32)
    tree = cKDTree(pts)
    nbr_lists = tree.query_ball_point(pts, r=20.0)

    stipple_ids: List[int] = []
    for idx, js in enumerate(nbr_lists):
        if len(js) < 6:
            continue
        sub = pts[js]
        if (float(sub[:, 0].max() - sub[:, 0].min()) >= 8.0) and (
            float(sub[:, 1].max() - sub[:, 1].min()) >= 8.0
        ):
            stipple_ids.append(int(cand_indices[idx]))

    if len(stipple_ids) < 25:
        return gray_norm, binary

    lut = np.zeros(n_lbl, dtype=np.bool_)
    lut[stipple_ids] = True
    stipple_mask = lut[labels]

    binary_clean = binary.copy()
    binary_clean[stipple_mask] = 0
    gray_clean = gray_norm.copy()
    gray_clean[stipple_mask] = 255
    return gray_clean, binary_clean


def _binarize_tile_fast(tile_gray: np.ndarray, opts: CVOptions) -> np.ndarray:
    """Fast local normalization, binarization, stipple removal, and vectorized despeckle."""
    gray = tile_gray
    bright = gray[gray > 160]
    bg_std = float(np.std(bright)) if bright.size > 50 else 30.0
    if bg_std >= 12.0:
        bg_k = max(21, int(min(gray.shape[:2]) * 0.04) | 1)
        bg = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        )
        gray_norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    else:
        gray_norm = gray

    bright_norm = gray_norm[gray_norm > 175]
    norm_std = float(np.std(bright_norm)) if bright_norm.size > 50 else 30.0
    if norm_std < 13.0:
        thresh_val = max(100, min(235, 218 - opts.threshold_offset * 3))
        _, binary = cv2.threshold(gray_norm, thresh_val, 255, cv2.THRESH_BINARY_INV)
    else:
        c_val = max(10, opts.threshold_offset + 2)
        binary = cv2.adaptiveThreshold(
            gray_norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, c_val
        )
        binary[gray_norm > 218] = 0

    _, binary = _remove_halftone_stipple_tile(gray_norm, binary)

    if opts.denoise_strength > 0:
        max_speck_area = opts.denoise_strength * 2
        max_speck_dim = opts.denoise_strength + 2
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            dims = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
            bad = np.nonzero((areas <= max_speck_area) & (dims <= max_speck_dim))[0] + 1
            if bad.size > 0:
                lut = np.zeros(n_lbl, dtype=np.bool_)
                lut[bad] = True
                binary[lut[labels]] = 0

    return binary


def _estimate_tile_stroke_width(binary: np.ndarray) -> float:
    """Fast distance-transform stroke-width estimate matching Stage 1 VectorGraph."""
    if not np.any(binary > 0):
        return 2.0
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    nz = dt[binary > 0]
    if nz.size == 0:
        return 2.0
    med = float(np.median(nz))
    return float(max(1.2, min(5.5, 2.0 * med - 0.15)))


def _mask_local_ocr_boxes(
    binary: np.ndarray,
    local_ocr_tokens: Sequence[AnnotatedTextToken],
    local_elements: Sequence[DetectedElement],
    min_wire_length: int = 22,
) -> np.ndarray:
    """
    Safely erase detected local OCR text boxes from a tile binary mask while strictly
    protecting long orthogonal wires AND every detected component body bbox.
    """
    no_text = binary.copy()
    if not local_ocr_tokens:
        return no_text

    h, w = binary.shape[:2]
    wire_k = max(24, int(min_wire_length) + 4)
    long_wires = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wire_k, 1))),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_k))),
    )

    comp_protect = np.zeros((h, w), dtype=np.uint8)
    for el in local_elements:
        bx, by, bw, bh = el.bbox
        x0, y0 = max(0, bx - 2), max(0, by - 2)
        x1, y1 = min(w, bx + bw + 2), min(h, by + bh + 2)
        if x1 > x0 and y1 > y0:
            comp_protect[y0:y1, x0:x1] = 255

    protected = cv2.bitwise_or(long_wires, comp_protect)
    unprotected = cv2.bitwise_and(binary, cv2.bitwise_not(protected))
    n_ucc, ucc_lbl, ucc_stats, _ = cv2.connectedComponentsWithStats(unprotected, connectivity=8)
    if n_ucc <= 1:
        return no_text

    for tok in local_ocr_tokens:
        tx, ty, tw, th = tok.bbox
        if tw <= 1 or th <= 1:
            continue
        x0, y0 = max(0, tx - 1), max(0, ty - 1)
        x1, y1 = min(w, tx + tw + 1), min(h, ty + th + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        roi_lbl = ucc_lbl[y0:y1, x0:x1]
        roi_bin = no_text[y0:y1, x0:x1]
        for cid_np in np.unique(roi_lbl):
            cid = int(cid_np)
            if cid == 0:
                continue
            cc_area = int(ucc_stats[cid, cv2.CC_STAT_AREA])
            if cc_area <= 0:
                continue
            in_mask = roi_lbl == cid
            frac = int(np.sum(in_mask)) / float(cc_area)
            if frac >= 0.68 or (tok.role != "other" and frac >= 0.50 and cc_area <= 260):
                roi_bin[in_mask] = 0

    return no_text


def _build_fast_tile_vg(
    no_text_bin: np.ndarray,
    stroke_w: float,
    local_elements: Sequence[DetectedElement],
) -> VectorGraph:
    """
    Construct a lightweight tile VectorGraph (~5-10ms) carrying accurate stroke width,
    hollow circles (for circled BJT masking + PCB terminal ring unification), and
    op-amp triangles when op-amps exist in the tile — avoiding redundant Stage-1
    full skeletonization/LSD on every tile.
    """
    h, w = no_text_bin.shape[:2]
    circles: List[VecCircle] = []
    triangles: List[VecTriangle] = []

    contours, _ = cv2.findContours(no_text_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cid = 1
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 65.0 or area > 8500.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 28.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.72:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 10 or max(bw, bh) > 105:
            continue
        if max(bw, bh) / float(max(1, min(bw, bh))) > 1.32:
            continue
        (cx, cy), rad = cv2.minEnclosingCircle(cnt)
        if not (5.0 <= rad <= 48.0):
            continue
        # Check interior fill (must be hollow ring/envelope, not solid filled blob)
        r_in = max(2, int(round(rad - max(2.0, stroke_w * 1.1))))
        iy0, iy1 = max(0, int(round(cy)) - r_in), min(h, int(round(cy)) + r_in + 1)
        ix0, ix1 = max(0, int(round(cx)) - r_in), min(w, int(round(cx)) + r_in + 1)
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        patch = no_text_bin[iy0:iy1, ix0:ix1]
        fill_r = float(np.mean(patch > 0))
        if fill_r < 0.45:
            if not any(math.hypot(cx - c.cx, cy - c.cy) <= max(6.0, 0.35 * rad) for c in circles):
                circles.append(VecCircle(id=cid, cx=float(cx), cy=float(cy), radius=float(rad), fill_ratio=fill_r, is_filled_dot=False))
                cid += 1

    # Extract op-amp triangle vertices only inside detected op-amp bboxes
    opamps = [el for el in local_elements if el.comp_type in ("opamp", "opamp2")]
    tid = 1
    for op in opamps:
        bx, by, bw, bh = op.bbox
        x0, y0 = max(0, bx - 4), max(0, by - 4)
        x1, y1 = min(w, bx + bw + 4), min(h, by + bh + 4)
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue
        sub = no_text_bin[y0:y1, x0:x1]
        sub_cnts, _ = cv2.findContours(sub, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sub_cnts:
            area = cv2.contourArea(cnt)
            if area < 0.15 * bw * bh:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim < 30.0:
                continue
            for eps in (0.045, 0.065, 0.085):
                approx = cv2.approxPolyDP(cnt, eps * perim, True)
                if len(approx) == 3:
                    pts = [(float(p[0][0] + x0), float(p[0][1] + y0)) for p in approx]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    tb = (int(min(xs)), int(min(ys)), max(1, int(max(xs) - min(xs))), max(1, int(max(ys) - min(ys))))
                    triangles.append(
                        VecTriangle(
                            id=tid,
                            vertices=pts,
                            cx=float(np.mean(xs)),
                            cy=float(np.mean(ys)),
                            area=float(area),
                            apex_dir="R",
                            bbox=tb,
                            is_filled=False,
                        )
                    )
                    tid += 1
                    break

    return VectorGraph(
        width=w,
        height=h,
        circles=circles,
        triangles=triangles,
        avg_stroke_width=stroke_w,
        is_dense_sheet=False,
    )


def extract_boundary_portals(
    trace: GraphTraceResult,
    tile_x0: int,
    tile_y0: int,
    tile_w: int,
    tile_h: int,
    tile_id: str,
    *,
    core_box: Optional[Tuple[int, int, int, int]] = None,
    edge_margin: float = 14.0,
) -> List[BoundaryPortal]:
    """
    Extract global-coordinate boundary portals wherever a traced wire segment reaches
    a tile's 4 outer edges (`L`, `R`, `T`, `B`) or crosses its interior Keep-Core seam
    (`CL`, `CR`, `CT`, `CB`), tagged with orientation (`H` or `V`) so global stitching
    connects continuing wires across seams without ever shorting perpendicular crossings.
    """
    portals: List[BoundaryPortal] = []
    cx0, cy0, cx1, cy1 = core_box if core_box is not None else (tile_x0, tile_y0, tile_x0 + tile_w, tile_y0 + tile_h)
    lx_core0, ly_core0 = cx0 - tile_x0, cy0 - tile_y0
    lx_core1, ly_core1 = cx1 - tile_x0, cy1 - tile_y0

    for seg in trace.traced_segments:
        if not seg.net_name:
            continue
        if seg.orient == "H":
            x_lo, x_hi = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
            gy = float(tile_y0) + float(seg.y1)
            if x_lo <= edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="L", x=float(tile_x0) + x_lo, y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if x_hi >= (tile_w - 1) - edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="R", x=float(tile_x0) + x_hi, y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if lx_core0 > edge_margin and x_lo <= lx_core0 <= x_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CL", x=float(cx0), y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if lx_core1 < (tile_w - 1) - edge_margin and x_lo <= lx_core1 <= x_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CR", x=float(cx1), y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
        elif seg.orient == "V":
            y_lo, y_hi = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
            gx = float(tile_x0) + float(seg.x1)
            if y_lo <= edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="T", x=gx, y=float(tile_y0) + y_lo, local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if y_hi >= (tile_h - 1) - edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="B", x=gx, y=float(tile_y0) + y_hi, local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if ly_core0 > edge_margin and y_lo <= ly_core0 <= y_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CT", x=gx, y=float(cy0), local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if ly_core1 < (tile_h - 1) - edge_margin and y_lo <= ly_core1 <= y_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CB", x=gx, y=float(cy1), local_net=seg.net_name, orient="V", hw=seg.hw)
                )

    return portals


def _shift_element_local(el: DetectedElement, dx: int, dy: int, tile_w: int, tile_h: int) -> Optional[DetectedElement]:
    bx, by, bw, bh = el.bbox
    lx0 = max(0, min(tile_w - 1, bx - dx))
    ly0 = max(0, min(tile_h - 1, by - dy))
    lx1 = max(0, min(tile_w, bx + bw - dx))
    ly1 = max(0, min(tile_h, by + bh - dy))
    if lx1 - lx0 < 2 or ly1 - ly0 < 2:
        return None
    shifted_ports = []
    for p in el.ports:
        sp = dict(p)
        if "x" in sp and "y" in sp:
            px = float(sp["x"]) - dx
            py = float(sp["y"]) - dy
            if -6.0 <= px <= tile_w + 6.0 and -6.0 <= py <= tile_h + 6.0:
                sp["x"] = float(max(0.0, min(float(tile_w - 1), px)))
                sp["y"] = float(max(0.0, min(float(tile_h - 1), py)))
                shifted_ports.append(sp)
        else:
            shifted_ports.append(sp)
    return DetectedElement(
        id=el.id,
        comp_type=el.comp_type,
        bbox=(lx0, ly0, lx1 - lx0, ly1 - ly0),
        cx=float(max(0.0, min(float(tile_w - 1), el.cx - dx))),
        cy=float(max(0.0, min(float(tile_h - 1), el.cy - dy))),
        rotation=el.rotation,
        confidence=el.confidence,
        ports=shifted_ports,
        vector_evidence=dict(el.vector_evidence or {}),
        refdes=el.refdes,
        value=el.value,
        part_number=el.part_number,
        annotations=dict(el.annotations or {}),
    )


def _shift_token_local(tok: AnnotatedTextToken, dx: int, dy: int) -> AnnotatedTextToken:
    bx, by, bw, bh = tok.bbox
    return AnnotatedTextToken(
        text=tok.text,
        raw_text=tok.raw_text,
        cx=tok.cx - dx,
        cy=tok.cy - dy,
        bbox=(bx - dx, by - dy, bw, bh),
        score=tok.score,
        role=tok.role,
        comp_hint=tok.comp_hint,
        parsed_value=tok.parsed_value,
        refdes_list=list(tok.refdes_list),
        assigned_element_id=tok.assigned_element_id,
    )


def _globalize_tile_trace(trace: GraphTraceResult, x0: int, y0: int) -> GraphTraceResult:
    """Shift a tile-local GraphTraceResult's coordinates into full native sheet space."""
    segs = [
        TraceSegment(
            id=s.id,
            orient=s.orient,
            x1=s.x1 + x0,
            y1=s.y1 + y0,
            x2=s.x2 + x0,
            y2=s.y2 + y0,
            hw=s.hw,
            net_name=s.net_name,
        )
        for s in trace.traced_segments
    ]
    juncs = [
        TracedJunction(x=j.x + x0, y=j.y + y0, degree=j.degree, net_name=j.net_name, source=j.source)
        for j in trace.traced_junctions
    ]
    crosses = [
        TracedCrossing(x=c.x + x0, y=c.y + y0, h_net=c.h_net, v_net=c.v_net, source=c.source)
        for c in trace.traced_crossings
    ]
    touches: Dict[int, List[PinTouch]] = {}
    for c_idx, tlist in trace.comp_touches.items():
        touches[c_idx] = [
            PinTouch(
                x=t.x + x0,
                y=t.y + y0,
                net_name=t.net_name,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
            for t in tlist
        ]
    return GraphTraceResult(
        element_pin_nets=dict(trace.element_pin_nets),
        comp_touches=touches,
        traced_segments=segs,
        traced_junctions=juncs,
        traced_crossings=crosses,
        valid_gnd_elements=list(trace.valid_gnd_elements),
        comp_elements=list(trace.comp_elements),
        flag_to_net=dict(trace.flag_to_net),
        crossing_zones=[(zx + x0, zy + y0, rx, ry) for zx, zy, rx, ry in trace.crossing_zones],
        net_to_comp_indices={k: set(v) for k, v in trace.net_to_comp_indices.items()},
        two_pin_is_horiz=dict(trace.two_pin_is_horiz),
        repair_stats=dict(getattr(trace, "repair_stats", {}) or {}),
        dotted_counts=dict(getattr(trace, "dotted_counts", {}) or {}),
    )


def trace_tile_local(
    tile_gray: np.ndarray,
    *,
    tile_id: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    core_x0: int,
    core_y0: int,
    core_x1: int,
    core_y1: int,
    global_elements: Sequence[DetectedElement],
    global_junctions: Sequence[Tuple[float, float, float]],
    global_crossings: Sequence[Tuple[float, float, float]],
    global_ocr_tokens: Sequence[AnnotatedTextToken],
    global_net_flags: Sequence[Dict[str, Any]],
    opts: CVOptions,
    corridor_only: bool = False,
    precomputed_binary: Optional[np.ndarray] = None,
) -> TileTraceOutput:
    """
    Run local binarization, safe OCR text masking, and crossing-aware wire tracing on a
    single tile window, returning globalized trace segments, pin touches, and boundary portals.
    """
    th, tw = tile_gray.shape[:2]
    binary = precomputed_binary if precomputed_binary is not None else _binarize_tile_fast(tile_gray, opts)
    stroke_w = _estimate_tile_stroke_width(binary)

    local_els = [
        sel for el in global_elements
        if (sel := _shift_element_local(el, x0, y0, tw, th)) is not None
    ]
    local_toks = [_shift_token_local(tok, x0, y0) for tok in global_ocr_tokens]
    local_juncs = [(jx - x0, jy - y0, jc) for jx, jy, jc in global_junctions]
    local_cross = [(cx - x0, cy - y0, cc) for cx, cy, cc in global_crossings]
    local_flags = [
        {**nf, "cx": float(nf["cx"]) - x0, "cy": float(nf["cy"]) - y0}
        for nf in global_net_flags
    ]

    no_text_bin = _mask_local_ocr_boxes(
        binary,
        local_toks,
        local_els,
        min_wire_length=opts.min_wire_length,
    )
    vg_local = _build_fast_tile_vg(no_text_bin, stroke_w, local_els)

    # Detect board-edge terminal posts inside non-corridor active tiles using already-extracted
    # native-resolution OCR tokens (fast & thread-safe; boundary wires filtered to outer sheet edges)
    local_ext_ports: List[ExternalPort] = []
    if not corridor_only:
        raw_tile_ports = detect_external_edge_ports(
            tile_gray,
            binary,
            local_els,
            local_toks,
            vg=vg_local,
            enable_local_ocr=False,
        )
        for p in raw_tile_ports:
            gx_p = float(p.x) + x0
            gy_p = float(p.y) + y0
            if not (core_x0 <= gx_p <= core_x1 and core_y0 <= gy_p <= core_y1):
                continue
            if p.kind == "boundary_wire":
                continue
            local_ext_ports.append(p)
            local_flags.append(p.to_net_flag_dict())

    local_trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg_local,
        elements=local_els,
        yolo_junctions=local_juncs,
        yolo_crossings=local_cross,
        net_flags=local_flags,
        ocr_tokens=local_toks,
        gray=tile_gray,
        external_ports=local_ext_ports,
    )

    if corridor_only and local_trace.traced_segments:
        # In 0-component corridor tiles, drop tiny stray text/dash runs while preserving
        # long inter-module bus lines and any wire touching the tile boundary!
        edge_m = 18.0
        kept_segs = []
        for s in local_trace.traced_segments:
            slen = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
            touches_edge = (
                min(s.x1, s.x2) <= edge_m
                or max(s.x1, s.x2) >= tw - 1 - edge_m
                or min(s.y1, s.y2) <= edge_m
                or max(s.y1, s.y2) >= th - 1 - edge_m
            )
            if slen >= 36.0 or (touches_edge and slen >= 16.0):
                kept_segs.append(s)
        local_trace.traced_segments = kept_segs

    portals = extract_boundary_portals(
        local_trace,
        tile_x0=x0,
        tile_y0=y0,
        tile_w=tw,
        tile_h=th,
        tile_id=tile_id,
        core_box=(core_x0, core_y0, core_x1, core_y1),
        edge_margin=14.0,
    )

    el_id_by_local_idx = [el.id for el in local_trace.comp_elements]
    global_trace = _globalize_tile_trace(local_trace, x0, y0)
    global_ext_ports = [
        ExternalPort(
            x=round(float(p.x) + x0, 1),
            y=round(float(p.y) + y0, 1),
            pin_number=p.pin_number,
            label_name=p.label_name,
            edge_side=p.edge_side,
            wire_dir=p.wire_dir,
            confidence=p.confidence,
            kind=p.kind,
            raw_text=p.raw_text,
            center_x=round(float(p.center_x) + x0, 1),
            center_y=round(float(p.center_y) + y0, 1),
            radius=p.radius,
        )
        for p in local_ext_ports
    ]

    return TileTraceOutput(
        tile_id=tile_id,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        core_x0=core_x0,
        core_y0=core_y0,
        core_x1=core_x1,
        core_y1=core_y1,
        trace=global_trace,
        element_id_by_local_idx=el_id_by_local_idx,
        portals=portals,
        corridor_only=corridor_only,
        external_ports=global_ext_ports,
    )


# ---------------------------------------------------------------------------
# Step C2: Boundary-Portal Global Net Stitching (O(N) Union-Find)
# ---------------------------------------------------------------------------

def stitch_tile_traces(
    tile_outputs: Sequence[TileTraceOutput],
    global_elements: Sequence[DetectedElement],
    net_flags: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    portal_tol: float = 12.0,
    overlap_perp_tol: float = 6.0,
    pin_touch_tol: float = 16.0,
) -> StitchedGlobalTrace:
    """
    Merge tile-local `GraphTraceResult`s into one globally consistent `GraphTraceResult`
    using O(N) spatial-hashed Union-Find:
      1. Unifies all ground ("0") nets across tiles.
      2. Stitches tile-local nets sharing an interior overlapping component pin.
      3. Stitches orientation-matched boundary portals (portal-to-portal AND
         portal-to-segment across overlap bands) without ever shorting crossings.
      4. Stitches collinear overlapping same-orientation wire segments across seams.
      5. Unifies unambiguous global rail flags (+B, -16V, VCC, GND, 0, etc.).
      6. Deduplicates & merges collinear same-net global wires, junctions, crossings,
         and component pin touches (prioritizing each component's Keep-Core tile).
    """
    comp_elements = [el for el in global_elements if el.comp_type != "gnd"]
    gnd_elements = [el for el in global_elements if el.comp_type == "gnd"]
    el_by_id: Dict[str, DetectedElement] = {el.id: el for el in comp_elements}
    el_idx_by_id: Dict[str, int] = {el.id: idx for idx, el in enumerate(comp_elements)}
    gnd_by_id: Dict[str, DetectedElement] = {g.id: g for g in gnd_elements}

    comp_body_grid = _build_comp_body_grid(comp_elements, cell=128)

    uf = _UnionFind()
    GLOBAL_GND_ID = 0
    uf.add(GLOBAL_GND_ID)

    net_key_to_id: Dict[Tuple[str, str], int] = {}

    def _get_net_id(tile_id: str, local_net: str) -> int:
        if not local_net:
            return -1
        if local_net == "0":
            return GLOBAL_GND_ID
        key = (tile_id, local_net)
        nid = net_key_to_id.get(key)
        if nid is None:
            nid = len(net_key_to_id) + 1
            net_key_to_id[key] = nid
            uf.add(nid)
        return nid

    # Register all tile-local nets from segments, portals, touches, and valid grounds
    tile_by_id: Dict[str, TileTraceOutput] = {}
    valid_gnd_ids: Set[str] = set()
    corridor_seg_count = 0

    for to in tile_outputs:
        tile_by_id[to.tile_id] = to
        if to.corridor_only:
            corridor_seg_count += len(to.trace.traced_segments)
        for s in to.trace.traced_segments:
            if s.net_name:
                _get_net_id(to.tile_id, s.net_name)
        for p in to.portals:
            if p.local_net:
                _get_net_id(to.tile_id, p.local_net)
        for tlist in to.trace.comp_touches.values():
            for t in tlist:
                if t.net_name:
                    _get_net_id(to.tile_id, t.net_name)
        for g in to.trace.valid_gnd_elements:
            if g.id in gnd_by_id:
                valid_gnd_ids.add(g.id)

    # ---- Rule 2: Overlapping interior component pin stitching ----
    pin_overlap_stitches = 0
    # el_id -> list of (tile_id, PinTouch, is_in_core)
    el_tile_touches: Dict[str, List[Tuple[str, PinTouch, bool]]] = defaultdict(list)
    for to in tile_outputs:
        for local_idx, el_id in enumerate(to.element_id_by_local_idx):
            el = el_by_id.get(el_id)
            if el is None:
                continue
            bx, by, bw, bh = el.bbox
            # Require component bbox to lie fully inside this tile (>= 4px margin)
            # before trusting its pin touches to stitch across tiles
            fully_inside = (
                bx >= to.x0 + 4
                and by >= to.y0 + 4
                and (bx + bw) <= to.x1 - 4
                and (by + bh) <= to.y1 - 4
            )
            in_core = (to.core_x0 <= el.cx <= to.core_x1) and (to.core_y0 <= el.cy <= to.core_y1)
            for t in to.trace.comp_touches.get(local_idx, ()):
                if t.net_name:
                    el_tile_touches[el_id].append((to.tile_id, t, in_core))
                    if not fully_inside:
                        # Still recorded for touch collection, marked separately below
                        pass

    for el_id, recs in el_tile_touches.items():
        el = el_by_id[el_id]
        bx, by, bw, bh = el.bbox
        # Only stitch touches from tiles where the component is unclipped
        clean_recs: List[Tuple[str, PinTouch]] = []
        for tid, t, _ in recs:
            to = tile_by_id[tid]
            if bx >= to.x0 + 4 and by >= to.y0 + 4 and (bx + bw) <= to.x1 - 4 and (by + bh) <= to.y1 - 4:
                clean_recs.append((tid, t))
        if len(clean_recs) < 2:
            continue

        # Minimum distance between distinct pins of this element (safety clamp)
        min_pin_sep = max(16.0, 0.45 * max(bw, bh))
        if len(el.ports) >= 2:
            ppts = [(float(p["x"]), float(p["y"])) for p in el.ports if "x" in p and "y" in p]
            if len(ppts) >= 2:
                d_pairs = [
                    math.hypot(ppts[i][0] - ppts[j][0], ppts[i][1] - ppts[j][1])
                    for i in range(len(ppts))
                    for j in range(i + 1, len(ppts))
                ]
                if d_pairs:
                    min_pin_sep = max(10.0, min(d_pairs))
        max_match_r = min(pin_touch_tol, 0.44 * min_pin_sep)

        for i in range(len(clean_recs)):
            tid_a, ta = clean_recs[i]
            na = _get_net_id(tid_a, ta.net_name)
            for j in range(i + 1, len(clean_recs)):
                tid_b, tb = clean_recs[j]
                if tid_a == tid_b:
                    continue
                nb = _get_net_id(tid_b, tb.net_name)
                if uf.find(na) == uf.find(nb):
                    continue
                dist = math.hypot(ta.x - tb.x, ta.y - tb.y)
                same_named = bool(ta.port_name and tb.port_name and ta.port_name == tb.port_name)
                if (same_named and dist <= max(pin_touch_tol, 0.45 * min_pin_sep)) or (
                    (not ta.port_name or not tb.port_name or ta.port_name == tb.port_name)
                    and dist <= max_match_r
                ):
                    if uf.union(na, nb):
                        pin_overlap_stitches += 1

    # ---- Rule 3a: Portal-to-Portal Stitching (O(N) Spatial Hash, Orientation-Matched!) ----
    portal_stitches = 0
    all_portals: List[BoundaryPortal] = []
    for to in tile_outputs:
        all_portals.extend(to.portals)

    _CORE_EDGES = ("CL", "CR", "CT", "CB")
    p_cell = max(12.0, portal_tol)
    portal_grid: Dict[Tuple[str, int, int], List[BoundaryPortal]] = defaultdict(list)
    for p in all_portals:
        gx, gy = int(p.x // p_cell), int(p.y // p_cell)
        portal_grid[(p.orient, gx, gy)].append(p)

    for p in all_portals:
        na = _get_net_id(p.tile_id, p.local_net)
        if na < 0:
            continue
        p_is_core = p.edge in _CORE_EDGES
        gx, gy = int(p.x // p_cell), int(p.y // p_cell)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for q in portal_grid.get((p.orient, gx + dx, gy + dy), ()):
                    if q.tile_id <= p.tile_id:
                        continue
                    q_is_core = q.edge in _CORE_EDGES
                    if p.orient == "H":
                        along_diff = abs(p.x - q.x)
                        perp_diff = abs(p.y - q.y)
                    else:
                        along_diff = abs(p.y - q.y)
                        perp_diff = abs(p.x - q.x)

                    if p_is_core or q_is_core:
                        # Interior Keep-Core portals must align tightly on BOTH axes
                        # so we NEVER jump an intentional gap between adjacent wires!
                        max_along = 2.5
                        max_perp = min(overlap_perp_tol, max(3.0, 0.55 * (p.hw + q.hw) + 1.5))
                    else:
                        # Outer-edge portals abutting across a non-overlapping / corridor seam:
                        # require facing edges (R<->L for H, B<->T for V).
                        facing = (
                            (p.orient == "H" and {p.edge, q.edge} == {"L", "R"})
                            or (p.orient == "V" and {p.edge, q.edge} == {"T", "B"})
                        )
                        if not facing:
                            continue
                        max_along = portal_tol
                        max_perp = min(overlap_perp_tol, max(3.5, 0.60 * (p.hw + q.hw) + 1.5))

                    if along_diff > max_along or perp_diff > max_perp:
                        continue
                    mx, my = 0.5 * (p.x + q.x), 0.5 * (p.y + q.y)
                    if _point_in_any_comp_body(mx, my, comp_body_grid):
                        continue
                    nb = _get_net_id(q.tile_id, q.local_net)
                    if nb >= 0 and uf.union(na, nb):
                        portal_stitches += 1

    # ---- Rule 3b & 3c: Portal-to-Segment & Collinear Overlap-Band Segment Stitching (O(N)) ----
    # Bucket all globalized segments by quantized perpendicular coordinate (8px bins)
    bin_w = 8
    h_seg_bins: Dict[int, List[Tuple[str, TraceSegment]]] = defaultdict(list)
    v_seg_bins: Dict[int, List[Tuple[str, TraceSegment]]] = defaultdict(list)
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            if s.orient == "H":
                h_seg_bins[int(round(s.y1)) // bin_w].append((to.tile_id, s))
            else:
                v_seg_bins[int(round(s.x1)) // bin_w].append((to.tile_id, s))

    # 3b. Portal-to-Segment (e.g., Tile A's outer-edge portal lands on Tile B's wire in overlap band)
    #     CRITICAL: For interior Keep-Core portals (CL/CR/CT/CB) OR outer portals landing strictly
    #     inside the target tile's interior (>= 16px from its cut edges), require strict along-axis
    #     straddling (<= 2.0px past endpoint) and tight perpendicular tolerance so intentional 8-12px
    #     gaps between unrelated rails can NEVER be jumped! Reserve +-portal_tol strictly for outer
    #     portals abutting a non-overlapping / corridor tile's own cut edge.
    edge_abut_margin = 16.0
    for p in all_portals:
        na = _get_net_id(p.tile_id, p.local_net)
        if na < 0:
            continue
        if _point_in_any_comp_body(p.x, p.y, comp_body_grid):
            continue
        p_is_core = p.edge in _CORE_EDGES
        if p.orient == "H":
            by_bin = int(round(p.y)) // bin_w
            for b in (by_bin - 1, by_bin, by_bin + 1):
                for seg_tid, s in h_seg_bins.get(b, ()):
                    if seg_tid == p.tile_id:
                        continue
                    seg_to = tile_by_id.get(seg_tid)
                    in_target_interior = (
                        seg_to is not None
                        and (seg_to.x0 + edge_abut_margin) <= p.x <= (seg_to.x1 - edge_abut_margin)
                    )
                    if p_is_core or in_target_interior:
                        along_tol = 2.0
                        perp_tol = min(overlap_perp_tol, max(3.0, 0.55 * (p.hw + s.hw) + 1.5))
                    else:
                        along_tol = portal_tol
                        perp_tol = min(overlap_perp_tol, max(3.5, 0.60 * (p.hw + s.hw) + 1.5))
                    if abs(p.y - s.y1) > perp_tol:
                        continue
                    sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
                    if sx0 - along_tol <= p.x <= sx1 + along_tol:
                        nb = _get_net_id(seg_tid, s.net_name)
                        if nb >= 0 and uf.union(na, nb):
                            portal_stitches += 1
        else:
            bx_bin = int(round(p.x)) // bin_w
            for b in (bx_bin - 1, bx_bin, bx_bin + 1):
                for seg_tid, s in v_seg_bins.get(b, ()):
                    if seg_tid == p.tile_id:
                        continue
                    seg_to = tile_by_id.get(seg_tid)
                    in_target_interior = (
                        seg_to is not None
                        and (seg_to.y0 + edge_abut_margin) <= p.y <= (seg_to.y1 - edge_abut_margin)
                    )
                    if p_is_core or in_target_interior:
                        along_tol = 2.0
                        perp_tol = min(overlap_perp_tol, max(3.0, 0.55 * (p.hw + s.hw) + 1.5))
                    else:
                        along_tol = portal_tol
                        perp_tol = min(overlap_perp_tol, max(3.5, 0.60 * (p.hw + s.hw) + 1.5))
                    if abs(p.x - s.x1) > perp_tol:
                        continue
                    sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                    if sy0 - along_tol <= p.y <= sy1 + along_tol:
                        nb = _get_net_id(seg_tid, s.net_name)
                        if nb >= 0 and uf.union(na, nb):
                            portal_stitches += 1

    # 3c. Collinear overlap-band segment stitching (same orientation, overlapping X or Y span!)
    for seg_bins, is_h in ((h_seg_bins, True), (v_seg_bins, False)):
        for b_key, items in seg_bins.items():
            # Compare within same bin and adjacent bin (b_key + 1) to avoid boundary misses
            cand_right = items + seg_bins.get(b_key + 1, [])
            n_left = len(items)
            for i in range(n_left):
                tid_a, sa = items[i]
                na = _get_net_id(tid_a, sa.net_name)
                ca = sa.y1 if is_h else sa.x1
                a0, a1 = (min(sa.x1, sa.x2), max(sa.x1, sa.x2)) if is_h else (min(sa.y1, sa.y2), max(sa.y1, sa.y2))
                len_a = max(1.0, a1 - a0)
                for j in range(i + 1, len(cand_right)):
                    tid_b, sb = cand_right[j]
                    if tid_a == tid_b:
                        continue
                    cb = sb.y1 if is_h else sb.x1
                    perp_tol_c = min(overlap_perp_tol, max(3.0, 0.55 * (sa.hw + sb.hw) + 1.5))
                    if abs(ca - cb) > perp_tol_c:
                        continue
                    b0, b1 = (min(sb.x1, sb.x2), max(sb.x1, sb.x2)) if is_h else (min(sb.y1, sb.y2), max(sb.y1, sb.y2))
                    ov = min(a1, b1) - max(a0, b0)
                    min_ov = min(14.0, 0.45 * min(len_a, max(1.0, b1 - b0)))
                    if ov < min_ov:
                        continue
                    mid_ax = 0.5 * (max(a0, b0) + min(a1, b1))
                    mid_p = 0.5 * (ca + cb)
                    mx, my = (mid_ax, mid_p) if is_h else (mid_p, mid_ax)
                    if _point_in_any_comp_body(mx, my, comp_body_grid):
                        continue
                    nb = _get_net_id(tid_b, sb.net_name)
                    if nb >= 0 and uf.union(na, nb):
                        portal_stitches += 1

    # ---- Rule 4: Attach & Unify Unambiguous Global Power/Ground Rail Flags ----
    flags_list = list(net_flags or [])
    flag_to_raw_nid: Dict[int, int] = {}
    global_rail_to_nid: Dict[str, int] = {"0": GLOBAL_GND_ID}

    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_large_sheet_global_rail(fname, bool(nf.get("is_ground")))
        best_nid: Optional[int] = None
        best_d = 46.0

        # Query nearby H segments (within 46px -> +-6 bins)
        by_b = int(round(fy)) // bin_w
        for b in range(by_b - 6, by_b + 7):
            for seg_tid, s in h_seg_bins.get(b, ()):
                sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
                px_c = min(max(fx, sx0), sx1)
                d = math.hypot(fx - px_c, fy - s.y1)
                if d < best_d:
                    best_d = d
                    best_nid = _get_net_id(seg_tid, s.net_name)
        bx_b = int(round(fx)) // bin_w
        for b in range(bx_b - 6, bx_b + 7):
            for seg_tid, s in v_seg_bins.get(b, ()):
                sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                py_c = min(max(fy, sy0), sy1)
                d = math.hypot(fx - s.x1, fy - py_c)
                if d < best_d:
                    best_d = d
                    best_nid = _get_net_id(seg_tid, s.net_name)

        if best_nid is not None and best_nid >= 0:
            if is_glob:
                gkey = "0" if fname == "0" else fname.upper()
                if gkey in global_rail_to_nid:
                    uf.union(global_rail_to_nid[gkey], best_nid)
                else:
                    global_rail_to_nid[gkey] = best_nid
            flag_to_raw_nid[nf_idx] = best_nid

    # ---- Rule 5: Canonical Global Net Names ----
    gnd_root = uf.find(GLOBAL_GND_ID)
    root_to_name: Dict[int, str] = {gnd_root: "0"}
    used_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(flags_list):
        if nf_idx not in flag_to_raw_nid:
            continue
        r = uf.find(flag_to_raw_nid[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_large_sheet_global_rail(fname, bool(nf.get("is_ground"))):
            if fname not in used_names:
                root_to_name[r] = fname
                used_names.add(fname)

    # Order remaining roots deterministically by top-most, left-most coordinate
    root_min_pos: Dict[int, Tuple[float, float]] = {}
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            r = uf.find(_get_net_id(to.tile_id, s.net_name))
            pt = (min(s.y1, s.y2), min(s.x1, s.x2))
            if r not in root_min_pos or pt < root_min_pos[r]:
                root_min_pos[r] = pt
        for tlist in to.trace.comp_touches.values():
            for t in tlist:
                if not t.net_name:
                    continue
                r = uf.find(_get_net_id(to.tile_id, t.net_name))
                pt = (t.y, t.x)
                if r not in root_min_pos or pt < root_min_pos[r]:
                    root_min_pos[r] = pt

    auto_n = 1
    for r in sorted(root_min_pos.keys(), key=lambda k: root_min_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_names:
                auto_n += 1
            nm = f"N{auto_n:03d}"
            root_to_name[r] = nm
            used_names.add(nm)

    def _canon(tile_id: str, local_net: str) -> str:
        nid = _get_net_id(tile_id, local_net)
        if nid < 0:
            return ""
        return root_to_name.get(uf.find(nid), "N999")

    # ---- Rule 6a: Merge Collinear Same-Net Global Wire Segments Across Seams ----
    by_net_orient: Dict[Tuple[str, str], List[TraceSegment]] = defaultdict(list)
    for to in tile_outputs:
        for s in to.trace.traced_segments:
            if not s.net_name:
                continue
            cnet = _canon(to.tile_id, s.net_name)
            if cnet:
                by_net_orient[(cnet, s.orient)].append(s)

    merged_segments: List[TraceSegment] = []
    seg_id = 0
    for (cnet, orient), segs in by_net_orient.items():
        is_h = orient == "H"
        # Sort by perpendicular coordinate then start
        items = []
        for s in segs:
            c = s.y1 if is_h else s.x1
            a, b = (min(s.x1, s.x2), max(s.x1, s.x2)) if is_h else (min(s.y1, s.y2), max(s.y1, s.y2))
            items.append((c, a, b, s.hw))
        items.sort(key=lambda it: (it[0], it[1]))

        # Cluster tracks within perp_tol = 4.5px
        clusters: List[List[Tuple[float, float, float, float]]] = []
        for it in items:
            if not clusters or abs(it[0] - clusters[-1][0][0]) > 4.5:
                clusters.append([it])
            else:
                clusters[-1].append(it)

        for cl in clusters:
            cl.sort(key=lambda it: it[1])
            # Merge overlapping / near-touching intervals (never bridging across a component body!)
            cur_c_vals = [cl[0][0]]
            cur_a, cur_b, cur_hw = cl[0][1], cl[0][2], cl[0][3]
            for c, a, b, hw in cl[1:]:
                gap = a - cur_b
                can_merge = gap <= 8.0
                if can_merge and gap > 1.0:
                    mid_ax = 0.5 * (cur_b + a)
                    mid_p = float(np.median(cur_c_vals))
                    mx, my = (mid_ax, mid_p) if is_h else (mid_p, mid_ax)
                    if _point_in_any_comp_body(mx, my, comp_body_grid):
                        can_merge = False
                if can_merge:
                    cur_b = max(cur_b, b)
                    cur_c_vals.append(c)
                    cur_hw = max(cur_hw, hw)
                else:
                    mc = float(np.median(cur_c_vals))
                    if is_h:
                        merged_segments.append(TraceSegment(seg_id, "H", cur_a, mc, cur_b, mc, cur_hw, cnet))
                    else:
                        merged_segments.append(TraceSegment(seg_id, "V", mc, cur_a, mc, cur_b, cur_hw, cnet))
                    seg_id += 1
                    cur_c_vals = [c]
                    cur_a, cur_b, cur_hw = a, b, hw
            mc = float(np.median(cur_c_vals))
            if is_h:
                merged_segments.append(TraceSegment(seg_id, "H", cur_a, mc, cur_b, mc, cur_hw, cnet))
            else:
                merged_segments.append(TraceSegment(seg_id, "V", mc, cur_a, mc, cur_b, cur_hw, cnet))
            seg_id += 1

    # ---- Rule 6b: Core-Prioritized Deduplication of Junctions & Crossings ----
    raw_j_obs: List[Tuple[int, TracedJunction]] = []
    raw_c_obs: List[Tuple[int, TracedCrossing]] = []
    for to in tile_outputs:
        for j in to.trace.traced_junctions:
            in_core = 1 if (to.core_x0 <= j.x <= to.core_x1 and to.core_y0 <= j.y <= to.core_y1) else 0
            raw_j_obs.append(
                (in_core, TracedJunction(j.x, j.y, j.degree, _canon(to.tile_id, j.net_name), j.source))
            )
        for c in to.trace.traced_crossings:
            in_core = 1 if (to.core_x0 <= c.x <= to.core_x1 and to.core_y0 <= c.y <= to.core_y1) else 0
            raw_c_obs.append(
                (
                    in_core,
                    TracedCrossing(c.x, c.y, _canon(to.tile_id, c.h_net), _canon(to.tile_id, c.v_net), c.source),
                )
            )

    raw_j_obs.sort(key=lambda item: item[0], reverse=True)
    raw_c_obs.sort(key=lambda item: item[0], reverse=True)

    def _dedup_traced_pts(obs: List[Tuple[int, Any]], r: float = 12.0) -> List[Any]:
        grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
        out: List[Any] = []
        r2 = r * r
        for _, obj in obs:
            gx, gy = int(obj.x // r), int(obj.y // r)
            dup = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for ox, oy in grid.get((gx + dx, gy + dy), ()):
                        if (obj.x - ox) ** 2 + (obj.y - oy) ** 2 <= r2:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            if not dup:
                out.append(obj)
                grid[(gx, gy)].append((obj.x, obj.y))
        return out

    global_junctions = _dedup_traced_pts(raw_j_obs, r=12.0)
    global_crossings = _dedup_traced_pts(raw_c_obs, r=12.0)

    # ---- Rule 6c: Merge Global Component Pin Touches (Keep-Core Tile Priority) ----
    global_comp_touches: Dict[int, List[PinTouch]] = {}
    global_element_pin_nets: Dict[str, Dict[str, str]] = {}
    global_net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    global_two_pin_is_horiz: Dict[int, bool] = {}

    # Collect two_pin_is_horiz from core tile (fallback to any tile)
    two_pin_core_votes: Dict[str, Tuple[int, bool]] = {}
    for to in tile_outputs:
        for local_idx, el_id in enumerate(to.element_id_by_local_idx):
            if local_idx not in to.trace.two_pin_is_horiz:
                continue
            el = el_by_id.get(el_id)
            if el is None:
                continue
            in_core = 1 if (to.core_x0 <= el.cx <= to.core_x1 and to.core_y0 <= el.cy <= to.core_y1) else 0
            prev = two_pin_core_votes.get(el_id)
            if prev is None or in_core > prev[0]:
                two_pin_core_votes[el_id] = (in_core, to.trace.two_pin_is_horiz[local_idx])
    for el_id, (_, is_h) in two_pin_core_votes.items():
        if el_id in el_idx_by_id:
            global_two_pin_is_horiz[el_idx_by_id[el_id]] = is_h

    for g_idx, el in enumerate(comp_elements):
        recs = el_tile_touches.get(el.id, [])
        # Core tile touches come first, then keypoint touches, then nearest distance
        recs_sorted = sorted(
            recs,
            key=lambda item: (
                0 if item[2] else 1,
                0 if item[1].from_keypoint else 1,
                item[1].dist,
            ),
        )
        tlist: List[PinTouch] = []
        pdict: Dict[str, str] = {}
        seen_pin_net: Set[Tuple[Optional[str], str]] = set()
        for tid, t, _ in recs_sorted:
            cnet = _canon(tid, t.net_name)
            if not cnet:
                continue
            # Deduplicate redundant touches on same (port_name, net) or same (x, y, net)
            if t.port_name and (t.port_name, cnet) in seen_pin_net:
                continue
            if any(
                existing.net_name == cnet and math.hypot(existing.x - t.x, existing.y - t.y) <= 10.0
                for existing in tlist
            ):
                continue
            pt_obj = PinTouch(
                x=t.x,
                y=t.y,
                net_name=cnet,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
            tlist.append(pt_obj)
            if t.port_name:
                seen_pin_net.add((t.port_name, cnet))
                pdict.setdefault(t.port_name, cnet)
            global_net_to_comp_indices[cnet].add(g_idx)

        global_comp_touches[g_idx] = tlist
        global_element_pin_nets[el.id] = pdict

    global_valid_gnds = [g for g in gnd_elements if g.id in valid_gnd_ids]
    global_flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(raw_nid)]
        for nf_idx, raw_nid in flag_to_raw_nid.items()
        if uf.find(raw_nid) in root_to_name
    }

    global_trace = GraphTraceResult(
        element_pin_nets=global_element_pin_nets,
        comp_touches=global_comp_touches,
        traced_segments=merged_segments,
        traced_junctions=global_junctions,
        traced_crossings=global_crossings,
        valid_gnd_elements=global_valid_gnds,
        comp_elements=comp_elements,
        flag_to_net=global_flag_to_net,
        crossing_zones=[],
        net_to_comp_indices=dict(global_net_to_comp_indices),
        two_pin_is_horiz=global_two_pin_is_horiz,
    )

    return StitchedGlobalTrace(
        trace=global_trace,
        stitched_net_count=len(root_to_name),
        portal_stitches=portal_stitches,
        pin_overlap_stitches=pin_overlap_stitches,
        corridor_segments=corridor_seg_count,
    )


# ---------------------------------------------------------------------------
# Step D Helpers: Spatial Subcircuit Module Discovery & Crisp Scalable Previews
# ---------------------------------------------------------------------------

def cluster_detected_modules(
    elements: Sequence[DetectedElement],
    img_w: int,
    img_h: int,
    *,
    estimated_symbol_px: float = 85.0,
) -> List[Dict[str, Any]]:
    """
    Cluster detected non-ground circuit elements spatially (cKDTree connected proximity)
    into high-level analog subcircuit modules with normalized bounding boxes & auto-names.
    """
    comps = [el for el in elements if el.comp_type != "gnd"]
    if not comps:
        return []

    pts = np.array([[el.cx, el.cy] for el in comps], dtype=np.float32)
    # Adaptive neighborhood radius scaled to native symbol size (~4.5x symbol span)
    cluster_r = float(np.clip(estimated_symbol_px * 4.5, 220.0, 540.0))
    tree = cKDTree(pts)
    nbrs = tree.query_ball_point(pts, r=cluster_r)

    uf = _UnionFind()
    for i in range(len(comps)):
        uf.add(i)
    for i, js in enumerate(nbrs):
        for j in js:
            if j > i:
                uf.union(i, j)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(comps)):
        groups[uf.find(i)].append(i)

    # Merge tiny 1-2 element stragglers into nearest larger cluster if within 1.8x cluster_r
    large_roots = [r for r, idxs in groups.items() if len(idxs) >= 3]
    if large_roots:
        for r, idxs in list(groups.items()):
            if len(idxs) >= 3:
                continue
            cx_s = float(np.mean([comps[i].cx for i in idxs]))
            cy_s = float(np.mean([comps[i].cy for i in idxs]))
            best_r = None
            best_d = cluster_r * 1.8
            for lr in large_roots:
                d = min(math.hypot(comps[i].cx - cx_s, comps[i].cy - cy_s) for i in groups[lr])
                if d < best_d:
                    best_d = d
                    best_r = lr
            if best_r is not None:
                groups[best_r].extend(idxs)
                del groups[r]

    min_cluster_size = 3 if len(comps) >= 12 else 1
    valid_clusters = [idxs for idxs in groups.values() if len(idxs) >= min_cluster_size]
    if not valid_clusters:
        valid_clusters = list(groups.values())

    # Deterministic reading order (top-to-bottom bands, left-to-right)
    def _cluster_sort_key(idxs: List[int]) -> Tuple[int, float]:
        cy = float(np.mean([comps[i].cy for i in idxs]))
        cx = float(np.mean([comps[i].cx for i in idxs]))
        return (int(cy // max(400.0, img_h * 0.18)), cx)

    valid_clusters.sort(key=_cluster_sort_key)

    modules: List[Dict[str, Any]] = []
    pad = max(36.0, estimated_symbol_px * 0.55)
    for mod_idx, idxs in enumerate(valid_clusters, start=1):
        cl_els = [comps[i] for i in idxs]
        x0 = max(0.0, min(el.bbox[0] for el in cl_els) - pad)
        y0 = max(0.0, min(el.bbox[1] for el in cl_els) - pad)
        x1 = min(float(img_w), max(el.bbox[0] + el.bbox[2] for el in cl_els) + pad)
        y1 = min(float(img_h), max(el.bbox[1] + el.bbox[3] for el in cl_els) + pad)

        pns = [el.part_number.upper() for el in cl_els if el.part_number]
        types = [el.comp_type for el in cl_els]
        unique_pns = list(dict.fromkeys(pns))

        # Smart semantic subcircuit naming from recognized ICs / semiconductors
        if any("TA7136" in p for p in unique_pns):
            name = "Phono EQ / Op-Amp Stage (TA7136P)"
        elif any("HA1137" in p for p in unique_pns):
            name = "FM IF Amplifier Stage (HA1137)"
        elif any("HA1156" in p for p in unique_pns):
            name = "FM MPX Stereo Decoder (HA1156)"
        elif any("HA1196" in p or "HA1138" in p for p in unique_pns):
            name = f"AM/FM Tuner IC Stage ({unique_pns[0]})"
        elif any("2SK" in p for p in unique_pns) or "antenna" in types:
            tag = next((p for p in unique_pns if "2SK" in p), None)
            name = f"RF Front-End Stage ({tag})" if tag else "RF Front-End Stage"
        elif any("WZ-" in p or "2SD313" in p or "2SB507" in p for p in unique_pns) or (
            "zener" in types and sum(1 for t in types if t in ("diode", "zener")) >= 2
        ):
            tag = next((p for p in unique_pns if "WZ-" in p or "2SD" in p), None)
            name = f"Power Supply / Regulator ({tag})" if tag else "Power Supply / Regulator"
        elif "opamp" in types or "opamp2" in types:
            name = f"Op-Amp Stage ({unique_pns[0]})" if unique_pns else f"Op-Amp Stage {mod_idx}"
        elif "transformer" in types:
            name = f"RF/IF Transformer Stage {mod_idx}"
        elif unique_pns:
            top_pns = ", ".join(unique_pns[:2])
            name = f"Analog Stage {mod_idx} ({top_pns})"
        else:
            name = f"Subcircuit Module {mod_idx}"

        modules.append(
            {
                "id": f"mod_{mod_idx}",
                "name": name,
                "bbox_norm": [
                    round(x0 / max(1, img_w), 4),
                    round(y0 / max(1, img_h), 4),
                    round((x1 - x0) / max(1, img_w), 4),
                    round((y1 - y0) / max(1, img_h), 4),
                ],
                "component_count": len(cl_els),
            }
        )

    # Deduplicate any identical fallback module names cleanly
    name_counts: Dict[str, int] = defaultdict(int)
    for mod in modules:
        name_counts[mod["name"]] += 1
    seen_counts: Dict[str, int] = defaultdict(int)
    for mod in modules:
        base_name = mod["name"]
        if name_counts[base_name] > 1:
            seen_counts[base_name] += 1
            mod["name"] = f"{base_name} #{seen_counts[base_name]}"

    return modules


def _build_large_sheet_previews(
    bgr: np.ndarray,
    gray: np.ndarray,
    elements: Sequence[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
    trace: GraphTraceResult,
    modules: Sequence[Dict[str, Any]],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    *,
    max_side: int = 2400,
) -> Dict[str, str]:
    """
    Build all 5 crisp diagnostic previews directly at capped resolution (<= 2400px max
    side) so they stay ultra-sharp under 12x browser zoom while remaining lightweight.
    """
    orig_h, orig_w = gray.shape[:2]
    scale = min(1.0, float(max_side) / float(max(1, max(orig_h, orig_w))))
    pw = max(1, int(round(orig_w * scale)))
    ph = max(1, int(round(orig_h * scale)))

    def _pt(x: float, y: float) -> Tuple[int, int]:
        return int(round(x * scale)), int(round(y * scale))

    # 1. Original (crisp downscaled)
    orig_small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr.copy()
    gray_small = cv2.resize(gray, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray.copy()

    # 2. Preprocessed (vintage blueprint phosphor style)
    _, bin_small = cv2.threshold(gray_small, 215, 255, cv2.THRESH_BINARY_INV)
    prep_vis = np.full((ph, pw, 3), (20, 26, 33), dtype=np.uint8)
    prep_vis[bin_small > 0] = (145, 240, 200)
    for bx0, by0, bx1, by1 in non_circuit_blocks:
        p0, p1 = _pt(bx0, by0), _pt(bx1, by1)
        cv2.rectangle(prep_vis, p0, p1, (75, 85, 110), 1)

    # 3. Vectors (traced global wires + component boxes + junctions)
    vec_vis = np.full((ph, pw, 3), (13, 19, 26), dtype=np.uint8)
    for ts in trace.traced_segments:
        cv2.line(vec_vis, _pt(ts.x1, ts.y1), _pt(ts.x2, ts.y2), (248, 189, 56), 1, cv2.LINE_AA)
    for el in elements:
        bx, by, bw, bh = el.bbox
        cv2.rectangle(vec_vis, _pt(bx, by), _pt(bx + bw, by + bh), (36, 191, 251), 1)
    for tj in trace.traced_junctions:
        cv2.circle(vec_vis, _pt(tj.x, tj.y), 3, (94, 197, 34), -1)

    # 4. Wires, Junctions (green) & Insulated Crossings (red X)
    wires_vis = np.full((ph, pw, 3), (18, 22, 28), dtype=np.uint8)
    wires_vis[bin_small > 0] = (62, 74, 86)
    for ts in trace.traced_segments:
        cv2.line(wires_vis, _pt(ts.x1, ts.y1), _pt(ts.x2, ts.y2), (80, 220, 255), 2, cv2.LINE_AA)
    for tj in trace.traced_junctions:
        cv2.circle(wires_vis, _pt(tj.x, tj.y), 4, (80, 255, 130), -1)
    for tc in trace.traced_crossings:
        cv2.drawMarker(wires_vis, _pt(tc.x, tc.y), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 9, 2)

    # 5. AI Detections + Pin Keypoints + Junctions + Crossings + OCR + Module Regions
    det_vis = cv2.cvtColor(gray_small, cv2.COLOR_GRAY2BGR)
    for ts in trace.traced_segments:
        cv2.line(det_vis, _pt(ts.x1, ts.y1), _pt(ts.x2, ts.y2), (210, 140, 30), 1, cv2.LINE_AA)
    for tj in trace.traced_junctions:
        cv2.circle(det_vis, _pt(tj.x, tj.y), 3, (30, 200, 90), -1)
    for tc in trace.traced_crossings:
        cp = _pt(tc.x, tc.y)
        cv2.circle(det_vis, cp, 4, (40, 40, 235), 1)
        cv2.drawMarker(det_vis, cp, (40, 40, 235), cv2.MARKER_TILTED_CROSS, 7, 1)

    for el in elements:
        bx, by, bw, bh = el.bbox
        p0, p1 = _pt(bx, by), _pt(bx + bw, by + bh)
        if el.comp_type == "transformer":
            col = (210, 80, 235)
        elif el.comp_type == "antenna":
            col = (40, 200, 235)
        elif el.comp_type == "ic":
            col = (240, 120, 175)
        else:
            col = (235, 130, 30)
        cv2.rectangle(det_vis, p0, p1, col, 2)

        ic_pins = (el.annotations or {}).get("ic_pins") or []
        if ic_pins:
            for ip in ic_pins:
                pp = _pt(float(ip["x"]), float(ip["y"]))
                pcol = (20, 220, 255) if ip.get("connected", True) else (150, 150, 150)
                cv2.circle(det_vis, pp, 2, pcol, -1)
                pnum = str(ip.get("pin", ""))
                sd = ip.get("side", "T")
                tx = pp[0] - 4 if sd in ("T", "B") else (pp[0] - 11 if sd == "L" else pp[0] + 4)
                ty = pp[1] + 9 if sd == "T" else (pp[1] - 3 if sd == "B" else pp[1] + 3)
                cv2.putText(det_vis, pnum, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (210, 40, 195), 1, cv2.LINE_AA)
        else:
            for p in el.ports:
                if "x" in p and "y" in p:
                    pp = _pt(float(p["x"]), float(p["y"]))
                    cv2.circle(det_vis, pp, 2, (0, 215, 255), -1)

        lbl_parts = [el.refdes or el.comp_type.upper()]
        if el.part_number:
            lbl_parts.append(el.part_number)
        elif el.value:
            lbl_parts.append(el.value)
        tag = " ".join(lbl_parts)
        cv2.putText(
            det_vis,
            tag,
            (p0[0], max(11, p0[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            col,
            1,
            cv2.LINE_AA,
        )

    for tok in ocr_tokens:
        tx, ty, tw, th = tok.bbox
        cv2.rectangle(det_vis, _pt(tx, ty), _pt(tx + tw, ty + th), (180, 95, 230), 1)

    for mod in modules:
        nx, ny, nw, nh = mod["bbox_norm"]
        mp0 = (int(round(nx * pw)), int(round(ny * ph)))
        mp1 = (int(round((nx + nw) * pw)), int(round((ny + nh) * ph)))
        cv2.rectangle(det_vis, mp0, mp1, (190, 165, 50), 1)
        cv2.putText(
            det_vis,
            f"{mod['name']} ({mod['component_count']})",
            (mp0[0] + 4, max(14, mp0[1] + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (180, 130, 20),
            1,
            cv2.LINE_AA,
        )

    return {
        "original": _encode_png_b64(orig_small),
        "preprocessed": _encode_png_b64(prep_vis),
        "vectors": _encode_png_b64(vec_vis),
        "wires": _encode_png_b64(wires_vis),
        "detections": _encode_png_b64(det_vis),
    }


def _build_compact_vector_svg(
    orig_w: int,
    orig_h: int,
    trace: GraphTraceResult,
    elements: Sequence[DetectedElement],
) -> str:
    """Emit a crisp scalable vector SVG of the stitched full-sheet circuit."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}" style="background:#0d131a">'
    ]
    for s in trace.traced_segments:
        parts.append(
            f'<line x1="{s.x1:.1f}" y1="{s.y1:.1f}" x2="{s.x2:.1f}" y2="{s.y2:.1f}" '
            f'stroke="#38bdf8" stroke-width="{max(1.8, s.hw * 2.0):.1f}" stroke-linecap="round"/>'
        )
    for el in elements:
        bx, by, bw, bh = el.bbox
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" '
            f'fill="none" stroke="#fbbf24" stroke-width="2.0"/>'
        )
    for j in trace.traced_junctions:
        parts.append(f'<circle cx="{j.x:.1f}" cy="{j.y:.1f}" r="4.5" fill="#22c55e"/>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Helpers for Component Placement & Metadata (mirroring cv_pipeline.py)
# ---------------------------------------------------------------------------

def _place_component_for_center(comp_type: str, rotation: str, cx: float, cy: float) -> Tuple[int, int]:
    pins = get_world_pins(comp_type, 0, 0, rotation)
    if not pins:
        return snap_to_grid(cx), snap_to_grid(cy)
    xs = [p["x"] for p in pins]
    ys = [p["y"] for p in pins]
    return snap_to_grid(cx - 0.5 * (min(xs) + max(xs))), snap_to_grid(cy - 0.5 * (min(ys) + max(ys)))


def _merge_element_annotations(el: DetectedElement) -> Dict[str, Any]:
    ann: Dict[str, Any] = dict(el.annotations or {})
    ev = dict(el.vector_evidence or {})
    for key in (
        "winding_count",
        "core_type",
        "core_bar_count",
        "has_center_tap",
        "has_shield_can",
        "pin_count",
        "antenna_type",
        "loop_count",
        "circled",
        "source",
    ):
        if key in ev and key not in ann:
            ann[key] = ev[key]
    if el.ports and "ports" not in ann:
        ann["ports"] = [dict(p) for p in el.ports]
    if ev:
        ann["vector_evidence"] = ev
    return ann


# ---------------------------------------------------------------------------
# Main Public Entry Point: Seamless Native-Resolution Large-Schematic Pipeline
# ---------------------------------------------------------------------------

def extract_large_schematic(
    bgr: np.ndarray,
    img_meta: Dict[str, Any],
    filename: str,
    opts: CVOptions,
    *,
    detector: Any,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """
    Full native-resolution large-schematic extraction pipeline (`max(h, w) > 2200`):
      - Step A: Auto-scaled overlapping tiled YOLOv11n-pose detection + non-circuit exclusion
      - Step B: Detect-first local OCR + spatially partitioned O(N) annotation
      - Step C: Parallel tile-local crossing-aware wire tracing + boundary-portal O(N) global net stitching
      - Step D: Spatially-indexed LTspice grid projection + module clustering + crisp <=2400px previews
    """
    t0 = time.perf_counter()
    orig_h, orig_w = bgr.shape[:2]

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Handle inverted dark blueprints cleanly
    if float(np.median(gray[::4, ::4])) < 115.0:
        gray = 255 - gray
        bgr_work = cv2.bitwise_not(bgr)
    else:
        bgr_work = bgr

    # ---- Step A: Auto-Scaled Tiled Vision First (Full Native Resolution!) ----
    from ..vision_model.fusion import _reconcile_borderline_classes_with_ocr
    from ..vision_model.tiler import (
        detect_large_schematic_tiled,
        detect_non_circuit_blocks,
    )

    vision_res, tile_plan = detect_large_schematic_tiled(bgr_work, detector)
    non_circuit_blocks = detect_non_circuit_blocks(tile_plan, vision_res)

    elements, yolo_junctions, yolo_crossings = _vision_result_to_global_elements(vision_res)

    # ---- Step B: Detect-First Local OCR + Spatially Partitioned Annotation ----
    ocr_tokens: List[AnnotatedTextToken] = []
    net_flags: List[Dict[str, Any]] = []
    if opts.enable_ocr and elements:
        from .ocr_annotator import (
            annotate_large_sheet_elements,
            extract_local_ocr_for_elements,
        )

        ocr_tokens = extract_local_ocr_for_elements(
            gray,
            None,
            elements,
            exclude_rects=non_circuit_blocks,
            tile_windows=tile_plan.windows,
            target_tile_px=max(800, min(1152, int(tile_plan.tile_size))),
            max_workers=max_workers,
            bgr=bgr_work,
        )
        elements, _ = _filter_ocr_text_ghosts_spatial(elements, ocr_tokens)
        _reconcile_polcap_diode_spatial(elements, ocr_tokens)
        annotated_elements, ocr_tokens, net_flags = annotate_large_sheet_elements(elements, ocr_tokens)
        _reconcile_borderline_classes_with_ocr(annotated_elements)
    else:
        annotated_elements = elements

    # Re-assign stable sequential IDs after any OCR ghost filtering
    for i, el in enumerate(annotated_elements, start=1):
        el.id = f"vis_{i}"

    # ---- Step B2: Fast Local-ROI IC & Multi-Pin Op-Amp Pin-Number Extraction ----
    # 1. Pre-snap every `ic` box onto its exact ink frame and unify any co-linear fragments
    #    sharing the exact same top/bottom (or left/right) rails into ONE unified IC.
    # 2. Extract exact numbered pins (`1..16`, `1..14`, `1..7`) on a tight padded crop per IC
    #    BEFORE Step C wire tracing so tile-local graph tracing resolves every IC pin's net!
    from .ic_pin_extractor import (
        bind_traced_nets_to_ic_pins,
        extract_ic_pins_and_numbers,
        has_valid_ic_frame,
        snap_ic_bbox_to_frame,
    )

    drop_ic_idxs: List[int] = []
    for idx, el in enumerate(annotated_elements):
        if el.comp_type != "ic":
            continue
        bx, by, bw, bh = el.bbox
        enclosed_raw = sum(
            1
            for j, other in enumerate(annotated_elements)
            if j != idx
            and other.comp_type not in ("ic", "gnd")
            and (bx + 6) <= other.cx <= (bx + bw - 6)
            and (by + 6) <= other.cy <= (by + bh - 6)
        )
        if enclosed_raw >= 2 and not el.part_number:
            drop_ic_idxs.append(idx)
            continue
        pad_x = max(72, int(bw * 0.50)) if bw >= bh else 72
        pad_y = max(72, int(bh * 0.50)) if bh > bw else 72
        rx0, ry0 = max(0, bx - pad_x), max(0, by - pad_y)
        rx1, ry1 = min(orig_w, bx + bw + pad_x), min(orig_h, by + bh + pad_y)
        if rx1 - rx0 < 32 or ry1 - ry0 < 28:
            drop_ic_idxs.append(idx)
            continue
        roi_bin = _binarize_tile_fast(gray[ry0:ry1, rx0:rx1], opts)
        snapped_local = snap_ic_bbox_to_frame(roi_bin, (bx - rx0, by - ry0, bw, bh))
        sx, sy, sw, sh = snapped_local
        gx, gy = sx + rx0, sy + ry0
        enclosed_after = sum(
            1
            for j, other in enumerate(annotated_elements)
            if j != idx
            and other.comp_type not in ("ic", "gnd")
            and (gx + 6) <= other.cx <= (gx + sw - 6)
            and (gy + 6) <= other.cy <= (gy + sh - 6)
        )
        if enclosed_after >= 2 and not el.part_number:
            drop_ic_idxs.append(idx)
            continue
        if not has_valid_ic_frame(roi_bin, snapped_local):
            # Preserve high-confidence shaded/badged vintage DIP ICs (e.g. Toshiba
            # pink-halftone packages whose circled pin badges break solid outer
            # frame coverage down to ~60-68%) when they enclose no discrete parts.
            inner_pink_frac = 0.0
            if bgr_work is not None and sw >= 48 and sh >= 48:
                in_bgr = bgr_work[
                    max(0, gy + 12) : min(orig_h, gy + sh - 12),
                    max(0, gx + 12) : min(orig_w, gx + sw - 12),
                ]
                if in_bgr.size > 0:
                    inner_pink_frac = float(
                        np.mean(
                            (in_bgr[:, :, 2].astype(np.int16) - in_bgr[:, :, 1].astype(np.int16)) >= 12
                        )
                    )
            is_shaded_badged_ic = (
                el.confidence >= 0.80
                and enclosed_after == 0
                and min(sw, sh) >= 60
                and (max(sw, sh) / max(1.0, float(min(sw, sh)))) <= 6.5
                and (inner_pink_frac >= 0.15 or (el.confidence >= 0.85 and min(sw, sh) >= 120))
            )
            if not is_shaded_badged_ic:
                if not el.part_number or min(sw, sh) < 16 or max(sw, sh) / max(1.0, float(min(sw, sh))) > 9.5:
                    drop_ic_idxs.append(idx)
                    continue
        el.bbox = (gx, gy, sw, sh)
        el.cx = gx + 0.5 * sw
        el.cy = gy + 0.5 * sh
    for idx in reversed(drop_ic_idxs):
        annotated_elements.pop(idx)

    # Post-snap co-linear frame unification across full sheet
    merged_changed = True
    while merged_changed:
        merged_changed = False
        ic_idxs = [idx for idx, e in enumerate(annotated_elements) if e.comp_type == "ic"]
        for ii in range(len(ic_idxs)):
            for jj in range(ii + 1, len(ic_idxs)):
                ia, ib = ic_idxs[ii], ic_idxs[jj]
                a, b = annotated_elements[ia], annotated_elements[ib]
                ax0, ay0, aw, ah = a.bbox
                bx0, by0, bw, bh = b.bbox
                ax1, ay1 = ax0 + aw, ay0 + ah
                bx1, by1 = bx0 + bw, by0 + bh
                same_h = abs(ay0 - by0) <= 14 and abs(ay1 - by1) <= 14 and (max(ax0, bx0) - min(ax1, bx1) <= 28)
                same_v = abs(ax0 - bx0) <= 14 and abs(ax1 - bx1) <= 14 and (max(ay0, by0) - min(ay1, by1) <= 28)
                if same_h or same_v:
                    ux0, uy0 = min(ax0, bx0), min(ay0, by0)
                    ux1, uy1 = max(ax1, bx1), max(ay1, by1)
                    a.bbox = (ux0, uy0, ux1 - ux0, uy1 - uy0)
                    a.cx, a.cy = 0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1)
                    a.confidence = max(a.confidence, b.confidence)
                    a.rotation = "R0" if (ux1 - ux0) >= (uy1 - uy0) else "R90"
                    if not a.part_number and b.part_number:
                        a.part_number = b.part_number
                    if not a.refdes and b.refdes:
                        a.refdes = b.refdes
                    if not a.value and b.value:
                        a.value = b.value
                    annotated_elements.pop(ib)
                    merged_changed = True
                    break
            if merged_changed:
                break

    for i, el in enumerate(annotated_elements, start=1):
        el.id = f"vis_{i}"

    for el in annotated_elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        bx, by, bw, bh = el.bbox
        pad = 72
        rx0, ry0 = max(0, bx - pad), max(0, by - pad)
        rx1, ry1 = min(orig_w, bx + bw + pad), min(orig_h, by + bh + pad)
        if rx1 - rx0 < 32 or ry1 - ry0 < 28:
            continue
        roi_gray = gray[ry0:ry1, rx0:rx1]
        # On pink/red halftone-shaded IC packages (e.g. Toshiba service manuals), the red
        # channel cleanly strips halftone shading while keeping black pin leads & text crisp.
        if bgr_work is not None and bw >= 48 and bh >= 48:
            in_bgr_ic = bgr_work[
                max(0, by + 10) : min(orig_h, by + bh - 10),
                max(0, bx + 10) : min(orig_w, bx + bw - 10),
            ]
            if in_bgr_ic.size > 0:
                pink_ic_frac = float(
                    np.mean(
                        (in_bgr_ic[:, :, 2].astype(np.int16) - in_bgr_ic[:, :, 1].astype(np.int16)) >= 12
                    )
                )
                if pink_ic_frac >= 0.15:
                    roi_gray = bgr_work[ry0:ry1, rx0:rx1, 2]

        # Scaled interior OCR fallback for oversized shaded ICs (>=520px) whose giant display
        # part numbers (~80-140px tall, e.g. Toshiba "Q103 HA11211") exceed native 1x DBNet scale.
        if opts.enable_ocr and el.comp_type == "ic" and not el.part_number and max(bw, bh) >= 520 and min(bw, bh) >= 100:
            try:
                from .ocr_annotator import _extract_tokens_from_raw_box, _get_ocr_worker_engines

                inner_ch = (
                    bgr_work[by : by + bh, bx : bx + bw, 2]
                    if bgr_work is not None
                    else gray[by : by + bh, bx : bx + bw]
                )
                if inner_ch.size > 0:
                    sc_ic = min(0.50, 480.0 / float(max(bw, bh)))
                    sm_ch = cv2.resize(inner_ch, (0, 0), fx=sc_ic, fy=sc_ic, interpolation=cv2.INTER_AREA)
                    eng_list = _get_ocr_worker_engines(1)
                    if eng_list:
                        raw_res, _ = eng_list[0](cv2.cvtColor(sm_ch, cv2.COLOR_GRAY2BGR))
                        for item in raw_res or []:
                            if len(item) < 3:
                                continue
                            poly_i, txt_i, sc_raw = item[0], str(item[1] or ""), float(item[2] or 0.0)
                            if not txt_i.strip() or sc_raw < 0.40:
                                continue
                            xs_p = [float(pt[0]) / sc_ic for pt in poly_i]
                            ys_p = [float(pt[1]) / sc_ic for pt in poly_i]
                            tx0 = int(round(bx + min(xs_p)))
                            ty0 = int(round(by + min(ys_p)))
                            tw_i = max(4, int(round(max(xs_p) - min(xs_p))))
                            th_i = max(4, int(round(max(ys_p) - min(ys_p))))
                            for sub_t in _extract_tokens_from_raw_box(txt_i, tx0, ty0, tw_i, th_i, sc_raw):
                                if (
                                    sub_t.role == "part_number"
                                    and not el.part_number
                                    and sub_t.comp_hint in ("ic", "opamp", "opamp2", None)
                                ):
                                    el.part_number = sub_t.text
                                    el.value = sub_t.text
                                    el.annotations["ocr_confidence"] = max(
                                        float(el.annotations.get("ocr_confidence", 0.0)),
                                        round(sub_t.score, 3),
                                    )
                                elif sub_t.role == "refdes" and not el.refdes:
                                    el.refdes = sub_t.text
            except Exception:
                pass

        roi_bin = _binarize_tile_fast(roi_gray, opts)

        # Shift element & nearby OCR tokens into local ROI coordinates
        local_el = copy.deepcopy(el)
        local_el.bbox = (bx - rx0, by - ry0, bw, bh)
        local_el.cx = el.cx - rx0
        local_el.cy = el.cy - ry0
        local_toks: List[AnnotatedTextToken] = []
        for tok in ocr_tokens:
            if rx0 <= tok.cx <= rx1 and ry0 <= tok.cy <= ry1:
                lt = copy.deepcopy(tok)
                tx, ty, tw_t, th_t = lt.bbox
                lt.bbox = (tx - rx0, ty - ry0, tw_t, th_t)
                lt.cx -= rx0
                lt.cy -= ry0
                local_toks.append(lt)

        l_frame, l_pins = extract_ic_pins_and_numbers(
            roi_gray,
            roi_bin,
            local_el,
            ocr_tokens=local_toks,
            snap_bbox=(el.comp_type == "ic"),
        )
        if not l_pins:
            continue

        if el.comp_type == "ic":
            fx, fy, fw, fh = l_frame
            el.bbox = (fx + rx0, fy + ry0, fw, fh)
            el.cx = el.bbox[0] + 0.5 * fw
            el.cy = el.bbox[1] + 0.5 * fh

        global_pins: List[Dict[str, Any]] = []
        for p in l_pins:
            gp = dict(p)
            gp["x"] = round(float(p["x"]) + rx0, 1)
            gp["y"] = round(float(p["y"]) + ry0, 1)
            global_pins.append(gp)

        el.annotations["ic_pins"] = global_pins
        el.annotations["pin_count"] = len(global_pins)
        el.vector_evidence["pin_count"] = len(global_pins)
        if el.comp_type == "ic" or len(global_pins) >= 4:
            out_off = 8.0 if el.comp_type == "ic" else 0.0
            pin_ports = []
            for gp in global_pins:
                if not gp.get("connected", True):
                    continue
                sd = gp["side"]
                px_p = max(0.0, min(float(orig_w - 1), float(gp["x"]) + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))))
                py_p = max(0.0, min(float(orig_h - 1), float(gp["y"]) + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))))
                pin_ports.append({
                    "name": f"pin{gp['pin']}",
                    "pin": str(gp["pin"]),
                    "side": sd,
                    "x": px_p,
                    "y": py_p,
                    "source": "ic_pin_extractor",
                })
            if pin_ports:
                el.ports = pin_ports
                el.annotations["ports"] = [dict(pp) for pp in pin_ports]

    # ---- Step C: Tile-Local Crossing-Aware Wire Tracing + Boundary-Portal Global Net Stitching ----
    windows = list(tile_plan.windows)

    # Compute overall circuit bounding box (for selecting inter-module corridor tiles)
    if annotated_elements:
        circ_x0 = max(0, min(el.bbox[0] for el in annotated_elements) - tile_plan.tile_size)
        circ_y0 = max(0, min(el.bbox[1] for el in annotated_elements) - tile_plan.tile_size)
        circ_x1 = min(orig_w, max(el.bbox[0] + el.bbox[2] for el in annotated_elements) + tile_plan.tile_size)
        circ_y1 = min(orig_h, max(el.bbox[1] + el.bbox[3] for el in annotated_elements) + tile_plan.tile_size)
    else:
        circ_x0, circ_y0, circ_x1, circ_y1 = 0, 0, orig_w, orig_h

    def _rect_overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], pad: int = 0) -> bool:
        return not (
            a[2] + pad < b[0]
            or a[0] - pad > b[2]
            or a[3] + pad < b[1]
            or a[1] - pad > b[3]
        )

    def _tile_in_non_circuit_block(tw: Any) -> bool:
        t_area = float(max(1, (tw.x1 - tw.x0) * (tw.y1 - tw.y0)))
        for bx0, by0, bx1, by1 in non_circuit_blocks:
            ix0, iy0 = max(tw.x0, bx0), max(tw.y0, by0)
            ix1, iy1 = min(tw.x1, bx1), min(tw.y1, by1)
            if ix1 > ix0 and iy1 > iy0:
                if ((ix1 - ix0) * (iy1 - iy0)) / t_area >= 0.60:
                    return True
        return False

    # Spatially assign elements, junctions, crossings, OCR tokens, net flags to overlapping tiles
    tile_els: Dict[str, List[DetectedElement]] = defaultdict(list)
    tile_juncs: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    tile_cross: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    tile_toks: Dict[str, List[AnnotatedTextToken]] = defaultdict(list)
    tile_flags: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # Index tiles by (row, col) for O(1) spatial lookup
    win_by_rc: Dict[Tuple[int, int], Any] = {(tw.row, tw.col): tw for tw in windows}
    stride = max(1, int(round(tile_plan.tile_size * (1.0 - tile_plan.overlap))))

    def _candidate_tiles_for_box(bx0: float, by0: float, bx1: float, by1: float) -> List[Any]:
        c0 = max(0, int((bx0 - tile_plan.tile_size) // stride))
        c1 = min(tile_plan.cols - 1, int(bx1 // stride) + 1)
        r0 = max(0, int((by0 - tile_plan.tile_size) // stride))
        r1 = min(tile_plan.rows - 1, int(by1 // stride) + 1)
        out = []
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                tw = win_by_rc.get((r, c))
                if tw is not None and _rect_overlaps((tw.x0, tw.y0, tw.x1, tw.y1), (int(bx0), int(by0), int(bx1), int(by1)), pad=0):
                    out.append(tw)
        return out

    for el in annotated_elements:
        ex, ey, ew, eh = el.bbox
        for tw in _candidate_tiles_for_box(ex, ey, ex + ew, ey + eh):
            tile_els[tw.tile_id].append(el)

    for jx, jy, jc in yolo_junctions:
        for tw in _candidate_tiles_for_box(jx, jy, jx, jy):
            if tw.x0 <= jx <= tw.x1 and tw.y0 <= jy <= tw.y1:
                tile_juncs[tw.tile_id].append((jx, jy, jc))

    for cx_p, cy_p, cc in yolo_crossings:
        for tw in _candidate_tiles_for_box(cx_p, cy_p, cx_p, cy_p):
            if tw.x0 <= cx_p <= tw.x1 and tw.y0 <= cy_p <= tw.y1:
                tile_cross[tw.tile_id].append((cx_p, cy_p, cc))

    for tok in ocr_tokens:
        tx, ty, tw_b, th_b = tok.bbox
        for tw in _candidate_tiles_for_box(tx, ty, tx + tw_b, ty + th_b):
            tile_toks[tw.tile_id].append(tok)

    for nf in net_flags:
        fx, fy = float(nf["cx"]), float(nf["cy"])
        for tw in _candidate_tiles_for_box(fx, fy, fx, fy):
            if tw.x0 <= fx <= tw.x1 and tw.y0 <= fy <= tw.y1:
                tile_flags[tw.tile_id].append(nf)

    # Select active circuit tiles (with >=1 element in an active tile or core) +
    # non-blank inter-module corridor tiles bridging circuit areas
    el_tile_rcs: Set[Tuple[int, int]] = set()
    for tw in windows:
        els_in_tw = tile_els.get(tw.tile_id, ())
        if els_in_tw and (
            getattr(tw, "active", True)
            or any(tw.core_x0 <= el.cx <= tw.core_x1 and tw.core_y0 <= el.cy <= tw.core_y1 for el in els_in_tw)
        ):
            el_tile_rcs.add((tw.row, tw.col))

    trace_jobs: List[Tuple[Any, bool]] = []  # (TileWindow, corridor_only)
    for tw in windows:
        if (tw.row, tw.col) in el_tile_rcs:
            trace_jobs.append((tw, False))
            continue
        # Candidate inter-module bus corridor tile
        if float(getattr(tw, "ink_density", 0.0)) < 0.0015:
            continue
        if not _rect_overlaps((tw.x0, tw.y0, tw.x1, tw.y1), (circ_x0, circ_y0, circ_x1, circ_y1)):
            continue
        has_adj_circuit = any(
            (tw.row + dr, tw.col + dc) in el_tile_rcs
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        )
        if _tile_in_non_circuit_block(tw):
            continue
        if getattr(tw, "active", False) or has_adj_circuit:
            trace_jobs.append((tw, True))

    def _run_one_tile(job: Tuple[Any, bool]) -> TileTraceOutput:
        tw, is_corr = job
        crop = gray[tw.y0 : tw.y1, tw.x0 : tw.x1]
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
            global_elements=tile_els.get(tw.tile_id, ()),
            global_junctions=tile_juncs.get(tw.tile_id, ()),
            global_crossings=tile_cross.get(tw.tile_id, ()),
            global_ocr_tokens=tile_toks.get(tw.tile_id, ()),
            global_net_flags=tile_flags.get(tw.tile_id, ()),
            opts=opts,
            corridor_only=is_corr,
        )

    tile_outputs: List[TileTraceOutput] = []
    if trace_jobs:
        if max_workers > 1 and len(trace_jobs) >= 4:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(trace_jobs))) as pool:
                tile_outputs = list(pool.map(_run_one_tile, trace_jobs))
        else:
            tile_outputs = [_run_one_tile(job) for job in trace_jobs]

    # Aggregate tile external board-edge ports (spatially deduplicated with unique LTspice names)
    # plus Pass-2 wire repair & dotted-outline suppression stats across all traced tiles.
    raw_global_ext_ports: List[ExternalPort] = []
    agg_repair_stats: Dict[str, int] = defaultdict(int)
    agg_dotted_counts: Dict[str, int] = defaultdict(int)
    for to in tile_outputs:
        raw_global_ext_ports.extend(to.external_ports)
        for k, v in (getattr(to.trace, "repair_stats", None) or {}).items():
            agg_repair_stats[k] += int(v)
        for k, v in (getattr(to.trace, "dotted_counts", None) or {}).items():
            agg_dotted_counts[k] += int(v)

    global_ext_ports: List[ExternalPort] = []
    raw_global_ext_ports.sort(key=lambda p: (-float(p.confidence), int(p.y // 32), int(p.x)))
    for p in raw_global_ext_ports:
        if any(math.hypot(p.x - q.x, p.y - q.y) <= 24.0 for q in global_ext_ports):
            continue
        global_ext_ports.append(p)
    if global_ext_ports:
        # Ensure unique non-global port label names across the full sheet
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
        ext_dicts = [p.to_net_flag_dict() for p in global_ext_ports]
        merged_flags_ls: List[Dict[str, Any]] = []
        for nf in net_flags:
            nx, ny = float(nf["cx"]), float(nf["cy"])
            is_gnd_nf = bool(nf.get("is_ground"))
            if any((not is_gnd_nf) and math.hypot(nx - ed["cx"], ny - ed["cy"]) <= 32.0 for ed in ext_dicts):
                continue
            merged_flags_ls.append(nf)
        merged_flags_ls.extend(ext_dicts)
        net_flags = merged_flags_ls

    # Stitch all tile traces into a unified global electrical connectivity graph
    stitched = stitch_tile_traces(
        tile_outputs=tile_outputs,
        global_elements=annotated_elements,
        net_flags=net_flags,
    )
    global_trace = stitched.trace

    # ---- Step D: Global SchematicModel Projection, Modules & Crisp Previews ----
    spans = [
        max(el.bbox[2], el.bbox[3])
        for el in annotated_elements
        if el.comp_type in ("res", "ind", "npn", "pnp", "voltage")
    ]
    if spans:
        med_span = float(np.median(spans))
        auto_scale = float(np.clip(80.0 / max(24.0, med_span), 0.55, 2.2))
    else:
        auto_scale = float(np.clip(80.0 / max(24.0, float(tile_plan.estimated_symbol_px or 80.0)), 0.55, 2.0))
    grid_scale = auto_scale * float(opts.grid_scale)
    offset_x = 48.0
    offset_y = 48.0

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * grid_scale + offset_x), snap_to_grid(py * grid_scale + offset_y)

    # Build ComponentModels in exact correspondence with global_trace.comp_elements
    # (deterministic reading order on global_trace.comp_elements so indices stay aligned!)
    comp_elements_ordered = list(global_trace.comp_elements)
    order_indices = sorted(
        range(len(comp_elements_ordered)),
        key=lambda i: (int(comp_elements_ordered[i].cy // 64), int(comp_elements_ordered[i].cx)),
    )

    components: List[ComponentModel] = []
    ordered_comp_elements: List[DetectedElement] = []
    remapped_touches: Dict[int, List[PinTouch]] = {}
    remapped_two_pin: Dict[int, bool] = {}
    old_to_new_idx: Dict[int, int] = {}

    prefix_counts: Dict[str, int] = defaultdict(int)
    used_refdes: Set[str] = set()
    comp_id_num = 1

    for old_idx in order_indices:
        el = comp_elements_ordered[old_idx]
        ctype = el.comp_type
        sym = SYMBOL_LIBRARY.get(ctype)
        if not sym:
            continue

        scx = el.cx * grid_scale + offset_x
        scy = el.cy * grid_scale + offset_y
        sx, sy = _place_component_for_center(ctype, el.rotation, scx, scy)

        if el.ports:
            if el.rotation in ("R0", "R180") and ctype in (
                "res", "cap", "polcap", "ind", "diode", "zener", "voltage", "current"
            ):
                tb_ports = [p for p in el.ports if p.get("side") in ("T", "B")]
                if tb_ports:
                    wx, _ = px_to_sch(float(np.mean([float(p["x"]) for p in tb_ports])), el.cy)
                    pin0_dx, _ = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                    sx = snap_to_grid(wx - pin0_dx)
            elif el.rotation in ("R90", "R270") and ctype in (
                "res", "cap", "polcap", "ind", "diode", "zener", "voltage", "current"
            ):
                lr_ports = [p for p in el.ports if p.get("side") in ("L", "R")]
                if lr_ports:
                    _, wy = px_to_sch(el.cx, float(np.mean([float(p["y"]) for p in lr_ports])))
                    _, pin0_dy = transform_point(sym.pins[0].dx, sym.pins[0].dy, el.rotation)
                    sy = snap_to_grid(wy - pin0_dy)

        if el.refdes and el.refdes.strip().upper() not in used_refdes:
            refdes = el.refdes.strip()
        else:
            prefix_counts[sym.prefix] += 1
            while f"{sym.prefix}{prefix_counts[sym.prefix]}".upper() in used_refdes:
                prefix_counts[sym.prefix] += 1
            refdes = f"{sym.prefix}{prefix_counts[sym.prefix]}"
        used_refdes.add(refdes.upper())

        part_number = el.part_number.strip() if el.part_number else None
        ann = _merge_element_annotations(el)

        model_name: Optional[str] = ann.get("spice_model")
        if not model_name and part_number:
            if part_number in VINTAGE_MODELS:
                model_name = part_number
            elif ctype in (
                "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic"
            ):
                model_name = part_number
        if not model_name:
            model_name = sym.default_model

        if el.value:
            value = normalize_vintage_value(el.value, ctype)
            if ctype == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", value):
                value = f"{value}u"
        elif part_number:
            value = part_number
        else:
            value = sym.default_value

        bx, by, bw_b, bh_b = el.bbox
        new_idx = len(components)
        old_to_new_idx[old_idx] = new_idx
        remapped_touches[new_idx] = global_trace.comp_touches.get(old_idx, [])
        if old_idx in global_trace.two_pin_is_horiz:
            remapped_two_pin[new_idx] = global_trace.two_pin_is_horiz[old_idx]

        comp = ComponentModel(
            id=f"c{comp_id_num}",
            refdes=refdes,
            type=ctype,
            value=value,
            model=model_name,
            part_number=part_number,
            x=sx,
            y=sy,
            rotation=el.rotation,
            confidence=round(float(el.confidence), 2),
            source_bbox=[int(bx), int(by), int(bw_b), int(bh_b)],
            annotations=ann,
        )
        build_grid_aligned_ic_geometry(el, comp, px_to_sch)
        components.append(comp)
        ordered_comp_elements.append(el)
        comp_id_num += 1

    # Remap net_to_comp_indices to ordered component indices and prune non-electrical
    # floating mechanical/table/title-block nets (0 components, 0 grounds, 0 rail flags)
    # so LTspice projection, extract_topology(), and export_ltspice_asc() stay crisp & O(N) fast!
    remapped_net_to_comps: Dict[str, Set[int]] = {}
    for net_name, old_set in global_trace.net_to_comp_indices.items():
        mapped = {old_to_new_idx[i] for i in old_set if i in old_to_new_idx}
        if mapped:
            remapped_net_to_comps[net_name] = mapped

    if components:
        electrical_nets: Set[str] = (
            {"0"} | set(remapped_net_to_comps.keys()) | set(global_trace.flag_to_net.values())
        )
        elec_segments = [s for s in global_trace.traced_segments if s.net_name in electrical_nets]
        elec_junctions = [j for j in global_trace.traced_junctions if j.net_name in electrical_nets]
        elec_crossings = [
            c
            for c in global_trace.traced_crossings
            if (c.h_net in electrical_nets) or (c.v_net in electrical_nets)
        ]
        reported_net_count = len(electrical_nets & ({s.net_name for s in elec_segments} | set(remapped_net_to_comps.keys()) | {"0"}))
    else:
        elec_segments = global_trace.traced_segments
        elec_junctions = global_trace.traced_junctions
        elec_crossings = global_trace.traced_crossings
        reported_net_count = int(stitched.stitched_net_count)

    projected_trace = GraphTraceResult(
        element_pin_nets=global_trace.element_pin_nets,
        comp_touches=remapped_touches,
        traced_segments=elec_segments,
        traced_junctions=elec_junctions,
        traced_crossings=elec_crossings,
        valid_gnd_elements=global_trace.valid_gnd_elements,
        comp_elements=ordered_comp_elements,
        flag_to_net=global_trace.flag_to_net,
        crossing_zones=global_trace.crossing_zones,
        net_to_comp_indices=remapped_net_to_comps,
        two_pin_is_horiz=remapped_two_pin,
    )

    sch_wires, sch_junctions, labels = project_trace_to_schematic_grid(
        trace=projected_trace,
        comp_elements=ordered_comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
    )
    bind_traced_nets_to_ic_pins(ordered_comp_elements, components, projected_trace)

    unmatched_notes: List[TextNoteModel] = []
    note_id = 1
    for tok in ocr_tokens:
        if tok.assigned_element_id is not None:
            continue
        if tok.role in ("refdes", "value", "part_number", "multi_refdes"):
            lx, ly = px_to_sch(tok.cx, tok.cy)
            unmatched_notes.append(TextNoteModel(id=f"n{note_id}", text=tok.text, x=lx, y=ly, is_spice=False))
            note_id += 1

    sheet_w = max(880, snap_to_grid(orig_w * grid_scale + offset_x * 2 + 80))
    sheet_h = max(680, snap_to_grid(orig_h * grid_scale + offset_y * 2 + 80))
    clean_title = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip().title()

    schematic = SchematicModel(
        title=clean_title or "Vintage Circuit Diagram",
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        components=components,
        wires=sch_wires,
        junctions=sch_junctions,
        labels=labels,
        notes=unmatched_notes,
        image_transform={
            "scale": round(grid_scale, 4),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "img_width": orig_w,
            "img_height": orig_h,
        },
    )

    detected_modules = cluster_detected_modules(
        annotated_elements,
        orig_w,
        orig_h,
        estimated_symbol_px=float(tile_plan.estimated_symbol_px or 85.0),
    )

    previews = _build_large_sheet_previews(
        bgr=bgr_work,
        gray=gray,
        elements=annotated_elements,
        ocr_tokens=ocr_tokens,
        trace=projected_trace,
        modules=detected_modules,
        non_circuit_blocks=non_circuit_blocks,
        max_side=2400,
    )

    vector_svg = _build_compact_vector_svg(orig_w, orig_h, projected_trace, annotated_elements)
    vector_summary = {
        "width": orig_w,
        "height": orig_h,
        "total_segments": len(projected_trace.traced_segments),
        "wire_segments": len(projected_trace.traced_segments),
        "symbol_segments": 0,
        "polylines": 0,
        "arcs": 0,
        "circles": 0,
        "rects": len(annotated_elements),
        "triangles": 0,
        "junctions": len(projected_trace.traced_junctions),
        "avg_stroke_width": 2.4,
        "is_dense_sheet": False,
        "large_sheet_tiled": True,
    }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tiling_stats = {
        "native_size": [orig_w, orig_h],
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
        "non_circuit_blocks": len(non_circuit_blocks),
        "stitched_nets": int(reported_net_count),
        "portal_stitches": int(stitched.portal_stitches),
        "pin_overlap_stitches": int(stitched.pin_overlap_stitches),
        "elapsed_ms": round(elapsed_ms, 1),
    }

    vision_model_name = getattr(vision_res, "model_name", None)
    vision_det_count = len(getattr(vision_res, "detections", []) or [])
    vision_junc_count = len(getattr(vision_res, "junctions", []) or [])
    vision_cross_count = len(getattr(vision_res, "crossings", []) or [])

    return {
        "schematic": schematic,
        "meta": {
            **img_meta,
            "work_width": orig_w,
            "work_height": orig_h,
            "skew_corrected_deg": 0.0,
            "dense_sheet_mode": False,
            "large_sheet_tiled": True,
            "tiling_stats": tiling_stats,
            "detected_modules": detected_modules,
            "non_circuit_blocks": [list(b) for b in non_circuit_blocks],
            "wire_segments_detected": len(projected_trace.traced_segments),
            "junctions_detected": len(projected_trace.traced_junctions),
            "components_detected": len(components),
            "ocr_tokens_detected": len(ocr_tokens),
            "vector_primitives_detected": len(projected_trace.traced_segments) + len(annotated_elements),
            "vision_model_active": True,
            "vision_model_name": vision_model_name,
            "vision_detections": vision_det_count,
            "vision_junctions": vision_junc_count,
            "vision_crossings": vision_cross_count,
            "traced_junctions": len(projected_trace.traced_junctions),
            "traced_crossings": len(projected_trace.traced_crossings),
            "external_ports_detected": len(global_ext_ports),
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
                for p in global_ext_ports
            ],
            "wire_repair_stats": dict(agg_repair_stats),
            "dotted_outlines_suppressed": dict(agg_dotted_counts),
            "quality_warning": None,
        },
        "ocr_tokens": [
            {
                "text": t.text,
                "kind": t.role,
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
