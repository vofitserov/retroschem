"""
Deterministic Crossing-Aware Image + Vector Planar Wire Graph Tracer.

Computes exact component pin-to-net electrical connectivity from the clean
no-text binary ink mask, Stage 1 VectorGraph primitives, detected elements
(carrying exact YOLOv11n-pose pin keypoints or vector ports), and optional
YOLO/vector junction & crossing detections, then projects the traced circuit
onto the LTspice 16-unit schematic grid with a strict topology-fidelity
guarantee (zero false shorts at crossings, zero grid-quantization splits).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import heapq
import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    WireModel,
)
from ..netlist import extract_topology, point_on_segment
from ..vintage_library import get_world_pins, snap_to_grid, transform_point
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import (
    detect_dotted_dashed_outlines,
    repair_disconnected_wires_and_pins,
)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TraceSegment:
    """Clean orthogonal wire centerline extracted from the wire-only ink mask."""
    id: int
    orient: str  # "H" | "V"
    x1: float
    y1: float
    x2: float
    y2: float
    hw: float    # Estimated ink half-width in px
    net_name: str = ""


@dataclass
class TracedJunction:
    """Verified electrical wire junction (T-junction or solid-dot 4-way)."""
    x: float
    y: float
    degree: int
    net_name: str = ""
    source: str = "dot_img"  # "dot_img" | "dot_yolo" | "vg_dot" | "tee"


@dataclass
class TracedCrossing:
    """Verified insulated (non-connecting) 4-way wire crossing."""
    x: float
    y: float
    h_net: str = ""
    v_net: str = ""
    source: str = "bare_img"  # "bare_img" | "yolo_crossing"


@dataclass
class PinTouch:
    """Single traced electrical contact from a component pin/port or rim."""
    x: float
    y: float
    net_name: str
    port_name: Optional[str] = None
    side: Optional[str] = None
    dist: int = 0
    from_keypoint: bool = False


@dataclass
class GraphTraceResult:
    """Complete image-space electrical connectivity trace result."""
    element_pin_nets: Dict[str, Dict[str, str]] = field(default_factory=dict)
    comp_touches: Dict[int, List[PinTouch]] = field(default_factory=dict)
    traced_segments: List[TraceSegment] = field(default_factory=list)
    traced_junctions: List[TracedJunction] = field(default_factory=list)
    traced_crossings: List[TracedCrossing] = field(default_factory=list)
    valid_gnd_elements: List[DetectedElement] = field(default_factory=list)
    comp_elements: List[DetectedElement] = field(default_factory=list)
    flag_to_net: Dict[int, str] = field(default_factory=dict)
    crossing_zones: List[Tuple[int, int, int, int]] = field(default_factory=list)
    net_to_comp_indices: Dict[str, Set[int]] = field(default_factory=dict)
    two_pin_is_horiz: Dict[int, bool] = field(default_factory=dict)
    repair_stats: Dict[str, int] = field(default_factory=dict)
    dotted_counts: Dict[str, int] = field(default_factory=dict)


# Mapping from YOLOv11n-pose schema pin names -> LTspice SYMBOL_LIBRARY pin names
_VISION_PIN_TO_LTSPICE: Dict[str, Dict[str, str]] = {
    "res": {"p0": "1", "p1": "2"},
    "cap": {"p0": "1", "p1": "2"},
    "polcap": {"pos": "+", "neg": "-"},
    "ind": {"p0": "1", "p1": "2"},
    "diode": {"anode": "A", "cathode": "K"},
    "zener": {"anode": "A", "cathode": "K"},
    "voltage": {"pos": "+", "neg": "-"},
    "current": {"pos": "+", "neg": "-"},
    "npn": {"B": "B", "C": "C", "E": "E"},
    "pnp": {"B": "B", "C": "C", "E": "E"},
    "njf": {"G": "G", "D": "D", "S": "S"},
    "pjf": {"G": "G", "D": "D", "S": "S"},
    "nmos": {"G": "G", "D": "D", "S": "S"},
    "pmos": {"G": "G", "D": "D", "S": "S"},
    "opamp": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "opamp2": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "transformer": {"pri1": "P1", "pri2": "P2", "sec1": "S1", "sec2": "S2"},
    "ic": {"p0": "IN1", "p1": "IN2", "p2": "OUT1", "p3": "OUT2"},
    "antenna": {"p0": "RF"},
}


# ---------------------------------------------------------------------------
# Union-Find & Geometry Helpers
# ---------------------------------------------------------------------------

class _IntUnionFind:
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
        curr = x
        while curr != r:
            nxt = self.parent[curr]
            self.parent[curr] = r
            curr = nxt
        return r

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _normalize_xyc_list(items: Optional[Sequence[Any]]) -> List[Tuple[float, float, float]]:
    """Accept tuples (x, y[, conf]) or VisionJunction/VisionCrossing/VecJunction objects."""
    out: List[Tuple[float, float, float]] = []
    if not items:
        return out
    for it in items:
        if isinstance(it, (tuple, list)):
            if len(it) >= 3:
                out.append((float(it[0]), float(it[1]), float(it[2])))
            elif len(it) == 2:
                out.append((float(it[0]), float(it[1]), 1.0))
        elif hasattr(it, "x") and hasattr(it, "y"):
            conf = float(getattr(it, "confidence", getattr(it, "conf", 1.0)))
            out.append((float(it.x), float(it.y), conf))
    return out


def _fill_small_pinholes(binary: np.ndarray, max_area: int = 10) -> np.ndarray:
    """Fill tiny 1-10px scan pinholes trapped inside strokes & junction dots."""
    inv = cv2.bitwise_not(binary)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_lbl <= 2:
        return binary.copy()
    small_ids = [
        i
        for i in range(1, n_lbl)
        if int(stats[i, cv2.CC_STAT_AREA]) <= max_area
        and int(stats[i, cv2.CC_STAT_WIDTH]) <= 5
        and int(stats[i, cv2.CC_STAT_HEIGHT]) <= 5
    ]
    if not small_ids:
        return binary.copy()
    out = binary.copy()
    lut = np.zeros(n_lbl, dtype=np.bool_)
    lut[small_ids] = True
    out[lut[labels]] = 255
    return out


def _line_ink_fraction(
    binary: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: int = 1
) -> float:
    h, w = binary.shape
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(3, min(48, int(round(length)) + 1))
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    hits = 0
    for xf, yf in zip(xs, ys):
        xi, yi = int(round(xf)), int(round(yf))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            continue
        x0, x1i = max(0, xi - pad), min(w, xi + pad + 1)
        y0, y1i = max(0, yi - pad), min(h, yi + pad + 1)
        if np.any(binary[y0:y1i, x0:x1i] > 0):
            hits += 1
    return hits / float(max(1, n))


def _line_hits_mask(
    mask: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: int = 0
) -> bool:
    h, w = mask.shape
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(3, min(64, int(round(length)) + 1))
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    for xf, yf in zip(xs, ys):
        xi, yi = int(round(xf)), int(round(yf))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            continue
        if pad <= 0:
            if mask[yi, xi] > 0:
                return True
        else:
            if np.any(
                mask[max(0, yi - pad) : min(h, yi + pad + 1), max(0, xi - pad) : min(w, xi + pad + 1)] > 0
            ):
                return True
    return False


# ---------------------------------------------------------------------------
# Step 1: Dash-Dot Border Removal, Ground Validation & Component Body Masking
# ---------------------------------------------------------------------------

def _detect_dash_dot_border_tracks(
    solid_bin: np.ndarray, vg: VectorGraph, stroke_w: float
) -> List[Tuple[str, float, float, float]]:
    """
    Detect mechanical dash-dot PCB border tracks (- . - . -) from VectorGraph
    ``border_segments`` / dashed ``rects`` plus direct periodic dash-dot detection
    so electrical net tracing NEVER shorts PCB terminals along a module border.
    Returns list of (orient, coord, start, end).
    """
    tracks: List[Tuple[str, float, float, float]] = []

    for bs in getattr(vg, "border_segments", []) or []:
        if bs.orient == "H":
            tracks.append(("H", 0.5 * (bs.y1 + bs.y2), min(bs.x1, bs.x2), max(bs.x1, bs.x2)))
        elif bs.orient == "V":
            tracks.append(("V", 0.5 * (bs.x1 + bs.x2), min(bs.y1, bs.y2), max(bs.y1, bs.y2)))

    for r in getattr(vg, "rects", []) or []:
        if r.is_dashed and max(r.w, r.h) >= 80:
            tracks.append(("H", float(r.y), float(r.x), float(r.x + r.w)))
            tracks.append(("H", float(r.y + r.h), float(r.x), float(r.x + r.w)))
            tracks.append(("V", float(r.x), float(r.y), float(r.y + r.h)))
            tracks.append(("V", float(r.x + r.w), float(r.y), float(r.y + r.h)))

    n_lbl, _, stats, centroids = cv2.connectedComponentsWithStats(solid_bin, connectivity=8)
    max_t = max(7, int(round(stroke_w * 2.6)))
    dots: List[Tuple[float, float]] = []
    h_dashes: List[Tuple[float, float, float]] = []
    v_dashes: List[Tuple[float, float, float]] = []

    for i in range(1, n_lbl):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        if 2 <= bw <= 9 and 2 <= bh <= 9 and 3 <= area <= 55:
            dots.append((cx, cy))
        elif 14 <= bw <= 120 and bh <= max_t and area >= bw * 0.7:
            h_dashes.append((cy, float(x), float(x + bw)))
        elif 14 <= bh <= 120 and bw <= max_t and area >= bh * 0.7:
            v_dashes.append((cx, float(y), float(y + bh)))

    track_tol = max(4.5, stroke_w * 1.6)
    for orient, dashes in (("H", h_dashes), ("V", v_dashes)):
        if len(dashes) < 2 or len(dots) < 2:
            continue
        dashes.sort(key=lambda d: d[0])
        clusters: List[List[Tuple[float, float, float]]] = []
        for d in dashes:
            if not clusters or abs(d[0] - clusters[-1][0][0]) > track_tol:
                clusters.append([d])
            else:
                clusters[-1].append(d)
        for cl in clusters:
            if len(cl) < 2:
                continue
            coord = float(np.median([d[0] for d in cl]))
            cl_sorted = sorted(cl, key=lambda d: d[1])
            aligned_dots = [
                (dx if orient == "H" else dy)
                for dx, dy in dots
                if abs((dy if orient == "H" else dx) - coord) <= track_tol
            ]
            if len(aligned_dots) < 2:
                continue
            dot_in_gaps = 0
            span_lo = cl_sorted[0][1]
            span_hi = cl_sorted[-1][2]
            for j in range(len(cl_sorted) - 1):
                g_lo = cl_sorted[j][2]
                g_hi = cl_sorted[j + 1][1]
                if 5.0 <= (g_hi - g_lo) <= 55.0:
                    if any(g_lo + 1.0 <= dp <= g_hi - 1.0 for dp in aligned_dots):
                        dot_in_gaps += 1
            flank_dots = sum(
                1
                for dp in aligned_dots
                if (span_lo - 30.0 <= dp < span_lo - 2.0) or (span_hi + 2.0 < dp <= span_hi + 30.0)
            )
            if (
                dot_in_gaps >= 2
                or (dot_in_gaps >= 1 and len(cl_sorted) >= 3)
                or (dot_in_gaps >= 1 and flank_dots >= 1 and len(cl_sorted) >= 2)
            ):
                ext_lo = min(
                    [span_lo] + [dp - 4.0 for dp in aligned_dots if span_lo - 40.0 <= dp <= span_hi + 40.0]
                )
                ext_hi = max(
                    [span_hi] + [dp + 4.0 for dp in aligned_dots if span_lo - 40.0 <= dp <= span_hi + 40.0]
                )
                tracks.append((orient, coord, ext_lo, ext_hi))

    return tracks


def _is_on_border_track(
    orient: str,
    coord: float,
    a: float,
    b: float,
    border_tracks: List[Tuple[str, float, float, float]],
    tol: float = 5.5,
) -> bool:
    seg_len = max(1.0, b - a)
    for bo, bc, ba, bb in border_tracks:
        if bo != orient:
            continue
        if abs(coord - bc) > tol:
            continue
        ov = min(b, bb + 6.0) - max(a, ba - 6.0)
        if ov >= 0.55 * seg_len:
            return True
    return False


def _is_valid_gnd_element(
    el: DetectedElement,
    solid_bin: np.ndarray,
    non_gnd_elements: List[DetectedElement],
) -> bool:
    """
    Filter out false-positive ground detections (floating bar fragments with no
    incoming wire, 2-bar cap plates, or symbols overlapping another component)
    while cleanly accepting both vector earth/triangle grounds and YOLO chassis-rake grounds.
    """
    bx, by, bw, bh = el.bbox
    ev = el.vector_evidence or {}
    style = ev.get("style", "")
    is_vision = ev.get("source") == "vision" or any(p.get("source") == "vision" for p in el.ports)

    el_area = max(1, bw * bh)
    for other in non_gnd_elements:
        ox, oy, ow, oh = other.bbox
        ix0, iy0 = max(bx, ox), max(by, oy)
        ix1, iy1 = min(bx + bw, ox + ow), min(by + bh, oy + oh)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / float(el_area) >= 0.35:
                return False

    if not is_vision and style == "bar_stack":
        if not ev.get("has_top_wire", False):
            return False
        if int(ev.get("bar_count", 0)) < 3:
            return False

    h, w = solid_bin.shape
    port = next((p for p in el.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
    if port is None and el.ports:
        port = el.ports[0]
    tx = int(round(float(port["x"]))) if port else int(round(el.cx))
    ty = int(round(float(port["y"]))) if port else by
    side = (port.get("side") if port else "T") or "T"

    # Check incoming lead along the port side (supports upright and rotated grounds)
    def _lead_cov(dx0: int, dx1: int, dy0: int, dy1: int, axis: int) -> float:
        xa, xb = max(0, min(w, tx + dx0)), max(0, min(w, tx + dx1))
        ya, yb = max(0, min(h, ty + dy0)), max(0, min(h, ty + dy1))
        if xb <= xa or yb <= ya:
            return 0.0
        band = solid_bin[ya:yb, xa:xb] > 0
        return float(np.mean(np.any(band, axis=axis))) if band.size > 0 else 0.0

    if side == "B":
        cov = _lead_cov(-4, 5, 1, 15, 1)
    elif side == "L":
        cov = _lead_cov(-15, -1, -4, 5, 0)
    elif side == "R":
        cov = _lead_cov(1, 15, -4, 5, 0)
    else:
        cov = _lead_cov(-5, 6, -15, -1, 1)

    if cov >= (0.45 if is_vision else 0.60):
        return True

    # Vision grounds may have their port slightly below the top bar; also check above bbox top
    if is_vision and el.confidence >= 0.45:
        y0, y1 = max(0, by - 14), max(0, by)
        x0, x1 = max(0, bx + max(0, bw // 4)), min(w, bx + bw - max(0, bw // 4))
        if y1 > y0 and x1 > x0:
            band = solid_bin[y0:y1, x0:x1] > 0
            if band.size > 0 and float(np.mean(np.any(band, axis=1))) >= 0.45:
                return True
    return False


def _infer_2pin_is_horiz(el: DetectedElement, solid_bin: np.ndarray) -> bool:
    """
    Determine whether a 2-terminal element's electrical leads exit horizontally (L/R)
    or vertically (T/B). Checks physical incoming wire probes AND well-separated
    keypoints (ignoring closely bunched interior keypoints!) so a slightly noisy
    YOLO keypoint pair never flips a vertical cap/polcap into horizontal.
    """
    h, w = solid_bin.shape
    bx, by, bw, bh = el.bbox
    cx, cy = int(round(el.cx)), int(round(el.cy))
    win = max(3, min(7, min(bw, bh) // 3))

    def _probe(x0: int, x1: int, y0: int, y1: int, axis: int) -> float:
        xa, xb = max(0, min(w, x0)), max(0, min(w, x1))
        ya, yb = max(0, min(h, y0)), max(0, min(h, y1))
        if xb <= xa or yb <= ya:
            return 0.0
        sub = solid_bin[ya:yb, xa:xb] > 0
        return float(np.mean(np.any(sub, axis=axis))) if sub.size > 0 else 0.0

    lr_score = _probe(bx - 10, bx - 2, cy - win, cy + win + 1, 0) + _probe(
        bx + bw + 2, bx + bw + 10, cy - win, cy + win + 1, 0
    )
    tb_score = _probe(cx - win, cx + win + 1, by - 10, by - 2, 1) + _probe(
        cx - win, cx + win + 1, by + bh + 2, by + bh + 10, 1
    )

    # 1. Exact port coordinates ONLY when 2 genuine opposite-side ports (or 2 vision keypoints) exist
    #    (never slice el.ports[:2] when 3+ noisy vector ports include an adjacent-side corner!)
    vis_ports = [p for p in el.ports if p.get("source") == "vision" and "x" in p and "y" in p]
    cand_ports = vis_ports if len(vis_ports) == 2 else (el.ports if len(el.ports) == 2 else [])
    if len(cand_ports) == 2:
        pts = [(float(p["x"]), float(p["y"])) for p in cand_ports if "x" in p and "y" in p]
        if len(pts) == 2:
            dx = abs(pts[1][0] - pts[0][0])
            dy = abs(pts[1][1] - pts[0][1])
            min_sep = max(12.0, 0.42 * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy

    # 2. Decisive physical wire-entry probe strictly outside the 4 edges of el.bbox
    if abs(lr_score - tb_score) >= 0.35:
        return lr_score > tb_score

    # 3. Opposite-side explicit vector port pair (e.g. T+B overrides stray corner L)
    port_sides = {p.get("side") for p in el.ports if p.get("side") in ("L", "R", "T", "B")}
    has_lr_pair = ("L" in port_sides) and ("R" in port_sides)
    has_tb_pair = ("T" in port_sides) and ("B" in port_sides)
    if has_lr_pair and not has_tb_pair:
        return True
    if has_tb_pair and not has_lr_pair:
        return False
    lr_cnt = sum(1 for p in el.ports if p.get("side") in ("L", "R"))
    tb_cnt = sum(1 for p in el.ports if p.get("side") in ("T", "B"))
    if lr_cnt > 0 and tb_cnt == 0:
        return True
    if tb_cnt > 0 and lr_cnt == 0:
        return False

    # 4. Fallback to LTspice rotation convention (R90/R270 horizontal, R0/R180 vertical)
    return (el.rotation or "R0").upper() in ("R90", "R270")


def _build_component_body_masks(
    h: int,
    w: int,
    comp_elements: List[DetectedElement],
    valid_gnds: List[DetectedElement],
    vg: VectorGraph,
    solid_bin: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[int, bool]]:
    """
    Build the union component-body exclusion mask ``comp_body_mask``, per-component
    masks ``el_masks``, and 2-terminal lead orientation map ``two_pin_is_horiz``.

    Crucially:
    - Capacitor / electrolytic plates are 100% covered (NEVER inset along plate faces!)
      so plates can never become fake wire segments that steal pin connections.
    - Op-amp triangles use a stroke-aware dilation so thick triangle edges never bridge pins.
    - DIP IC & transformer outlines are fully covered so box frames never short pins.
    """
    comp_body_mask = np.zeros((h, w), dtype=np.uint8)
    el_masks: List[np.ndarray] = []
    two_pin_is_horiz: Dict[int, bool] = {}

    pad_stroke = max(2, int(round(stroke_w * 0.65)))

    for idx, el in enumerate(comp_elements):
        m = np.zeros((h, w), dtype=np.uint8)
        bx, by, bw, bh = el.bbox
        ctype = el.comp_type

        if ctype in ("opamp", "opamp2"):
            best_tri = None
            best_ov = 0.0
            for tri in getattr(vg, "triangles", []) or []:
                tx, ty, tw, th = tri.bbox
                ix0, iy0 = max(bx, tx), max(by, ty)
                ix1, iy1 = min(bx + bw, tx + tw), min(by + bh, ty + th)
                if ix1 > ix0 and iy1 > iy0:
                    ov = (ix1 - ix0) * (iy1 - iy0) / float(max(1, bw * bh))
                    if ov > best_ov:
                        best_ov = ov
                        best_tri = tri
            if best_tri is not None and best_ov >= 0.35:
                poly = np.round(np.asarray(best_tri.vertices, dtype=np.float32)).astype(np.int32)
            else:
                rot = (el.rotation or "R0").upper()
                if rot == "R180":
                    poly = np.array(
                        [[bx + bw, by], [bx + bw, by + bh], [bx, int(round(el.cy))]], dtype=np.int32
                    )
                elif rot == "R90":
                    poly = np.array(
                        [[bx, by], [bx + bw, by], [int(round(el.cx)), by + bh]], dtype=np.int32
                    )
                elif rot == "R270":
                    poly = np.array(
                        [[bx, by + bh], [bx + bw, by + bh], [int(round(el.cx)), by]], dtype=np.int32
                    )
                else:
                    poly = np.array(
                        [[bx, by], [bx, by + bh], [bx + bw, int(round(el.cy))]], dtype=np.int32
                    )
            cv2.fillConvexPoly(m, poly, 255)
            # Clear thick 4-5px vintage op-amp triangle borders completely so sloped/vertical
            # walls never leave a 1-2px sliver shorting IN+ to IN- or collapsing perimeter pins!
            dk = max(7, int(math.ceil(stroke_w * 3.2)) | 1)
            dk = min(13, dk | 1)
            m = cv2.dilate(m, np.ones((dk, dk), dtype=np.uint8))

        elif ctype in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "voltage", "current"):
            circled = bool((el.vector_evidence or {}).get("circled", False))
            matched_circle = None
            if circled or (min(bw, bh) >= 22 and abs(bw - bh) <= max(16, int(0.38 * max(bw, bh)))):
                for c in getattr(vg, "circles", []) or []:
                    if not c.is_filled_dot and c.radius >= 9.0:
                        if math.hypot(c.cx - el.cx, c.cy - el.cy) <= max(12.0, 0.35 * max(bw, bh)):
                            if matched_circle is None or c.radius > matched_circle.radius:
                                matched_circle = c
            if matched_circle is not None:
                # Add extra +2px clearance so slightly elliptical scanned transistor circles
                # never leave a vertical/horizontal arc sliver that blocks the Base/Gate wire!
                rad_c = max(int(math.ceil(matched_circle.radius)) + pad_stroke + 2, int(round(0.46 * min(bw, bh))))
                cv2.circle(
                    m,
                    (int(round(matched_circle.cx)), int(round(matched_circle.cy))),
                    rad_c,
                    255,
                    -1,
                )
            elif circled and min(bw, bh) >= 20:
                rad = int(math.ceil(0.5 * min(bw, bh))) + pad_stroke + 1
                cv2.circle(m, (int(round(el.cx)), int(round(el.cy))), rad, 255, -1)
            else:
                x0 = max(0, bx)
                y0 = max(0, by)
                x1 = min(w, bx + max(2, bw))
                y1 = min(h, by + max(2, bh))
                m[y0:y1, x0:x1] = 255

        elif ctype in ("cap", "polcap"):
            # Cover 100% of BOTH capacitor plates (+ dynamic plate-hugging extension) so
            # thick 6-8px plates sticking 2-4px outside el.bbox NEVER become fake wires!
            # When YOLO bbox is oversized perpendicular to lead axis (e.g. includes adjacent text),
            # clamp perpendicular width around the vision keypoint axis so neighboring components aren't swallowed!
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            two_pin_is_horiz[idx] = is_horiz
            x0 = max(0, bx - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y0 = max(0, by - pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
            vis_pts = [(float(p["x"]), float(p["y"])) for p in el.ports[:2] if p.get("source") == "vision" and "x" in p and "y" in p]
            if len(vis_pts) == 2:
                kp_span = math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1])
                if kp_span >= max(12.0, 0.42 * min(bw, bh)):
                    mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
                    my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
                    max_half = max(22, int(round(kp_span * 0.72)))
                    if is_horiz and bh > max_half * 2 + 8:
                        y0 = max(y0, int(round(my_k)) - max_half)
                        y1 = min(y1, int(round(my_k)) + max_half)
                    elif (not is_horiz) and bw > max_half * 2 + 8:
                        x0 = max(x0, int(round(mx_k)) - max_half)
                        x1 = min(x1, int(round(mx_k)) + max_half)
            max_plate_ext = max(6, int(math.ceil(stroke_w * 2.5)))
            if is_horiz:
                # Vertical plates sit on left (x0) and right (x1); absorb contiguous wide vertical plate cols
                perp_thr = max(9, int(round(bh * 0.42)))
                ya_p, yb_p = max(0, by - 2), min(h, by + bh + 2)
                for step in range(1, max_plate_ext + 1):
                    col_x = x0 - 1
                    if col_x < 0 or col_x >= w:
                        break
                    ys_ink = np.nonzero(solid_bin[ya_p:yb_p, col_x] > 0)[0]
                    if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                        x0 = col_x
                    else:
                        break
                for step in range(1, max_plate_ext + 1):
                    col_x = x1
                    if col_x < 0 or col_x >= w:
                        break
                    ys_ink = np.nonzero(solid_bin[ya_p:yb_p, col_x] > 0)[0]
                    if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                        x1 = col_x + 1
                    else:
                        break
            else:
                # Horizontal plates sit on top (y0) and bottom (y1); absorb contiguous wide horizontal plate rows
                perp_thr = max(9, int(round(bw * 0.42)))
                xa_p, xb_p = max(0, bx - 2), min(w, bx + bw + 2)
                for step in range(1, max_plate_ext + 1):
                    row_y = y0 - 1
                    if row_y < 0 or row_y >= h:
                        break
                    xs_ink = np.nonzero(solid_bin[row_y, xa_p:xb_p] > 0)[0]
                    if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                        y0 = row_y
                    else:
                        break
                for step in range(1, max_plate_ext + 1):
                    row_y = y1
                    if row_y < 0 or row_y >= h:
                        break
                    xs_ink = np.nonzero(solid_bin[row_y, xa_p:xb_p] > 0)[0]
                    if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                        y1 = row_y + 1
                    else:
                        break
            m[y0:y1, x0:x1] = 255

        elif ctype in ("res", "ind", "diode", "zener"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            two_pin_is_horiz[idx] = is_horiz
            axial_pad = pad_stroke if ctype in ("diode", "zener") else 0
            perp_pad = pad_stroke
            vis_pts = [(float(p["x"]), float(p["y"])) for p in el.ports[:2] if p.get("source") == "vision" and "x" in p and "y" in p]
            if is_horiz:
                x0 = max(0, bx - axial_pad)
                x1 = min(w, bx + bw + axial_pad)
                y0 = max(0, by - perp_pad)
                y1 = min(h, by + bh + perp_pad)
                if len(vis_pts) == 2 and math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1]) >= 14.0:
                    my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
                    kp_span = abs(vis_pts[1][0] - vis_pts[0][0])
                    max_half = max(16, min(24, int(round(kp_span * 0.34)))) if ctype == "res" else max(18, int(round(kp_span * 0.50)))
                    if bh > max_half * 2 + 8:
                        y0 = max(y0, int(round(my_k)) - max_half)
                        y1 = min(y1, int(round(my_k)) + max_half)
                if ctype in ("diode", "zener"):
                    perp_thr = max(9, int(round(bh * 0.42)))
                    ya_p, yb_p = max(0, by - 2), min(h, by + bh + 2)
                    for _ in range(max(5, int(math.ceil(stroke_w * 2.0)))):
                        if 0 <= x0 - 1 < w:
                            ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x0 - 1] > 0)[0]
                            if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                                x0 -= 1
                                continue
                        break
                    for _ in range(max(5, int(math.ceil(stroke_w * 2.0)))):
                        if 0 <= x1 < w:
                            ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x1] > 0)[0]
                            if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                                x1 += 1
                                continue
                        break
            else:
                x0 = max(0, bx - perp_pad)
                x1 = min(w, bx + bw + perp_pad)
                y0 = max(0, by - axial_pad)
                y1 = min(h, by + bh + axial_pad)
                if len(vis_pts) == 2 and math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1]) >= 14.0:
                    mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
                    kp_span = abs(vis_pts[1][1] - vis_pts[0][1])
                    max_half = max(16, min(24, int(round(kp_span * 0.34)))) if ctype == "res" else max(18, int(round(kp_span * 0.50)))
                    if bw > max_half * 2 + 8:
                        x0 = max(x0, int(round(mx_k)) - max_half)
                        x1 = min(x1, int(round(mx_k)) + max_half)
                if ctype in ("diode", "zener"):
                    perp_thr = max(9, int(round(bw * 0.42)))
                    xa_p, xb_p = max(0, bx - 2), min(w, bx + bw + 2)
                    for _ in range(max(5, int(math.ceil(stroke_w * 2.0)))):
                        if 0 <= y0 - 1 < h:
                            xs_ink = np.nonzero(solid_bin[y0 - 1, xa_p:xb_p] > 0)[0]
                            if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                                y0 -= 1
                                continue
                        break
                    for _ in range(max(5, int(math.ceil(stroke_w * 2.0)))):
                        if 0 <= y1 < h:
                            xs_ink = np.nonzero(solid_bin[y1, xa_p:xb_p] > 0)[0]
                            if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                                y1 += 1
                                continue
                        break
            m[y0:y1, x0:x1] = 255

        elif ctype == "antenna":
            x0 = max(0, bx - 1)
            x1 = min(w, bx + bw + 1)
            y0 = max(0, by - 1)
            y1 = min(h, by + max(1, bh - 4))
            m[y0:y1, x0:x1] = 255

        elif ctype == "ic":
            # Dynamically expand past thick 4-8px vintage DIP IC frame walls (where ink
            # coverage stays >= 0.30) so the IC's own outer border NEVER shorts adjacent pins!
            x0 = max(0, bx - pad_stroke)
            y0 = max(0, by - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
            max_wall_ext = max(6, int(math.ceil(stroke_w * 3.0)) + 2)
            hx0, hx1 = max(0, bx + max(2, int(bw * 0.08))), min(w, bx + bw - max(2, int(bw * 0.08)))
            vy0, vy1 = max(0, by + max(2, int(bh * 0.08))), min(h, by + bh - max(2, int(bh * 0.08)))
            if hx1 > hx0 + 6:
                for _ in range(max_wall_ext):
                    if y0 > 0 and float(np.mean(solid_bin[y0 - 1, hx0:hx1] > 0)) >= 0.30:
                        y0 -= 1
                    else:
                        break
                for _ in range(max_wall_ext):
                    if y1 < h and float(np.mean(solid_bin[y1, hx0:hx1] > 0)) >= 0.30:
                        y1 += 1
                    else:
                        break
            if vy1 > vy0 + 6:
                for _ in range(max_wall_ext):
                    if x0 > 0 and float(np.mean(solid_bin[vy0:vy1, x0 - 1] > 0)) >= 0.30:
                        x0 -= 1
                    else:
                        break
                for _ in range(max_wall_ext):
                    if x1 < w and float(np.mean(solid_bin[vy0:vy1, x1] > 0)) >= 0.30:
                        x1 += 1
                    else:
                        break
            # Add 1 extra safety clearance pixel past the thick wall edge
            y0 = max(0, y0 - 1)
            y1 = min(h, y1 + 1)
            x0 = max(0, x0 - 1)
            x1 = min(w, x1 + 1)
            m[y0:y1, x0:x1] = 255

        else:  # transformer
            # Cover outer box edges completely so transformer shafts never short pins
            x0 = max(0, bx - pad_stroke)
            y0 = max(0, by - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
            m[y0:y1, x0:x1] = 255

        el_masks.append(m)
        comp_body_mask = cv2.bitwise_or(comp_body_mask, m)

    # Erase lower bars / rake ticks of valid ground symbols (preserving incoming top lead)
    for g in valid_gnds:
        gx, gy, gw, gh = g.bbox
        y0 = max(0, gy + max(1, int(round(gh * 0.15))))
        y1 = min(h, gy + gh + pad_stroke)
        x0 = max(0, gx - pad_stroke)
        x1 = min(w, gx + gw + pad_stroke)
        comp_body_mask[y0:y1, x0:x1] = 255

    return comp_body_mask, el_masks, two_pin_is_horiz


def _strip_floating_text_remnants(
    wire_only_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    gnd_seed_mask: np.ndarray,
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    stroke_w: float,
) -> np.ndarray:
    """
    Remove unmasked floating text strokes (e.g. vertical '100P', '0.1/35', bold '2SC1312')
    and stray '+' polarity signs from ``wire_only_bin`` BEFORE wire extraction so text
    glyphs never become fake wire segments or steal component pin touches.
    """
    h, w = wire_only_bin.shape
    cleaned = wire_only_bin.copy()

    # Build dilated guard mask around component bodies & gnd seeds so short inter-component
    # bridges touching a component are ALWAYS preserved!
    k_guard = np.ones((9, 9), dtype=np.uint8)
    guard_mask = (cv2.dilate(comp_body_mask, k_guard) > 0) | (gnd_seed_mask > 0)

    ocr_boxes: List[Tuple[int, int, int, int]] = []
    if ocr_tokens:
        for tok in ocr_tokens:
            ocr_boxes.append(tok.bbox)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    max_text_dim = max(28, int(round(stroke_w * 9.5)))
    remove_ids: List[int] = []

    for i in range(1, n_lbl):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        # Never touch any long wire or wire network
        if max(bw, bh) >= max_text_dim and (bw >= max_text_dim or bh >= max_text_dim):
            # Still check if completely enclosed in a large bold OCR token box (e.g. '2SC1312')
            inside_ocr = False
            for ox, oy, ow, oh in ocr_boxes:
                if x >= ox - 3 and y >= oy - 3 and (x + bw) <= (ox + ow + 3) and (y + bh) <= (oy + oh + 3):
                    inside_ocr = True
                    break
            if not inside_ocr:
                continue

        # Check if this small CC touches a component rim or ground seed: NEVER delete
        # short 45-degree transistor leads or inter-component stubs touching a component!
        roi_lbl = labels[y : y + bh, x : x + bw] == i
        if np.any(guard_mask[y : y + bh, x : x + bw] & roi_lbl):
            continue

        # Isolated small CC not touching any component or long wire -> text/speck remnant!
        remove_ids.append(i)

    if remove_ids:
        lut = np.zeros(n_lbl, dtype=np.bool_)
        lut[remove_ids] = True
        cleaned[lut[labels]] = 0

    return cleaned


# ---------------------------------------------------------------------------
# Step 2: Clean Wire Segment Extraction
# ---------------------------------------------------------------------------

def _extract_runs_from_axis_mask(
    axis_mask: np.ndarray,
    orient: str,
    min_run: int,
    max_bus_t: int,
    border_tracks: List[Tuple[str, float, float, float]],
    next_id: int,
    stroke_w: float = 2.0,
) -> Tuple[List[TraceSegment], int]:
    """
    Extract clean centerline wire segments (thin signal wires AND thick power/ground
    buses, even with junction dots attached) from an H or V morphologically opened mask.
    """
    segs: List[TraceSegment] = []
    work = axis_mask if orient == "H" else axis_mask.T
    work_h = work.shape[0]
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)

    for i in range(1, n_lbl):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if bw < min_run:
            continue

        roi = labels[y : y + bh, x : x + bw] == i

        col_runs: List[List[Tuple[int, int]]] = []
        single_hs: List[int] = []
        single_mids: List[Tuple[float, int]] = []
        multi_cols = 0
        empty_cols = 0

        for dx in range(bw):
            col = roi[:, dx]
            if not np.any(col):
                col_runs.append([])
                empty_cols += 1
                continue
            padded = np.empty(bh + 2, dtype=np.bool_)
            padded[0] = False
            padded[-1] = False
            padded[1:-1] = col
            diffs = np.diff(padded.astype(np.int8))
            starts = np.nonzero(diffs == 1)[0]
            ends = np.nonzero(diffs == -1)[0] - 1
            runs = [(int(s), int(e)) for s, e in zip(starts, ends)]
            col_runs.append(runs)
            if len(runs) == 1:
                rh = runs[0][1] - runs[0][0] + 1
                single_hs.append(rh)
                single_mids.append((0.5 * (runs[0][0] + runs[0][1]), rh))
            elif len(runs) > 1:
                multi_cols += 1

        # Fast path: clean single-track wire (including thick buses with multiple dots!)
        if single_hs and empty_cols == 0 and (multi_cols <= max(4, int(0.14 * bw))):
            med_h = float(np.median(single_hs))
            if med_h <= max_bus_t:
                good_mids = [m for m, rh in single_mids if rh <= max(med_h * 1.65, med_h + 3.0)]
                yc = float(y) + (float(np.median(good_mids)) if good_mids else 0.5 * (bh - 1))
                # Drop razor-thin 1px crop-edge slivers hugging the outermost image boundary
                if stroke_w >= 1.8 and med_h <= 1.5 and (yc <= 1.0 or yc >= float(work_h - 2)):
                    continue
                a, b = float(x), float(x + bw - 1)
                if not _is_on_border_track(orient, yc, a, b, border_tracks):
                    hw = max(0.5, 0.5 * med_h)
                    if orient == "H":
                        segs.append(TraceSegment(next_id, "H", a, yc, b, yc, hw))
                    else:
                        segs.append(TraceSegment(next_id, "V", yc, a, yc, b, hw))
                    next_id += 1
                continue

        # Multi-track CC: split parallel tracks via column-run midpoint chaining
        active: List[List[Any]] = []
        finished: List[List[Any]] = []

        for dx, runs in enumerate(col_runs):
            used_chain: Set[int] = set()
            next_active: List[List[Any]] = []

            for r0, r1 in runs:
                rh = r1 - r0 + 1
                rmid = 0.5 * (r0 + r1)
                if rh > max_bus_t + 6:
                    for ci, ch in enumerate(active):
                        if ch[4] <= r1 and ch[5] >= r0 and ci not in used_chain:
                            ch[1] = dx
                            used_chain.add(ci)
                    continue
                best_ci = -1
                best_d = 1e9
                for ci, ch in enumerate(active):
                    if ci in used_chain:
                        continue
                    if ch[4] <= r1 + 1 and ch[5] >= r0 - 1:
                        prev_mid = 0.5 * (ch[4] + ch[5])
                        d = abs(rmid - prev_mid)
                        if d < best_d and d <= max(4.0, 0.75 * max(rh, ch[5] - ch[4] + 1)):
                            best_d = d
                            best_ci = ci
                if best_ci >= 0:
                    ch = active[best_ci]
                    ch[1] = dx
                    ch[2].append(rmid)
                    ch[3].append(rh)
                    ch[4] = r0
                    ch[5] = r1
                    used_chain.add(best_ci)
                else:
                    next_active.append([dx, dx, [rmid], [rh], r0, r1])

            for ci, ch in enumerate(active):
                if ci in used_chain:
                    next_active.append(ch)
                else:
                    finished.append(ch)
            active = next_active

        finished.extend(active)
        for ch in finished:
            span = ch[1] - ch[0] + 1
            if span < min_run or not ch[3]:
                continue
            med_h = float(np.median(ch[3]))
            if med_h > max_bus_t:
                continue
            yc = float(y) + float(np.median(ch[2]))
            if stroke_w >= 1.8 and med_h <= 1.5 and (yc <= 1.0 or yc >= float(work_h - 2)):
                continue
            a, b = float(x + ch[0]), float(x + ch[1])
            if _is_on_border_track(orient, yc, a, b, border_tracks):
                continue
            hw = max(0.5, 0.5 * med_h)
            if orient == "H":
                segs.append(TraceSegment(next_id, "H", a, yc, b, yc, hw))
            else:
                segs.append(TraceSegment(next_id, "V", yc, a, yc, b, hw))
            next_id += 1

    return segs, next_id


def _extract_trace_wire_segments(
    wire_only_bin: np.ndarray,
    border_tracks: List[Tuple[str, float, float, float]],
    stroke_w: float,
) -> List[TraceSegment]:
    """Extract all H and V wire segments (thin wires + thick buses) from wire_only_bin."""
    min_run = max(10, min(16, int(round(stroke_w * 3.6))))
    max_bus_t = max(16, int(round(stroke_w * 5.2)))

    h_open = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1))
    )
    h_open = cv2.morphologyEx(h_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1)))

    v_open = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run))
    )
    v_open = cv2.morphologyEx(v_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)))

    segs_h, next_id = _extract_runs_from_axis_mask(
        h_open, "H", min_run, max_bus_t, border_tracks, 0, stroke_w=stroke_w
    )
    segs_v, _ = _extract_runs_from_axis_mask(
        v_open, "V", min_run, max_bus_t, border_tracks, next_id, stroke_w=stroke_w
    )
    return segs_h + segs_v


# ---------------------------------------------------------------------------
# Step 3: Distance-Transform + Armpit + YOLO 4-Way Junction vs Crossing Classifier
# ---------------------------------------------------------------------------

def _measure_continuous_arm_halfwidths(
    solid_bin: np.ndarray, px: int, py: int, is_horiz: bool, d_sample: int, fallback_hw: float
) -> Tuple[float, float]:
    """
    Measure exact continuous foreground half-widths (neg_side, pos_side) of an H or V
    wire strictly OUTSIDE a crossing/dot at distance ``d_sample`` on both sides, taking
    the minimum across valid sides so adjacent text/symbols never inflate wire width.
    """
    h, w = solid_bin.shape
    max_scan = min(14, max(5, int(math.ceil(fallback_hw)) + 5))
    neg_vals: List[float] = []
    pos_vals: List[float] = []

    for sign in (-1, 1):
        for off in (d_sample, d_sample + 3):
            if is_horiz:
                xx = px + sign * off
                if xx < 0 or xx >= w or solid_bin[py, xx] == 0:
                    continue
                up = 0
                while up < max_scan and py - up - 1 >= 0 and solid_bin[py - up - 1, xx] > 0:
                    up += 1
                dn = 0
                while dn < max_scan and py + dn + 1 < h and solid_bin[py + dn + 1, xx] > 0:
                    dn += 1
                neg_vals.append(float(up))
                pos_vals.append(float(dn))
            else:
                yy = py + sign * off
                if yy < 0 or yy >= h or solid_bin[yy, px] == 0:
                    continue
                lt = 0
                while lt < max_scan and px - lt - 1 >= 0 and solid_bin[yy, px - lt - 1] > 0:
                    lt += 1
                rt = 0
                while rt < max_scan and px + rt + 1 < w and solid_bin[yy, px + rt + 1] > 0:
                    rt += 1
                neg_vals.append(float(lt))
                pos_vals.append(float(rt))

    if neg_vals and pos_vals:
        return min(neg_vals), min(pos_vals)
    return fallback_hw, fallback_hw


def _find_local_dt_peak(
    dt: np.ndarray, ix: int, iy: int, search_r: int = 5
) -> Tuple[int, int, float]:
    """Locate the Euclidean distance-transform maximum within ±search_r of (ix, iy)."""
    h, w = dt.shape
    x0, x1 = max(0, ix - search_r), min(w, ix + search_r + 1)
    y0, y1 = max(0, iy - search_r), min(h, iy + search_r + 1)
    patch = dt[y0:y1, x0:x1]
    if patch.size == 0:
        return ix, iy, 0.0
    flat_idx = int(np.argmax(patch))
    py_rel, px_rel = divmod(flat_idx, patch.shape[1])
    return x0 + px_rel, y0 + py_rel, float(patch[py_rel, px_rel])


def _best_nearby_conf(
    pts: List[Tuple[float, float, float]], x: float, y: float, radius: float
) -> float:
    best = 0.0
    r2 = radius * radius
    for px, py, conf in pts:
        dx = px - x
        dy = py - y
        if dx * dx + dy * dy <= r2 and conf > best:
            best = conf
    return best


def _classify_4way_intersection(
    solid_bin: np.ndarray,
    px: int,
    py: int,
    r_peak: float,
    h_top: float,
    h_bot: float,
    v_left: float,
    v_right: float,
    stroke_w: float,
    vg_dot_pts: List[Tuple[float, float, float]],
    yolo_juncs: List[Tuple[float, float, float]],
    yolo_crossings: List[Tuple[float, float, float]],
) -> Tuple[bool, str]:
    """
    Decide whether a verified 4-arm '+' intersection is a TRUE JUNCTION or an
    INSULATED CROSSING by fusing:
      1. Analytical Euclidean distance-transform inscribed-circle excess over a bare cross
         (R_bare = sqrt(h_eff^2 + v_eff^2)), centered accurately on the local DT peak (px, py).
      2. Re-centered 4-armpit diagonal ink fill check strictly outside the bare cross rectangle.
      3. VectorGraph verified solid dot ('kind == "dot"') evidence.
      4. YOLOv11n-pose junction & crossing confidences.
    Returns (is_junction, source_tag).
    """
    h, w = solid_bin.shape
    h_eff = 0.5 * (h_top + h_bot) + 0.5
    v_eff = 0.5 * (v_left + v_right) + 0.5
    r_bare = math.hypot(h_eff, v_eff)
    dt_excess = r_peak - r_bare

    # Re-centered 2x2 armpit probe strictly outside the bare cross rectangle
    # [px - v_left, px + v_right] x [py - h_top, py + h_bot].
    # Use uniform +2px clearance with compact bs=2 so bare crossings (including thick
    # 7-8px buses with 1-2px ink-bleed meniscus!) NEVER falsely trigger, while real dots
    # on thin, medium (5px), and thick (8px) wires cleanly fill the outer 2x2 corners!
    clr = 2
    ox_l = max(2, int(math.ceil(v_left)) + clr)
    ox_r = max(2, int(math.ceil(v_right)) + clr)
    oy_t = max(2, int(math.ceil(h_top)) + clr)
    oy_b = max(2, int(math.ceil(h_bot)) + clr)
    bs = 2

    quads = [
        solid_bin[
            max(0, py - oy_t - bs + 1) : max(0, py - oy_t + 1),
            max(0, px - ox_l - bs + 1) : max(0, px - ox_l + 1),
        ],
        solid_bin[
            max(0, py - oy_t - bs + 1) : max(0, py - oy_t + 1),
            min(w, px + ox_r) : min(w, px + ox_r + bs),
        ],
        solid_bin[
            min(h, py + oy_b) : min(h, py + oy_b + bs),
            max(0, px - ox_l - bs + 1) : max(0, px - ox_l + 1),
        ],
        solid_bin[
            min(h, py + oy_b) : min(h, py + oy_b + bs),
            min(w, px + ox_r) : min(w, px + ox_r + bs),
        ],
    ]
    armpit_hits = sum(1 for q in quads if q.size > 0 and float(np.mean(q > 0)) >= 0.48)

    match_r = max(12.0, stroke_w * 4.5)
    j_conf = _best_nearby_conf(yolo_juncs, float(px), float(py), match_r)
    c_conf = _best_nearby_conf(yolo_crossings, float(px), float(py), match_r)
    vg_dot_conf = _best_nearby_conf(vg_dot_pts, float(px), float(py), max(8.0, stroke_w * 3.0))

    # 1. Strong solid black dot in the image (unmistakable circular bulge + >=3/4 armpits)
    strong_dt_thr = max(1.25, 0.42 * stroke_w)
    if dt_excess >= strong_dt_thr and armpit_hits >= 3:
        # Only let an overwhelmingly confident YOLO crossing override a marginal 3-armpit dot
        if c_conf >= 0.88 and j_conf < 0.25 and armpit_hits < 4 and dt_excess < max(2.2, 0.70 * stroke_w):
            return False, "yolo_crossing"
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    # 2. Very thick circular dot even if a label/arrow clipped 1-2 outer armpit probes
    if dt_excess >= max(2.2, 0.75 * stroke_w) and armpit_hits >= 2 and c_conf < 0.75:
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    # 3. Moderate image dot corroborated by YOLO junction or VectorGraph solid dot
    mod_dt_thr = max(0.85, 0.28 * stroke_w)
    if dt_excess >= mod_dt_thr and armpit_hits >= 2:
        if (j_conf >= 0.30 or vg_dot_conf > 0.0) and not (c_conf > j_conf + 0.25):
            return True, "dot_yolo" if j_conf >= 0.30 else "vg_dot"

    # 4. Crisp 1px GIF small junction dot (3x3 or 5x5 dot on 1px wire: armpits 3-4/4, smaller dt_excess)
    if stroke_w < 1.8 and armpit_hits >= 3 and dt_excess >= 0.65 and c_conf < 0.65:
        return True, "dot_img"

    # 5. High-confidence YOLO junction corroborated by >=2 filled armpits & clear bulge
    #    (never short a flat bare thick-bus crossing where only 0-1 armpit has noise!)
    if j_conf >= 0.55 and j_conf > c_conf + 0.15 and dt_excess >= max(0.85, 0.28 * stroke_w) and armpit_hits >= 2:
        return True, "dot_yolo"

    return False, "yolo_crossing" if c_conf >= 0.30 else "bare_img"


def _is_global_rail_flag_name(name: str, is_ground: bool) -> bool:
    """
    Return True ONLY for global ground/power rail flags (0, GND, VCC, +15V, -15V, etc.)
    that legitimately unify separated nets, NOT unsigned DC bias test-point annotations
    like '6.3V' or '11.2V' printed on both stereo channels.
    """
    if is_ground:
        return True
    s = name.strip().upper()
    if s in {"0", "GND", "AGND", "DGND", "EARTH", "COM", "VCC", "VDD", "VEE", "VSS", "V+", "V-", "B+"}:
        return True
    if re.fullmatch(r"[+-]\d+(?:\.\d+)?V", s):
        return True
    return False


# ---------------------------------------------------------------------------
# Public API 1: Pure Image/Vector Planar Wire Connectivity Tracer
# ---------------------------------------------------------------------------

def trace_pin_connectivity(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    elements: List[DetectedElement],
    *,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    net_flags: Optional[List[Dict[str, Any]]] = None,
    ocr_tokens: Optional[List[AnnotatedTextToken]] = None,
    gray: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
) -> GraphTraceResult:
    """
    Deterministic crossing-aware planar wire connectivity tracer operating directly
    in working image coordinates.

    Computes exact Union-Find net equivalence classes across all wire segments,
    short inter-component bridges, grounds, and global rail flags while strictly
    separating insulated 4-way '+' crossings from true junctions.
    """
    h, w = no_text_bin.shape[:2]
    stroke_w = max(1.0, float(getattr(vg, "avg_stroke_width", 1.8) or 1.8))
    solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)

    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    vg_dot_pts = [
        (float(j.x), float(j.y), 1.0)
        for j in (getattr(vg, "junctions", []) or [])
        if getattr(j, "kind", "dot") == "dot" and getattr(j, "has_dot", True)
    ]

    comp_elements = [el for el in elements if el.comp_type != "gnd"]
    raw_gnds = [el for el in elements if el.comp_type == "gnd"]
    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_bin, comp_elements)]

    # Step 1: Dotted/dashed/dash-dot PCB borders, component body masks, and ground seeds
    border_tracks = _detect_dash_dot_border_tracks(solid_bin, vg, stroke_w)
    comp_body_mask, el_masks, two_pin_is_horiz = _build_component_body_masks(
        h, w, comp_elements, valid_gnds, vg, solid_bin, stroke_w
    )
    dd_res = detect_dotted_dashed_outlines(
        solid_bin,
        stroke_w=stroke_w,
        vg=vg,
        exclude_mask=comp_body_mask,
    )
    dotted_mask = dd_res.mask
    dotted_counts = dict(dd_res.counts_by_kind or {})
    if dd_res.tracks:
        border_tracks = list(border_tracks) + list(dd_res.tracks)

    gnd_seed_mask = np.zeros((h, w), dtype=np.uint8)
    for g in valid_gnds:
        port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
        if port is None and g.ports:
            port = g.ports[0]
        tx = int(round(float(port["x"]))) if port else int(round(g.cx))
        ty = int(round(float(port["y"]))) if port else g.bbox[1]
        cv2.circle(gnd_seed_mask, (tx, max(0, ty - 2)), max(4, int(round(stroke_w * 1.8))), 255, -1)

    wire_only_bin = solid_bin.copy()
    wire_only_bin[comp_body_mask > 0] = 0
    if dotted_mask is not None and dotted_mask.shape == wire_only_bin.shape:
        wire_only_bin[dotted_mask > 0] = 0
    wire_only_bin = _strip_floating_text_remnants(
        wire_only_bin, comp_body_mask, gnd_seed_mask, ocr_tokens, stroke_w
    )

    # Step 2: Extract orthogonal wire segments (thin wires + thick buses)
    trace_segs = _extract_trace_wire_segments(wire_only_bin, border_tracks, stroke_w)
    h_segs = [s for s in trace_segs if s.orient == "H"]
    v_segs = [s for s in trace_segs if s.orient == "V"]

    uf = _IntUnionFind()
    for s in trace_segs:
        uf.add(s.id)

    # Step 3a: Collinear continuation merging (never bridge across comp_body_mask or borders)
    gap_tol = max(8.0, stroke_w * 3.0)
    for group, is_h in ((h_segs, True), (v_segs, False)):
        n_g = len(group)
        for i in range(n_g):
            sa = group[i]
            ca = sa.y1 if is_h else sa.x1
            a0, a1 = (
                (min(sa.x1, sa.x2), max(sa.x1, sa.x2))
                if is_h
                else (min(sa.y1, sa.y2), max(sa.y1, sa.y2))
            )
            for j in range(i + 1, n_g):
                sb = group[j]
                cb = sb.y1 if is_h else sb.x1
                if abs(ca - cb) > max(3.5, 0.65 * (sa.hw + sb.hw) + 1.5):
                    continue
                b0, b1 = (
                    (min(sb.x1, sb.x2), max(sb.x1, sb.x2))
                    if is_h
                    else (min(sb.y1, sb.y2), max(sb.y1, sb.y2))
                )
                if a0 <= b0:
                    g0, g1 = a1, b0
                else:
                    g0, g1 = b1, a0
                gap = g1 - g0
                if gap > gap_tol:
                    continue
                mid_c = 0.5 * (ca + cb)
                if gap <= 1.0:
                    ov_mid = 0.5 * (max(a0, b0) + min(a1, b1))
                    if is_h:
                        blocked = _line_hits_mask(comp_body_mask, ov_mid - 1, mid_c, ov_mid + 1, mid_c)
                    else:
                        blocked = _line_hits_mask(comp_body_mask, mid_c, ov_mid - 1, mid_c, ov_mid + 1)
                    if not blocked:
                        uf.union(sa.id, sb.id)
                else:
                    if _is_on_border_track("H" if is_h else "V", mid_c, g0, g1, border_tracks):
                        continue
                    pad_c = max(1, int(round(max(sa.hw, sb.hw))))
                    if is_h:
                        if _line_hits_mask(comp_body_mask, g0, mid_c, g1, mid_c):
                            continue
                        ink_f = _line_ink_fraction(solid_bin, g0, mid_c, g1, mid_c, pad=pad_c)
                    else:
                        if _line_hits_mask(comp_body_mask, mid_c, g0, mid_c, g1):
                            continue
                        ink_f = _line_ink_fraction(solid_bin, mid_c, g0, mid_c, g1, pad=pad_c)
                    if ink_f >= (0.50 if gap <= 4.0 else 0.72):
                        uf.union(sa.id, sb.id)

    # Step 3b: Hollow PCB / shield-can terminal pin circle unification (non-component hollow rings only!)
    # Every non-border wire segment (H or V) whose endpoint terminates directly on the perimeter
    # of a hollow terminal ring (e.g. T5 shield-can pins, PCB terminal posts 36/37) shares that node!
    non_comp_circles = [
        c
        for c in (getattr(vg, "circles", []) or [])
        if (not c.is_filled_dot)
        and 5.0 <= c.radius <= 18.0
        and 0 <= int(round(c.cy)) < h
        and 0 <= int(round(c.cx)) < w
        and comp_body_mask[int(round(c.cy)), int(round(c.cx))] == 0
    ]
    for circ in non_comp_circles:
        cr = circ.radius
        ring_tol = max(7.0, cr * 0.70)
        align_tol = max(5.5, cr * 0.65)
        attached_ids: List[int] = []
        for s in trace_segs:
            if s.orient == "H":
                if abs(s.y1 - circ.cy) > align_tol:
                    continue
                x0, x1 = min(s.x1, s.x2), max(s.x1, s.x2)
                if (abs(x1 - (circ.cx - cr)) <= ring_tol and x0 < circ.cx - cr * 0.5) or (
                    abs(x0 - (circ.cx + cr)) <= ring_tol and x1 > circ.cx + cr * 0.5
                ):
                    attached_ids.append(s.id)
            else:
                if abs(s.x1 - circ.cx) > align_tol:
                    continue
                y0, y1 = min(s.y1, s.y2), max(s.y1, s.y2)
                if (abs(y1 - (circ.cy - cr)) <= ring_tol and y0 < circ.cy - cr * 0.5) or (
                    abs(y0 - (circ.cy + cr)) <= ring_tol and y1 > circ.cy + cr * 0.5
                ):
                    attached_ids.append(s.id)
        if len(attached_ids) >= 2:
            base_id = attached_ids[0]
            for other_id in attached_ids[1:]:
                uf.union(base_id, other_id)

    # Step 3c: Orthogonal H x V intersections — L-corners, T-junctions, and dot-verified 4-way crossings
    int_tol = max(4.5, stroke_w * 1.8)
    raw_junctions: List[Tuple[float, float, int, int, str]] = []  # (x, y, deg, seg_id, source)
    raw_crossings: List[Tuple[float, float, int, int, str]] = []  # (x, y, h_seg_id, v_seg_id, source)
    crossing_zones: List[Tuple[int, int, int, int]] = []

    for hs in h_segs:
        hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
        hy = hs.y1
        for vs in v_segs:
            vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
            vx = vs.x1
            if not (hx0 - int_tol <= vx <= hx1 + int_tol and vy0 - int_tol <= hy <= vy1 + int_tol):
                continue

            ix, iy = int(round(vx)), int(round(hy))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                continue

            chk_r = max(2, int(math.ceil(max(hs.hw, vs.hw))) + 1)
            patch = solid_bin[
                max(0, iy - chk_r) : min(h, iy + chk_r + 1),
                max(0, ix - chk_r) : min(w, ix + chk_r + 1),
            ]
            if not np.any(patch > 0):
                continue

            hx_clamped = min(max(vx, hx0), hx1)
            vy_clamped = min(max(hy, vy0), vy1)
            if abs(hx_clamped - vx) > 1.5 and _line_hits_mask(comp_body_mask, hx_clamped, hy, vx, hy):
                continue
            if abs(vy_clamped - hy) > 1.5 and _line_hits_mask(comp_body_mask, vx, vy_clamped, vx, hy):
                continue
            if comp_body_mask[iy, ix] > 0:
                continue

            # Find exact local DT peak (centers cleanly on slightly off-center junction dots!)
            px, py, r_peak = _find_local_dt_peak(dt, ix, iy, search_r=max(4, int(round(stroke_w * 1.6))))

            # Measure true bare-wire arm half-widths STRICTLY OUTSIDE any dot
            d_sample = max(9, int(math.ceil(r_peak)) + 5, int(round(max(hs.hw, vs.hw) * 2.2)) + 5)
            h_top, h_bot = _measure_continuous_arm_halfwidths(solid_bin, px, py, True, d_sample, hs.hw)
            v_left, v_right = _measure_continuous_arm_halfwidths(solid_bin, px, py, False, d_sample, vs.hw)
            cap_h = max(hs.hw + 1.5, 5.5)
            cap_v = max(vs.hw + 1.5, 5.5)
            h_top, h_bot = min(h_top, cap_h), min(h_bot, cap_h)
            v_left, v_right = min(v_left, cap_v), min(v_right, cap_v)

            # Check true arms strictly OUTSIDE the dot radius so a big T-junction dot
            # NEVER fakes a 4th arm!
            dot_clear = int(math.ceil(r_peak)) + 2
            arm_s_h = max(4, int(math.ceil(max(v_left, v_right))) + 2, dot_clear)
            arm_e_h = arm_s_h + max(7, int(round(stroke_w * 2.5)))
            arm_s_v = max(4, int(math.ceil(max(h_top, h_bot))) + 2, dot_clear)
            arm_e_v = arm_s_v + max(7, int(round(stroke_w * 2.5)))
            pad_h = max(1, int(math.ceil(max(h_top, h_bot))) + 1)
            pad_v = max(1, int(math.ceil(max(v_left, v_right))) + 1)

            def _has_arm(dx0: int, dx1: int, dy0: int, dy1: int, is_h_arm: bool, arm_dir: int) -> bool:
                xa, xb = max(0, min(w, px + dx0)), max(0, min(w, px + dx1))
                ya, yb = max(0, min(h, py + dy0)), max(0, min(h, py + dy1))
                if xb <= xa or yb <= ya:
                    return False
                roi = solid_bin[ya:yb, xa:xb] > 0
                if is_h_arm:
                    if float(np.mean(np.any(roi, axis=0))) < 0.55:
                        return False
                    # Require ink continuity from the actual intersection ix out to the probe window
                    # so a disconnected text glyph 8px away NEVER fakes a 4th arm on an L-corner!
                    c_pad = max(2, int(math.ceil(hs.hw)) + 1)
                    cy0, cy1 = max(0, iy - c_pad), min(h, iy + c_pad + 1)
                    cx0 = max(0, min(ix, xb - 1)) if arm_dir > 0 else max(0, xa)
                    cx1 = min(w, max(ix + 1, xb)) if arm_dir > 0 else min(w, ix + 1)
                    if cx1 > cx0 and cy1 > cy0:
                        bridge = np.any(solid_bin[cy0:cy1, cx0:cx1] > 0, axis=0)
                        max_z, cur_z = 0, 0
                        for hit in bridge:
                            if not hit:
                                cur_z += 1
                                if cur_z > max_z:
                                    max_z = cur_z
                            else:
                                cur_z = 0
                        if max_z >= 3:
                            return False
                    return True
                else:
                    if float(np.mean(np.any(roi, axis=1))) < 0.55:
                        return False
                    c_pad = max(2, int(math.ceil(vs.hw)) + 1)
                    cx0, cx1 = max(0, ix - c_pad), min(w, ix + c_pad + 1)
                    cy0 = max(0, min(iy, yb - 1)) if arm_dir > 0 else max(0, ya)
                    cy1 = min(h, max(iy + 1, yb)) if arm_dir > 0 else min(h, iy + 1)
                    if cy1 > cy0 and cx1 > cx0:
                        bridge = np.any(solid_bin[cy0:cy1, cx0:cx1] > 0, axis=1)
                        max_z, cur_z = 0, 0
                        for hit in bridge:
                            if not hit:
                                cur_z += 1
                                if cur_z > max_z:
                                    max_z = cur_z
                            else:
                                cur_z = 0
                        if max_z >= 3:
                            return False
                    return True

            arm_l = (hx0 <= ix - arm_s_h - 1) or _has_arm(-arm_e_h, -arm_s_h + 1, -pad_h, pad_h + 1, True, -1)
            arm_r = (hx1 >= ix + arm_s_h + 1) or _has_arm(arm_s_h, arm_e_h + 1, -pad_h, pad_h + 1, True, 1)
            arm_u = (vy0 <= iy - arm_s_v - 1) or _has_arm(-pad_v, pad_v + 1, -arm_e_v, -arm_s_v + 1, False, -1)
            arm_d = (vy1 >= iy + arm_s_v + 1) or _has_arm(-pad_v, pad_v + 1, arm_s_v, arm_e_v + 1, False, 1)
            n_arms = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)

            # A 3-arm T-junction whose missing 4th arm is clipped by the image crop edge
            # cannot be assumed to be a T-junction (it may be a bare 4-way crossing clipped
            # at the frame boundary!) — require dot verification just like a 4-way crossing.
            boundary_clipped_tee = (n_arms == 3) and (
                ((not arm_u) and py <= arm_s_v)
                or ((not arm_d) and py >= h - 1 - arm_s_v)
                or ((not arm_l) and px <= arm_s_h)
                or ((not arm_r) and px >= w - 1 - arm_s_h)
            )

            if n_arms >= 4 or boundary_clipped_tee:
                is_junc, src_tag = _classify_4way_intersection(
                    solid_bin,
                    px,
                    py,
                    r_peak,
                    h_top,
                    h_bot,
                    v_left,
                    v_right,
                    stroke_w,
                    vg_dot_pts,
                    y_juncs,
                    y_cross,
                )
                if is_junc:
                    uf.union(hs.id, vs.id)
                    raw_junctions.append((float(px), float(py), n_arms, hs.id, src_tag))
                else:
                    rx_z = max(int(math.ceil(max(v_left, v_right))) + 2, 3)
                    ry_z = max(int(math.ceil(max(h_top, h_bot))) + 2, 3)
                    crossing_zones.append((ix, iy, rx_z, ry_z))
                    raw_crossings.append((float(ix), float(iy), hs.id, vs.id, src_tag))
            else:
                # Verify continuous ink across any endpoint gap using perpendicular-only
                # padding of each segment's OWN half-width (zero along-axis dilation so a
                # 3px white gap to a nearby text glyph can NEVER falsely pass!), and snap
                # the target perpendicular wire coordinate to its ACTUAL local ink position
                # so a 0.2-degree tilted 600px wire never creates a fake outer empty margin!
                gap_pad_h = max(2, int(math.ceil(hs.hw)) + 1)
                gap_pad_v = max(2, int(math.ceil(vs.hw)) + 1)
                ok_h = True
                gap_h = abs(hx_clamped - vx)
                if gap_h > 1.5:
                    # Snap vx_eff to actual local ink column of vs near hy
                    vx_eff = vx
                    sr_v = max(3, int(math.ceil(vs.hw)) + 2)
                    y_ref = int(round(min(max(hy, vy0), vy1)))
                    row_v = solid_bin[
                        max(0, y_ref - 2) : min(h, y_ref + 3),
                        max(0, ix - sr_v) : min(w, ix + sr_v + 1),
                    ] > 0
                    if row_v.size > 0 and np.any(row_v):
                        xs_ink = np.nonzero(np.any(row_v, axis=0))[0] + max(0, ix - sr_v)
                        # Pick ink column closest to hx_clamped (near edge of vs!)
                        vx_eff = float(xs_ink[int(np.argmin(np.abs(xs_ink - hx_clamped)))])
                    x_lo = max(0, int(round(min(hx_clamped, vx_eff))))
                    x_hi = min(w - 1, int(round(max(hx_clamped, vx_eff))))
                    my_i = int(round(hy))
                    band = solid_bin[
                        max(0, my_i - gap_pad_h) : min(h, my_i + gap_pad_h + 1),
                        x_lo : x_hi + 1,
                    ] > 0
                    col_hits = np.any(band, axis=0) if band.size > 0 else np.zeros(0, dtype=np.bool_)
                    eff_gap_h = abs(hx_clamped - vx_eff)
                    thr_h = 0.65 if eff_gap_h <= 2.5 else 0.68
                    ok_h = (eff_gap_h <= 1.5) or ((col_hits.size > 0) and (float(np.mean(col_hits)) >= thr_h))
                    if ok_h and eff_gap_h > max(2.2, vs.hw + 1.0):
                        max_zero = 0
                        cur_zero = 0
                        for hit in col_hits:
                            if not hit:
                                cur_zero += 1
                                if cur_zero > max_zero:
                                    max_zero = cur_zero
                            else:
                                cur_zero = 0
                        if max_zero >= 3:
                            ok_h = False
                ok_v = True
                gap_v = abs(vy_clamped - hy)
                if gap_v > 1.5:
                    # Snap hy_eff to actual local ink row of hs near vx
                    hy_eff = hy
                    sr_h = max(3, int(math.ceil(hs.hw)) + 2)
                    x_ref = int(round(min(max(vx, hx0), hx1)))
                    col_h = solid_bin[
                        max(0, iy - sr_h) : min(h, iy + sr_h + 1),
                        max(0, x_ref - 2) : min(w, x_ref + 3),
                    ] > 0
                    if col_h.size > 0 and np.any(col_h):
                        ys_ink = np.nonzero(np.any(col_h, axis=1))[0] + max(0, iy - sr_h)
                        hy_eff = float(ys_ink[int(np.argmin(np.abs(ys_ink - vy_clamped)))])
                    y_lo = max(0, int(round(min(vy_clamped, hy_eff))))
                    y_hi = min(h - 1, int(round(max(vy_clamped, hy_eff))))
                    mx_i = int(round(vx))
                    band = solid_bin[
                        y_lo : y_hi + 1,
                        max(0, mx_i - gap_pad_v) : min(w, mx_i + gap_pad_v + 1),
                    ] > 0
                    row_hits = np.any(band, axis=1) if band.size > 0 else np.zeros(0, dtype=np.bool_)
                    eff_gap_v = abs(vy_clamped - hy_eff)
                    thr_v = 0.65 if eff_gap_v <= 2.5 else 0.68
                    ok_v = (eff_gap_v <= 1.5) or ((row_hits.size > 0) and (float(np.mean(row_hits)) >= thr_v))
                    if ok_v and eff_gap_v > max(2.2, hs.hw + 1.0):
                        max_zero = 0
                        cur_zero = 0
                        for hit in row_hits:
                            if not hit:
                                cur_zero += 1
                                if cur_zero > max_zero:
                                    max_zero = cur_zero
                            else:
                                cur_zero = 0
                        if max_zero >= 3:
                            ok_v = False
                if ok_h and ok_v:
                    uf.union(hs.id, vs.id)
                    if n_arms == 3:
                        raw_junctions.append((float(px), float(py), 3, hs.id, "tee"))

    # Step 3d: Build segment-owner image (marking insulated '+' crossing patches as -2)
    seg_owner_img = np.full((h, w), -1, dtype=np.int32)
    for s in trace_segs:
        thick = max(2, int(round(s.hw * 2.0)) + 1)
        cv2.line(
            seg_owner_img,
            (int(round(s.x1)), int(round(s.y1))),
            (int(round(s.x2)), int(round(s.y2))),
            s.id,
            thick,
        )
    for cx_z, cy_z, rx_z, ry_z in crossing_zones:
        seg_owner_img[
            max(0, cy_z - ry_z) : min(h, cy_z + ry_z + 1),
            max(0, cx_z - rx_z) : min(w, cx_z + rx_z + 1),
        ] = -2

    comp_owner_img = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        comp_owner_img[m > 0] = c_idx

    border_px_mask = np.zeros((h, w), dtype=np.uint8)
    for bo, bc, ba, bb in border_tracks:
        if bo == "H":
            cv2.line(border_px_mask, (int(round(ba)), int(round(bc))), (int(round(bb)), int(round(bc))), 255, 5)
        else:
            cv2.line(border_px_mask, (int(round(bc)), int(round(ba))), (int(round(bc)), int(round(bb))), 255, 5)
    if dotted_mask is not None and dotted_mask.shape == border_px_mask.shape:
        border_px_mask = cv2.bitwise_or(border_px_mask, dotted_mask)
    border_px_mask[seg_owner_img >= 0] = 0

    next_node_id = len(trace_segs)
    GND_NODE_ID = next_node_id
    uf.add(GND_NODE_ID)
    next_node_id += 1

    walkable_bin = (wire_only_bin > 0) & (border_px_mask == 0)
    nbrs8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))

    def _bounded_stub_walk(
        seed_pixels: List[Tuple[int, int]],
        src_comp_idx: int,
        max_steps: int = 32,
        max_euclid: float = 30.0,
    ) -> Tuple[Optional[int], List[Tuple[int, int, int, int]], bool]:
        """
        BFS from pin/rim seed pixels along ``walkable_bin``, stopping immediately
        at the first Tier-1 wire segment (never crossing over it or entering a
        crossing zone -2) or adjacent component body.
        """
        if not seed_pixels:
            return None, [], False
        sx0 = sum(p[0] for p in seed_pixels) / float(len(seed_pixels))
        sy0 = sum(p[1] for p in seed_pixels) / float(len(seed_pixels))
        q: deque = deque()
        visited: Set[Tuple[int, int]] = set()
        for px_s, py_s in seed_pixels:
            if 0 <= px_s < w and 0 <= py_s < h and (px_s, py_s) not in visited:
                visited.add((px_s, py_s))
                q.append((px_s, py_s, 0))

        best_seg: Optional[int] = None
        best_seg_dist = 999
        direct_hits: List[Tuple[int, int, int, int]] = []
        hit_gnd = False

        while q:
            x, y, d = q.popleft()
            if best_seg is not None and d > best_seg_dist + 2:
                continue
            if gnd_seed_mask[y, x] > 0:
                hit_gnd = True
            s_id = int(seg_owner_img[y, x])
            if s_id >= 0:
                if d < best_seg_dist:
                    best_seg_dist = d
                    best_seg = s_id
                continue
            if s_id == -2:
                continue
            if d >= max_steps:
                continue

            for dx, dy in nbrs8:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h or (nx, ny) in visited:
                    continue
                oc = int(comp_owner_img[ny, nx])
                if oc >= 0 and oc != src_comp_idx:
                    if d <= 24:
                        eu = math.hypot(nx - sx0, ny - sy0)
                        if d <= 1.85 * eu + 5.0:
                            direct_hits.append((oc, nx, ny, d))
                    continue
                if not walkable_bin[ny, nx]:
                    continue
                if math.hypot(nx - sx0, ny - sy0) > max_euclid:
                    continue
                visited.add((nx, ny))
                q.append((nx, ny, d + 1))

        # Tiny 1-3px scan-gap fallback: if a lead stub ended right beside a Tier-1 wire
        # without touching it directly (e.g. 1-2px scan break at a 45-degree transistor elbow),
        # check strictly outside comp_body_mask & crossing zones (-2) around visited lead pixels.
        if best_seg is None and visited:
            gap_r = 3
            best_gap_d2 = 999
            for vx, vy in visited:
                for dy in range(-gap_r, gap_r + 1):
                    ny = vy + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in range(-gap_r, gap_r + 1):
                        nx = vx + dx
                        if nx < 0 or nx >= w:
                            continue
                        d2 = dx * dx + dy * dy
                        if d2 == 0 or d2 >= best_gap_d2:
                            continue
                        s_id = int(seg_owner_img[ny, nx])
                        if s_id >= 0:
                            # Ensure midpoint does not cross a foreign component or crossing zone
                            mx, my = (vx + nx) // 2, (vy + ny) // 2
                            if comp_body_mask[my, mx] == 0 and int(seg_owner_img[my, mx]) != -2:
                                best_gap_d2 = d2
                                best_seg = s_id

        return best_seg, direct_hits, hit_gnd

    # Unify all valid ground symbols onto GND_NODE_ID
    for g in valid_gnds:
        port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
        if port is None and g.ports:
            port = g.ports[0]
        tx = int(round(float(port["x"]))) if port else int(round(g.cx))
        ty = int(round(float(port["y"]))) if port else g.bbox[1]
        r_g = max(5, int(round(stroke_w * 2.2)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        ys_g, xs_g = np.nonzero(walkable_bin[y0_g:y1_g, x0_g:x1_g])
        seeds = [(int(x + x0_g), int(y + y0_g)) for y, x in zip(ys_g, xs_g)]
        seg_id, _, _ = _bounded_stub_walk(seeds, -1, max_steps=24, max_euclid=24.0)
        if seg_id is not None:
            uf.union(GND_NODE_ID, seg_id)

    # Step 3e: Directed Pin-Keypoint Probes + Perimeter Rim Walks
    # raw_touches[comp_idx] = list of (x, y, node_id, port_name, side, dist, from_kp)
    raw_touches: Dict[int, List[Tuple[float, float, int, Optional[str], Optional[str], int, bool]]] = defaultdict(list)
    direct_bridge_records: List[
        Tuple[int, float, float, Optional[str], Optional[str], bool, int, float, float, int]
    ] = []

    k5 = np.ones((5, 5), dtype=np.uint8)
    k9 = np.ones((9, 9), dtype=np.uint8)
    dir_vecs = {"L": (-1.0, 0.0), "R": (1.0, 0.0), "T": (0.0, -1.0), "B": (0.0, 1.0)}

    for c_idx, el in enumerate(comp_elements):
        bx, by, bw, bh = el.bbox
        is_2pin = c_idx in two_pin_is_horiz
        el_is_horiz = two_pin_is_horiz.get(c_idx, False)

        # Pass 1: Directed keypoint / explicit port probes
        kp_hit_pts: List[Tuple[float, float]] = []
        for port in el.ports:
            if "x" not in port or "y" not in port:
                continue
            px_f = float(port["x"])
            py_f = float(port["y"])
            pname = port.get("name")
            pside = port.get("side")
            is_vis = port.get("source") == "vision"

            # Compute outward unit vector from component center through pin
            dx_o = px_f - el.cx
            dy_o = py_f - el.cy
            dlen = math.hypot(dx_o, dy_o)
            if dlen >= 2.0:
                ox, oy = dx_o / dlen, dy_o / dlen
            elif pside in dir_vecs:
                ox, oy = dir_vecs[pside]
            else:
                ox, oy = 0.0, -1.0

            # Sample a tight directed band stepping outward along the lead from (px_f, py_f).
            # For transistors, vision keypoints (B/C/E) often sit deep inside the masked circle/oval
            # body, so extend max_step_out cleanly past the bbox perimeter along (ox, oy)!
            seeds: List[Tuple[int, int]] = []
            is_transistor = el.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
            base_step_out = max(16 if is_transistor else 10, int(round(stroke_w * (5.0 if is_transistor else 3.5))))
            if is_transistor:
                dist_to_edge = 0.0
                if abs(ox) > 1e-4:
                    tx_edge = ((bx + bw) - px_f) / ox if ox > 0 else (bx - px_f) / ox
                    if tx_edge > 0:
                        dist_to_edge = tx_edge if dist_to_edge == 0.0 else min(dist_to_edge, tx_edge)
                if abs(oy) > 1e-4:
                    ty_edge = ((by + bh) - py_f) / oy if oy > 0 else (by - py_f) / oy
                    if ty_edge > 0:
                        dist_to_edge = ty_edge if dist_to_edge == 0.0 else min(dist_to_edge, ty_edge)
                max_step_out = max(
                    base_step_out,
                    min(int(round(max(bw, bh) * 0.75)), int(math.ceil(dist_to_edge)) + max(12, int(round(stroke_w * 3.5)))),
                )
            else:
                max_step_out = base_step_out
            perp_half = max(4 if is_transistor else 3, int(round(stroke_w * (1.5 if is_transistor else 1.1))))
            seen_s: Set[Tuple[int, int]] = set()
            for step in range(-2, max_step_out + 1):
                cx_s = px_f + ox * step
                cy_s = py_f + oy * step
                for off in range(-perp_half, perp_half + 1):
                    sx_i = int(round(cx_s - oy * off))
                    sy_i = int(round(cy_s + ox * off))
                    if 0 <= sx_i < w and 0 <= sy_i < h and (sx_i, sy_i) not in seen_s:
                        if walkable_bin[sy_i, sx_i] and comp_owner_img[sy_i, sx_i] != c_idx:
                            seen_s.add((sx_i, sy_i))
                            seeds.append((sx_i, sy_i))
                # Stop extending probe ray once we already captured clear lead ink outside the body
                if len(seeds) >= 4 and step >= 2:
                    break

            if not seeds:
                continue
            seg_id, direct_hits, hit_gnd = _bounded_stub_walk(seeds, c_idx)
            if seg_id is not None:
                if hit_gnd:
                    uf.union(GND_NODE_ID, seg_id)
                raw_touches[c_idx].append((px_f, py_f, seg_id, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f))
            elif hit_gnd:
                raw_touches[c_idx].append((px_f, py_f, GND_NODE_ID, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f))
            elif direct_hits:
                direct_hits.sort(key=lambda t: t[3])
                oc, ox_h, oy_h, d_st = direct_hits[0]
                direct_bridge_records.append(
                    (c_idx, px_f, py_f, pname, pside, is_vis, oc, float(ox_h), float(oy_h), d_st)
                )
                kp_hit_pts.append((px_f, py_f))

        # Pass 2: Full perimeter rim walk (ALWAYS for opamps/ICs/transformers with >3 pins,
        #         and as fallback/supplement whenever a component lacks full distinct-net pin coverage)
        kp_distinct_roots = {uf.find(t[2]) for t in raw_touches.get(c_idx, [])}
        expected_min_pins = 2 if is_2pin else 3
        need_rim = (
            el.comp_type in ("opamp", "opamp2", "ic", "transformer")
            or len(kp_hit_pts) < max(expected_min_pins, len(el.ports))
            or len(kp_distinct_roots) < expected_min_pins
        )
        if not need_rim:
            continue

        pad_roi = 18 if el.comp_type == "ic" else 8
        rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
        rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
        sub_m = el_masks[c_idx][ry0:ry1, rx0:rx1]
        rim_mask = (cv2.dilate(sub_m, k5) > 0) & (sub_m == 0)
        rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
        if not np.any(rim_ink):
            rim_mask = (cv2.dilate(sub_m, k9) > 0) & (sub_m == 0)
            rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
        if not np.any(rim_ink):
            continue

        n_b, b_lbls, _, b_cents = cv2.connectedComponentsWithStats(
            rim_ink.astype(np.uint8), connectivity=8
        )
        for bi in range(1, n_b):
            ys_b, xs_b = np.nonzero(b_lbls == bi)
            if ys_b.size == 0:
                continue
            rim_x = float(b_cents[bi][0]) + rx0
            rim_y = float(b_cents[bi][1]) + ry0

            # Skip rim cluster if a directed keypoint probe already traced right here
            if any(math.hypot(rim_x - kx, rim_y - ky) <= max(7.0, stroke_w * 2.5) for kx, ky in kp_hit_pts):
                continue

            # For 2-pin components, ignore non-lead side grazing unless it is clearly near an axial end
            if is_2pin:
                if el_is_horiz:
                    in_middle_x = (bx + bw * 0.22) < rim_x < (bx + bw * 0.78)
                    far_y = abs(rim_y - el.cy) > max(4.0, bh * 0.42)
                    if in_middle_x and far_y:
                        continue
                else:
                    in_middle_y = (by + bh * 0.22) < rim_y < (by + bh * 0.78)
                    far_x = abs(rim_x - el.cx) > max(4.0, bw * 0.42)
                    if in_middle_y and far_x:
                        continue

            seeds = [(int(x + rx0), int(y + ry0)) for y, x in zip(ys_b, xs_b)]
            seg_id, direct_hits, hit_gnd = _bounded_stub_walk(seeds, c_idx)
            if seg_id is not None:
                if hit_gnd:
                    uf.union(GND_NODE_ID, seg_id)
                raw_touches[c_idx].append((rim_x, rim_y, seg_id, None, None, 1, False))
            elif hit_gnd:
                raw_touches[c_idx].append((rim_x, rim_y, GND_NODE_ID, None, None, 1, False))
            elif direct_hits:
                direct_hits.sort(key=lambda t: t[3])
                oc, ox_h, oy_h, d_st = direct_hits[0]
                direct_bridge_records.append(
                    (c_idx, rim_x, rim_y, None, None, False, oc, float(ox_h), float(oy_h), d_st)
                )

    # Materialize direct component-to-component short bridges as shared Union-Find nodes
    for c_a, ax, ay, pname_a, pside_a, is_vis_a, c_b, bx_p, by_p, d_st in direct_bridge_records:
        existing_node: Optional[int] = None
        for tx, ty, nid, _, _, _, _ in raw_touches[c_a]:
            if math.hypot(tx - ax, ty - ay) <= 12.0:
                existing_node = nid
                break
        if existing_node is None:
            for tx, ty, nid, _, _, _, _ in raw_touches[c_b]:
                if math.hypot(tx - bx_p, ty - by_p) <= 12.0:
                    existing_node = nid
                    break
        if existing_node is None:
            existing_node = next_node_id
            uf.add(existing_node)
            next_node_id += 1
        raw_touches[c_a].append((ax, ay, existing_node, pname_a, pside_a, d_st, is_vis_a))
        raw_touches[c_b].append((bx_p, by_p, existing_node, None, None, d_st, False))

    # Step 3e-2: Pass-2 targeted disconnected-wire & unconnected-pin repair
    repair_stats: Dict[str, int] = {}
    if trace_segs or comp_elements:
        repair_res = repair_disconnected_wires_and_pins(
            trace_segs,
            comp_elements,
            raw_touches,
            gray=gray,
            binary=solid_bin,
            dotted_mask=dotted_mask,
            comp_body_mask=comp_body_mask,
            el_masks=el_masks,
            ocr_tokens=ocr_tokens,
            external_ports=external_ports,
            seg_net_map={s.id: uf.find(s.id) for s in trace_segs},
            stroke_w=stroke_w,
        )
        repair_stats = dict(repair_res.stats or {})
        repaired_idx_to_sid: Dict[int, int] = {}
        for r_idx, rseg in enumerate(repair_res.added_segments):
            new_sid = next_node_id
            next_node_id += 1
            uf.add(new_sid)
            trace_segs.append(
                TraceSegment(
                    id=new_sid,
                    orient=rseg.orient,
                    x1=float(rseg.x1),
                    y1=float(rseg.y1),
                    x2=float(rseg.x2),
                    y2=float(rseg.y2),
                    hw=max(0.5, float(rseg.hw)),
                )
            )
            repaired_idx_to_sid[r_idx] = new_sid
            for conn_sid in rseg.connects_seg_ids:
                if conn_sid in uf.parent:
                    uf.union(new_sid, conn_sid)
        for sid_a, sid_b in repair_res.segment_unions:
            if sid_a in uf.parent and sid_b in uf.parent:
                uf.union(sid_a, sid_b)
        for link in repair_res.reconnected_pin_links:
            target_nid: Optional[int] = None
            if link.seg_id is not None and link.seg_id in uf.parent:
                target_nid = int(link.seg_id)
            elif link.repaired_seg_idx is not None and link.repaired_seg_idx in repaired_idx_to_sid:
                target_nid = repaired_idx_to_sid[link.repaired_seg_idx]
            if target_nid is not None:
                raw_touches[link.comp_idx].append(
                    (
                        float(link.x),
                        float(link.y),
                        target_nid,
                        link.port_name,
                        link.side,
                        int(link.dist),
                        bool(link.from_keypoint),
                    )
                )

    # Step 3f: Attach OCR net flags (unifying ONLY global power/ground rail names!)
    flag_to_root: Dict[int, int] = {}
    global_name_to_node: Dict[str, int] = {"0": GND_NODE_ID}
    flags_list = net_flags or []
    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_global = _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
        best_sid: Optional[int] = None
        best_d = 42.0
        for s in trace_segs:
            if s.orient == "H":
                px_c = min(max(fx, min(s.x1, s.x2)), max(s.x1, s.x2))
                d = math.hypot(fx - px_c, fy - s.y1)
            else:
                py_c = min(max(fy, min(s.y1, s.y2)), max(s.y1, s.y2))
                d = math.hypot(fx - s.x1, fy - py_c)
            if d < best_d:
                best_d = d
                best_sid = s.id
        if best_sid is not None:
            if is_global:
                gkey = "0" if fname == "0" else fname.upper()
                if gkey in global_name_to_node:
                    uf.union(global_name_to_node[gkey], best_sid)
                else:
                    global_name_to_node[gkey] = best_sid
            flag_to_root[nf_idx] = best_sid

    # Step 4: Resolve canonical traced net IDs & assign clean deterministic net names
    gnd_root = uf.find(GND_NODE_ID)
    root_to_name: Dict[int, str] = {gnd_root: "0"}
    used_net_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_global_rail_flag_name(fname, bool(nf.get("is_ground"))):
            if fname not in used_net_names:
                root_to_name[r] = fname
                used_net_names.add(fname)

    non_global_counts: Dict[str, int] = defaultdict(int)
    for nf in flags_list:
        fn = str(nf["name"]).strip()
        if not _is_global_rail_flag_name(fn, bool(nf.get("is_ground"))):
            non_global_counts[fn.upper()] += 1
    for nf_idx, nf in enumerate(flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = str(nf["name"]).strip()
        if (
            r not in root_to_name
            and not _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
            and non_global_counts[fname.upper()] == 1
            and fname not in used_net_names
            and not re.fullmatch(r"\d+(?:\.\d+)?V", fname.upper())
        ):
            root_to_name[r] = fname
            used_net_names.add(fname)

    all_roots_pos: Dict[int, Tuple[float, float]] = {}
    for s in trace_segs:
        r = uf.find(s.id)
        pt = (min(s.y1, s.y2), min(s.x1, s.x2))
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt
    for c_idx, tlist in raw_touches.items():
        for rx, ry, nid, _, _, _, _ in tlist:
            r = uf.find(nid)
            pt = (ry, rx)
            if r not in all_roots_pos or pt < all_roots_pos[r]:
                all_roots_pos[r] = pt

    auto_n = 1
    for r in sorted(all_roots_pos.keys(), key=lambda k: all_roots_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_net_names:
                auto_n += 1
            name = f"N{auto_n:03d}"
            root_to_name[r] = name
            used_net_names.add(name)

    for s in trace_segs:
        s.net_name = root_to_name[uf.find(s.id)]

    # Deduplicate & annotate junctions and crossings
    traced_junctions: List[TracedJunction] = []
    for jx, jy, deg, sid, src in raw_junctions:
        if any(math.hypot(jx - tj.x, jy - tj.y) <= 8.0 for tj in traced_junctions):
            continue
        traced_junctions.append(
            TracedJunction(x=jx, y=jy, degree=deg, net_name=root_to_name[uf.find(sid)], source=src)
        )

    traced_crossings: List[TracedCrossing] = []
    for cx_p, cy_p, hsid, vsid, src in raw_crossings:
        if any(math.hypot(cx_p - tc.x, cy_p - tc.y) <= 8.0 for tc in traced_crossings):
            continue
        traced_crossings.append(
            TracedCrossing(
                x=cx_p,
                y=cy_p,
                h_net=root_to_name[uf.find(hsid)],
                v_net=root_to_name[uf.find(vsid)],
                source=src,
            )
        )

    comp_touches: Dict[int, List[PinTouch]] = {}
    net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    element_pin_nets: Dict[str, Dict[str, str]] = {}

    for c_idx, el in enumerate(comp_elements):
        tlist: List[PinTouch] = []
        pdict: Dict[str, str] = {}
        for rx, ry, nid, pname, pside, dist, from_kp in raw_touches.get(c_idx, []):
            tnet = root_to_name[uf.find(nid)]
            tlist.append(
                PinTouch(
                    x=rx,
                    y=ry,
                    net_name=tnet,
                    port_name=pname,
                    side=pside,
                    dist=dist,
                    from_keypoint=from_kp,
                )
            )
            net_to_comp_indices[tnet].add(c_idx)
            if pname:
                pdict[pname] = tnet
        comp_touches[c_idx] = tlist
        element_pin_nets[el.id] = pdict

    flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(sid)] for nf_idx, sid in flag_to_root.items()
    }

    return GraphTraceResult(
        element_pin_nets=element_pin_nets,
        comp_touches=comp_touches,
        traced_segments=trace_segs,
        traced_junctions=traced_junctions,
        traced_crossings=traced_crossings,
        valid_gnd_elements=valid_gnds,
        comp_elements=comp_elements,
        flag_to_net=flag_to_net,
        crossing_zones=crossing_zones,
        net_to_comp_indices=dict(net_to_comp_indices),
        two_pin_is_horiz=two_pin_is_horiz,
        repair_stats=repair_stats,
        dotted_counts=dotted_counts,
    )


# ---------------------------------------------------------------------------
# Public API 2: Grid-Aligned Multi-Pin IC Geometry & Topology-Preserving Projection
# ---------------------------------------------------------------------------

def _spread_edge_coords_on_grid(
    targets: Sequence[int],
    lo: int,
    hi: int,
    *,
    min_step: int = 16,
    margin: int = 16,
) -> Tuple[List[int], int, int]:
    """
    Project sorted 1D target coordinates onto the 16-unit schematic grid within
    `[lo + margin, hi - margin]` guaranteeing adjacent separation `>= min_step`
    with minimum displacement (Pool Adjacent Violators isotonic projection).
    Gently expands `[lo, hi]` on the 16-unit grid ONLY if needed to fit all pins.
    """
    n = len(targets)
    if n == 0:
        return [], lo, hi

    req_span = (n - 1) * min_step + 2 * margin
    if (hi - lo) < req_span:
        deficit = req_span - (hi - lo)
        left_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
        right_add = int(math.ceil(max(0, deficit - left_add) / 16.0)) * 16
        if left_add + right_add < deficit:
            right_add += 16
        lo -= left_add
        hi += right_add

    slot_lo = lo + margin
    slot_hi = hi - margin

    # PAV isotonic projection on u[i] = targets[i] - i * min_step
    blocks: List[List[float]] = []  # [start_idx, end_idx, sum_u, count]
    for i, t in enumerate(targets):
        u = float(t - i * min_step)
        blocks.append([float(i), float(i), u, 1.0])
        while len(blocks) >= 2 and (blocks[-2][2] / blocks[-2][3]) > (blocks[-1][2] / blocks[-1][3]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[1] = b2[1]
            b1[2] += b2[2]
            b1[3] += b2[3]

    pos: List[int] = [0] * n
    for b in blocks:
        mean_u = b[2] / b[3]
        for idx in range(int(b[0]), int(b[1]) + 1):
            val = snap_to_grid(mean_u + idx * min_step)
            pos[idx] = max(slot_lo, min(slot_hi, val))

    # Strict feasibility guarantee on exact 16-unit grid
    pos[0] = max(slot_lo, min(slot_hi, pos[0]))
    for i in range(1, n):
        if pos[i] < pos[i - 1] + min_step:
            pos[i] = pos[i - 1] + min_step
    if pos[-1] > slot_hi:
        pos[-1] = slot_hi
        for i in range(n - 2, -1, -1):
            if pos[i] > pos[i + 1] - min_step:
                pos[i] = pos[i + 1] - min_step
    return pos, lo, hi


def _build_grid_aligned_ic_geometry(
    el: DetectedElement,
    comp: ComponentModel,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> bool:
    """
    Build exact 16-unit schematic-grid `custom_bbox` and `custom_pins` on `comp`
    for every multi-pin `ic` (and multi-pin hybrid `opamp`/`opamp2` with `>= 4`
    extracted `ic_pins`, e.g. 7-pin TA7136P, 8-pin RC4558P-L, 15-pin IG02950,
    9-pin IG02980, 14/16/18/20-pin DIP/SIP ICs).

    Projects `el.bbox` and every extracted `ic_pin` through `px_to_sch`,
    enforces collision-free minimum edge spacing (`>= 16` or `32` units) while
    keeping pins aligned with their real incoming wires, centers `(comp.x, comp.y)`
    on the 16-unit grid with `comp.rotation = "R0"`, and returns True if populated.
    """
    ic_pins = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []
    if comp.type == "ic":
        if not ic_pins:
            return False
    elif comp.type in ("opamp", "opamp2"):
        if len(ic_pins) < 4:
            return False
    else:
        return False

    bx, by, bw, bh = el.bbox
    wx0, wy0 = px_to_sch(float(bx), float(by))
    wx1, wy1 = px_to_sch(float(bx + bw), float(by + bh))
    if wx1 < wx0:
        wx0, wx1 = wx1, wx0
    if wy1 < wy0:
        wy0, wy1 = wy1, wy0

    by_side: Dict[str, List[Dict[str, Any]]] = {"T": [], "B": [], "L": [], "R": []}
    for idx, ip in enumerate(ic_pins, start=1):
        px_img = float(ip.get("x", el.cx))
        py_img = float(ip.get("y", el.cy))
        rx, ry = px_to_sch(px_img, py_img)
        side = str(ip.get("side") or "").upper()
        if side not in ("T", "B", "L", "R"):
            dists = {
                "T": abs(py_img - by),
                "B": abs(py_img - (by + bh)),
                "L": abs(px_img - bx),
                "R": abs(px_img - (bx + bw)),
            }
            side = min(dists, key=dists.get)  # type: ignore[arg-type]
        raw_pin = str(ip.get("pin", "")).strip()
        if not raw_pin:
            raw_pin = str(idx)
        order = int(raw_pin) if raw_pin.isdigit() else (1000 + idx)
        by_side[side].append({
            "name": raw_pin,
            "order": order,
            "raw_x": rx,
            "raw_y": ry,
            "side": side,
            "connected": bool(ip.get("connected", True)),
        })

    # For multi-pin triangular/hybrid op-amps, tighten empty corners outside sloped
    # triangle edges onto the outermost pin coords so neighboring resistors never collide.
    if comp.type in ("opamp", "opamp2"):
        if by_side["T"]:
            wy0 = max(wy0, min(p["raw_y"] for p in by_side["T"]))
        if by_side["B"]:
            wy1 = min(wy1, max(p["raw_y"] for p in by_side["B"]))
        if by_side["L"]:
            wx0 = max(wx0, min(p["raw_x"] for p in by_side["L"]))
        if by_side["R"]:
            wx1 = min(wx1, max(p["raw_x"] for p in by_side["R"]))
        if wx1 < wx0:
            wx0, wx1 = wx1, wx0
        if wy1 < wy0:
            wy0, wy1 = wy1, wy0

    # Ensure minimum clean package size (64x64 = 4x4 grid cells)
    if (wx1 - wx0) < 64:
        pad = snap_to_grid((64 - (wx1 - wx0)) * 0.5)
        wx0 -= pad
        wx1 = wx0 + max(64, (wx1 - wx0) + pad)
    if (wy1 - wy0) < 64:
        pad = snap_to_grid((64 - (wy1 - wy0)) * 0.5)
        wy0 -= pad
        wy1 = wy0 + max(64, (wy1 - wy0) + pad)

    def _choose_edge_step(side_a: List[Dict[str, Any]], side_b: List[Dict[str, Any]], axis_key: str, span: int) -> int:
        max_n = max(len(side_a), len(side_b))
        if max_n < 2:
            return 16
        if span < (max_n - 1) * 32 + 32:
            return 16
        raw_gaps: List[int] = []
        for grp in (side_a, side_b):
            if len(grp) >= 2:
                vals = sorted(p[axis_key] for p in grp)
                raw_gaps.extend(vals[i + 1] - vals[i] for i in range(len(vals) - 1))
        if raw_gaps and float(np.median(raw_gaps)) >= 28.0:
            return 32
        return 16

    step_h = _choose_edge_step(by_side["T"], by_side["B"], "raw_x", wx1 - wx0)
    step_v = _choose_edge_step(by_side["L"], by_side["R"], "raw_y", wy1 - wy0)

    # Pre-widen [wx0, wx1] / [wy0, wy1] once so opposite sides share identical edge bounds
    max_n_h = max(len(by_side["T"]), len(by_side["B"]), 0)
    if max_n_h >= 1:
        req_w = max(64, (max_n_h - 1) * step_h + 32)
        if (wx1 - wx0) < req_w:
            deficit = req_w - (wx1 - wx0)
            left_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
            right_add = int(math.ceil(max(0, deficit - left_add) / 16.0)) * 16
            wx0 -= left_add
            wx1 += right_add

    max_n_v = max(len(by_side["L"]), len(by_side["R"]), 0)
    if max_n_v >= 1:
        req_h = max(64, (max_n_v - 1) * step_v + 32)
        if (wy1 - wy0) < req_h:
            deficit = req_h - (wy1 - wy0)
            top_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
            bot_add = int(math.ceil(max(0, deficit - top_add) / 16.0)) * 16
            wy0 -= top_add
            wy1 += bot_add

    placed_world: List[Dict[str, Any]] = []
    for side in ("T", "B"):
        grp = sorted(by_side[side], key=lambda p: (p["raw_x"], p["order"], p["name"]))
        if not grp:
            continue
        xs_placed, wx0, wx1 = _spread_edge_coords_on_grid(
            [p["raw_x"] for p in grp], wx0, wx1, min_step=step_h, margin=16
        )
        ey = wy0 if side == "T" else wy1
        for p, gx in zip(grp, xs_placed):
            placed_world.append({**p, "wx": gx, "wy": ey})

    for side in ("L", "R"):
        grp = sorted(by_side[side], key=lambda p: (p["raw_y"], p["order"], p["name"]))
        if not grp:
            continue
        ys_placed, wy0, wy1 = _spread_edge_coords_on_grid(
            [p["raw_y"] for p in grp], wy0, wy1, min_step=step_v, margin=16
        )
        ex = wx0 if side == "L" else wx1
        for p, gy in zip(grp, ys_placed):
            placed_world.append({**p, "wx": ex, "wy": gy})

    if not placed_world:
        return False

    # Re-align T/B pins' Y and L/R pins' X in case an orthogonal pass expanded the box
    for p in placed_world:
        if p["side"] == "T":
            p["wy"] = wy0
        elif p["side"] == "B":
            p["wy"] = wy1
        elif p["side"] == "L":
            p["wx"] = wx0
        elif p["side"] == "R":
            p["wx"] = wx1

    cx_sch = snap_to_grid(0.5 * (wx0 + wx1))
    cy_sch = snap_to_grid(0.5 * (wy0 + wy1))

    # Deduplicate names cleanly and emit sorted by pin order
    placed_world.sort(key=lambda p: (int(p["order"]), str(p["name"])))
    seen_names: Set[str] = set()
    custom_pins: List[Dict[str, Any]] = []
    for seq_idx, p in enumerate(placed_world, start=1):
        nm = str(p["name"])
        if nm in seen_names:
            suffix = 2
            while f"{nm}_{suffix}" in seen_names:
                suffix += 1
            nm = f"{nm}_{suffix}"
        seen_names.add(nm)
        order_val = int(p["order"]) if int(p["order"]) < 1000 else seq_idx
        custom_pins.append({
            "name": nm,
            "dx": int(p["wx"] - cx_sch),
            "dy": int(p["wy"] - cy_sch),
            "order": order_val,
            "side": str(p["side"]),
            "connected": bool(p["connected"]),
        })

    comp.x = int(cx_sch)
    comp.y = int(cy_sch)
    comp.rotation = "R0"
    comp.custom_bbox = [int(wx0 - cx_sch), int(wy0 - cy_sch), int(wx1 - cx_sch), int(wy1 - cy_sch)]
    comp.custom_pins = custom_pins
    return True


def _get_ic_world_boxes(components: Sequence[ComponentModel]) -> List[Tuple[int, int, int, int]]:
    """Return world `(ix0, iy0, ix1, iy1)` schematic boxes for every component with `custom_bbox`."""
    boxes: List[Tuple[int, int, int, int]] = []
    for comp in components:
        cb = getattr(comp, "custom_bbox", None)
        if not cb or len(cb) != 4:
            continue
        bx0, by0, bx1, by1 = int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3])
        corners = [
            transform_point(bx0, by0, comp.rotation),
            transform_point(bx1, by0, comp.rotation),
            transform_point(bx0, by1, comp.rotation),
            transform_point(bx1, by1, comp.rotation),
        ]
        xs = [int(comp.x) + c[0] for c in corners]
        ys = [int(comp.y) + c[1] for c in corners]
        ix0, ix1 = min(xs), max(xs)
        iy0, iy1 = min(ys), max(ys)
        if ix1 > ix0 and iy1 > iy0:
            boxes.append((ix0, iy0, ix1, iy1))
    return boxes


def _seg_hits_ic_interior(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[int, int, int, int]],
) -> bool:
    """Return True if an orthogonal wire segment enters the strict interior of any IC body box."""
    if not ic_boxes:
        return False
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        for ix0, iy0, ix1, iy1 in ic_boxes:
            if iy0 < y1 < iy1 and lo < ix1 and hi > ix0:
                return True
    elif x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        for ix0, iy0, ix1, iy1 in ic_boxes:
            if ix0 < x1 < ix1 and lo < iy1 and hi > iy0:
                return True
    return False


def _clip_seg_outside_ic_boxes(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[int, int, int, int]],
) -> List[Tuple[int, int, int, int]]:
    """
    Clip an orthogonal wire segment against the strict interiors of all `ic_boxes`
    so wires terminate cleanly ON the IC package perimeter (right on its pins!)
    and NEVER cross through an IC body interior.
    """
    if not ic_boxes:
        return [(x1, y1, x2, y2)]
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        pieces: List[Tuple[int, int]] = [(lo, hi)]
        for ix0, iy0, ix1, iy1 in ic_boxes:
            if not (iy0 < y1 < iy1):
                continue
            nxt: List[Tuple[int, int]] = []
            for a, b in pieces:
                if b <= ix0 or a >= ix1:
                    nxt.append((a, b))
                else:
                    if a < ix0:
                        nxt.append((a, ix0))
                    if b > ix1:
                        nxt.append((ix1, b))
            pieces = nxt
            if not pieces:
                break
        return [(a, y1, b, y1) for a, b in pieces if b > a]
    if x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        pieces = [(lo, hi)]
        for ix0, iy0, ix1, iy1 in ic_boxes:
            if not (ix0 < x1 < ix1):
                continue
            nxt = []
            for a, b in pieces:
                if b <= iy0 or a >= iy1:
                    nxt.append((a, b))
                else:
                    if a < iy0:
                        nxt.append((a, iy0))
                    if b > iy1:
                        nxt.append((iy1, b))
            pieces = nxt
            if not pieces:
                break
        return [(x1, a, x1, b) for a, b in pieces if b > a]
    return [(x1, y1, x2, y2)]


def _assign_touches_to_world_pins(
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    net_to_comp_set: Dict[str, Set[int]],
    phys_is_horiz: Optional[bool] = None,
    traced_segments: Optional[Sequence[TraceSegment]] = None,
) -> Dict[str, str]:
    """
    Map traced image touches for component ``el`` onto exact LTspice world pins,
    honoring dynamic `custom_pins` 1-to-1 pin correspondence first, vision pose
    pin names next, and falling back to axial/spatial assignment.
    """
    if not wpins:
        return {}

    # 0. First-class multi-pin IC / hybrid op-amp path (`comp.custom_pins` present):
    #    Match every connected numbered pin 1-to-1 (allowing multiple IC pins to share
    #    the same net, e.g. GND/VCC/shorted pins) while leaving intentional NC pins unassigned!
    if getattr(comp, "custom_pins", None):
        pin_assign_ic: Dict[str, str] = {}
        ic_pins_meta = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []
        ic_pin_by_name: Dict[str, Dict[str, Any]] = {
            str(ip.get("pin", "")).strip(): ip for ip in ic_pins_meta if str(ip.get("pin", "")).strip()
        }
        by_port_name: Dict[str, List[PinTouch]] = defaultdict(list)
        for t in touches:
            if t.port_name:
                raw_pn = str(t.port_name).strip()
                norm_pn = raw_pn[3:] if raw_pn.lower().startswith("pin") else raw_pn
                by_port_name[norm_pn].append(t)
                by_port_name[raw_pn].append(t)

        def _pt_seg_dist(px_f: float, py_f: float, seg: TraceSegment) -> float:
            dx = seg.x2 - seg.x1
            dy = seg.y2 - seg.y1
            l2 = dx * dx + dy * dy
            if l2 < 1e-6:
                return math.hypot(px_f - seg.x1, py_f - seg.y1)
            t_param = max(0.0, min(1.0, ((px_f - seg.x1) * dx + (py_f - seg.y1) * dy) / l2))
            return math.hypot(px_f - (seg.x1 + t_param * dx), py_f - (seg.y1 + t_param * dy))

        for wp in wpins:
            if wp.get("connected") is False:
                continue
            pname = str(wp["name"])
            named_hits = by_port_name.get(pname)
            if named_hits:
                best_t = min(named_hits, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
                pin_assign_ic[pname] = best_t.net_name
                continue
            ip = ic_pin_by_name.get(pname)
            if ip is not None:
                ix, iy = float(ip.get("x", el.cx)), float(ip.get("y", el.cy))
                if touches:
                    best_t = min(touches, key=lambda t: math.hypot(t.x - ix, t.y - iy))
                    if math.hypot(best_t.x - ix, best_t.y - iy) <= 28.0:
                        pin_assign_ic[pname] = best_t.net_name
                        continue
                if traced_segments:
                    best_s = None
                    best_d = 22.0
                    for seg in traced_segments:
                        if not seg.net_name:
                            continue
                        d = _pt_seg_dist(ix, iy, seg)
                        if d < best_d:
                            best_d = d
                            best_s = seg
                    if best_s is not None:
                        pin_assign_ic[pname] = best_s.net_name
                        continue
            elif touches:
                # Synthetic/manual custom_pins without image-space annotations["ic_pins"]
                wx_p, wy_p = float(wp["x"]), float(wp["y"])
                best_t = min(touches, key=lambda t: math.hypot(t.x - wx_p, t.y - wy_p))
                if math.hypot(best_t.x - wx_p, best_t.y - wy_p) <= 32.0:
                    pin_assign_ic[pname] = best_t.net_name
        return pin_assign_ic

    if not touches:
        return {}

    pin_assign: Dict[str, str] = {}
    valid_pin_names = {wp["name"] for wp in wpins}
    name_map = _VISION_PIN_TO_LTSPICE.get(comp.type, {})

    # 1. Direct named pin assignment from vision pose keypoints (exact B/C/E, G/D/S, A/K, +/-)
    #    For multi-pin opamps/ICs, avoid burning two pins on the same net if distinct perimeter nets exist.
    #    For 3+ pin components (e.g. transistors in dashed dual packages), never lock a pin to a
    #    0-neighbor dead-end fragment when >= len(wpins) real connected nets are already touching!
    connected_touch_nets: Set[str] = {
        t.net_name
        for t in touches
        if t.net_name == "0" or len(net_to_comp_set.get(t.net_name, set()) - {c_idx}) > 0
    }
    used_kp_nets: Set[str] = set()
    for t in touches:
        if t.from_keypoint and t.port_name:
            lt_name = name_map.get(t.port_name, t.port_name)
            if lt_name in valid_pin_names and lt_name not in pin_assign:
                if comp.type in ("opamp", "opamp2", "ic") and t.net_name in used_kp_nets:
                    continue
                if (
                    len(wpins) >= 3
                    and len(connected_touch_nets) >= len(wpins)
                    and t.net_name not in connected_touch_nets
                ):
                    continue
                pin_assign[lt_name] = t.net_name
                used_kp_nets.add(t.net_name)

    # If all pins were cleanly assigned from vision keypoints (and no false self-short on 2-pin
    # when 2 distinct nets are actually touching!), return immediately
    if len(pin_assign) == len(wpins):
        if len(wpins) == 2:
            distinct_all = list(dict.fromkeys(t.net_name for t in touches))
            if len(set(pin_assign.values())) == 1 and len(distinct_all) >= 2:
                # Re-resolve axially below to avoid accidental self-short
                pin_assign.clear()
            else:
                return pin_assign
        else:
            return pin_assign

    if len(wpins) == 1:
        ordered = sorted(touches, key=lambda t: (-len(net_to_comp_set.get(t.net_name, set())), t.dist))
        pin_assign[wpins[0]["name"]] = ordered[0].net_name
        return pin_assign

    if len(wpins) == 2:
        p0, p1 = wpins[0], wpins[1]
        if phys_is_horiz is not None:
            # Trust physical wire-entry axis over noisy YOLO cap/polcap rotation!
            ux, uy = (1.0, 0.0) if phys_is_horiz else (0.0, 1.0)
        else:
            ux = float(p1["x"] - p0["x"])
            uy = float(p1["y"] - p0["y"])
            ulen = math.hypot(ux, uy) or 1.0
            ux, uy = ux / ulen, uy / ulen

            rxs = [t.x for t in touches]
            rys = [t.y for t in touches]
            spread_x = max(rxs) - min(rxs)
            spread_y = max(rys) - min(rys)
            if abs(ux) > abs(uy) and spread_y > max(12.0, spread_x * 1.6):
                ux, uy = 0.0, 1.0
            elif abs(uy) > abs(ux) and spread_x > max(12.0, spread_y * 1.6):
                ux, uy = 1.0, 0.0

        neg_side = []
        pos_side = []
        for t in touches:
            proj = (t.x - el.cx) * ux + (t.y - el.cy) * uy
            perp = abs(-(t.x - el.cx) * uy + (t.y - el.cy) * ux)
            # Prefer keypoint touches and axial touches
            item = (0 if t.from_keypoint else 1, perp, t.dist, abs(proj), t.net_name)
            if proj <= 0:
                neg_side.append(item)
            else:
                pos_side.append(item)

        net0 = pin_assign.get(p0["name"]) or (min(neg_side)[4] if neg_side else None)
        net1 = pin_assign.get(p1["name"]) or (min(pos_side)[4] if pos_side else None)

        distinct_nets: List[str] = []
        for t in sorted(touches, key=lambda it: (it.x - el.cx) * ux + (it.y - el.cy) * uy):
            if t.net_name not in distinct_nets:
                distinct_nets.append(t.net_name)

        if net0 is None and len(distinct_nets) >= 1:
            net0 = distinct_nets[0]
        if net1 is None and len(distinct_nets) >= 2:
            net1 = distinct_nets[-1]
        if net0 is not None and net0 == net1 and len(distinct_nets) >= 2:
            other = next(n for n in distinct_nets if n != net0)
            if pos_side and any(it[4] == other for it in pos_side):
                net1 = other
            elif neg_side and any(it[4] == other for it in neg_side):
                net0 = other

        if net0 is not None:
            pin_assign[p0["name"]] = net0
        if net1 is not None:
            pin_assign[p1["name"]] = net1
        return pin_assign

    # 3+ pins: keep any already-assigned vision pins, assign remaining distinct nets spatially
    remaining_wpins = [wp for wp in wpins if wp["name"] not in pin_assign]
    already_used_nets = set(pin_assign.values())

    by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for t in touches:
        if t.net_name not in already_used_nets:
            by_net[t.net_name].append((t.x, t.y))

    net_items: List[Tuple[str, float, float]] = []
    for tnet, pts_n in by_net.items():
        mx = sum(p[0] for p in pts_n) / float(len(pts_n))
        my = sum(p[1] for p in pts_n) / float(len(pts_n))
        net_items.append((tnet, mx, my))

    if not net_items or not remaining_wpins:
        return pin_assign

    if len(net_items) > len(remaining_wpins):
        chosen: List[Tuple[str, float, float]] = []
        covered_neighbors: Set[int] = set()
        for un in already_used_nets:
            covered_neighbors |= (net_to_comp_set.get(un, set()) - {c_idx})
        rem = list(net_items)
        while len(chosen) < len(remaining_wpins) and rem:
            rem.sort(
                key=lambda it: (
                    len((net_to_comp_set.get(it[0], set()) - {c_idx}) - covered_neighbors),
                    len(net_to_comp_set.get(it[0], set()) - {c_idx}),
                    1 if it[0] == "0" else 0,
                ),
                reverse=True,
            )
            pick = rem.pop(0)
            chosen.append(pick)
            covered_neighbors |= (net_to_comp_set.get(pick[0], set()) - {c_idx})
        net_items = chosen

    px_mean = sum(p["x"] for p in wpins) / float(len(wpins))
    py_mean = sum(p["y"] for p in wpins) / float(len(wpins))
    p_rad = max(1.0, max(math.hypot(p["x"] - px_mean, p["y"] - py_mean) for p in wpins))
    el_rx = max(1.0, 0.5 * el.bbox[2])
    el_ry = max(1.0, 0.5 * el.bbox[3])

    cost = np.zeros((len(net_items), len(remaining_wpins)), dtype=np.float64)
    for ni, (_, mx, my) in enumerate(net_items):
        nx = (mx - el.cx) / el_rx
        ny = (my - el.cy) / el_ry
        for pi, wp in enumerate(remaining_wpins):
            wx_n = (wp["x"] - px_mean) / p_rad
            wy_n = (wp["y"] - py_mean) / p_rad
            cost[ni, pi] = math.hypot(nx - wx_n, ny - wy_n)
    r_ind, c_ind = linear_sum_assignment(cost)
    for ri, ci in zip(r_ind, c_ind):
        pin_assign[remaining_wpins[ci]["name"]] = net_items[ri][0]

    return pin_assign


def trace_and_project_schematic_topology(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    gnd_elements: List[DetectedElement],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    gray: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel], GraphTraceResult]:
    """
    Run deterministic crossing-aware wire graph tracing and project onto the
    LTspice 16-unit schematic grid with a strict topology-preservation guarantee:
      1. Never shorts crossing wires or foreign pins on the 16-unit grid.
      2. Resolves accidental pin-coordinate collisions if two distinct-net pins
         snapped onto the exact same grid point.
      3. Projects multi-pin ICs (and >=4-pin hybrid op-amps) onto exact 16-unit
         grid-aligned `custom_bbox` & `custom_pins`, routing wires straight onto
         every connected IC pin without crossing through IC body interiors.
      4. Verifies final connectivity via ``extract_topology`` and trims/relabels
         so every component pin belongs to its exact traced image net.
    """
    all_elements = list(comp_elements) + list(gnd_elements)
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg,
        elements=all_elements,
        yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        gray=gray,
        external_ports=external_ports,
    )

    # 0. Ensure grid-aligned IC geometry (`custom_bbox` & `custom_pins`) is populated
    for el, comp in zip(comp_elements, components):
        if not comp.custom_pins:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch)

    # 1. Assign traced nets to each component's exact LTspice / custom IC pins
    comp_pin_tnet: Dict[str, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        pin_assign = _assign_touches_to_world_pins(
            c_idx,
            el,
            comp,
            wpins,
            trace.comp_touches.get(c_idx, []),
            trace.net_to_comp_indices,
            phys_is_horiz=trace.two_pin_is_horiz.get(c_idx),
            traced_segments=trace.traced_segments,
        )
        comp_pin_tnet[comp.id] = pin_assign

    # 2. Guard against two components landing a pin on the exact same (x, y) grid
    #    coordinate when those two pins belong to DIFFERENT traced nets!
    #    Anchor multi-pin custom ICs first so discrete parts nudge around ICs instead of
    #    shifting a 16-pin DIP package off all its vertical wire tracks.
    occupied_pin_net: Dict[Tuple[int, int], str] = {}
    collision_order = sorted(components, key=lambda c: (0 if c.custom_pins else 1))
    for comp in collision_order:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)

        def _has_cross_net_collision(dx_off: int, dy_off: int) -> bool:
            for wp in wpins:
                pt = (int(wp["x"]) + dx_off, int(wp["y"]) + dy_off)
                my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                if pt in occupied_pin_net and occupied_pin_net[pt] != my_net:
                    return True
            return False

        if _has_cross_net_collision(0, 0):
            # Nudge component minimally on the 16-unit grid to eliminate the foreign pin collision
            for step in (16, 32, 48):
                moved = False
                for dx_o, dy_o in (
                    (step, 0), (-step, 0), (0, step), (0, -step),
                    (step, step), (-step, step), (step, -step), (-step, -step),
                ):
                    if not _has_cross_net_collision(dx_o, dy_o):
                        comp.x += dx_o
                        comp.y += dy_o
                        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                        moved = True
                        break
                if moved:
                    break

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            occupied_pin_net[pt] = my_net

    pin_coord_to_tnet: Dict[Tuple[int, int], str] = {}
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    pin_coord_to_side: Dict[Tuple[int, int], str] = {}
    custom_connected_pin_coords: Dict[Tuple[int, int], str] = {}
    pin_coord_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for comp in components:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        has_custom = bool(comp.custom_pins)
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            pt = (int(wp["x"]), int(wp["y"]))
            pname = wp["name"]
            if wp.get("connected", True) is not False:
                pin_coord_counts[pt] += 1
            if wp.get("side") in ("T", "B", "L", "R"):
                pin_coord_to_side[pt] = str(wp["side"])
            if pname in pin_assign:
                tn = pin_assign[pname]
                pin_coord_to_tnet[pt] = tn
                tnet_to_pin_coords[tn].append(pt)
                if has_custom and wp.get("connected", True) is not False:
                    custom_connected_pin_coords[pt] = tn
            else:
                pin_coord_to_tnet.setdefault(pt, f"__NC_{comp.id}_{pname}")

    # 3. Project traced wire segments onto the 16-unit LTspice grid with zero-false-short
    #    and zero-IC-interior-crossing guards
    ic_world_boxes = _get_ic_world_boxes(components)
    two_pin_bodies: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) == 2:
            two_pin_bodies.append(
                ((int(wpins[0]["x"]), int(wpins[0]["y"])), (int(wpins[1]["x"]), int(wpins[1]["y"])))
            )

    def _seg_conflicts_with_foreign(
        x1: int, y1: int, x2: int, y2: int, net_name: str, accepted_by_net: List[Tuple[int, int, int, int, str]]
    ) -> bool:
        if x1 == x2 and y1 == y2:
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, ic_world_boxes):
            return True
        tmp_w = WireModel(id="tmp", x1=x1, y1=y1, x2=x2, y2=y2)
        for pt, pnet in pin_coord_to_tnet.items():
            if pnet != net_name and point_on_segment(pt, tmp_w, tol=2):
                return True
        for (px1, py1), (px2, py2) in two_pin_bodies:
            if y1 == y2 and py1 == py2 and y1 == py1:
                lo, hi = min(px1, px2), max(px1, px2)
                if min(x1, x2) < lo and max(x1, x2) > hi:
                    return True
            elif x1 == x2 and px1 == px2 and x1 == px1:
                lo, hi = min(py1, py2), max(py1, py2)
                if min(y1, y2) < lo and max(y1, y2) > hi:
                    return True
        is_h = y1 == y2
        for fx1, fy1, fx2, fy2, fnet in accepted_by_net:
            if fnet == net_name:
                continue
            fw = WireModel(id="f", x1=fx1, y1=fy1, x2=fx2, y2=fy2)
            if point_on_segment((x1, y1), fw, tol=2) or point_on_segment((x2, y2), fw, tol=2):
                return True
            if point_on_segment((fx1, fy1), tmp_w, tol=2) or point_on_segment((fx2, fy2), tmp_w, tol=2):
                return True
            if is_h and fy1 == fy2 and y1 == fy1:
                if min(max(x1, x2), max(fx1, fx2)) >= max(min(x1, x2), min(fx1, fx2)):
                    return True
            elif (not is_h) and fx1 == fx2 and x1 == fx1:
                if min(max(y1, y2), max(fy1, fy2)) >= max(min(y1, y2), min(fy1, fy2)):
                    return True
        return False

    accepted_wires: List[Tuple[int, int, int, int, str]] = []
    seen_wire_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def _try_add_wire(x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b:
            return False
        key = (a, b) if a <= b else (b, a)
        if key in seen_wire_keys:
            return False
        if _seg_conflicts_with_foreign(a[0], a[1], b[0], b[1], net_name, accepted_wires):
            return False
        seen_wire_keys.add(key)
        accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
        return True

    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        net_name = s.net_name
        gx1, gy1 = px_to_sch(s.x1, s.y1)
        gx2, gy2 = px_to_sch(s.x2, s.y2)
        if gx1 == gx2 and gy1 == gy2:
            continue
        for cx1, cy1, cx2, cy2 in _clip_seg_outside_ic_boxes(gx1, gy1, gx2, gy2, ic_world_boxes):
            if _try_add_wire(cx1, cy1, cx2, cy2, net_name):
                continue
            if cy1 == cy2:
                lo, hi = min(cx1, cx2), max(cx1, cx2)
                for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                    if hi - d_hi > lo + d_lo and _try_add_wire(lo + d_lo, cy1, hi - d_hi, cy1, net_name):
                        break
            elif cx1 == cx2:
                lo, hi = min(cy1, cy2), max(cy1, cy2)
                for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                    if hi - d_hi > lo + d_lo and _try_add_wire(cx1, lo + d_lo, cx1, hi - d_hi, net_name):
                        break

    # Connect component pins (including every connected custom IC pin) to same-net projected wires
    # via conflict-free orthogonal stubs & outward-first Manhattan doglegs!
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = [(x1, y1, x2, y2) for x1, y1, x2, y2, n in accepted_wires if n == tnet]
        if not same_wires:
            continue
        for px, py in pcoords:
            if any(
                point_on_segment((px, py), WireModel(id="t", x1=x1, y1=y1, x2=x2, y2=y2), tol=2)
                for x1, y1, x2, y2 in same_wires
            ):
                continue
            pside = pin_coord_to_side.get((px, py))
            is_ic_pin = (px, py) in custom_connected_pin_coords
            max_search_d = 128.0 if is_ic_pin else 84.0
            best_target: Optional[Tuple[int, int]] = None
            best_score = max_search_d + 64.0
            for x1, y1, x2, y2 in same_wires:
                if y1 == y2:
                    tx = snap_to_grid(min(max(px, min(x1, x2)), max(x1, x2)))
                    ty = y1
                else:
                    tx = x1
                    ty = snap_to_grid(min(max(py, min(y1, y2)), max(y1, y2)))
                d = math.hypot(px - tx, py - ty)
                if d >= max_search_d:
                    continue
                score = d
                if is_ic_pin and pside:
                    outward = (
                        (pside == "T" and ty <= py)
                        or (pside == "B" and ty >= py)
                        or (pside == "L" and tx <= px)
                        or (pside == "R" and tx >= px)
                    )
                    if not outward:
                        score += 48.0
                    if (pside in ("T", "B") and tx == px) or (pside in ("L", "R") and ty == py):
                        score -= 8.0
                if score < best_score:
                    best_score = score
                    best_target = (tx, ty)
            if best_target is not None:
                tx, ty = best_target
                routed = False
                if px == tx or py == ty:
                    if _try_add_wire(px, py, tx, ty, tnet):
                        same_wires.append((px, py, tx, ty))
                        routed = True
                if not routed and px != tx and py != ty:
                    if is_ic_pin and pside in ("T", "B"):
                        elbows = ((px, ty), (tx, py))
                    elif is_ic_pin and pside in ("L", "R"):
                        elbows = ((tx, py), (px, ty))
                    else:
                        elbows = ((tx, py), (px, ty))
                    for ex, ey in elbows:
                        c1 = not _seg_conflicts_with_foreign(px, py, ex, ey, tnet, accepted_wires)
                        c2 = not _seg_conflicts_with_foreign(ex, ey, tx, ty, tnet, accepted_wires)
                        if c1 and c2:
                            _try_add_wire(px, py, ex, ey, tnet)
                            _try_add_wire(ex, ey, tx, ty, tnet)
                            same_wires.append((px, py, ex, ey))
                            same_wires.append((ex, ey, tx, ty))
                            routed = True
                            break
                if (not routed) and is_ic_pin and pside in ("T", "B", "L", "R"):
                    # 3-segment clean outward step-out dogleg if direct 2-seg was blocked along IC wall
                    for step_out in (16, 32):
                        if pside == "T":
                            p1, p2 = (px, py - step_out), (tx, py - step_out)
                        elif pside == "B":
                            p1, p2 = (px, py + step_out), (tx, py + step_out)
                        elif pside == "L":
                            p1, p2 = (px - step_out, py), (px - step_out, ty)
                        else:
                            p1, p2 = (px + step_out, py), (px + step_out, ty)
                        legs = [(px, py, p1[0], p1[1]), (p1[0], p1[1], p2[0], p2[1]), (p2[0], p2[1], tx, ty)]
                        non_zero = [lg for lg in legs if (lg[0], lg[1]) != (lg[2], lg[3])]
                        if non_zero and all(
                            not _seg_conflicts_with_foreign(lx1, ly1, lx2, ly2, tnet, accepted_wires)
                            for lx1, ly1, lx2, ly2 in non_zero
                        ):
                            for lx1, ly1, lx2, ly2 in non_zero:
                                if _try_add_wire(lx1, ly1, lx2, ly2, tnet):
                                    same_wires.append((lx1, ly1, lx2, ly2))
                            break

    # 4. Build NetLabelModels (grounds & OCR rail flags) BEFORE overshoot trimming so
    #    every wire-anchored ground/net label coordinate is protected and never orphaned.
    #    First check if the projected label already sits on a same-net wire (dist == 0)
    #    so it never snaps away onto a nearby 16-unit overshoot tip!
    raw_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    raw_wire_nets = [n for (_, _, _, _, n) in accepted_wires]

    labels: List[NetLabelModel] = []
    placed_label_keys: Set[Tuple[str, int, int]] = set()
    lbl_id_num = 1

    def _add_label(name: str, x: int, y: int) -> Optional[str]:
        nonlocal lbl_id_num
        gx, gy = snap_to_grid(x), snap_to_grid(y)
        key = (name, gx, gy)
        if key in placed_label_keys:
            return None
        lid = f"lbl{lbl_id_num}"
        lbl_id_num += 1
        labels.append(NetLabelModel(id=lid, name=name, x=gx, y=gy))
        placed_label_keys.add(key)
        return lid

    # 4a. Emit GND "0" labels for valid ground symbols
    for g in trace.valid_gnd_elements:
        port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
        if port is None and g.ports:
            port = g.ports[0]
        gx, gy = (
            px_to_sch(float(port["x"]), float(port["y"]))
            if port and "x" in port and "y" in port
            else px_to_sch(g.cx, float(g.bbox[1]))
        )
        best_pt = (gx, gy)
        on_gnd_wire = any(
            wn == "0" and point_on_segment(best_pt, sw, tol=2)
            for sw, wn in zip(raw_wires, raw_wire_nets)
        )
        if not on_gnd_wire:
            best_d = 48.0
            for sw, wn in zip(raw_wires, raw_wire_nets):
                if wn != "0":
                    continue
                for pt in ((sw.x1, sw.y1), (sw.x2, sw.y2)):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
        if pin_coord_to_tnet.get(best_pt, "0") == "0" and not any(
            wn != "0" and point_on_segment(best_pt, sw, tol=2) for sw, wn in zip(raw_wires, raw_wire_nets)
        ):
            _add_label("0", best_pt[0], best_pt[1])
        else:
            _add_label("0", gx, gy + 16)

    # 4b. Emit OCR net flags safely on their own traced net
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if not is_glob:
            if lname.upper() in used_non_global_flag_names:
                continue
            used_non_global_flag_names.add(lname.upper())

        best_pt = (lx, ly)
        on_target_wire = any(
            (target_tnet is None or wn == target_tnet) and point_on_segment(best_pt, sw, tol=2)
            for sw, wn in zip(raw_wires, raw_wire_nets)
        )
        if not on_target_wire:
            best_d = 64.0
            for sw, wn in zip(raw_wires, raw_wire_nets):
                if target_tnet is not None and wn != target_tnet:
                    continue
                for pt in ((sw.x1, sw.y1), (sw.x2, sw.y2)):
                    d = math.hypot(pt[0] - lx, pt[1] - ly)
                    if d < best_d:
                        best_d = d
                        best_pt = pt

        collides_foreign = (
            target_tnet is not None
            and (
                (best_pt in pin_coord_to_tnet and pin_coord_to_tnet[best_pt] != target_tnet)
                or any(
                    wn != target_tnet and point_on_segment(best_pt, sw, tol=2)
                    for sw, wn in zip(raw_wires, raw_wire_nets)
                )
            )
        )
        if collides_foreign:
            best_pt = (lx, ly)
            if any(point_on_segment(best_pt, sw, tol=2) for sw in raw_wires) or best_pt in pin_coord_to_tnet:
                continue

        lid = _add_label(lname, best_pt[0], best_pt[1])
        if lid is not None:
            for tok in ocr_tokens:
                if (
                    tok.role == "net"
                    and tok.assigned_element_id is None
                    and abs(tok.cx - float(nf["cx"])) <= 1.5
                    and abs(tok.cy - float(nf["cy"])) <= 1.5
                ):
                    tok.assigned_element_id = lid
                    break

    # Trim dead-end overshoot stubs past T-junctions & L-corners while protecting ALL pins & labels,
    # then rebuild WireModels and emit crisp JunctionModels ONLY at true degree >= 3 intersections!
    protected_points: Set[Tuple[int, int]] = set(pin_coord_to_tnet.keys())
    for lbl in labels:
        protected_points.add((int(lbl.x), int(lbl.y)))

    accepted_wires = _trim_junction_overshoot_stubs(
        accepted_wires,
        protected_points,
        two_pin_bodies=two_pin_bodies,
        pin_points=set(pin_coord_to_tnet.keys()),
    )
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pin_coord_to_tnet)

    # 5. Final Topology Verification Pass via extract_topology
    #    Guarantees exact 1-to-1 pin-net fidelity (zero grid shorts, zero grid splits)!
    tmp_sch = SchematicModel(
        components=components,
        wires=sch_wires,
        junctions=sch_junctions,
        labels=labels,
    )
    topo = extract_topology(tmp_sch)

    # 5a. Detect & prune any accidental cross-net grid merge (e.g. via a floating label)
    topo_net_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pin_coord_to_tnet.items():
        if tn.startswith("__NC_"):
            continue
        t_net = topo.point_to_net.get(pt)
        if t_net is not None:
            topo_net_to_tnets[t_net].add(tn)

    merged_topo_nets = {k for k, v in topo_net_to_tnets.items() if len(v) > 1}
    if merged_topo_nets:
        # Remove any non-ground label sitting on a merged cluster that caused two nets to unify
        bad_lbl_ids: Set[str] = set()
        for l in labels:
            lpt = (int(l.x), int(l.y))
            if topo.point_to_net.get(lpt) in merged_topo_nets:
                # Check if this label sits on a pin/wire whose traced net disagrees with another occurrence
                p_tn = pin_coord_to_tnet.get(lpt)
                if p_tn and p_tn != l.name:
                    bad_lbl_ids.add(l.id)
        if bad_lbl_ids:
            labels = [l for l in labels if l.id not in bad_lbl_ids]
            tmp_sch = SchematicModel(
                components=components,
                wires=sch_wires,
                junctions=sch_junctions,
                labels=labels,
            )
            topo = extract_topology(tmp_sch)

    # 5b. Unify any traced net whose pins got split across >1 grid clusters using clean NetLabelModels.
    #     CRITICAL: Never emit auto-unifying labels matching '^N\d{3}$' because extract_topology()
    #     auto-generates N001, N002... in (y, x) order without reserving later explicit label names,
    #     which would cause an unlabeled higher-up net to collide with a lower explicit 'N002' label!
    existing_label_names = {l.name for l in labels}
    tnet_to_emit_name: Dict[str, str] = {}
    safe_idx = 1
    for tnet, pcoords in sorted(tnet_to_pin_coords.items()):
        if tnet == "0":
            tnet_to_emit_name[tnet] = "0"
            continue
        if len(set(pcoords)) < 2 and tnet not in existing_label_names:
            continue
        cand_name = tnet
        # Avoid colliding with netlist.py's auto-generated N001..N999 sequence!
        is_auto_n = bool(re.fullmatch(r"N\d{3,}", cand_name))
        conflict_lbl = is_auto_n
        if not conflict_lbl:
            my_topo_nets = {topo.point_to_net.get(pt) for pt in pcoords}
            for l in labels:
                if l.name == cand_name:
                    l_topo_net = topo.point_to_net.get((int(l.x), int(l.y)))
                    if l_topo_net not in my_topo_nets:
                        conflict_lbl = True
                        break
        if conflict_lbl:
            while (
                f"NET{safe_idx:03d}" in existing_label_names
                or f"NET{safe_idx:03d}" in tnet_to_emit_name.values()
            ):
                safe_idx += 1
            cand_name = f"NET{safe_idx:03d}"
        tnet_to_emit_name[tnet] = cand_name

    for tnet, emit_name in tnet_to_emit_name.items():
        pcoords = sorted(set(tnet_to_pin_coords[tnet]))
        if not pcoords:
            continue
        by_topo_cluster: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for pt in pcoords:
            by_topo_cluster[topo.point_to_net.get(pt, f"__solo_{pt}")].append(pt)
        need_label = (emit_name == "0") or (len(by_topo_cluster) > 1)
        if need_label:
            for cluster_net, pts_in_c in by_topo_cluster.items():
                if emit_name == "0" and cluster_net == "0":
                    continue
                if cluster_net == emit_name and len(by_topo_cluster) == 1:
                    continue
                rep_pt = pts_in_c[0]
                _add_label(emit_name, rep_pt[0], rep_pt[1])

    # 5c. Guarantee NO connected custom IC pin is left floating (if blocked by foreign wires
    #     or on a 1-pin tile-edge traced net without a direct wire stub, place a clean net FLAG
    #     right on `(pin_x, pin_y)` and on its traced wire if present!)
    if custom_connected_pin_coords:
        lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
        used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
        for pt, tnet in sorted(custom_connected_pin_coords.items()):
            has_wire = any(point_on_segment(pt, sw, tol=2) for sw in sch_wires)
            has_lbl = pt in lbl_pts_now
            shared = pin_coord_counts.get(pt, 0) > 1
            if has_wire or has_lbl or shared:
                continue
            emit_name = tnet_to_emit_name.get(tnet)
            if not emit_name:
                if tnet == "0":
                    emit_name = "0"
                elif (not re.fullmatch(r"N\d{3,}", tnet)) and (tnet not in used_lbl_names_now):
                    emit_name = tnet
                else:
                    while f"NET{safe_idx:03d}" in used_lbl_names_now:
                        safe_idx += 1
                    emit_name = f"NET{safe_idx:03d}"
                tnet_to_emit_name[tnet] = emit_name
                used_lbl_names_now.add(emit_name)
            if _add_label(emit_name, pt[0], pt[1]) is not None:
                lbl_pts_now.add(pt)
            # If this traced net also has a wire segment on the schematic, label its nearest endpoint too
            net_wire_pts = [
                wpt
                for x1, y1, x2, y2, wn in accepted_wires
                if wn == tnet
                for wpt in ((x1, y1), (x2, y2))
            ]
            if net_wire_pts:
                near_wpt = min(net_wire_pts, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
                if pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                    if _add_label(emit_name, near_wpt[0], near_wpt[1]) is not None:
                        lbl_pts_now.add(near_wpt)

    return sch_wires, sch_junctions, labels, trace


# ---------------------------------------------------------------------------
# Junction Overshoot Stub Trimmer & Clean Same-Net Junction Emitter
# ---------------------------------------------------------------------------

def _trim_junction_overshoot_stubs(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    protected_points: Set[Tuple[int, int]],
    *,
    two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]] = (),
    pin_points: Optional[Set[Tuple[int, int]]] = None,
    max_overshoot_len: int = 64,
    max_whisker_len: int = 32,
    max_crossbar_arm_len: int = 64,
    max_pin_overshoot_len: int = 16,
) -> List[Tuple[int, int, int, int, str]]:
    """
    Deterministically trim dead-end overshoot stubs protruding past same-net
    3-wire T-junctions, 2-wire L-corners, and 2-pin component bodies without
    ever breaking electrical topology or creating cross-net shorts.

    Guarantees:
    - Every point in `protected_points` (component pins + net/ground labels)
      stays strictly covered by its net's wires (never orphaned).
    - Every true 4-wire connected junction (all 4 arms leading to pins, labels,
      or connected branches) keeps all 4 arms intact.
    - Dead-end collinear overshoots (<= `max_overshoot_len`) past intersections,
      dead-end crossbar hats, short perpendicular whiskers (<= `max_whisker_len`),
      and dead-end 2-pin body intrusions are trimmed smoothly back to the junction
      or pin, and collinear same-net edges are merged cleanly into maximal segments.
    - Runs in O(W log W) via per-net bisect spatial indexing + priority heap so
      9,000-wire large schematics complete in milliseconds.
    """
    if not accepted_wires:
        return []

    # 1. Global foreign-wire spatial index (ensures trimming never exposes a new
    #    endpoint sitting on a foreign-net wire).
    all_h_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    all_v_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = {}
    passthrough_diag: List[Tuple[int, int, int, int, str]] = []

    for x1, y1, x2, y2, net_name in accepted_wires:
        if x1 == x2 and y1 == y2:
            continue
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            all_h_by_y[y1].append((lo, hi, net_name))
            wires_by_net.setdefault(net_name, []).append((lo, y1, hi, y1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            all_v_by_x[x1].append((lo, hi, net_name))
            wires_by_net.setdefault(net_name, []).append((x1, lo, x1, hi))
        else:
            passthrough_diag.append((x1, y1, x2, y2, net_name))

    def _touches_foreign(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in all_h_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in all_v_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    # 2. Pre-bucket protected points and 2-pin component bodies for O(1) lookup
    prot_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    prot_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for px, py in protected_points:
        prot_by_y[py].append((px, py))
        prot_by_x[px].append((px, py))

    pin_set: Set[Tuple[int, int]] = set(pin_points) if pin_points is not None else set()
    body_intrusions_by_pin: Dict[Tuple[int, int], List[Tuple[str, int, int]]] = defaultdict(list)
    for (px1, py1), (px2, py2) in two_pin_bodies:
        if py1 == py2 and px1 != px2:
            lo, hi = (px1, px2) if px1 < px2 else (px2, px1)
            body_intrusions_by_pin[(px1, py1)].append(("H", lo, hi))
            body_intrusions_by_pin[(px2, py2)].append(("H", lo, hi))
        elif px1 == px2 and py1 != py2:
            lo, hi = (py1, py2) if py1 < py2 else (py2, py1)
            body_intrusions_by_pin[(px1, py1)].append(("V", lo, hi))
            body_intrusions_by_pin[(px2, py2)].append(("V", lo, hi))

    def _is_body_intrusion(v: Tuple[int, int], u: Tuple[int, int]) -> bool:
        for axis, lo, hi in body_intrusions_by_pin.get(v, ()):
            if axis == "H" and u[1] == v[1] and lo < u[0] < hi:
                return True
            if axis == "V" and u[0] == v[0] and lo < u[1] < hi:
                return True
        return False

    trimmed_output: List[Tuple[int, int, int, int, str]] = []

    # 3. Per-net planarization, priority-ordered dead-end pruning, & maximal merging
    for net_name, segs in wires_by_net.items():
        # 3a. Merge collinear overlapping/touching segments first
        h_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        v_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for x1, y1, x2, y2 in segs:
            if y1 == y2:
                h_raw[y1].append((x1, x2))
            else:
                v_raw[x1].append((y1, y2))

        merged_h: List[Tuple[int, int, int]] = []  # (x0, x1, y)
        for y, ivals in sorted(h_raw.items()):
            ivals.sort()
            c0, c1 = ivals[0]
            for n0, n1 in ivals[1:]:
                if n0 <= c1:
                    if n1 > c1:
                        c1 = n1
                else:
                    merged_h.append((c0, c1, y))
                    c0, c1 = n0, n1
            merged_h.append((c0, c1, y))

        merged_v: List[Tuple[int, int, int]] = []  # (x, y0, y1)
        v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for x, ivals in sorted(v_raw.items()):
            ivals.sort()
            c0, c1 = ivals[0]
            for n0, n1 in ivals[1:]:
                if n0 <= c1:
                    if n1 > c1:
                        c1 = n1
                else:
                    vi = len(merged_v)
                    merged_v.append((x, c0, c1))
                    v_by_x[x].append((c0, c1, vi))
                    c0, c1 = n0, n1
            vi = len(merged_v)
            merged_v.append((x, c0, c1))
            v_by_x[x].append((c0, c1, vi))

        # 3b. Split at all same-net HxV intersections & protected points (bisect O(N log N))
        h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in merged_h]
        v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in merged_v]
        net_protected: Set[Tuple[int, int]] = set()
        sorted_vx = sorted(v_by_x.keys())

        for hi, (x0, x1, y) in enumerate(merged_h):
            lo_idx = bisect_left(sorted_vx, x0)
            hi_idx = bisect_right(sorted_vx, x1)
            for vx in sorted_vx[lo_idx:hi_idx]:
                for vy0, vy1, vi in v_by_x[vx]:
                    if vy0 <= y <= vy1:
                        h_splits[hi].add(vx)
                        v_splits[vi].add(y)
            for yy in (y - 2, y - 1, y, y + 1, y + 2):
                for px, _ in prot_by_y.get(yy, ()):
                    if x0 - 2 <= px <= x1 + 2:
                        cx = min(max(px, x0), x1)
                        h_splits[hi].add(cx)
                        net_protected.add((cx, y))

        for vi, (x, y0, y1) in enumerate(merged_v):
            for xx in (x - 2, x - 1, x, x + 1, x + 2):
                for _, py in prot_by_x.get(xx, ()):
                    if y0 - 2 <= py <= y1 + 2:
                        cy = min(max(py, y0), y1)
                        v_splits[vi].add(cy)
                        net_protected.add((x, cy))

        # 3c. Build planar orthogonal adjacency graph
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for hi, (_, _, y) in enumerate(merged_h):
            xs = sorted(h_splits[hi])
            for xa, xb in zip(xs, xs[1:]):
                if xa != xb:
                    a, b = (xa, y), (xb, y)
                    adj[a].add(b)
                    adj[b].add(a)
        for vi, (x, _, _) in enumerate(merged_v):
            ys = sorted(v_splits[vi])
            for ya, yb in zip(ys, ys[1:]):
                if ya != yb:
                    a, b = (x, ya), (x, yb)
                    adj[a].add(b)
                    adj[b].add(a)

        # Track which axes ("H"/"V") had a collinear overshoot trimmed at each vertex
        trimmed_axes: Dict[Tuple[int, int], Set[str]] = defaultdict(set)

        def _maybe_contract(node: Tuple[int, int]) -> None:
            if node in net_protected or len(adj.get(node, ())) != 2:
                return
            a, b = tuple(adj[node])
            if (a[0] == node[0] == b[0]) or (a[1] == node[1] == b[1]):
                adj[a].discard(node)
                adj[b].discard(node)
                if a != b:
                    adj[a].add(b)
                    adj[b].add(a)
                del adj[node]
                trimmed_axes.pop(node, None)

        def _classify_leaf(
            u: Tuple[int, int],
        ) -> Optional[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]]:
            nbrs = adj.get(u)
            if not nbrs or len(nbrs) != 1 or u in net_protected:
                return None
            v = next(iter(nbrs))
            vnbrs = adj.get(v)
            if not vnbrs or len(vnbrs) < 2:
                return None
            seg_len = abs(u[0] - v[0]) + abs(u[1] - v[1])
            if seg_len <= 0:
                return None

            axis = "H" if u[1] == v[1] else "V"
            dx = u[0] - v[0]
            dy = u[1] - v[1]
            has_opposite = any(
                (o[0] - v[0]) * dx + (o[1] - v[1]) * dy < 0
                for o in vnbrs
                if o != u
            )

            if not _touches_foreign(v, net_name):
                # Cat 0: Dead-end stub intruding strictly into a 2-pin component body past its pin v
                if seg_len <= max_overshoot_len and _is_body_intrusion(v, u):
                    return (seg_len, 0, u, v, 0)

                # Cat 1: Collinear overshoot past a junction / corner (deg(v) >= 3)
                if len(vnbrs) >= 3 and has_opposite and seg_len <= max_overshoot_len:
                    return (seg_len, 1, u, v, 1)

                # Cat 2: Residual dead-end arm along the SAME axis as a trimmed overshoot at v
                #        (cleanly removes 100%-dead-end crossbar hats & crossing smudges while
                #         keeping every real perpendicular branch intact!)
                if (
                    axis in trimmed_axes.get(v, ())
                    and (not has_opposite)
                    and seg_len <= max_crossbar_arm_len
                ):
                    return (seg_len, 2, u, v, 2)

                # Cat 3: Short dead-end perpendicular whisker off a straight-through wire (deg(v) >= 3)
                if len(vnbrs) >= 3 and (not has_opposite) and seg_len <= max_whisker_len:
                    others = [o for o in vnbrs if o != u]
                    has_straight_through = False
                    for i_o in range(len(others)):
                        for j_o in range(i_o + 1, len(others)):
                            a, b = others[i_o], others[j_o]
                            if (a[0] == v[0] == b[0] and (a[1] - v[1]) * (b[1] - v[1]) < 0) or (
                                a[1] == v[1] == b[1] and (a[0] - v[0]) * (b[0] - v[0]) < 0
                            ):
                                has_straight_through = True
                                break
                        if has_straight_through:
                            break
                    if has_straight_through:
                        return (seg_len, 3, u, v, 3)

                # Cat 4: Tiny 1-grid-cell collinear overshoot straight past a component pin (deg(v) == 2)
                if (
                    v in pin_set
                    and len(vnbrs) == 2
                    and has_opposite
                    and seg_len <= max_pin_overshoot_len
                ):
                    return (seg_len, 4, u, v, 4)

            # Cat 5: Short dead-end L-hook overshoot chain (u -> unprotected deg-2 corner(s) -> branch b)
            #        where the chain exits a deg>=3 junction/corner `b` collinearly (e.g. when a pin shifts
            #        1 grid cell leaving a 16+32u dead-end hook sticking past the true corner).
            if len(vnbrs) == 2 and v not in net_protected and seg_len < max_overshoot_len:
                prev_pt = u
                cur_pt = v
                total_len = seg_len
                while (
                    cur_pt not in net_protected
                    and len(adj.get(cur_pt, ())) == 2
                    and total_len <= max_overshoot_len
                ):
                    n_a, n_b = tuple(adj[cur_pt])
                    nxt_pt = n_b if n_a == prev_pt else n_a
                    total_len += abs(nxt_pt[0] - cur_pt[0]) + abs(nxt_pt[1] - cur_pt[1])
                    prev_pt, cur_pt = cur_pt, nxt_pt
                if total_len <= max_overshoot_len:
                    bnbrs = adj.get(cur_pt, ())
                    if len(bnbrs) >= 3 and not _touches_foreign(cur_pt, net_name):
                        bdx = prev_pt[0] - cur_pt[0]
                        bdy = prev_pt[1] - cur_pt[1]
                        b_has_opp = any(
                            (o[0] - cur_pt[0]) * bdx + (o[1] - cur_pt[1]) * bdy < 0
                            for o in bnbrs
                            if o != prev_pt
                        )
                        if b_has_opp:
                            return (total_len, 5, u, cur_pt, 5)

            return None

        def _collect_reachable_leaves(start: Tuple[int, int]) -> List[Tuple[int, int]]:
            """Collect `start` plus any dead-end leaf reachable via short unprotected deg-2 chains."""
            out: List[Tuple[int, int]] = []
            if start not in adj:
                return out
            out.append(start)
            for nb in list(adj.get(start, ())):
                out.append(nb)
                if nb not in net_protected and len(adj.get(nb, ())) == 2:
                    prev_pt, cur_pt = start, nb
                    walked = abs(nb[0] - start[0]) + abs(nb[1] - start[1])
                    while (
                        cur_pt not in net_protected
                        and len(adj.get(cur_pt, ())) == 2
                        and walked <= max_overshoot_len
                    ):
                        n_a, n_b = tuple(adj[cur_pt])
                        nxt_pt = n_b if n_a == prev_pt else n_a
                        walked += abs(nxt_pt[0] - cur_pt[0]) + abs(nxt_pt[1] - cur_pt[1])
                        prev_pt, cur_pt = cur_pt, nxt_pt
                    if cur_pt in adj and len(adj[cur_pt]) == 1:
                        out.append(cur_pt)
            return out

        # 3d. Priority-ordered iterative pruning (shortest overshoot first -> deterministic)
        heap: List[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]] = []
        for node in list(adj.keys()):
            item = _classify_leaf(node)
            if item is not None:
                heapq.heappush(heap, item)

        while heap:
            item = heapq.heappop(heap)
            _, _, u, v, cat = item
            cur = _classify_leaf(u)
            if cur != item:
                continue

            if cat == 5:
                # Prune entire unprotected dead-end L-hook chain from u back to branch v
                prev_pt = u
                cur_pt = next(iter(adj[u]))
                del adj[u]
                trimmed_axes.pop(u, None)
                while cur_pt != v:
                    n_a, n_b = tuple(adj[cur_pt])
                    nxt_pt = n_b if n_a == prev_pt else n_a
                    del adj[cur_pt]
                    trimmed_axes.pop(cur_pt, None)
                    prev_pt, cur_pt = cur_pt, nxt_pt
                axis = "H" if prev_pt[1] == v[1] else "V"
                adj[v].discard(prev_pt)
                trimmed_axes[v].add(axis)
            else:
                axis = "H" if u[1] == v[1] else "V"
                adj[v].discard(u)
                del adj[u]
                trimmed_axes.pop(u, None)
                if cat == 1:
                    trimmed_axes[v].add(axis)

            recheck_seeds = list(adj.get(v, ()))
            recheck_seeds.append(v)
            _maybe_contract(v)

            seen_cands: Set[Tuple[int, int]] = set()
            for seed in recheck_seeds:
                for cand in _collect_reachable_leaves(seed):
                    if cand not in seen_cands and cand in adj:
                        seen_cands.add(cand)
                        nxt = _classify_leaf(cand)
                        if nxt is not None:
                            heapq.heappush(heap, nxt)

        # 3e. Reconstruct maximal clean orthogonal wires from the pruned planar graph
        h_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        v_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for u, nbrs in adj.items():
            for v in nbrs:
                if u < v:
                    if u[1] == v[1]:
                        h_edges[u[1]].append((u[0], v[0]))
                    elif u[0] == v[0]:
                        v_edges[u[0]].append((u[1], v[1]))

        for y, ivals in sorted(h_edges.items()):
            ivals.sort()
            c0, c1 = ivals[0]
            for n0, n1 in ivals[1:]:
                if n0 <= c1:
                    if n1 > c1:
                        c1 = n1
                else:
                    trimmed_output.append((c0, y, c1, y, net_name))
                    c0, c1 = n0, n1
            trimmed_output.append((c0, y, c1, y, net_name))

        for x, ivals in sorted(v_edges.items()):
            ivals.sort()
            c0, c1 = ivals[0]
            for n0, n1 in ivals[1:]:
                if n0 <= c1:
                    if n1 > c1:
                        c1 = n1
                else:
                    trimmed_output.append((x, c0, x, c1, net_name))
                    c0, c1 = n0, n1
            trimmed_output.append((x, c0, x, c1, net_name))

    trimmed_output.extend(passthrough_diag)
    return trimmed_output


def _emit_clean_same_net_junctions(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    pin_coord_to_tnet: Dict[Tuple[int, int], str],
) -> List[JunctionModel]:
    """
    Emit `JunctionModel` dots ONLY at true same-net degree >= 3 intersections
    (3-wire T-junctions and 4-wire connected crosses), NEVER at smooth 2-wire
    L-corners and NEVER touching foreign wires or pins. Runs in O(W log W).
    """
    all_h_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    all_v_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    h_by_net: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    v_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))

    for x1, y1, x2, y2, net_name in accepted_wires:
        if y1 == y2 and x1 != x2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            all_h_by_y[y1].append((lo, hi, net_name))
            h_by_net[net_name].append((lo, hi, y1))
        elif x1 == x2 and y1 != y2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            all_v_by_x[x1].append((lo, hi, net_name))
            v_by_net[net_name][x1].append((lo, hi))

    def _point_has_foreign_wire(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in all_h_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in all_v_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    sch_junctions: List[JunctionModel] = []
    seen_junc_pts: Set[Tuple[int, int]] = set()
    for net_name, net_h in h_by_net.items():
        net_v_map = v_by_net.get(net_name)
        if not net_v_map:
            continue
        sorted_vx = sorted(net_v_map.keys())
        for hx0, hx1, hy in net_h:
            lo_idx = bisect_left(sorted_vx, hx0)
            hi_idx = bisect_right(sorted_vx, hx1)
            for vx in sorted_vx[lo_idx:hi_idx]:
                for vy0, vy1 in net_v_map[vx]:
                    if vy0 <= hy <= vy1:
                        h_int = hx0 < vx < hx1
                        v_int = vy0 < hy < vy1
                        if not (h_int or v_int):
                            continue
                        pt = (vx, hy)
                        if pt in seen_junc_pts:
                            continue
                        if pin_coord_to_tnet.get(pt, net_name) != net_name:
                            continue
                        if not _point_has_foreign_wire(pt, net_name):
                            seen_junc_pts.add(pt)
                            sch_junctions.append(JunctionModel(x=vx, y=hy))
    return sch_junctions


# ---------------------------------------------------------------------------
# Public API 3: Reusable Helpers & Scalable Spatial-Indexed Grid Projection
#               (used by large_sheet_pipeline.py for 200+ component sheets)
# ---------------------------------------------------------------------------

# Expose proven internal helpers cleanly for tile-local / large-sheet reuse
is_global_rail_flag_name = _is_global_rail_flag_name
extract_trace_wire_segments = _extract_trace_wire_segments
is_valid_gnd_element = _is_valid_gnd_element
assign_touches_to_world_pins = _assign_touches_to_world_pins
build_grid_aligned_ic_geometry = _build_grid_aligned_ic_geometry


def _fast_indexed_point_to_net(
    components: List[ComponentModel],
    wires: List[WireModel],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel],
) -> Dict[Tuple[int, int], str]:
    """
    Spatially-indexed equivalent of `netlist.extract_topology(...).point_to_net`
    running in O(W + P) time on large multi-stage schematics (1000+ wires).
    Preserves exact LTspice crossing-vs-junction & label unification semantics.
    """
    from ..netlist import is_ground_label

    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def _add(pt: Tuple[int, int]) -> None:
        if pt not in parent:
            parent[pt] = pt

    def _find(pt: Tuple[int, int]) -> Tuple[int, int]:
        _add(pt)
        r = pt
        while parent[r] != r:
            r = parent[r]
        c = pt
        while c != r:
            nxt = parent[c]
            parent[c] = r
            c = nxt
        return r

    def _union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    wire_endpoints: Set[Tuple[int, int]] = set()
    h_wires_by_y: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)
    v_wires_by_x: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = defaultdict(list)
    diag_wires: List[WireModel] = []

    for w in wires:
        p1 = (int(w.x1), int(w.y1))
        p2 = (int(w.x2), int(w.y2))
        _union(p1, p2)
        wire_endpoints.add(p1)
        wire_endpoints.add(p2)
        if p1[1] == p2[1]:
            h_wires_by_y[p1[1]].append((min(p1[0], p2[0]), max(p1[0], p2[0]), p1))
        elif p1[0] == p2[0]:
            v_wires_by_x[p1[0]].append((min(p1[1], p2[1]), max(p1[1], p2[1]), p1))
        else:
            diag_wires.append(w)

    pin_points: Set[Tuple[int, int]] = set()
    for comp in components:
        for p in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            pt = (int(p["x"]), int(p["y"]))
            if p.get("connected", True) is not False:
                _add(pt)
                pin_points.add(pt)

    label_points: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for lbl in labels:
        pt = (int(lbl.x), int(lbl.y))
        _add(pt)
        norm = "0" if is_ground_label(lbl.name) else lbl.name.strip()
        label_points[pt].append(norm)

    junction_points: Set[Tuple[int, int]] = set()
    for j in junctions:
        pt = (int(j.x), int(j.y))
        _add(pt)
        junction_points.add(pt)

    special_points = wire_endpoints | pin_points | set(label_points.keys()) | junction_points
    for pt in special_points:
        px, py = pt
        for dy in (-2, -1, 0, 1, 2):
            for x_lo, x_hi, w_anchor in h_wires_by_y.get(py + dy, ()):
                if x_lo - 2 <= px <= x_hi + 2:
                    _union(pt, w_anchor)
        for dx in (-2, -1, 0, 1, 2):
            for y_lo, y_hi, w_anchor in v_wires_by_x.get(px + dx, ()):
                if y_lo - 2 <= py <= y_hi + 2:
                    _union(pt, w_anchor)
        if diag_wires:
            for dw in diag_wires:
                if point_on_segment(pt, dw, tol=2):
                    _union(pt, (int(dw.x1), int(dw.y1)))

    label_name_to_pts: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for pt, names in label_points.items():
        for name in names:
            label_name_to_pts[name].append(pt)
    for pts in label_name_to_pts.values():
        for other in pts[1:]:
            _union(pts[0], other)

    root_to_points: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for pt in list(parent.keys()):
        root_to_points[_find(pt)].append(pt)

    root_to_labels: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for pt, names in label_points.items():
        r = _find(pt)
        for n in names:
            if n not in root_to_labels[r]:
                root_to_labels[r].append(n)

    root_to_net: Dict[Tuple[int, int], str] = {}
    used_names: Set[str] = set()
    auto_idx = 1
    for r in sorted(root_to_points.keys(), key=lambda p: (p[1], p[0])):
        lbls = root_to_labels.get(r, [])
        if "0" in lbls:
            net_name = "0"
        elif lbls:
            net_name = lbls[0]
        else:
            while f"N{auto_idx:03d}" in used_names:
                auto_idx += 1
            net_name = f"N{auto_idx:03d}"
            auto_idx += 1
        root_to_net[r] = net_name
        used_names.add(net_name)

    point_to_net: Dict[Tuple[int, int], str] = {}
    for r, pts in root_to_points.items():
        nm = root_to_net[r]
        for pt in pts:
            point_to_net[pt] = nm
    return point_to_net


def project_trace_to_schematic_grid(
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """
    Spatially-indexed O(N) projection of an already-traced (or stitched multi-tile)
    `GraphTraceResult` onto the LTspice 16-unit schematic grid with strict zero-false-short
    and zero-grid-split guarantees.
    """
    # 0. Ensure grid-aligned IC geometry (`custom_bbox` & `custom_pins`) is populated
    for el, comp in zip(comp_elements, components):
        if not comp.custom_pins:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch)

    # 1. Assign traced nets to each component's exact LTspice / custom IC pins
    comp_pin_tnet: Dict[str, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        pin_assign = _assign_touches_to_world_pins(
            c_idx,
            el,
            comp,
            wpins,
            trace.comp_touches.get(c_idx, []),
            trace.net_to_comp_indices,
            phys_is_horiz=trace.two_pin_is_horiz.get(c_idx),
            traced_segments=trace.traced_segments,
        )
        comp_pin_tnet[comp.id] = pin_assign

    # 2. Prevent accidental cross-net pin coordinate collisions on the 16-unit grid
    #    Anchor multi-pin custom ICs first so discrete parts nudge around ICs cleanly.
    occupied_pin_net: Dict[Tuple[int, int], str] = {}
    collision_order = sorted(components, key=lambda c: (0 if c.custom_pins else 1))
    for comp in collision_order:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)

        def _has_cross_net_collision(dx_off: int, dy_off: int) -> bool:
            for wp in wpins:
                pt = (int(wp["x"]) + dx_off, int(wp["y"]) + dy_off)
                my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                if pt in occupied_pin_net and occupied_pin_net[pt] != my_net:
                    return True
            return False

        if _has_cross_net_collision(0, 0):
            for step in (16, 32, 48):
                moved = False
                for dx_o, dy_o in (
                    (step, 0), (-step, 0), (0, step), (0, -step),
                    (step, step), (-step, step), (step, -step), (-step, -step),
                ):
                    if not _has_cross_net_collision(dx_o, dy_o):
                        comp.x += dx_o
                        comp.y += dy_o
                        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                        moved = True
                        break
                if moved:
                    break

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            occupied_pin_net[pt] = my_net

    pin_coord_to_tnet: Dict[Tuple[int, int], str] = {}
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    pins_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    pins_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    pin_coord_to_side: Dict[Tuple[int, int], str] = {}
    custom_connected_pin_coords: Dict[Tuple[int, int], str] = {}
    pin_coord_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    for comp in components:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        has_custom = bool(comp.custom_pins)
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            pt = (int(wp["x"]), int(wp["y"]))
            pname = wp["name"]
            if wp.get("connected", True) is not False:
                pin_coord_counts[pt] += 1
            if wp.get("side") in ("T", "B", "L", "R"):
                pin_coord_to_side[pt] = str(wp["side"])
            if pname in pin_assign:
                tn = pin_assign[pname]
                pin_coord_to_tnet[pt] = tn
                tnet_to_pin_coords[tn].append(pt)
                if has_custom and wp.get("connected", True) is not False:
                    custom_connected_pin_coords[pt] = tn
            else:
                tn = pin_coord_to_tnet.setdefault(pt, f"__NC_{comp.id}_{pname}")
            pins_by_y[pt[1]].append((pt[0], tn))
            pins_by_x[pt[0]].append((pt[1], tn))

    # 3. Spatial indexes for O(1) conflict checking on orthogonal wires & IC interiors
    ic_world_boxes = _get_ic_world_boxes(components)
    two_pin_bodies: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) == 2:
            px1, py1 = int(wpins[0]["x"]), int(wpins[0]["y"])
            px2, py2 = int(wpins[1]["x"]), int(wpins[1]["y"])
            two_pin_bodies.append(((px1, py1), (px2, py2)))
            if py1 == py2:
                h_bodies_by_y[py1].append((min(px1, px2), max(px1, px2)))
            elif px1 == px2:
                v_bodies_by_x[px1].append((min(py1, py2), max(py1, py2)))

    # Spatial buckets of accepted wires (snapped to 16-unit multiples)
    h_wires_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    v_wires_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    h_endpoints_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
    v_endpoints_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

    accepted_wires: List[Tuple[int, int, int, int, str]] = []
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    seen_wire_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def _seg_conflicts_with_foreign_fast(x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        if x1 == x2 and y1 == y2:
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, ic_world_boxes):
            return True
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            for px, pnet in pins_by_y.get(y1, ()):
                if pnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
            for blo, bhi in h_bodies_by_y.get(y1, ()):
                if lo < blo and hi > bhi:
                    return True
            for fx_lo, fx_hi, fnet in h_wires_by_y.get(y1, ()):
                if fnet != net_name and min(hi, fx_hi) + 2 >= max(lo, fx_lo):
                    return True
            for end_x in (lo, hi):
                for fy_lo, fy_hi, fnet in v_wires_by_x.get(end_x, ()):
                    if fnet != net_name and fy_lo - 2 <= y1 <= fy_hi + 2:
                        return True
            for fx, fnet in v_endpoints_by_y.get(y1, ()):
                if fnet != net_name and lo - 2 <= fx <= hi + 2:
                    return True
            return False
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            for py, pnet in pins_by_x.get(x1, ()):
                if pnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
            for blo, bhi in v_bodies_by_x.get(x1, ()):
                if lo < blo and hi > bhi:
                    return True
            for fy_lo, fy_hi, fnet in v_wires_by_x.get(x1, ()):
                if fnet != net_name and min(hi, fy_hi) + 2 >= max(lo, fy_lo):
                    return True
            for end_y in (lo, hi):
                for fx_lo, fx_hi, fnet in h_wires_by_y.get(end_y, ()):
                    if fnet != net_name and fx_lo - 2 <= x1 <= fx_hi + 2:
                        return True
            for fy, fnet in h_endpoints_by_x.get(x1, ()):
                if fnet != net_name and lo - 2 <= fy <= hi + 2:
                    return True
            return False
        return True

    def _try_add_wire(x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b:
            return False
        if a[0] != b[0] and a[1] != b[1]:
            return False
        key = (a, b) if a <= b else (b, a)
        if key in seen_wire_keys:
            return False
        if _seg_conflicts_with_foreign_fast(a[0], a[1], b[0], b[1], net_name):
            return False
        seen_wire_keys.add(key)
        accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
        wires_by_net[net_name].append((a[0], a[1], b[0], b[1]))
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            h_wires_by_y[a[1]].append((lo, hi, net_name))
            h_endpoints_by_x[lo].append((a[1], net_name))
            h_endpoints_by_x[hi].append((a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            v_wires_by_x[a[0]].append((lo, hi, net_name))
            v_endpoints_by_y[lo].append((a[0], net_name))
            v_endpoints_by_y[hi].append((a[0], net_name))
        return True

    def _point_has_foreign_wire(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for x_lo, x_hi, fnet in h_wires_by_y.get(py, ()):
            if fnet != net_name and x_lo - 2 <= px <= x_hi + 2:
                return True
        for y_lo, y_hi, fnet in v_wires_by_x.get(px, ()):
            if fnet != net_name and y_lo - 2 <= py <= y_hi + 2:
                return True
        return False

    def _point_on_any_wire(pt: Tuple[int, int]) -> bool:
        px, py = pt
        for x_lo, x_hi, _ in h_wires_by_y.get(py, ()):
            if x_lo - 2 <= px <= x_hi + 2:
                return True
        for y_lo, y_hi, _ in v_wires_by_x.get(px, ()):
            if y_lo - 2 <= py <= y_hi + 2:
                return True
        return False

    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        net_name = s.net_name
        gx1, gy1 = px_to_sch(s.x1, s.y1)
        gx2, gy2 = px_to_sch(s.x2, s.y2)
        if gx1 == gx2 and gy1 == gy2:
            continue
        for cx1, cy1, cx2, cy2 in _clip_seg_outside_ic_boxes(gx1, gy1, gx2, gy2, ic_world_boxes):
            if _try_add_wire(cx1, cy1, cx2, cy2, net_name):
                continue
            if cy1 == cy2:
                lo, hi = min(cx1, cx2), max(cx1, cx2)
                for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                    if hi - d_hi > lo + d_lo and _try_add_wire(lo + d_lo, cy1, hi - d_hi, cy1, net_name):
                        break
            elif cx1 == cx2:
                lo, hi = min(cy1, cy2), max(cy1, cy2)
                for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                    if hi - d_hi > lo + d_lo and _try_add_wire(cx1, lo + d_lo, cx1, hi - d_hi, net_name):
                        break

    # Connect component pins (including every connected custom IC pin) to same-net projected wires
    # via conflict-free orthogonal stubs & outward-first Manhattan doglegs!
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = wires_by_net.get(tnet)
        if not same_wires:
            continue
        for px, py in pcoords:
            already_on = False
            for x1, y1, x2, y2 in same_wires:
                if (y1 == y2 == py and min(x1, x2) - 2 <= px <= max(x1, x2) + 2) or (
                    x1 == x2 == px and min(y1, y2) - 2 <= py <= max(y1, y2) + 2
                ):
                    already_on = True
                    break
            if already_on:
                continue
            pside = pin_coord_to_side.get((px, py))
            is_ic_pin = (px, py) in custom_connected_pin_coords
            max_search_d = 128.0 if is_ic_pin else 96.0
            best_target: Optional[Tuple[int, int]] = None
            best_score = max_search_d + 64.0
            for x1, y1, x2, y2 in same_wires:
                if y1 == y2:
                    tx = snap_to_grid(min(max(px, min(x1, x2)), max(x1, x2)))
                    ty = y1
                else:
                    tx = x1
                    ty = snap_to_grid(min(max(py, min(y1, y2)), max(y1, y2)))
                d = math.hypot(px - tx, py - ty)
                if d >= max_search_d:
                    continue
                score = d
                if is_ic_pin and pside:
                    outward = (
                        (pside == "T" and ty <= py)
                        or (pside == "B" and ty >= py)
                        or (pside == "L" and tx <= px)
                        or (pside == "R" and tx >= px)
                    )
                    if not outward:
                        score += 48.0
                    if (pside in ("T", "B") and tx == px) or (pside in ("L", "R") and ty == py):
                        score -= 8.0
                if score < best_score:
                    best_score = score
                    best_target = (tx, ty)
            if best_target is not None:
                tx, ty = best_target
                routed = False
                if px == tx or py == ty:
                    if _try_add_wire(px, py, tx, ty, tnet):
                        routed = True
                if not routed and px != tx and py != ty:
                    if is_ic_pin and pside in ("T", "B"):
                        elbows = ((px, ty), (tx, py))
                    elif is_ic_pin and pside in ("L", "R"):
                        elbows = ((tx, py), (px, ty))
                    else:
                        elbows = ((tx, py), (px, ty))
                    for ex, ey in elbows:
                        if not _seg_conflicts_with_foreign_fast(px, py, ex, ey, tnet) and not _seg_conflicts_with_foreign_fast(
                            ex, ey, tx, ty, tnet
                        ):
                            _try_add_wire(px, py, ex, ey, tnet)
                            _try_add_wire(ex, ey, tx, ty, tnet)
                            routed = True
                            break
                if (not routed) and is_ic_pin and pside in ("T", "B", "L", "R"):
                    for step_out in (16, 32):
                        if pside == "T":
                            p1, p2 = (px, py - step_out), (tx, py - step_out)
                        elif pside == "B":
                            p1, p2 = (px, py + step_out), (tx, py + step_out)
                        elif pside == "L":
                            p1, p2 = (px - step_out, py), (px - step_out, ty)
                        else:
                            p1, p2 = (px + step_out, py), (px + step_out, ty)
                        legs = [(px, py, p1[0], p1[1]), (p1[0], p1[1], p2[0], p2[1]), (p2[0], p2[1], tx, ty)]
                        non_zero = [lg for lg in legs if (lg[0], lg[1]) != (lg[2], lg[3])]
                        if non_zero and all(
                            not _seg_conflicts_with_foreign_fast(lx1, ly1, lx2, ly2, tnet)
                            for lx1, ly1, lx2, ly2 in non_zero
                        ):
                            for lx1, ly1, lx2, ly2 in non_zero:
                                _try_add_wire(lx1, ly1, lx2, ly2, tnet)
                            break

    def _point_on_same_net_wire(pt: Tuple[int, int], net_name: Optional[str]) -> bool:
        px, py = pt
        for x_lo, x_hi, wnet in h_wires_by_y.get(py, ()):
            if (net_name is None or wnet == net_name) and x_lo - 2 <= px <= x_hi + 2:
                return True
        for y_lo, y_hi, wnet in v_wires_by_x.get(px, ()):
            if (net_name is None or wnet == net_name) and y_lo - 2 <= py <= y_hi + 2:
                return True
        return False

    # 4. Build NetLabelModels (grounds & OCR rail flags) BEFORE overshoot trimming so
    #    every wire-anchored ground/net label coordinate is protected and never orphaned.
    labels: List[NetLabelModel] = []
    placed_label_keys: Set[Tuple[str, int, int]] = set()
    lbl_id_num = 1

    def _add_label(name: str, x: int, y: int) -> Optional[str]:
        nonlocal lbl_id_num
        gx, gy = snap_to_grid(x), snap_to_grid(y)
        key = (name, gx, gy)
        if key in placed_label_keys:
            return None
        lid = f"lbl{lbl_id_num}"
        lbl_id_num += 1
        labels.append(NetLabelModel(id=lid, name=name, x=gx, y=gy))
        placed_label_keys.add(key)
        return lid

    # 4a. Emit GND "0" labels for valid ground symbols
    gnd_wires = wires_by_net.get("0", [])
    for g in trace.valid_gnd_elements:
        port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
        if port is None and g.ports:
            port = g.ports[0]
        gx, gy = (
            px_to_sch(float(port["x"]), float(port["y"]))
            if port and "x" in port and "y" in port
            else px_to_sch(g.cx, float(g.bbox[1]))
        )
        best_pt = (gx, gy)
        if not _point_on_same_net_wire(best_pt, "0"):
            best_d = 48.0
            for x1, y1, x2, y2 in gnd_wires:
                for pt in ((x1, y1), (x2, y2)):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
        if pin_coord_to_tnet.get(best_pt, "0") == "0" and not _point_has_foreign_wire(best_pt, "0"):
            _add_label("0", best_pt[0], best_pt[1])
        else:
            _add_label("0", gx, gy + 16)

    # 4b. Emit OCR net flags safely on their own traced net
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if not is_glob:
            if lname.upper() in used_non_global_flag_names:
                continue
            used_non_global_flag_names.add(lname.upper())

        cand_wires = wires_by_net.get(target_tnet, []) if target_tnet is not None else []
        best_pt = (lx, ly)
        if not _point_on_same_net_wire(best_pt, target_tnet):
            best_d = 64.0
            for x1, y1, x2, y2 in cand_wires:
                for pt in ((x1, y1), (x2, y2)):
                    d = math.hypot(pt[0] - lx, pt[1] - ly)
                    if d < best_d:
                        best_d = d
                        best_pt = pt

        collides_foreign = (
            target_tnet is not None
            and (
                (best_pt in pin_coord_to_tnet and pin_coord_to_tnet[best_pt] != target_tnet)
                or _point_has_foreign_wire(best_pt, target_tnet)
            )
        )
        if collides_foreign:
            best_pt = (lx, ly)
            if _point_on_any_wire(best_pt) or best_pt in pin_coord_to_tnet:
                continue

        lid = _add_label(lname, best_pt[0], best_pt[1])
        if lid is not None:
            for tok in ocr_tokens:
                if (
                    tok.role == "net"
                    and tok.assigned_element_id is None
                    and abs(tok.cx - float(nf["cx"])) <= 1.5
                    and abs(tok.cy - float(nf["cy"])) <= 1.5
                ):
                    tok.assigned_element_id = lid
                    break

    # Trim dead-end overshoot stubs past T-junctions & L-corners while protecting ALL pins & labels,
    # then rebuild WireModels and emit crisp JunctionModels ONLY at true degree >= 3 intersections!
    protected_points: Set[Tuple[int, int]] = set(pin_coord_to_tnet.keys())
    for lbl in labels:
        protected_points.add((int(lbl.x), int(lbl.y)))

    accepted_wires = _trim_junction_overshoot_stubs(
        accepted_wires,
        protected_points,
        two_pin_bodies=two_pin_bodies,
        pin_points=set(pin_coord_to_tnet.keys()),
    )
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pin_coord_to_tnet)

    # 5. Fast Indexed Topology Verification Pass (exact match to extract_topology)
    point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, labels)

    topo_net_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pin_coord_to_tnet.items():
        if tn.startswith("__NC_"):
            continue
        t_net = point_to_net.get(pt)
        if t_net is not None:
            topo_net_to_tnets[t_net].add(tn)

    merged_topo_nets = {k for k, v in topo_net_to_tnets.items() if len(v) > 1}
    if merged_topo_nets:
        bad_lbl_ids: Set[str] = set()
        for l in labels:
            lpt = (int(l.x), int(l.y))
            if point_to_net.get(lpt) in merged_topo_nets:
                p_tn = pin_coord_to_tnet.get(lpt)
                if p_tn and p_tn != l.name:
                    bad_lbl_ids.add(l.id)
        if bad_lbl_ids:
            labels = [l for l in labels if l.id not in bad_lbl_ids]
            point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, labels)

    existing_label_names = {l.name for l in labels}
    tnet_to_emit_name: Dict[str, str] = {}
    safe_idx = 1
    for tnet, pcoords in sorted(tnet_to_pin_coords.items()):
        if tnet == "0":
            tnet_to_emit_name[tnet] = "0"
            continue
        if len(set(pcoords)) < 2 and tnet not in existing_label_names:
            continue
        cand_name = tnet
        is_auto_n = bool(re.fullmatch(r"N\d{3,}", cand_name))
        conflict_lbl = is_auto_n
        if not conflict_lbl:
            my_topo_nets = {point_to_net.get(pt) for pt in pcoords}
            for l in labels:
                if l.name == cand_name:
                    l_topo_net = point_to_net.get((int(l.x), int(l.y)))
                    if l_topo_net not in my_topo_nets:
                        conflict_lbl = True
                        break
        if conflict_lbl:
            while (
                f"NET{safe_idx:03d}" in existing_label_names
                or f"NET{safe_idx:03d}" in tnet_to_emit_name.values()
            ):
                safe_idx += 1
            cand_name = f"NET{safe_idx:03d}"
        tnet_to_emit_name[tnet] = cand_name

    for tnet, emit_name in tnet_to_emit_name.items():
        pcoords = sorted(set(tnet_to_pin_coords[tnet]))
        if not pcoords:
            continue
        by_topo_cluster: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for pt in pcoords:
            by_topo_cluster[point_to_net.get(pt, f"__solo_{pt}")].append(pt)
        need_label = (emit_name == "0") or (len(by_topo_cluster) > 1)
        if need_label:
            for cluster_net, pts_in_c in by_topo_cluster.items():
                if emit_name == "0" and cluster_net == "0":
                    continue
                if cluster_net == emit_name and len(by_topo_cluster) == 1:
                    continue
                rep_pt = pts_in_c[0]
                _add_label(emit_name, rep_pt[0], rep_pt[1])

    # 5c. Guarantee NO connected custom IC pin is left floating on large sheets (O(1) spatial check!)
    if custom_connected_pin_coords:
        final_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        final_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        final_wires_by_net: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for x1, y1, x2, y2, wn in accepted_wires:
            if y1 == y2:
                final_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
            elif x1 == x2:
                final_v_by_x[x1].append((min(y1, y2), max(y1, y2)))
            final_wires_by_net[wn].append((x1, y1))
            final_wires_by_net[wn].append((x2, y2))

        def _pt_on_final_wire(pt_c: Tuple[int, int]) -> bool:
            px_c, py_c = pt_c
            for lo, hi in final_h_by_y.get(py_c, ()):
                if lo - 2 <= px_c <= hi + 2:
                    return True
            for lo, hi in final_v_by_x.get(px_c, ()):
                if lo - 2 <= py_c <= hi + 2:
                    return True
            return False

        lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
        used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
        for pt, tnet in sorted(custom_connected_pin_coords.items()):
            if _pt_on_final_wire(pt) or (pt in lbl_pts_now) or (pin_coord_counts.get(pt, 0) > 1):
                continue
            emit_name = tnet_to_emit_name.get(tnet)
            if not emit_name:
                if tnet == "0":
                    emit_name = "0"
                elif (not re.fullmatch(r"N\d{3,}", tnet)) and (tnet not in used_lbl_names_now):
                    emit_name = tnet
                else:
                    while f"NET{safe_idx:03d}" in used_lbl_names_now:
                        safe_idx += 1
                    emit_name = f"NET{safe_idx:03d}"
                tnet_to_emit_name[tnet] = emit_name
                used_lbl_names_now.add(emit_name)
            if _add_label(emit_name, pt[0], pt[1]) is not None:
                lbl_pts_now.add(pt)
            net_wire_pts = final_wires_by_net.get(tnet)
            if net_wire_pts:
                near_wpt = min(net_wire_pts, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
                if pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                    if _add_label(emit_name, near_wpt[0], near_wpt[1]) is not None:
                        lbl_pts_now.add(near_wpt)

    return sch_wires, sch_junctions, labels
