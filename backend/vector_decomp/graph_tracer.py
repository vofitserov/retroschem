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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    WireModel,
)
from ..common.color import chromatic_mask
from ..common.scale import param as _sp, px as _spx
from ..netlist import point_on_segment
from ..vintage_library import (
    build_inline_transistor_custom_pins,
    get_world_pins,
    is_inline_transistor,
    snap_to_grid,
    transform_point,
)
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .transistor_pins import detect_inline_transistor_pins, resolve_transistor_pins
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
    promoted_boundary_flags: List[Dict[str, Any]] = field(default_factory=list)


# Mapping from YOLOv11n-pose / detector schema pin names -> LTspice SYMBOL_LIBRARY pin names
_VISION_PIN_TO_LTSPICE: Dict[str, Dict[str, str]] = {
    "res": {"p0": "1", "p1": "2"},
    "varres": {"p0": "1", "p1": "2", "W": "W"},
    "cap": {"p0": "1", "p1": "2"},
    "varcap": {"p0": "1", "p1": "2"},
    "polcap": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "ind": {
        "p0": "1",
        "p1": "2",
        "tap": "TAP",
        "CT": "TAP",
        "TAP": "TAP",
        "tap1": "TAP1",
        "TAP1": "TAP1",
        "tap2": "TAP2",
        "TAP2": "TAP2",
        "tap3": "TAP3",
        "TAP3": "TAP3",
        "tap4": "TAP4",
        "TAP4": "TAP4",
    },
    "ind_tapped": {
        "p0": "1",
        "p1": "2",
        "tap": "TAP",
        "CT": "TAP",
        "TAP": "TAP",
        "tap1": "TAP1",
        "TAP1": "TAP1",
        "tap2": "TAP2",
        "TAP2": "TAP2",
        "tap3": "TAP3",
        "TAP3": "TAP3",
        "tap4": "TAP4",
        "TAP4": "TAP4",
    },
    "diode": {"anode": "A", "cathode": "K", "A": "A", "K": "K"},
    "zener": {"anode": "A", "cathode": "K", "A": "A", "K": "K"},
    "voltage": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "current": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "npn": {"B": "B", "C": "C", "E": "E"},
    "pnp": {"B": "B", "C": "C", "E": "E"},
    "njf": {"G": "G", "D": "D", "S": "S"},
    "pjf": {"G": "G", "D": "D", "S": "S"},
    "nmos": {"G": "G", "D": "D", "S": "S"},
    "pmos": {"G": "G", "D": "D", "S": "S"},
    "opamp": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "opamp2": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "transformer": {"pri1": "P1", "pri2": "P2", "sec1": "S1", "sec2": "S2"},
    "crystal": {"p0": "1", "p1": "2", "gnd": "GND", "1": "1", "2": "2", "3": "GND", "GND": "GND"},
    "ic": {"p0": "IN1", "p1": "IN2", "p2": "OUT1", "p3": "OUT2"},
    "antenna": {"p0": "RF"},
    "ext_port": {"pin": "1", "p0": "1", "1": "1"},
}

_TRANSISTOR_TYPES: frozenset[str] = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})
_SYMMETRIC_2PIN_TYPES: frozenset[str] = frozenset({"cap", "varcap", "res", "ind", "crystal"})
_POLARIZED_2PIN_TYPES: frozenset[str] = frozenset({"polcap", "diode", "zener", "voltage", "current"})
_DIR_VECS: Dict[str, Tuple[float, float]] = {
    "L": (-1.0, 0.0),
    "R": (1.0, 0.0),
    "T": (0.0, -1.0),
    "B": (0.0, 1.0),
}


def _is_tapped_coil(el: DetectedElement) -> bool:
    """Return True if `el` is a middle-tapped / 3+-pin inductor."""
    if el.comp_type == "ind_tapped":
        return True
    if el.comp_type != "ind":
        return False
    ann = el.annotations or {}
    if ann.get("is_tapped_coil") or ann.get("coil_taps"):
        return True
    return any(
        bool(p.get("is_middle_tap"))
        or str(p.get("name", "")).strip().lower().startswith("tap")
        or str(p.get("name", "")).strip().upper() == "CT"
        for p in (el.ports or ())
    )


def _max_zero_run(hits: np.ndarray) -> int:
    """Return the longest contiguous run of False values in a 1D boolean array."""
    max_z = 0
    cur_z = 0
    for h_val in hits:
        if not h_val:
            cur_z += 1
            if cur_z > max_z:
                max_z = cur_z
        else:
            cur_z = 0
    return max_z


def _expand_plate_edges(
    solid_bin: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    is_horiz: bool,
    max_ext: int,
) -> Tuple[int, int, int, int]:
    """Absorb thick capacitor/diode plate bars sticking slightly outside bbox."""
    h, w = solid_bin.shape
    if is_horiz:
        perp_thr = max(9, int(round(bh * 0.42)))
        ya_p, yb_p = max(0, by - 2), min(h, by + bh + 2)
        for _ in range(max_ext):
            if 0 <= x0 - 1 < w:
                ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x0 - 1] > 0)[0]
                if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                    x0 -= 1
                    continue
            break
        for _ in range(max_ext):
            if 0 <= x1 < w:
                ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x1] > 0)[0]
                if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                    x1 += 1
                    continue
            break
    else:
        perp_thr = max(9, int(round(bw * 0.42)))
        xa_p, xb_p = max(0, bx - 2), min(w, bx + bw + 2)
        for _ in range(max_ext):
            if 0 <= y0 - 1 < h:
                xs_ink = np.nonzero(solid_bin[y0 - 1, xa_p:xb_p] > 0)[0]
                if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                    y0 -= 1
                    continue
            break
        for _ in range(max_ext):
            if 0 <= y1 < h:
                xs_ink = np.nonzero(solid_bin[y1, xa_p:xb_p] > 0)[0]
                if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                    y1 += 1
                    continue
            break
    return x0, x1, y0, y1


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

    # 1. Exact port coordinates ONLY when 2 genuine opposite-side ports (or 2 vision keypoints) exist.
    #    For `ind` / `ind_tapped` (which may carry 3-4+ ports with middle taps), always check the
    #    explicit `p0`/`p1` end keypoints directly so side-exit taps never flip the winding axis!
    if el.comp_type in ("ind", "ind_tapped"):
        end_pts = [
            (float(p["x"]), float(p["y"]))
            for p in (el.ports or ())
            if str(p.get("name", "")).lower() in ("p0", "p1", "1", "2") and "x" in p and "y" in p
        ]
        if len(end_pts) == 2:
            dx = abs(end_pts[1][0] - end_pts[0][0])
            dy = abs(end_pts[1][1] - end_pts[0][1])
            min_sep = max(10.0, 0.38 * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy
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


def _paint_ic_pin_badges(m: np.ndarray, el: DetectedElement) -> None:
    """Mask circled pin badges `(x, y, badge_radius)` so touching badge outlines never short pins."""
    for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
        br = float(pin_d.get("badge_radius", 0.0) or 0.0)
        if br > 0.0 and "x" in pin_d and "y" in pin_d:
            cv2.circle(
                m,
                (int(round(float(pin_d["x"]))), int(round(float(pin_d["y"])))),
                int(round(br + 2.0)),
                255,
                -1,
            )


def _triangle_body_polygon(el: DetectedElement, vg: VectorGraph) -> np.ndarray:
    """Op-amp triangle: annotated vertices, else best-overlapping vector triangle, else bbox by rotation."""
    bx, by, bw, bh = el.bbox
    tri_verts_ann = (el.annotations or {}).get("tri_vertices")
    if isinstance(tri_verts_ann, (list, tuple)) and len(tri_verts_ann) == 3:
        return np.round(np.asarray(tri_verts_ann, dtype=np.float32)).astype(np.int32)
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
        return np.round(np.asarray(best_tri.vertices, dtype=np.float32)).astype(np.int32)
    rot = (el.rotation or "R0").upper()
    if rot == "R180":
        return np.array([[bx + bw, by], [bx + bw, by + bh], [bx, int(round(el.cy))]], dtype=np.int32)
    if rot == "R90":
        return np.array([[bx, by], [bx + bw, by], [int(round(el.cx)), by + bh]], dtype=np.int32)
    if rot == "R270":
        return np.array([[bx, by + bh], [bx + bw, by + bh], [int(round(el.cx)), by]], dtype=np.int32)
    return np.array([[bx, by], [bx, by + bh], [bx + bw, int(round(el.cy))]], dtype=np.int32)


def _paint_triangle_body(m: np.ndarray, el: DetectedElement, vg: VectorGraph, stroke_w: float) -> np.ndarray:
    """Filled op-amp triangle, dilated past thick borders, plus circled pin badges."""
    cv2.fillConvexPoly(m, _triangle_body_polygon(el, vg), 255)
    # Clear thick triangle borders completely so no sliver can short IN+ to IN-
    dk = max(7, int(math.ceil(stroke_w * 3.2)) | 1)
    dk = min(13, dk | 1)
    m = cv2.dilate(m, np.ones((dk, dk), dtype=np.uint8))
    _paint_ic_pin_badges(m, el)
    return m


def _paint_round_body(
    m: np.ndarray, el: DetectedElement, vg: VectorGraph, h: int, w: int, pad_stroke: int
) -> None:
    """Transistors and voltage/current sources: matched circle, inscribed ellipse, or bbox."""
    bx, by, bw, bh = el.bbox
    ctype = el.comp_type
    circled = bool((el.vector_evidence or {}).get("circled", False))
    is_tr = ctype in _TRANSISTOR_TYPES
    edge_clipped = (
        is_tr
        and (bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2))
    )
    matched_circle = None
    min_circ_r = max(9.0, 0.34 * max(bw, bh) if is_tr else 9.0)
    if (not edge_clipped) and (
        circled or (min(bw, bh) >= 22 and abs(bw - bh) <= max(16, int(0.38 * max(bw, bh))))
    ):
        for c in getattr(vg, "circles", []) or []:
            if not c.is_filled_dot and c.radius >= min_circ_r:
                if math.hypot(c.cx - el.cx, c.cy - el.cy) <= max(12.0, 0.35 * max(bw, bh)):
                    if matched_circle is None or c.radius > matched_circle.radius:
                        matched_circle = c
    if edge_clipped:
        # Tile-edge-clipped transistor: cover the visible bbox so half-circles never
        # leak fake arc segments, leaving external leads intact.
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + max(2, bw) + 1), min(h, by + max(2, bh) + 1)
        m[y0:y1, x0:x1] = 255
    elif matched_circle is not None:
        rad_c = max(int(math.ceil(matched_circle.radius)) + pad_stroke + 2, int(round(0.46 * min(bw, bh))))
        cv2.circle(
            m,
            (int(round(matched_circle.cx)), int(round(matched_circle.cy))),
            rad_c,
            255,
            -1,
        )
        if is_tr:
            # Also cover the inscribed bbox ellipse so slightly elliptical / stippled
            # large circles never leave outer ring arcs unmasked.
            cv2.ellipse(
                m,
                (int(round(el.cx)), int(round(el.cy))),
                (max(2, int(round(0.5 * bw)) + 1), max(2, int(round(0.5 * bh)) + 1)),
                0,
                0,
                360,
                255,
                -1,
            )
    elif is_tr and (circled or (min(bw, bh) >= 24 and abs(bw - bh) <= max(16, int(0.35 * max(bw, bh))))):
        # Tight inscribed ellipse covers the round body without choking exiting leads
        cv2.ellipse(
            m,
            (int(round(el.cx)), int(round(el.cy))),
            (max(2, int(round(0.5 * bw)) + 2), max(2, int(round(0.5 * bh)) + 2)),
            0,
            0,
            360,
            255,
            -1,
        )
    elif circled and min(bw, bh) >= 20:
        rad = int(math.ceil(0.5 * min(bw, bh))) + pad_stroke + 1
        cv2.circle(m, (int(round(el.cx)), int(round(el.cy))), rad, 255, -1)
    else:
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + max(2, bw)), min(h, by + max(2, bh))
        m[y0:y1, x0:x1] = 255


def _vision_pin_points(el: DetectedElement) -> List[Tuple[float, float]]:
    if el.comp_type in ("ind", "ind_tapped"):
        end_vis = [
            (float(p["x"]), float(p["y"]))
            for p in (el.ports or ())
            if p.get("source") == "vision"
            and str(p.get("name", "")).lower() in ("p0", "p1", "1", "2")
            and "x" in p
            and "y" in p
        ]
        if len(end_vis) == 2:
            return end_vis
    return [
        (float(p["x"]), float(p["y"]))
        for p in el.ports[:2]
        if p.get("source") == "vision" and "x" in p and "y" in p
    ]


def _paint_capacitor_body(
    m: np.ndarray, el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> None:
    """Capacitor plates fully covered (never inset along plate faces), keypoint-limited transversely."""
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    x0, x1 = max(0, bx - pad_stroke), min(w, bx + bw + pad_stroke)
    y0, y1 = max(0, by - pad_stroke), min(h, by + bh + pad_stroke)
    vis_pts = _vision_pin_points(el)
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
    x0, x1, y0, y1 = _expand_plate_edges(
        solid_bin, x0, x1, y0, y1, bx, by, bw, bh, is_horiz, max(6, int(math.ceil(stroke_w * 2.5)))
    )
    m[y0:y1, x0:x1] = 255


def _paint_axial_body(
    m: np.ndarray, el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> None:
    """Resistors, inductors and diodes: bbox (keypoint-limited transversely); diodes expand to plates."""
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    ctype = el.comp_type
    axial_pad = pad_stroke if ctype in ("diode", "zener") else 0
    perp_pad = pad_stroke
    vis_pts = _vision_pin_points(el)
    has_kp_pair = (
        len(vis_pts) == 2
        and math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1]) >= 14.0
    )
    if is_horiz:
        x0, x1 = max(0, bx - axial_pad), min(w, bx + bw + axial_pad)
        y0, y1 = max(0, by - perp_pad), min(h, by + bh + perp_pad)
        if has_kp_pair:
            my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
            kp_span = abs(vis_pts[1][0] - vis_pts[0][0])
            max_half = max(16, min(24, int(round(kp_span * 0.34)))) if ctype == "res" else max(18, int(round(kp_span * 0.50)))
            if bh > max_half * 2 + 8:
                y0 = max(y0, int(round(my_k)) - max_half)
                y1 = min(y1, int(round(my_k)) + max_half)
    else:
        x0, x1 = max(0, bx - perp_pad), min(w, bx + bw + perp_pad)
        y0, y1 = max(0, by - axial_pad), min(h, by + bh + axial_pad)
        if has_kp_pair:
            mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
            kp_span = abs(vis_pts[1][1] - vis_pts[0][1])
            max_half = max(16, min(24, int(round(kp_span * 0.34)))) if ctype == "res" else max(18, int(round(kp_span * 0.50)))
            if bw > max_half * 2 + 8:
                x0 = max(x0, int(round(mx_k)) - max_half)
                x1 = min(x1, int(round(mx_k)) + max_half)
    if ctype in ("diode", "zener"):
        x0, x1, y0, y1 = _expand_plate_edges(
            solid_bin, x0, x1, y0, y1, bx, by, bw, bh, is_horiz, max(5, int(math.ceil(stroke_w * 2.0)))
        )
    m[y0:y1, x0:x1] = 255


def _is_3pin_crystal(el: DetectedElement) -> bool:
    return (
        int((el.annotations or {}).get("crystal_terminals", 0) or 0) == 3
        or any(str(p.get("name", "")).strip().lower() in ("gnd", "3") for p in (el.ports or ()))
    )


def _paint_crystal_body(
    m: np.ndarray, el: DetectedElement, h: int, w: int, is_horiz: Optional[bool], pad_stroke: int
) -> None:
    """Mask the piezo slab + electrode bars, leaving every lead tip exposed (`is_horiz` None = 3-pin)."""
    bx, by, bw, bh = el.bbox
    if is_horiz is not None:
        if is_horiz:
            x0 = max(0, bx + 2)
            x1 = min(w, bx + max(3, bw - 2))
            y0 = max(0, by - pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
        else:
            x0 = max(0, bx - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y0 = max(0, by + 2)
            y1 = min(h, by + max(3, bh - 2))
    else:
        inset = max(2, min(5, int(round(min(bw, bh) * 0.08))))
        x0 = max(0, bx + inset)
        x1 = min(w, bx + max(inset + 2, bw - inset))
        y0 = max(0, by + inset)
        y1 = min(h, by + max(inset + 2, bh - inset))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = 255


def _paint_ic_box_body(
    m: np.ndarray, el: DetectedElement, solid_bin: np.ndarray, stroke_w: float, pad_stroke: int
) -> None:
    """IC box grown past thick frame walls (ink coverage >= 0.30) + 1px clearance, plus pin badges."""
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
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
    y0 = max(0, y0 - 1)
    y1 = min(h, y1 + 1)
    x0 = max(0, x0 - 1)
    x1 = min(w, x1 + 1)
    m[y0:y1, x0:x1] = 255
    _paint_ic_pin_badges(m, el)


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

    - Capacitor / electrolytic plates are fully covered so plates never become fake wires.
    - Op-amp triangles use a stroke-aware dilation so thick edges never bridge pins.
    - DIP IC & transformer outlines are fully covered so box frames never short pins.
    - ext_port bodies stay empty so wires through the terminal post are never severed.
    """
    comp_body_mask = np.zeros((h, w), dtype=np.uint8)
    el_masks: List[np.ndarray] = []
    two_pin_is_horiz: Dict[int, bool] = {}
    pad_stroke = max(2, int(round(stroke_w * 0.65)))

    for idx, el in enumerate(comp_elements):
        m = np.zeros((h, w), dtype=np.uint8)
        bx, by, bw, bh = el.bbox
        ctype = el.comp_type
        if ctype in ("opamp", "opamp2") or (
            ctype == "ic" and str((el.annotations or {}).get("ic_shape") or "").lower() == "triangle"
        ):
            m = _paint_triangle_body(m, el, vg, stroke_w)
        elif ctype in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "voltage", "current"):
            _paint_round_body(m, el, vg, h, w, pad_stroke)
        elif ctype in ("cap", "varcap", "polcap"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            two_pin_is_horiz[idx] = is_horiz
            _paint_capacitor_body(m, el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype in ("res", "ind", "ind_tapped", "diode", "zener"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            if not _is_tapped_coil(el):
                two_pin_is_horiz[idx] = is_horiz
            _paint_axial_body(m, el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype == "crystal":
            crystal_horiz: Optional[bool] = None
            if not _is_3pin_crystal(el):
                crystal_horiz = _infer_2pin_is_horiz(el, solid_bin)
                two_pin_is_horiz[idx] = crystal_horiz
            _paint_crystal_body(m, el, h, w, crystal_horiz, pad_stroke)
        elif ctype == "antenna":
            m[max(0, by - 1) : min(h, by + max(1, bh - 4)), max(0, bx - 1) : min(w, bx + bw + 1)] = 255
        elif ctype == "ic":
            _paint_ic_box_body(m, el, solid_bin, stroke_w, pad_stroke)
        elif ctype == "ext_port":
            pass
        else:  # transformer: cover outer box edges so shafts never short pins
            m[
                max(0, by - pad_stroke) : min(h, by + bh + pad_stroke),
                max(0, bx - pad_stroke) : min(w, bx + bw + pad_stroke),
            ] = 255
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
    max_text_dim = max(int(_spx("trace_text_dim_floor")), int(round(stroke_w * _sp("trace_text_dim_k"))))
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

    # Also strip short non-wire text fragments surviving inside known RefDes/Value/Part-Number
    # OCR boxes when a glyph grazed a long wire (e.g. 'R21' touching the vertical B+ rail on
    # toshiba_sa500_val_001_opamp and bridging it into the adjacent R20/R21 dot!): protect ALL
    # long straight wires (>= 42px) and component/GND guard zones strictly!
    if ocr_tokens:
        long_k = max(int(_spx("trace_long_k_floor")), int(round(stroke_w * 11.0)))
        for tok in ocr_tokens:
            if tok.role not in ("refdes", "value", "part_number"):
                continue
            tx, ty, tw, th = [int(v) for v in tok.bbox]
            if tw < 12 or th < 12 or tw > 220 or th > 120:
                continue
            ix0, iy0 = max(0, tx + 1), max(0, ty + 1)
            ix1, iy1 = min(w, tx + tw - 1), min(h, ty + th - 1)
            if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
                continue
            if not np.any(cleaned[iy0:iy1, ix0:ix1] > 0):
                continue
            # Local ROI padded enough for directional long-wire protection
            pad_r = long_k + 4
            rx0, ry0 = max(0, ix0 - pad_r), max(0, iy0 - pad_r)
            rx1, ry1 = min(w, ix1 + pad_r), min(h, iy1 + pad_r)
            roi = (cleaned[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
            rh, rw = roi.shape
            prot_l = np.zeros_like(roi)
            if rw >= long_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((1, long_k), dtype=np.uint8)))
            if rh >= long_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((long_k, 1), dtype=np.uint8)))
            prot_l = cv2.dilate(prot_l, np.ones((3, 3), dtype=np.uint8))
            sub_prot = prot_l[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] > 0
            sub_guard = guard_mask[iy0:iy1, ix0:ix1]
            erase_here = (~sub_prot) & (~sub_guard)
            if np.any(erase_here):
                patch_c = cleaned[iy0:iy1, ix0:ix1]
                patch_c[erase_here] = 0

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
                # Drop razor-thin 1px crop-edge slivers hugging the outermost image boundary,
                # clipped border-hugging margin wires on thick scans (e.g. Yamaha CR-600 x=2),
                # AND short 1px text-removal residual hairlines on thick scans (e.g. IC102 y=365!)
                if stroke_w >= 1.8 and med_h <= 1.5 and (yc <= 1.0 or yc >= float(work_h - 2)):
                    continue
                if stroke_w >= 2.2 and (yc <= min(3.0, 0.85 * stroke_w) or yc >= float(work_h - 1) - min(3.0, 0.85 * stroke_w)):
                    continue
                if stroke_w >= 2.6 and med_h <= 1.05 and bw <= _spx("trace_hairline_max_len"):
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
            if stroke_w >= 2.2 and (yc <= min(3.0, 0.85 * stroke_w) or yc >= float(work_h - 1) - min(3.0, 0.85 * stroke_w)):
                continue
            if stroke_w >= 2.6 and med_h <= 1.05 and span <= 80:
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
    min_run = max(
        int(_spx("trace_min_run_floor")),
        min(int(_spx("trace_min_run_cap")), int(round(stroke_w * _sp("trace_min_run_k")))),
    )
    max_bus_t = max(int(_spx("trace_max_bus_floor")), int(round(stroke_w * _sp("trace_max_bus_k"))))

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
    armpit_fills = [float(np.mean(q > 0)) if q.size > 0 else 0.0 for q in quads]
    armpit_hits = sum(1 for f in armpit_fills if f >= 0.48)
    strong_armpits = sum(1 for f in armpit_fills if f >= 0.72)
    max_armpit = max(armpit_fills) if armpit_fills else 0.0
    armpit_sum = sum(armpit_fills)
    is_med_thick = stroke_w >= 2.0
    has_solid_armpit_support = (
        (not is_med_thick)
        or strong_armpits >= 2
        or armpit_sum >= 2.6
        or (max_armpit >= 0.99 and armpit_hits >= 3 and dt_excess >= max(2.2, 0.70 * stroke_w))
    )

    match_r = max(_spx("trace_match_r_floor"), stroke_w * _sp("trace_match_r_k"))
    j_conf = _best_nearby_conf(yolo_juncs, float(px), float(py), match_r)
    c_conf = _best_nearby_conf(yolo_crossings, float(px), float(py), match_r)
    vg_dot_conf = _best_nearby_conf(vg_dot_pts, float(px), float(py), max(8.0, stroke_w * 3.0))

    # 1. Strong solid black dot in the image (unmistakable circular bulge + >=3/4 armpits).
    #    On medium/thick vintage scans (stroke_w >= 2.0), require solid armpit ink support
    #    so blurred crossing meniscuses (0.50/0.25) never trigger false mega-shorts!
    strong_dt_thr = max(1.25, 0.42 * stroke_w)
    if dt_excess >= strong_dt_thr and armpit_hits >= 3 and has_solid_armpit_support:
        # Only let an overwhelmingly confident YOLO crossing override a marginal 3-armpit dot
        if (
            c_conf >= _sp("xing_c_conf_hi")
            and j_conf < _sp("xing_j_conf_lo")
            and armpit_hits < 4
            and dt_excess < max(2.2, 0.70 * stroke_w)
        ):
            return False, "yolo_crossing"
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    # 2. Very thick circular dot even if a label/arrow clipped 1-2 outer armpit probes
    if (
        dt_excess >= max(2.2, 0.75 * stroke_w)
        and armpit_hits >= 2
        and has_solid_armpit_support
        and c_conf < _sp("xing_c_conf_thick")
    ):
        return True, "dot_yolo" if j_conf >= 0.35 else "dot_img"

    # 3. Moderate image dot corroborated by YOLO junction or VectorGraph solid dot
    mod_dt_thr = max(0.85, 0.28 * stroke_w)
    if dt_excess >= mod_dt_thr and armpit_hits >= 2 and has_solid_armpit_support:
        if (j_conf >= 0.30 or vg_dot_conf > 0.0) and not (c_conf > j_conf + 0.25):
            return True, "dot_yolo" if j_conf >= 0.30 else "vg_dot"

    # 4. Crisp 1px GIF small junction dot (3x3 or 5x5 dot on 1px wire: armpits 3-4/4, smaller dt_excess)
    if stroke_w < 1.8 and armpit_hits >= 3 and dt_excess >= 0.65 and c_conf < 0.65:
        return True, "dot_img"

    # 5. High-confidence YOLO junction corroborated by >=2 filled armpits & clear bulge
    #    (never short a flat bare thick-bus crossing where only 0-1 armpit has noise!)
    if (
        j_conf >= _sp("xing_j_conf_min")
        and j_conf > c_conf + _sp("xing_j_margin")
        and dt_excess >= max(0.85, 0.28 * stroke_w)
        and armpit_hits >= 2
        and has_solid_armpit_support
    ):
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

def _merge_collinear_wire_segments(
    h_segs: List[TraceSegment],
    v_segs: List[TraceSegment],
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    border_tracks: Sequence[Tuple[str, float, float, float]],
    stroke_w: float,
    uf: _IntUnionFind,
) -> None:
    """Step 3a: Collinear continuation merging (never bridging across component bodies or borders)."""
    gap_tol = max(_spx("trace_gap_tol_floor"), stroke_w * _sp("trace_gap_tol_k"))
    for group, is_h in ((h_segs, True), (v_segs, False)):
        orient = "H" if is_h else "V"
        n_g = len(group)
        for i in range(n_g):
            sa = group[i]
            ca = sa.y1 if is_h else sa.x1
            a0, a1 = (min(sa.x1, sa.x2), max(sa.x1, sa.x2)) if is_h else (min(sa.y1, sa.y2), max(sa.y1, sa.y2))
            for j in range(i + 1, n_g):
                sb = group[j]
                cb = sb.y1 if is_h else sb.x1
                if abs(ca - cb) > max(3.5, 0.65 * (sa.hw + sb.hw) + 1.5):
                    continue
                b0, b1 = (min(sb.x1, sb.x2), max(sb.x1, sb.x2)) if is_h else (min(sb.y1, sb.y2), max(sb.y1, sb.y2))
                g0, g1 = (a1, b0) if a0 <= b0 else (b1, a0)
                gap = g1 - g0
                if gap > gap_tol:
                    continue
                mid_c = 0.5 * (ca + cb)
                if gap <= 1.0:
                    ov = 0.5 * (max(a0, b0) + min(a1, b1))
                    pts = (ov - 1, mid_c, ov + 1, mid_c) if is_h else (mid_c, ov - 1, mid_c, ov + 1)
                    if not _line_hits_mask(comp_body_mask, *pts):
                        uf.union(sa.id, sb.id)
                else:
                    if _is_on_border_track(orient, mid_c, g0, g1, border_tracks):
                        continue
                    pts = (g0, mid_c, g1, mid_c) if is_h else (mid_c, g0, mid_c, g1)
                    if _line_hits_mask(comp_body_mask, *pts):
                        continue
                    pad_c = max(1, int(round(max(sa.hw, sb.hw))))
                    if _line_ink_fraction(solid_bin, *pts, pad=pad_c) >= (0.50 if gap <= 4.0 else 0.72):
                        uf.union(sa.id, sb.id)


def _unify_hollow_terminal_circles(
    trace_segs: List[TraceSegment],
    vg: VectorGraph,
    comp_body_mask: np.ndarray,
    h: int,
    w: int,
    uf: _IntUnionFind,
) -> None:
    """Step 3b: Unify wires terminating directly on non-component hollow PCB/shield-can terminal rings."""
    for circ in getattr(vg, "circles", []) or []:
        if circ.is_filled_dot or not (5.0 <= circ.radius <= 18.0):
            continue
        ciy, cix = int(round(circ.cy)), int(round(circ.cx))
        if not (0 <= ciy < h and 0 <= cix < w) or comp_body_mask[ciy, cix] != 0:
            continue
        cr = circ.radius
        ring_tol = max(7.0, cr * 0.70)
        align_tol = max(5.5, cr * 0.65)
        attached: List[int] = []
        for s in trace_segs:
            is_h = s.orient == "H"
            c_axis = s.y1 if is_h else s.x1
            c_ref = circ.cy if is_h else circ.cx
            if abs(c_axis - c_ref) > align_tol:
                continue
            p_lo, p_hi = (min(s.x1, s.x2), max(s.x1, s.x2)) if is_h else (min(s.y1, s.y2), max(s.y1, s.y2))
            p_ref = circ.cx if is_h else circ.cy
            if (abs(p_hi - (p_ref - cr)) <= ring_tol and p_lo < p_ref - cr * 0.5) or (
                abs(p_lo - (p_ref + cr)) <= ring_tol and p_hi > p_ref + cr * 0.5
            ):
                attached.append(s.id)
        for other_id in attached[1:]:
            uf.union(attached[0], other_id)


def _verify_hv_endpoint_gap(
    solid_bin: np.ndarray,
    is_h_seg: bool,
    seg_clamped: float,
    perp_coord: float,
    seg_const: float,
    other_lo: float,
    other_hi: float,
    seg_hw: float,
    other_hw: float,
    w: int,
    h: int,
) -> bool:
    """
    Verify continuous ink across a small endpoint gap between an H and V segment using
    perpendicular-only half-width padding and local ink snapping (no along-axis dilation).
    """
    if abs(seg_clamped - perp_coord) <= 1.5:
        return True
    gap_pad = max(2, int(math.ceil(seg_hw)) + 1)
    sr_other = max(3, int(math.ceil(other_hw)) + 2)
    other_ref = int(round(min(max(seg_const, other_lo), other_hi)))
    perp_i = int(round(perp_coord))
    const_i = int(round(seg_const))

    # Snap target coordinate to actual local ink edge of the perpendicular wire
    eff_target = perp_coord
    if is_h_seg:
        x0 = max(0, perp_i - sr_other)
        roi = solid_bin[max(0, other_ref - 2) : min(h, other_ref + 3), x0 : min(w, perp_i + sr_other + 1)] > 0
        if roi.size > 0 and np.any(roi):
            coords = np.nonzero(np.any(roi, axis=0))[0] + x0
            eff_target = float(coords[int(np.argmin(np.abs(coords - seg_clamped)))])
        lo, hi = max(0, int(round(min(seg_clamped, eff_target)))), min(w - 1, int(round(max(seg_clamped, eff_target))))
        band = solid_bin[max(0, const_i - gap_pad) : min(h, const_i + gap_pad + 1), lo : hi + 1] > 0
        hits = np.any(band, axis=0) if band.size > 0 else np.zeros(0, dtype=np.bool_)
    else:
        y0 = max(0, perp_i - sr_other)
        roi = solid_bin[y0 : min(h, perp_i + sr_other + 1), max(0, other_ref - 2) : min(w, other_ref + 3)] > 0
        if roi.size > 0 and np.any(roi):
            coords = np.nonzero(np.any(roi, axis=1))[0] + y0
            eff_target = float(coords[int(np.argmin(np.abs(coords - seg_clamped)))])
        lo, hi = max(0, int(round(min(seg_clamped, eff_target)))), min(h - 1, int(round(max(seg_clamped, eff_target))))
        band = solid_bin[lo : hi + 1, max(0, const_i - gap_pad) : min(w, const_i + gap_pad + 1)] > 0
        hits = np.any(band, axis=1) if band.size > 0 else np.zeros(0, dtype=np.bool_)

    eff_gap = abs(seg_clamped - eff_target)
    if eff_gap <= 1.5:
        return True
    thr = 0.65 if eff_gap <= 2.5 else 0.68
    if hits.size == 0 or float(np.mean(hits)) < thr:
        return False
    if eff_gap > max(2.2, other_hw + 1.0) and _max_zero_run(hits) >= 3:
        return False
    return True


def _classify_hv_intersections(
    h_segs: List[TraceSegment],
    v_segs: List[TraceSegment],
    solid_bin: np.ndarray,
    dt: np.ndarray,
    comp_body_mask: np.ndarray,
    stroke_w: float,
    vg_dot_pts: Sequence[Tuple[float, float, float]],
    y_juncs: Sequence[Tuple[float, float, float]],
    y_cross: Sequence[Tuple[float, float, float]],
    uf: _IntUnionFind,
    dot_bin: Optional[np.ndarray] = None,
    dt_dot: Optional[np.ndarray] = None,
) -> Tuple[
    List[Tuple[float, float, int, int, str]],
    List[Tuple[float, float, int, int, str]],
    List[Tuple[int, int, int, int]],
]:
    """Step 3c: Classify orthogonal H x V intersections into L-corners, T-junctions, and 4-way dot/bare crossings."""
    h, w = solid_bin.shape[:2]
    int_tol = max(_spx("trace_int_tol_floor"), stroke_w * _sp("trace_int_tol_k"))
    raw_junctions: List[Tuple[float, float, int, int, str]] = []
    raw_crossings: List[Tuple[float, float, int, int, str]] = []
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
            if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
                continue

            chk_r = max(2, int(math.ceil(max(hs.hw, vs.hw))) + 1)
            if not np.any(solid_bin[max(0, iy - chk_r) : min(h, iy + chk_r + 1), max(0, ix - chk_r) : min(w, ix + chk_r + 1)] > 0):
                continue

            hx_clamped = min(max(vx, hx0), hx1)
            vy_clamped = min(max(hy, vy0), vy1)
            if abs(hx_clamped - vx) > 1.5 and _line_hits_mask(comp_body_mask, hx_clamped, hy, vx, hy):
                continue
            if abs(vy_clamped - hy) > 1.5 and _line_hits_mask(comp_body_mask, vx, vy_clamped, vx, hy):
                continue

            px, py, r_peak = _find_local_dt_peak(dt, ix, iy, search_r=max(4, int(round(stroke_w * 1.6))))
            d_sample = max(9, int(math.ceil(r_peak)) + 5, int(round(max(hs.hw, vs.hw) * 2.2)) + 5)
            h_top, h_bot = _measure_continuous_arm_halfwidths(solid_bin, px, py, True, d_sample, hs.hw)
            v_left, v_right = _measure_continuous_arm_halfwidths(solid_bin, px, py, False, d_sample, vs.hw)
            cap_h, cap_v = max(hs.hw + 1.5, 5.5), max(vs.hw + 1.5, 5.5)
            h_top, h_bot = min(h_top, cap_h), min(h_bot, cap_h)
            v_left, v_right = min(v_left, cap_v), min(v_right, cap_v)

            dot_clear = int(math.ceil(r_peak)) + 2
            arm_span = max(7, int(round(stroke_w * 2.5)))
            arm_s_h = max(4, int(math.ceil(max(v_left, v_right))) + 2, dot_clear)
            arm_s_v = max(4, int(math.ceil(max(h_top, h_bot))) + 2, dot_clear)
            arm_e_h, arm_e_v = arm_s_h + arm_span, arm_s_v + arm_span
            pad_h = max(1, int(math.ceil(max(h_top, h_bot))) + 1)
            pad_v = max(1, int(math.ceil(max(v_left, v_right))) + 1)

            def _has_arm(dx0: int, dx1: int, dy0: int, dy1: int, is_h_arm: bool, arm_dir: int) -> bool:
                xa, xb = max(0, min(w, px + dx0)), max(0, min(w, px + dx1))
                ya, yb = max(0, min(h, py + dy0)), max(0, min(h, py + dy1))
                if xb <= xa or yb <= ya:
                    return False
                axis = 0 if is_h_arm else 1
                if float(np.mean(np.any(solid_bin[ya:yb, xa:xb] > 0, axis=axis))) < 0.55:
                    return False
                c_pad = max(2, int(math.ceil(hs.hw if is_h_arm else vs.hw)) + 1)
                if is_h_arm:
                    cy0, cy1 = max(0, iy - c_pad), min(h, iy + c_pad + 1)
                    cx0 = max(0, min(ix, xb - 1)) if arm_dir > 0 else max(0, xa)
                    cx1 = min(w, max(ix + 1, xb)) if arm_dir > 0 else min(w, ix + 1)
                else:
                    cx0, cx1 = max(0, ix - c_pad), min(w, ix + c_pad + 1)
                    cy0 = max(0, min(iy, yb - 1)) if arm_dir > 0 else max(0, ya)
                    cy1 = min(h, max(iy + 1, yb)) if arm_dir > 0 else min(h, iy + 1)
                if cx1 > cx0 and cy1 > cy0:
                    if _max_zero_run(np.any(solid_bin[cy0:cy1, cx0:cx1] > 0, axis=axis)) >= 3:
                        return False
                return True

            arm_l = (hx0 <= ix - arm_s_h - 1) or _has_arm(-arm_e_h, -arm_s_h + 1, -pad_h, pad_h + 1, True, -1)
            arm_r = (hx1 >= ix + arm_s_h + 1) or _has_arm(arm_s_h, arm_e_h + 1, -pad_h, pad_h + 1, True, 1)
            arm_u = (vy0 <= iy - arm_s_v - 1) or _has_arm(-pad_v, pad_v + 1, -arm_e_v, -arm_s_v + 1, False, -1)
            arm_d = (vy1 >= iy + arm_s_v + 1) or _has_arm(-pad_v, pad_v + 1, arm_s_v, arm_e_v + 1, False, 1)
            n_arms = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)

            boundary_clipped_tee = (n_arms == 3) and (
                ((not arm_u) and py <= arm_s_v)
                or ((not arm_d) and py >= h - 1 - arm_s_v)
                or ((not arm_l) and px <= arm_s_h)
                or ((not arm_r) and px >= w - 1 - arm_s_h)
            )

            if n_arms >= 4 or boundary_clipped_tee:
                # Use chromatic-highlight-stripped black-ink binary (`dot_bin` / `dt_dot`) when available
                # so red/pink signal-path shading along wires NEVER fills crossing armpits as fake dots!
                if dot_bin is not None and dt_dot is not None:
                    d_px, d_py, d_rp = _find_local_dt_peak(dt_dot, ix, iy, search_r=max(4, int(round(stroke_w * 1.6))))
                    if d_rp >= 1.0:
                        d_samp = max(9, int(math.ceil(d_rp)) + 5, int(round(max(hs.hw, vs.hw) * 2.2)) + 5)
                        d_ht, d_hb = _measure_continuous_arm_halfwidths(dot_bin, d_px, d_py, True, d_samp, min(hs.hw, 3.0))
                        d_vl, d_vr = _measure_continuous_arm_halfwidths(dot_bin, d_px, d_py, False, d_samp, min(vs.hw, 3.0))
                        d_ht, d_hb = min(d_ht, cap_h), min(d_hb, cap_h)
                        d_vl, d_vr = min(d_vl, cap_v), min(d_vr, cap_v)
                        is_junc, src_tag = _classify_4way_intersection(
                            dot_bin, d_px, d_py, d_rp, d_ht, d_hb, d_vl, d_vr, stroke_w, vg_dot_pts, y_juncs, y_cross
                        )
                    else:
                        is_junc, src_tag = _classify_4way_intersection(
                            solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, vg_dot_pts, y_juncs, y_cross
                        )
                else:
                    is_junc, src_tag = _classify_4way_intersection(
                        solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, vg_dot_pts, y_juncs, y_cross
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
                ok_h = _verify_hv_endpoint_gap(solid_bin, True, hx_clamped, vx, hy, vy0, vy1, hs.hw, vs.hw, w, h)
                ok_v = _verify_hv_endpoint_gap(solid_bin, False, vy_clamped, hy, vx, hx0, hx1, vs.hw, hs.hw, w, h)
                if ok_h and ok_v:
                    uf.union(hs.id, vs.id)
                    if n_arms == 3:
                        raw_junctions.append((float(px), float(py), 3, hs.id, "tee"))

    return raw_junctions, raw_crossings, crossing_zones


def _promote_boundary_edge_ports(
    trace_segs: List[TraceSegment],
    raw_touches: Dict[int, List[Tuple[float, float, int, Optional[str], Optional[str], int, bool]]],
    flags_list: List[Dict[str, Any]],
    valid_gnds: List[DetectedElement],
    comp_roots: Set[int],
    uf: _IntUnionFind,
    flag_to_root: Dict[int, int],
    w: int,
    h: int,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Step 3g: Promote unlabeled component-connected wires exiting the image border into `EXT_{L,R,T,B}*` ports."""
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    edge_tol = max(12.0, min(28.0, 0.025 * min(w, h)))
    existing_pts: List[Tuple[float, float]] = [(float(nf["cx"]), float(nf["cy"])) for nf in flags_list]
    existing_pts.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_counters: Dict[str, int] = defaultdict(int)
    used_names: Set[str] = {str(nf.get("name", "")).strip().upper() for nf in flags_list}

    cands: List[Tuple[str, float, float, int]] = []
    for s in trace_segs:
        if uf.find(s.id) not in comp_roots or math.hypot(s.x2 - s.x1, s.y2 - s.y1) < 14.0:
            continue
        if s.orient == "H":
            x_lo, x_hi = min(s.x1, s.x2), max(s.x1, s.x2)
            sy = 0.5 * (s.y1 + s.y2)
            if ml == 0 and x_lo <= edge_tol:
                cands.append(("L", x_lo, sy, s.id))
            if mr == 0 and x_hi >= (w - 1) - edge_tol:
                cands.append(("R", x_hi, sy, s.id))
        else:
            y_lo, y_hi = min(s.y1, s.y2), max(s.y1, s.y2)
            sx = 0.5 * (s.x1 + s.x2)
            if mt == 0 and y_lo <= edge_tol:
                cands.append(("T", sx, y_lo, s.id))
            if mb == 0 and y_hi >= (h - 1) - edge_tol:
                cands.append(("B", sx, y_hi, s.id))

    promoted: List[Dict[str, Any]] = []
    all_touch_pts = [(rx, ry) for tl in raw_touches.values() for rx, ry, *_ in tl]
    # Track promoted border ports per electrical net root so collinear stacked stubs on the
    # same border edge/corner (e.g. T103 EXT_T3/R1/R2/R3/R4) collapse to ONE clean border port!
    root_promoted_pts: Dict[int, List[Tuple[str, float, float]]] = defaultdict(list)
    cands.sort(key=lambda it: (it[0], round(it[2], 1), round(it[1], 1)))
    for eside, ex, ey, sid in cands:
        if any(math.hypot(ex - fx, ey - fy) <= 36.0 for fx, fy in existing_pts):
            continue
        if any(math.hypot(ex - rx, ey - ry) <= 18.0 for rx, ry in all_touch_pts):
            continue
        s_root = uf.find(sid)
        if any(
            (pside == eside and math.hypot(ex - px_p, ey - py_p) <= 140.0)
            or math.hypot(ex - px_p, ey - py_p) <= 96.0
            for pside, px_p, py_p in root_promoted_pts.get(s_root, ())
        ):
            continue
        side_counters[eside] += 1
        pname = f"EXT_{eside}{side_counters[eside]}"
        while pname.upper() in used_names:
            side_counters[eside] += 1
            pname = f"EXT_{eside}{side_counters[eside]}"
        used_names.add(pname.upper())
        nf_dict: Dict[str, Any] = {
            "name": pname,
            "cx": round(float(ex), 1),
            "cy": round(float(ey), 1),
            "is_ground": False,
            "is_external_port": True,
            "edge_side": eside,
            "kind": "boundary_wire",
            "auto_boundary": True,
        }
        flag_to_root[len(flags_list) + len(promoted)] = sid
        promoted.append(nf_dict)
        existing_pts.append((ex, ey))
        root_promoted_pts[s_root].append((eside, ex, ey))
    return promoted


def _prune_unanchored_pixel_segments(
    trace_segs: List[TraceSegment],
    raw_touches: Dict[int, List[Tuple[float, float, int, Optional[str], Optional[str], int, bool]]],
    flag_to_root: Dict[int, int],
    valid_gnds: List[DetectedElement],
    repaired_seg_unions: Sequence[Tuple[int, int]],
    comp_roots: Set[int],
    root_to_name: Dict[int, str],
    stroke_w: float,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    img_wh: Optional[Tuple[int, int]] = None,
) -> Tuple[List[TraceSegment], Set[str]]:
    """Step 4b: Drop 0-component floating lines and iteratively peel unanchored dead-end leaf segments."""
    comp_net_names: Set[str] = {root_to_name[r] for r in comp_roots if r in root_to_name}
    seam_sids: Set[int] = set()
    keep_net_names: Set[str] = set(comp_net_names)
    if seam_margins_px is not None and img_wh is not None and any(m > 0 for m in seam_margins_px):
        ml, mt, mr, mb = seam_margins_px
        iw, ih = img_wh

        def _in_seam(x: float, y: float) -> bool:
            return (
                (ml > 0 and x <= ml)
                or (mr > 0 and x >= iw - mr)
                or (mt > 0 and y <= mt)
                or (mb > 0 and y >= ih - mb)
            )

        by_net_all: Dict[str, List[TraceSegment]] = defaultdict(list)
        for s in trace_segs:
            by_net_all[s.net_name].append(s)
            if _in_seam(s.x1, s.y1) or _in_seam(s.x2, s.y2):
                seam_sids.add(s.id)
        # Only keep a 0-component corridor net if it genuinely traverses from one non-sheet
        # tile border to a DIFFERENT non-sheet tile border (avoids projecting floating boxes/text).
        edge_tol = 36.0
        for net_nm, nsegs in by_net_all.items():
            if net_nm in keep_net_names:
                continue
            sides: Set[str] = set()
            for s in nsegs:
                for x, y in ((s.x1, s.y1), (s.x2, s.y2)):
                    if ml > 0 and x <= edge_tol:
                        sides.add("L")
                    if mr > 0 and x >= iw - edge_tol:
                        sides.add("R")
                    if mt > 0 and y <= edge_tol:
                        sides.add("T")
                    if mb > 0 and y >= ih - edge_tol:
                        sides.add("B")
            if len(sides) >= 2:
                keep_net_names.add(net_nm)

    anchored_segs = [s for s in trace_segs if s.net_name in keep_net_names]

    anchored_sids: Set[int] = {nid for tl in raw_touches.values() for _, _, nid, *_ in tl}
    anchored_sids.update(flag_to_root.values())
    anchored_sids.update(seam_sids)
    for sa, sb in repaired_seg_unions:
        anchored_sids.add(sa)
        anchored_sids.add(sb)
    for g_el in valid_gnds:
        gp = (
            (float(g_el.ports[0]["x"]), float(g_el.ports[0]["y"]))
            if g_el.ports and "x" in g_el.ports[0] and "y" in g_el.ports[0]
            else (g_el.cx, g_el.cy)
        )
        for s in anchored_segs:
            if s.net_name != "0":
                continue
            if s.orient == "H":
                d = math.hypot(gp[0] - min(max(gp[0], min(s.x1, s.x2)), max(s.x1, s.x2)), gp[1] - s.y1)
            else:
                d = math.hypot(gp[0] - s.x1, gp[1] - min(max(gp[1], min(s.y1, s.y2)), max(s.y1, s.y2)))
            if d <= 26.0:
                anchored_sids.add(s.id)

    seg_by_net: Dict[str, List[TraceSegment]] = defaultdict(list)
    for s in anchored_segs:
        seg_by_net[s.net_name].append(s)

    kept: List[TraceSegment] = []
    px_tol = max(6.0, stroke_w * 2.5)
    for nsegs in seg_by_net.values():
        if len(nsegs) == 1:
            if nsegs[0].id in anchored_sids:
                kept.append(nsegs[0])
            continue
        adj_s: Dict[int, Set[int]] = {s.id: set() for s in nsegs}
        hs_n = [s for s in nsegs if s.orient == "H"]
        vs_n = [s for s in nsegs if s.orient == "V"]
        for h_s in hs_n:
            hx0, hx1 = min(h_s.x1, h_s.x2), max(h_s.x1, h_s.x2)
            for v_s in vs_n:
                vy0, vy1 = min(v_s.y1, v_s.y2), max(v_s.y1, v_s.y2)
                if hx0 - px_tol <= v_s.x1 <= hx1 + px_tol and vy0 - px_tol <= h_s.y1 <= vy1 + px_tol:
                    adj_s[h_s.id].add(v_s.id)
                    adj_s[v_s.id].add(h_s.id)
        for group, is_h in ((hs_n, True), (vs_n, False)):
            for i in range(len(group)):
                si = group[i]
                ci = si.y1 if is_h else si.x1
                i0, i1 = (min(si.x1, si.x2), max(si.x1, si.x2)) if is_h else (min(si.y1, si.y2), max(si.y1, si.y2))
                for j in range(i + 1, len(group)):
                    sj = group[j]
                    cj = sj.y1 if is_h else sj.x1
                    j0, j1 = (min(sj.x1, sj.x2), max(sj.x1, sj.x2)) if is_h else (min(sj.y1, sj.y2), max(sj.y1, sj.y2))
                    if abs(ci - cj) <= px_tol and max(i0, j0) <= min(i1, j1) + px_tol:
                        adj_s[si.id].add(sj.id)
                        adj_s[sj.id].add(si.id)
        for sa, sb in repaired_seg_unions:
            if sa in adj_s and sb in adj_s:
                adj_s[sa].add(sb)
                adj_s[sb].add(sa)

        peel_q: deque[int] = deque(sid for sid, nbrs in adj_s.items() if sid not in anchored_sids and len(nbrs) <= 1)
        dead_sids: Set[int] = set()
        while peel_q:
            sid = peel_q.popleft()
            if sid in dead_sids or sid in anchored_sids or len(adj_s[sid]) > 1:
                continue
            dead_sids.add(sid)
            for nb in list(adj_s[sid]):
                adj_s[nb].discard(sid)
                if nb not in dead_sids and nb not in anchored_sids and len(adj_s[nb]) <= 1:
                    peel_q.append(nb)
            adj_s[sid].clear()
        kept.extend(s for s in nsegs if s.id not in dead_sids)

    return kept, {s.net_name for s in kept} | comp_net_names


# ---------------------------------------------------------------------------
# trace_pin_connectivity: stage helpers
# ---------------------------------------------------------------------------

# (x, y, node_id, port_name, side, dist, from_keypoint)
_RawTouch = Tuple[float, float, int, Optional[str], Optional[str], int, bool]
# (c_idx, x, y, port_name, side, is_vis, other_c_idx, other_x, other_y, steps)
_DirectBridge = Tuple[int, float, float, Optional[str], Optional[str], bool, int, float, float, int]


def _build_dot_ink_mask(
    solid_bin: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Black-ink mask with chromatic red/pink highlight shading removed (for dot vs. crossing checks)."""
    h, w = solid_bin.shape[:2]
    if not (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w)):
        return None, None
    g_ref = gray if (gray is not None and gray.shape[:2] == (h, w)) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Strictly chromatic red/pink (R >> G and R >> B); sepia/yellowed paper is untouched.
    chromatic_red = chromatic_mask(bgr, "dot_chromatic", gray=g_ref)
    if not np.any(chromatic_red):
        return None, None
    dot_bin = np.where((solid_bin > 0) & (~chromatic_red), 255, 0).astype(np.uint8)
    dt_dot = cv2.distanceTransform(dot_bin, cv2.DIST_L2, 5)
    return dot_bin, dt_dot


def _gnd_anchor_px(g: DetectedElement) -> Tuple[int, int]:
    """Pixel anchor of a ground symbol's connection point (its `gnd`/top port, else bbox top)."""
    port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
    if port is None and g.ports:
        port = g.ports[0]
    tx = int(round(float(port["x"]))) if port else int(round(g.cx))
    ty = int(round(float(port["y"]))) if port else g.bbox[1]
    return tx, ty


def _build_gnd_seed_mask(h: int, w: int, valid_gnds: Sequence[DetectedElement], stroke_w: float) -> np.ndarray:
    gnd_seed_mask = np.zeros((h, w), dtype=np.uint8)
    for g in valid_gnds:
        tx, ty = _gnd_anchor_px(g)
        cv2.circle(gnd_seed_mask, (tx, max(0, ty - 2)), max(4, int(round(stroke_w * 1.8))), 255, -1)
    return gnd_seed_mask


def _strip_bezel_frames(wire_only_bin: np.ndarray, stroke_w: float) -> None:
    """
    In place: erase heavy mechanical bezel/enclosure frames (stroke >= 3.55 * wire stroke)
    when both horizontal and vertical ultra-thick bars are present. Shorter elongated thick
    bars near the confirmed frame are erased too; round junction dots are kept (aspect test).
    """
    h, w = wire_only_bin.shape[:2]
    thick_k = max(16, int(round(stroke_w * 3.55)))
    min_bar_len = max(44, thick_k * 4)
    if not (h > min_bar_len + 8 and w > min_bar_len + 8):
        return
    h_bezel = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((thick_k, min_bar_len), dtype=np.uint8)
    )
    v_bezel = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((min_bar_len, thick_k), dtype=np.uint8)
    )
    if not (np.any(h_bezel) and np.any(v_bezel)):
        return
    long_bezel = cv2.bitwise_or(h_bezel, v_bezel)
    near_long = cv2.dilate(long_bezel, np.ones((81, 81), dtype=np.uint8))
    short_k = max(12, thick_k - 2)
    short_bar_len = max(24, short_k * 2)
    h_bezel_s_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((short_k, short_bar_len), dtype=np.uint8)
    )
    v_bezel_s_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((short_bar_len, short_k), dtype=np.uint8)
    )
    h_bezel_s = np.zeros_like(h_bezel_s_raw)
    v_bezel_s = np.zeros_like(v_bezel_s_raw)
    for raw_m, dst_m in ((h_bezel_s_raw, h_bezel_s), (v_bezel_s_raw, v_bezel_s)):
        if not np.any(raw_m):
            continue
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(raw_m, connectivity=8)
        for cid in range(1, n_cc):
            cw = int(cc_st[cid, cv2.CC_STAT_WIDTH])
            ch = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
            if max(cw, ch) / float(max(1, min(cw, ch))) < 1.55:
                continue
            cx0 = int(cc_st[cid, cv2.CC_STAT_LEFT])
            cy0 = int(cc_st[cid, cv2.CC_STAT_TOP])
            sub_m = cc_lbl[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid
            if np.any(near_long[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_m]):
                dst_m[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_m] = 255
    h_bez_d = cv2.dilate(cv2.bitwise_or(h_bezel, h_bezel_s), np.ones((5, 3), dtype=np.uint8))
    v_bez_d = cv2.dilate(cv2.bitwise_or(v_bezel, v_bezel_s), np.ones((3, 5), dtype=np.uint8))
    bezel_mask = cv2.bitwise_or(h_bez_d, v_bez_d)
    wire_only_bin[bezel_mask > 0] = 0


def _select_post_bracketed_walls(
    raw: np.ndarray,
    hollow_posts: Sequence[Tuple[float, float, float]],
    vertical: bool,
) -> np.ndarray:
    """Keep only thick bars of `raw` that are locally bracketed by >= 2 collinear hollow terminal posts."""
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    strip = np.zeros_like(raw)
    for cid in range(1, n_cc):
        x0 = int(st[cid, cv2.CC_STAT_LEFT])
        y0 = int(st[cid, cv2.CC_STAT_TOP])
        bw = int(st[cid, cv2.CC_STAT_WIDTH])
        bh = int(st[cid, cv2.CC_STAT_HEIGHT])
        # "across" = axis perpendicular to the bar, "along" = bar direction
        if vertical:
            across0, across_len, along0, along_len = x0, bw, y0, bh
        else:
            across0, across_len, along0, along_len = y0, bh, x0, bw
        across_c = across0 + 0.5 * across_len
        aligned = [
            (cy_p if vertical else cx_p)
            for cx_p, cy_p, _ in hollow_posts
            if abs((cx_p if vertical else cy_p) - across_c) <= max(12.0, 0.5 * across_len + 6.0)
            and (along0 - 420.0) <= (cy_p if vertical else cx_p) <= (along0 + along_len + 420.0)
        ]
        if (
            len(aligned) >= 2
            and 60.0 <= (max(aligned) - min(aligned)) <= 900.0
            and (min(aligned) - 60.0) <= (along0 + 0.5 * along_len) <= (max(aligned) + 60.0)
            and min(min(abs(a - along0), abs(a - (along0 + along_len))) for a in aligned) <= 180.0
        ):
            sub = lbl[y0 : y0 + bh, x0 : x0 + bw] == cid
            strip[y0 : y0 + bh, x0 : x0 + bw][sub] = 255
    return strip


def _strip_pcb_boundary_walls(wire_only_bin: np.ndarray, vg: VectorGraph, stroke_w: float) -> None:
    """
    In place: erase single-axis thick PCB module-boundary walls (>= 2.15 * stroke) only when
    >= 2 large hollow terminal posts sit collinearly on and locally bracket that bar.
    """
    h, w = wire_only_bin.shape[:2]
    pcb_thick_k = max(8, int(round(stroke_w * 2.15)))
    pcb_min_len = max(48, pcb_thick_k * 5)
    min_post_r = max(14.0, stroke_w * 3.2)
    hollow_posts = [
        (float(c.cx), float(c.cy), float(c.radius))
        for c in (getattr(vg, "circles", []) or [])
        if (not getattr(c, "is_filled_dot", False)) and min_post_r <= float(getattr(c, "radius", 0.0)) <= 32.0
    ]
    if not (len(hollow_posts) >= 2 and h > pcb_min_len + 8 and w > pcb_min_len + 8):
        return
    v_pcb_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((pcb_min_len, pcb_thick_k), dtype=np.uint8)
    )
    if np.any(v_pcb_raw):
        v_pcb_strip = _select_post_bracketed_walls(v_pcb_raw, hollow_posts, vertical=True)
        if np.any(v_pcb_strip):
            # Dilate only across the wall so wires crossing at terminal posts stay intact.
            v_pcb_d = cv2.dilate(v_pcb_strip, np.ones((1, 5), dtype=np.uint8))
            wire_only_bin[v_pcb_d > 0] = 0
    h_pcb_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((pcb_thick_k, pcb_min_len), dtype=np.uint8)
    )
    if np.any(h_pcb_raw):
        h_pcb_strip = _select_post_bracketed_walls(h_pcb_raw, hollow_posts, vertical=False)
        if np.any(h_pcb_strip):
            h_pcb_d = cv2.dilate(h_pcb_strip, np.ones((5, 1), dtype=np.uint8))
            wire_only_bin[h_pcb_d > 0] = 0


def _build_wire_only_mask(
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    gnd_seed_mask: np.ndarray,
    vg: VectorGraph,
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    stroke_w: float,
) -> np.ndarray:
    """Ink mask with component bodies, dotted outlines, bezels, PCB walls and text remnants removed."""
    wire_only_bin = solid_bin.copy()
    wire_only_bin[comp_body_mask > 0] = 0
    if dotted_mask is not None and dotted_mask.shape == wire_only_bin.shape:
        wire_only_bin[dotted_mask > 0] = 0
    _strip_bezel_frames(wire_only_bin, stroke_w)
    _strip_pcb_boundary_walls(wire_only_bin, vg, stroke_w)
    return _strip_floating_text_remnants(
        wire_only_bin, comp_body_mask, gnd_seed_mask, ocr_tokens, stroke_w
    )


def _recover_transistor_rim_tees(
    comp_elements: Sequence[DetectedElement],
    h_segs: Sequence[TraceSegment],
    v_segs: Sequence[TraceSegment],
    rim_ink_bin: np.ndarray,
    uf: _IntUnionFind,
    raw_junctions: List[Tuple[float, float, int, int, str]],
) -> None:
    """
    Re-unify orthogonal H + V wire endpoints converging on a verified ink dot inside the
    outer rim band (0.72r..1.18r) of a large circled transistor, where the transistor body
    mask would otherwise sever the T-junction.
    """
    h, w = rim_ink_bin.shape[:2]
    for el_tr in comp_elements:
        if el_tr.comp_type not in _TRANSISTOR_TYPES:
            continue
        tbx, tby, tbw, tbh = el_tr.bbox
        tr_r = 0.5 * max(float(tbw), float(tbh))
        if tr_r < 22.0:
            continue
        rim_tol = max(16.0, min(32.0, 0.16 * max(float(tbw), float(tbh))))
        near_h = [
            hs for hs in h_segs
            if (tby - rim_tol <= hs.y1 <= tby + tbh + rim_tol)
            and (
                (tbx - rim_tol <= hs.x1 <= tbx + tbw + rim_tol)
                or (tbx - rim_tol <= hs.x2 <= tbx + tbw + rim_tol)
            )
        ]
        near_v = [
            vs for vs in v_segs
            if (tbx - rim_tol <= vs.x1 <= tbx + tbw + rim_tol)
            and (
                (tby - rim_tol <= vs.y1 <= tby + tbh + rim_tol)
                or (tby - rim_tol <= vs.y2 <= tby + tbh + rim_tol)
            )
        ]
        for hs in near_h:
            hx_lo, hx_hi = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            for vs in near_v:
                vy_lo, vy_hi = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                ix, iy = int(round(vs.x1)), int(round(hs.y1))
                if not (0 <= ix < w and 0 <= iy < h):
                    continue
                dh = 0.0 if (hx_lo <= ix <= hx_hi) else min(abs(ix - hx_lo), abs(ix - hx_hi))
                dv = 0.0 if (vy_lo <= iy <= vy_hi) else min(abs(iy - vy_lo), abs(iy - vy_hi))
                if dh > rim_tol or dv > rim_tol or (dh == 0.0 and dv == 0.0):
                    continue
                d_center = math.hypot(float(ix) - el_tr.cx, float(iy) - el_tr.cy)
                if not (0.72 * tr_r <= d_center <= 1.18 * tr_r):
                    continue
                # Verify real ink at the rim junction and along both short gaps
                patch_r = rim_ink_bin[max(0, iy - 3) : min(h, iy + 4), max(0, ix - 3) : min(w, ix + 4)]
                if patch_r.size == 0 or float(np.mean(patch_r > 0)) < 0.45:
                    continue
                hx_end = hx_lo if abs(ix - hx_lo) <= abs(ix - hx_hi) else hx_hi
                vy_end = vy_lo if abs(iy - vy_lo) <= abs(iy - vy_hi) else vy_hi
                if dh > 2.0 and _line_ink_fraction(rim_ink_bin, float(ix), float(iy), hx_end, hs.y1, pad=2) < 0.55:
                    continue
                if dv > 2.0 and _line_ink_fraction(rim_ink_bin, float(ix), float(iy), vs.x1, vy_end, pad=2) < 0.55:
                    continue
                uf.union(hs.id, vs.id)
                raw_junctions.append((float(ix), float(iy), 3, hs.id, "tr_rim_tee"))


def _build_seg_owner_image(
    h: int,
    w: int,
    trace_segs: Sequence[TraceSegment],
    crossing_zones: Sequence[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Per-pixel owning segment id (-1 none, -2 insulated crossing patch)."""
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
    return seg_owner_img


def _build_comp_owner_image(h: int, w: int, el_masks: Sequence[np.ndarray]) -> np.ndarray:
    comp_owner_img = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        comp_owner_img[m > 0] = c_idx
    return comp_owner_img


def _build_border_px_mask(
    h: int,
    w: int,
    border_tracks: Sequence[Tuple[str, float, float, float]],
    dotted_mask: Optional[np.ndarray],
    seg_owner_img: np.ndarray,
) -> np.ndarray:
    """Pixels of dashed/dotted borders that are not part of a Tier-1 wire segment."""
    border_px_mask = np.zeros((h, w), dtype=np.uint8)
    for bo, bc, ba, bb in border_tracks:
        if bo == "H":
            cv2.line(border_px_mask, (int(round(ba)), int(round(bc))), (int(round(bb)), int(round(bc))), 255, 5)
        else:
            cv2.line(border_px_mask, (int(round(bc)), int(round(ba))), (int(round(bc)), int(round(bb))), 255, 5)
    if dotted_mask is not None and dotted_mask.shape == border_px_mask.shape:
        border_px_mask = cv2.bitwise_or(border_px_mask, dotted_mask)
    border_px_mask[seg_owner_img >= 0] = 0
    return border_px_mask


_NBRS8: Tuple[Tuple[int, int], ...] = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


class _PinProber:
    """Pixel-level probing primitives over the segment/component owner images."""

    def __init__(
        self,
        seg_owner_img: np.ndarray,
        comp_owner_img: np.ndarray,
        walkable_bin: np.ndarray,
        gnd_seed_mask: np.ndarray,
    ) -> None:
        self.h, self.w = seg_owner_img.shape[:2]
        self.seg_owner_img = seg_owner_img
        self.comp_owner_img = comp_owner_img
        self.walkable_bin = walkable_bin
        self.gnd_seed_mask = gnd_seed_mask

    def gap_path_is_clear(self, vx: int, vy: int, nx: int, ny: int, src_comp_idx: int) -> bool:
        """Straight pixel bridge (vx, vy) -> (nx, ny) crosses no foreign component or crossing (-2)."""
        comp_owner_img = self.comp_owner_img
        seg_owner_img = self.seg_owner_img
        n_st = max(2, int(round(math.hypot(nx - vx, ny - vy))))
        for k in range(1, n_st):
            t_f = k / float(n_st)
            mx = int(round(vx + (nx - vx) * t_f))
            my = int(round(vy + (ny - vy) * t_f))
            oc = int(comp_owner_img[my, mx])
            if oc >= 0 and oc != src_comp_idx:
                return False
            if int(seg_owner_img[my, mx]) == -2:
                return False
        return True

    def bounded_stub_walk(
        self,
        seed_pixels: List[Tuple[int, int]],
        src_comp_idx: int,
        max_steps: int = 32,
        max_euclid: float = 30.0,
        gap_r: int = 3,
    ) -> Tuple[Optional[int], List[Tuple[int, int, int, int]], bool]:
        """
        BFS from seed pixels along walkable ink, stopping at the first Tier-1 wire segment
        (never crossing it or entering a crossing zone) or an adjacent component body.
        Returns (segment id, direct component hits, touched ground seed).
        """
        if not seed_pixels:
            return None, [], False
        h, w = self.h, self.w
        seg_owner_img = self.seg_owner_img
        comp_owner_img = self.comp_owner_img
        walkable_bin = self.walkable_bin
        gnd_seed_mask = self.gnd_seed_mask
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

            for dx, dy in _NBRS8:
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

        # Scan-gap fallback: bridge up to `gap_r` px from the walked stub to a nearby Tier-1
        # wire, strictly outside foreign bodies and crossing zones.
        if best_seg is None and visited and gap_r > 0:
            best_gap_d2 = gap_r * gap_r + 1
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
                        if s_id >= 0 and self.gap_path_is_clear(vx, vy, nx, ny, src_comp_idx):
                            best_gap_d2 = d2
                            best_seg = s_id

        return best_seg, direct_hits, hit_gnd

    def probe_corridor_seeds(
        self,
        px_f: float,
        py_f: float,
        ox: float,
        oy: float,
        max_step_out: int,
        perp_half: int,
        c_idx: int,
    ) -> List[Tuple[int, int]]:
        """Step outward along (ox, oy) within +-perp_half, stopping before foreign bodies or crossings (-2)."""
        h, w = self.h, self.w
        seg_owner_img = self.seg_owner_img
        comp_owner_img = self.comp_owner_img
        walkable_bin = self.walkable_bin
        seeds: List[Tuple[int, int]] = []
        seen_s: Set[Tuple[int, int]] = set()
        for step in range(-2, max_step_out + 1):
            cx_s = px_f + ox * step
            cy_s = py_f + oy * step
            cxi, cyi = int(round(cx_s)), int(round(cy_s))
            if step >= 2 and 0 <= cxi < w and 0 <= cyi < h:
                oc_c = int(comp_owner_img[cyi, cxi])
                if (oc_c >= 0 and oc_c != c_idx) or int(seg_owner_img[cyi, cxi]) == -2:
                    break
            hit_tier1 = False
            for off in range(-perp_half, perp_half + 1):
                sx_i = int(round(cx_s - oy * off))
                sy_i = int(round(cy_s + ox * off))
                if 0 <= sx_i < w and 0 <= sy_i < h and (sx_i, sy_i) not in seen_s:
                    if int(seg_owner_img[sy_i, sx_i]) == -2:
                        continue
                    oc = int(comp_owner_img[sy_i, sx_i])
                    if oc >= 0 and oc != c_idx:
                        continue
                    if walkable_bin[sy_i, sx_i] and oc != c_idx:
                        seen_s.add((sx_i, sy_i))
                        seeds.append((sx_i, sy_i))
                        if int(seg_owner_img[sy_i, sx_i]) >= 0:
                            hit_tier1 = True
            if (hit_tier1 or len(seeds) >= 4) and step >= 2:
                break
        return seeds


@dataclass
class _TraceState:
    """Mutable connectivity state shared by the probing / repair / naming stages."""
    uf: _IntUnionFind
    next_node_id: int
    gnd_node_id: int
    raw_touches: Dict[int, List[_RawTouch]] = field(default_factory=lambda: defaultdict(list))
    direct_bridge_records: List[_DirectBridge] = field(default_factory=list)

    def new_node(self) -> int:
        nid = self.next_node_id
        self.next_node_id += 1
        self.uf.add(nid)
        return nid


def _nearest_segment_id(
    trace_segs: Sequence[TraceSegment], px: float, py: float, max_d: float
) -> Optional[int]:
    """Id of the segment strictly closer than `max_d` to (px, py) (first wins on ties)."""
    best_sid: Optional[int] = None
    best_d = max_d
    for s in trace_segs:
        if s.orient == "H":
            qx = min(max(px, min(s.x1, s.x2)), max(s.x1, s.x2))
            d_s = math.hypot(px - qx, py - s.y1)
        else:
            qy = min(max(py, min(s.y1, s.y2)), max(s.y1, s.y2))
            d_s = math.hypot(px - s.x1, py - qy)
        if d_s < best_d:
            best_d = d_s
            best_sid = s.id
    return best_sid


def _unify_ground_symbols(
    valid_gnds: Sequence[DetectedElement],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Union every wire reached from a valid ground symbol onto the GND node."""
    h, w = prober.h, prober.w
    for g in valid_gnds:
        tx, ty = _gnd_anchor_px(g)
        r_g = max(5, int(round(stroke_w * 2.2)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        ys_g, xs_g = np.nonzero(prober.walkable_bin[y0_g:y1_g, x0_g:x1_g])
        seeds = [(int(x + x0_g), int(y + y0_g)) for y, x in zip(ys_g, xs_g)]
        seg_id, _, _ = prober.bounded_stub_walk(seeds, -1, max_steps=24, max_euclid=24.0)
        if seg_id is not None:
            state.uf.union(state.gnd_node_id, seg_id)


def _probe_ext_port(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    trace_segs: Sequence[TraceSegment],
    stroke_w: float,
    state: _TraceState,
) -> None:
    """
    1-pin external port: wires may arrive/depart on any of the 4 sides of the terminal
    post. Probe all sides, unify every wire touching the post (pass-through stays
    continuous) and record a pin "1" touch.
    """
    uf = state.uf
    bx, by, bw, bh = el.bbox
    port0 = el.ports[0] if el.ports else {"name": "1", "x": el.cx, "y": el.cy, "side": "C"}
    px_f = float(port0.get("x", el.cx))
    py_f = float(port0.get("y", el.cy))
    is_vis = port0.get("source") in ("vision", "fused")
    rad_ep = max(6.0, float((el.annotations or {}).get("radius") or 0.5 * max(bw, bh)))
    step_out = max(16, int(math.ceil(rad_ep)) + max(12, int(round(stroke_w * 4.0))))
    perp_ep = max(4, min(10, int(round(max(stroke_w * 1.6, rad_ep * 0.45)))))
    attached_sids: List[int] = []
    hit_any_gnd = False
    for cx_chk, cy_chk in ((px_f, py_f), (el.cx, el.cy)):
        cxi, cyi = int(round(cx_chk)), int(round(cy_chk))
        if 0 <= cxi < prober.w and 0 <= cyi < prober.h:
            sid0 = int(prober.seg_owner_img[cyi, cxi])
            if sid0 >= 0 and sid0 not in attached_sids:
                attached_sids.append(sid0)
    for dname, (ox, oy) in _DIR_VECS.items():
        seeds_ep = prober.probe_corridor_seeds(el.cx, el.cy, ox, oy, step_out, perp_ep, c_idx)
        if not seeds_ep and math.hypot(px_f - el.cx, py_f - el.cy) >= 2.0:
            seeds_ep = prober.probe_corridor_seeds(px_f, py_f, ox, oy, step_out, perp_ep, c_idx)
        if not seeds_ep:
            continue
        seg_id, _, hit_gnd = prober.bounded_stub_walk(
            seeds_ep,
            c_idx,
            max_steps=32,
            max_euclid=max(32.0, rad_ep + 24.0),
            gap_r=4,
        )
        if hit_gnd:
            hit_any_gnd = True
        if seg_id is not None and seg_id not in attached_sids:
            attached_sids.append(seg_id)
    if not attached_sids:
        # Nearest Tier-1 wire fallback within terminal radius + tolerance
        best_sid = _nearest_segment_id(trace_segs, px_f, py_f, max(20.0, rad_ep + 14.0))
        if best_sid is not None:
            attached_sids.append(best_sid)
    if attached_sids:
        for other_sid in attached_sids[1:]:
            uf.union(attached_sids[0], other_sid)
        if hit_any_gnd:
            uf.union(state.gnd_node_id, attached_sids[0])
        state.raw_touches[c_idx].append((px_f, py_f, attached_sids[0], "1", "C", 0, is_vis))
    elif hit_any_gnd:
        state.raw_touches[c_idx].append((px_f, py_f, state.gnd_node_id, "1", "C", 0, is_vis))


def _transistor_control_side(el: DetectedElement) -> Optional[str]:
    """Side of the B/G control pin of a transistor, if declared."""
    for pt_c in el.ports:
        if str(pt_c.get("name", "")).upper() in ("B", "G") and pt_c.get("side") in _DIR_VECS:
            return str(pt_c["side"])
    return None


def _port_probe_directions(
    el: DetectedElement,
    port: Dict[str, Any],
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
) -> List[Tuple[float, float]]:
    """Deduplicated outward probe directions for one keypoint/port."""
    px_f = float(port["x"])
    py_f = float(port["y"])
    pname = port.get("name")
    pside = port.get("side")
    exit_dir = port.get("lead_exit_dir")
    dx_o = px_f - el.cx
    dy_o = py_f - el.cy
    dlen = math.hypot(dx_o, dy_o)
    rad_vec = (dx_o / dlen, dy_o / dlen) if dlen >= 2.0 else _DIR_VECS.get(str(pside or ""), (0.0, -1.0))

    cand_dirs: List[Tuple[float, float]] = []
    is_ind_tap = (
        el.comp_type in ("ind", "ind_tapped")
        and (
            bool(port.get("is_middle_tap"))
            or str(pname or "").strip().lower().startswith("tap")
            or str(pname or "").strip().upper() == "CT"
        )
    )
    if exit_dir in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[exit_dir])
    if is_ind_tap:
        # Middle taps exit perpendicularly from the coil spine; try declared exit side
        # first, then opposite perpendicular side (never radial toward p0/p1 loops!).
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        opp_map_tap = {"L": "R", "R": "L", "T": "B", "B": "T"}
        base_d = str(exit_dir or pside or "").upper()
        if base_d in opp_map_tap:
            cand_dirs.append(_DIR_VECS[opp_map_tap[base_d]])
        elif str(el.rotation or "R0").upper() in ("R90", "R270"):
            cand_dirs.extend([(0.0, -1.0), (0.0, 1.0)])
        else:
            cand_dirs.extend([(-1.0, 0.0), (1.0, 0.0)])
    elif is_transistor:
        # Transistor wires exit the circle orthogonally: cardinal side first, then radial,
        # then the axis perpendicular to / opposite the control pin.
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append(rad_vec)
        if str(pname or "").upper() in ("C", "E", "D", "S") and tr_ctrl_side in _DIR_VECS:
            opp_map = {"L": "R", "R": "L", "T": "B", "B": "T"}
            if tr_ctrl_side in ("L", "R"):
                cand_dirs.append((0.0, -1.0 if py_f <= el.cy else 1.0))
            else:
                cand_dirs.append((-1.0 if px_f <= el.cx else 1.0, 0.0))
            cand_dirs.append(_DIR_VECS[opp_map[tr_ctrl_side]])
    else:
        cand_dirs.append(rad_vec)

    uniq_dirs: List[Tuple[float, float]] = []
    for d_vec in cand_dirs:
        if not any(d_vec[0] * u[0] + d_vec[1] * u[1] > 0.92 for u in uniq_dirs):
            uniq_dirs.append(d_vec)
    return uniq_dirs


def _transistor_max_step_out(
    bbox: Tuple[int, int, int, int],
    px_f: float,
    py_f: float,
    ox: float,
    oy: float,
    base_step_out: int,
    stroke_w: float,
) -> int:
    """Probe reach for a transistor lead: up to the bbox edge plus a lead allowance."""
    bx, by, bw, bh = bbox
    dist_to_edge = 0.0
    if abs(ox) > 1e-4:
        tx_edge = ((bx + bw) - px_f) / ox if ox > 0 else (bx - px_f) / ox
        if tx_edge > 0:
            dist_to_edge = tx_edge if dist_to_edge == 0.0 else min(dist_to_edge, tx_edge)
    if abs(oy) > 1e-4:
        ty_edge = ((by + bh) - py_f) / oy if oy > 0 else (by - py_f) / oy
        if ty_edge > 0:
            dist_to_edge = ty_edge if dist_to_edge == 0.0 else min(dist_to_edge, ty_edge)
    return max(
        base_step_out,
        min(
            int(round(max(bw, bh) * 0.72)),
            int(math.ceil(dist_to_edge)) + max(14, int(round(stroke_w * 4.0))),
        ),
    )


def _snap_transistor_lead_to_wire(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    px_f: float,
    py_f: float,
    direction: Tuple[float, float],
    perp_half: int,
) -> Tuple[Optional[int], float]:
    """Direct Tier-1 wire snap within the outward lead corridor (bridges tiny ink gaps)."""
    h, w = prober.h, prober.w
    bx, by, bw, bh = el.bbox
    ox, oy = direction
    snap_r = max(14, min(28, int(round(0.32 * max(bw, bh)))))
    best_snap_seg: Optional[int] = None
    best_snap_d = 1e9
    for step in range(1, snap_r + 1):
        cx_s = px_f + ox * step
        cy_s = py_f + oy * step
        cxi, cyi = int(round(cx_s)), int(round(cy_s))
        if not (0 <= cxi < w and 0 <= cyi < h):
            break
        oc_c = int(prober.comp_owner_img[cyi, cxi])
        if (oc_c >= 0 and oc_c != c_idx) or int(prober.seg_owner_img[cyi, cxi]) == -2:
            break
        for off in range(-perp_half, perp_half + 1):
            sx_i = int(round(cx_s - oy * off))
            sy_i = int(round(cy_s + ox * off))
            if 0 <= sx_i < w and 0 <= sy_i < h:
                sid_s = int(prober.seg_owner_img[sy_i, sx_i])
                if sid_s >= 0:
                    d_s = math.hypot(sx_i - px_f, sy_i - py_f)
                    if d_s < best_snap_d and prober.gap_path_is_clear(
                        max(0, min(w - 1, int(round(px_f)))),
                        max(0, min(h - 1, int(round(py_f)))),
                        sx_i,
                        sy_i,
                        c_idx,
                    ):
                        best_snap_d = d_s
                        best_snap_seg = sid_s
        if best_snap_seg is not None:
            break
    return best_snap_seg, best_snap_d


def _probe_keypoint_ports(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> List[Tuple[float, float, int]]:
    """Pass 1: directed probes from each explicit port / keypoint. Returns keypoint hits."""
    uf = state.uf
    raw_touches = state.raw_touches
    bx, by, bw, bh = el.bbox
    is_transistor = el.comp_type in _TRANSISTOR_TYPES
    stub_gap_r = 6 if is_transistor else 3
    tr_ctrl_side = _transistor_control_side(el) if is_transistor else None

    kp_hit_pts: List[Tuple[float, float, int]] = []
    for port in el.ports:
        if "x" not in port or "y" not in port:
            continue
        px_f = float(port["x"])
        py_f = float(port["y"])
        pname = port.get("name")
        pside = port.get("side")
        is_vis = port.get("source") == "vision"
        uniq_dirs = _port_probe_directions(el, port, is_transistor, tr_ctrl_side)

        base_step_out = max(
            int(_spx("trace_step_out_bjt_floor" if is_transistor else "trace_step_out_floor")),
            int(round(stroke_w * _sp("trace_step_out_bjt_k" if is_transistor else "trace_step_out_k"))),
        )
        perp_half = (
            max(5, min(11, int(round(max(stroke_w * 1.8, 0.12 * max(bw, bh))))))
            if is_transistor
            else max(3, int(round(stroke_w * 1.1)))
        )

        is_ind_tap = (
            el.comp_type in ("ind", "ind_tapped")
            and (
                bool(port.get("is_middle_tap"))
                or str(pname or "").strip().lower().startswith("tap")
                or str(pname or "").strip().upper() == "CT"
            )
        )
        matched_dir = False
        for ox, oy in uniq_dirs:
            if is_transistor:
                max_step_out = _transistor_max_step_out(el.bbox, px_f, py_f, ox, oy, base_step_out, stroke_w)
            elif is_ind_tap:
                # Allow spine-centered tap keypoints to clear the coil body mask out to the exiting wire
                max_step_out = max(base_step_out, int(round(0.75 * min(bw, bh))) + 12)
            else:
                max_step_out = base_step_out

            seeds = prober.probe_corridor_seeds(px_f, py_f, ox, oy, max_step_out, perp_half, c_idx)
            if not seeds:
                continue
            seg_id, direct_hits, hit_gnd = prober.bounded_stub_walk(
                seeds,
                c_idx,
                max_steps=38 if is_transistor else 32,
                max_euclid=36.0 if is_transistor else 30.0,
                gap_r=stub_gap_r,
            )
            if seg_id is not None:
                if hit_gnd:
                    uf.union(state.gnd_node_id, seg_id)
                raw_touches[c_idx].append((px_f, py_f, seg_id, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f, seg_id))
                matched_dir = True
                break
            elif hit_gnd:
                raw_touches[c_idx].append((px_f, py_f, state.gnd_node_id, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f, state.gnd_node_id))
                matched_dir = True
                break
            elif direct_hits:
                direct_hits.sort(key=lambda t: t[3])
                oc, ox_h, oy_h, d_st = direct_hits[0]
                state.direct_bridge_records.append(
                    (c_idx, px_f, py_f, pname, pside, is_vis, oc, float(ox_h), float(oy_h), d_st)
                )
                kp_hit_pts.append((px_f, py_f, -1))
                matched_dir = True
                break
        if not matched_dir and is_transistor:
            best_snap_seg, best_snap_d = _snap_transistor_lead_to_wire(
                c_idx, el, prober, px_f, py_f, uniq_dirs[0], perp_half
            )
            if best_snap_seg is not None:
                raw_touches[c_idx].append(
                    (px_f, py_f, best_snap_seg, pname, pside, int(round(best_snap_d)), is_vis)
                )
                kp_hit_pts.append((px_f, py_f, best_snap_seg))
    return kp_hit_pts


def _needs_rim_walk(
    c_idx: int,
    el: DetectedElement,
    is_2pin: bool,
    kp_hit_pts: Sequence[Tuple[float, float, int]],
    state: _TraceState,
) -> bool:
    """Rim walk always for multi-pin parts, else whenever keypoints left pins uncovered."""
    kp_distinct_roots = {state.uf.find(t[2]) for t in state.raw_touches.get(c_idx, [])}
    expected_min_pins = 2 if is_2pin else 3
    return (
        el.comp_type in ("opamp", "opamp2", "ic", "transformer")
        or el.comp_type in _TRANSISTOR_TYPES
        or _is_tapped_coil(el)
        or len(kp_hit_pts) < max(expected_min_pins, len(el.ports))
        or len(kp_distinct_roots) < expected_min_pins
    )


_K5 = np.ones((5, 5), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


def _walk_component_rim(
    c_idx: int,
    el: DetectedElement,
    el_mask: np.ndarray,
    two_pin_is_horiz: Dict[int, bool],
    kp_hit_pts: Sequence[Tuple[float, float, int]],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Pass 2: walk outward from every ink cluster on the body perimeter rim."""
    uf = state.uf
    raw_touches = state.raw_touches
    h, w = prober.h, prober.w
    walkable_bin = prober.walkable_bin
    bx, by, bw, bh = el.bbox
    is_2pin = c_idx in two_pin_is_horiz
    el_is_horiz = two_pin_is_horiz.get(c_idx, False)
    is_transistor = el.comp_type in _TRANSISTOR_TYPES
    stub_gap_r = 6 if is_transistor else 3

    pad_roi = 18 if el.comp_type == "ic" else (12 if is_transistor else 8)
    rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
    rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
    sub_m = el_mask[ry0:ry1, rx0:rx1]
    rim_mask = (cv2.dilate(sub_m, _K5) > 0) & (sub_m == 0)
    rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
    if not np.any(rim_ink):
        rim_mask = (cv2.dilate(sub_m, _K9) > 0) & (sub_m == 0)
        rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
    if not np.any(rim_ink):
        return

    dup_r = max(7.0, stroke_w * 2.5)
    n_b, b_lbls, _, b_cents = cv2.connectedComponentsWithStats(
        rim_ink.astype(np.uint8), connectivity=8
    )
    for bi in range(1, n_b):
        ys_b, xs_b = np.nonzero(b_lbls == bi)
        if ys_b.size == 0:
            continue
        rim_x = float(b_cents[bi][0]) + rx0
        rim_y = float(b_cents[bi][1]) + ry0

        # 2-pin parts: ignore side grazing in the middle of the body (away from axial ends)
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
        seg_id, direct_hits, hit_gnd = prober.bounded_stub_walk(seeds, c_idx, gap_r=stub_gap_r)
        if seg_id is not None:
            if hit_gnd:
                uf.union(state.gnd_node_id, seg_id)
            # Skip a duplicate rim cluster only if a keypoint already traced the same net nearby
            if any(
                (knid >= 0 and uf.find(knid) == uf.find(seg_id))
                and math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, knid in kp_hit_pts
            ):
                continue
            raw_touches[c_idx].append((rim_x, rim_y, seg_id, None, None, 1, False))
        elif hit_gnd:
            if any(
                knid == state.gnd_node_id
                and math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, knid in kp_hit_pts
            ):
                continue
            raw_touches[c_idx].append((rim_x, rim_y, state.gnd_node_id, None, None, 1, False))
        elif direct_hits:
            if any(
                math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, _ in kp_hit_pts
            ):
                continue
            direct_hits.sort(key=lambda t: t[3])
            oc, ox_h, oy_h, d_st = direct_hits[0]
            state.direct_bridge_records.append(
                (c_idx, rim_x, rim_y, None, None, False, oc, float(ox_h), float(oy_h), d_st)
            )


def _probe_all_component_pins(
    comp_elements: Sequence[DetectedElement],
    el_masks: Sequence[np.ndarray],
    two_pin_is_horiz: Dict[int, bool],
    trace_segs: Sequence[TraceSegment],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Directed keypoint probes + perimeter rim walks for every component."""
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type == "ext_port":
            _probe_ext_port(c_idx, el, prober, trace_segs, stroke_w, state)
            continue
        kp_hit_pts = _probe_keypoint_ports(c_idx, el, prober, stroke_w, state)
        if not _needs_rim_walk(c_idx, el, c_idx in two_pin_is_horiz, kp_hit_pts, state):
            continue
        _walk_component_rim(
            c_idx, el, el_masks[c_idx], two_pin_is_horiz, kp_hit_pts, prober, stroke_w, state
        )


def _materialize_direct_bridges(state: _TraceState) -> None:
    """Turn direct component-to-component short bridges into shared Union-Find nodes."""
    raw_touches = state.raw_touches
    for c_a, ax, ay, pname_a, pside_a, is_vis_a, c_b, bx_p, by_p, d_st in state.direct_bridge_records:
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
            existing_node = state.new_node()
        raw_touches[c_a].append((ax, ay, existing_node, pname_a, pside_a, d_st, is_vis_a))
        raw_touches[c_b].append((bx_p, by_p, existing_node, None, None, d_st, False))


def _apply_wire_repair(
    trace_segs: List[TraceSegment],
    comp_elements: Sequence[DetectedElement],
    *,
    gray: Optional[np.ndarray],
    solid_bin: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    comp_body_mask: np.ndarray,
    el_masks: Sequence[np.ndarray],
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    external_ports: Optional[Sequence[Any]],
    stroke_w: float,
    state: _TraceState,
) -> Tuple[Dict[str, int], List[Tuple[int, int]]]:
    """Targeted disconnected-wire & unconnected-pin repair. Returns (stats, repaired unions)."""
    uf = state.uf
    raw_touches = state.raw_touches
    repair_stats: Dict[str, int] = {}
    repaired_seg_unions: List[Tuple[int, int]] = []
    if not (trace_segs or comp_elements):
        return repair_stats, repaired_seg_unions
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
        new_sid = state.new_node()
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
                repaired_seg_unions.append((new_sid, conn_sid))
    for sid_a, sid_b in repair_res.segment_unions:
        if sid_a in uf.parent and sid_b in uf.parent:
            uf.union(sid_a, sid_b)
            repaired_seg_unions.append((sid_a, sid_b))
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
    return repair_stats, repaired_seg_unions


def _attach_net_flags(
    flags_list: Sequence[Dict[str, Any]],
    trace_segs: Sequence[TraceSegment],
    state: _TraceState,
) -> Dict[int, int]:
    """Bind OCR net flags to their nearest segment; union only global power/ground rail names."""
    uf = state.uf
    flag_to_root: Dict[int, int] = {}
    global_name_to_node: Dict[str, int] = {"0": state.gnd_node_id}
    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_global = _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
        best_sid = _nearest_segment_id(trace_segs, fx, fy, 42.0)
        if best_sid is not None:
            if is_global:
                gkey = "0" if fname == "0" else fname.upper()
                if gkey in global_name_to_node:
                    uf.union(global_name_to_node[gkey], best_sid)
                else:
                    global_name_to_node[gkey] = best_sid
            flag_to_root[nf_idx] = best_sid
    return flag_to_root


def _component_net_roots(comp_elements: Sequence[DetectedElement], state: _TraceState) -> Set[int]:
    """Roots of nets touched by a real circuit component OR a confirmed terminal-post ext_port."""
    has_non_port_comps = any(el.comp_type != "ext_port" for el in comp_elements)

    def _is_anchor_comp(c_idx: int) -> bool:
        if not has_non_port_comps:
            return True
        if c_idx >= len(comp_elements):
            return False
        el = comp_elements[c_idx]
        if el.comp_type != "ext_port":
            return True
        return str((el.annotations or {}).get("port_kind") or "") in ("terminal_post", "square_pad")

    return {
        state.uf.find(nid)
        for c_idx, tlist in state.raw_touches.items()
        if _is_anchor_comp(c_idx)
        for _, _, nid, *_ in tlist
    }


def _border_edge_for_port(
    el: DetectedElement,
    pside: str,
    px_p: float,
    py_p: float,
    w: int,
    h: int,
    border_reach: float,
) -> Optional[Tuple[str, float, float]]:
    """Tile border (side, x, y) a port lead would exit through, if the port is near that border."""
    cand_edge: Optional[Tuple[str, float, float]] = None
    if pside == "B" and (h - 1 - py_p) <= border_reach:
        cand_edge = ("B", px_p, float(h - 1))
    elif pside == "T" and py_p <= border_reach:
        cand_edge = ("T", px_p, 0.0)
    elif pside == "L" and px_p <= border_reach:
        cand_edge = ("L", 0.0, py_p)
    elif pside == "R" and (w - 1 - px_p) <= border_reach:
        cand_edge = ("R", float(w - 1), py_p)
    elif pside not in ("L", "R", "T", "B"):
        # Infer outward border direction from component center
        dx_o, dy_o = px_p - float(el.cx), py_p - float(el.cy)
        if abs(dy_o) >= abs(dx_o):
            if dy_o > 0 and (h - 1 - py_p) <= border_reach:
                cand_edge = ("B", px_p, float(h - 1))
            elif dy_o < 0 and py_p <= border_reach:
                cand_edge = ("T", px_p, 0.0)
        else:
            if dx_o > 0 and (w - 1 - px_p) <= border_reach:
                cand_edge = ("R", float(w - 1), py_p)
            elif dx_o < 0 and px_p <= border_reach:
                cand_edge = ("L", 0.0, py_p)
    return cand_edge


def _border_ray_ink_coverage(
    eside: str,
    px_p: float,
    py_p: float,
    ex_b: float,
    ey_b: float,
    solid_u8: np.ndarray,
    other_body_mask: np.ndarray,
    dotted_mask: Optional[np.ndarray],
) -> Optional[float]:
    """Ink coverage of the straight ray port -> border; None if blocked by a body or dashed line."""
    h, w = solid_u8.shape[:2]
    if eside in ("T", "B"):
        ix_c = max(0, min(w - 1, int(round(px_p))))
        ya_r = max(0, int(round(min(py_p, ey_b))))
        yb_r = min(h, int(round(max(py_p, ey_b))) + 1)
        xa_r, xb_r = max(0, ix_c - 3), min(w, ix_c + 4)
        if yb_r - ya_r < 2 or np.any(other_body_mask[ya_r:yb_r, max(0, ix_c - 1) : min(w, ix_c + 2)]):
            return None
        if dotted_mask is not None and float(np.mean(dotted_mask[ya_r:yb_r, xa_r:xb_r] > 0)) > 0.35:
            return None
        return float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=1).mean())
    iy_c = max(0, min(h - 1, int(round(py_p))))
    xa_r = max(0, int(round(min(px_p, ex_b))))
    xb_r = min(w, int(round(max(px_p, ex_b))) + 1)
    ya_r, yb_r = max(0, iy_c - 3), min(h, iy_c + 4)
    if xb_r - xa_r < 2 or np.any(other_body_mask[max(0, iy_c - 1) : min(h, iy_c + 2), xa_r:xb_r]):
        return None
    if dotted_mask is not None and float(np.mean(dotted_mask[ya_r:yb_r, xa_r:xb_r] > 0)) > 0.35:
        return None
    return float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=0).mean())


def _promote_border_exiting_leads(
    comp_elements: Sequence[DetectedElement],
    trace_segs: List[TraceSegment],
    flags_list: Sequence[Dict[str, Any]],
    promoted_boundary_flags: List[Dict[str, Any]],
    valid_gnds: Sequence[DetectedElement],
    flag_to_root: Dict[int, int],
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    el_masks: Sequence[np.ndarray],
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
    state: _TraceState,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """
    For still-unconnected ports near a tile border whose lead ink runs straight out to the
    border, synthesize a short border TraceSegment and promote an `EXT_{L,R,T,B}n` port.
    Appends to `trace_segs`, `promoted_boundary_flags` and `flag_to_root` in place.
    """
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    seam_side = {"L": ml > 0, "T": mt > 0, "R": mr > 0, "B": mb > 0}
    h, w = solid_bin.shape[:2]
    raw_touches = state.raw_touches
    border_reach = max(28.0, min(52.0, 0.045 * float(min(w, h))))
    used_ext_names: Set[str] = {
        str(nf.get("name", "")).strip().upper()
        for nf in (list(flags_list) + list(promoted_boundary_flags))
    }
    ext_pts_existing: List[Tuple[float, float]] = [
        (float(nf["cx"]), float(nf["cy"])) for nf in (list(flags_list) + list(promoted_boundary_flags))
    ]
    ext_pts_existing.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_cnt_extra: Dict[str, int] = defaultdict(int)
    for nf in promoted_boundary_flags:
        es_p = str(nf.get("edge_side") or "")
        if es_p in ("L", "R", "T", "B"):
            side_cnt_extra[es_p] += 1
    solid_u8 = (solid_bin > 0).astype(np.uint8)
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type in ("ext_port", "gnd") or not el.ports:
            continue
        cur_touches = raw_touches.get(c_idx, [])
        other_body_mask = (comp_body_mask > 0) & (el_masks[c_idx] == 0)
        for p in el.ports:
            pname = p.get("name")
            px_p, py_p = float(p["x"]), float(p["y"])
            if any(
                (pname is not None and tp == pname) or math.hypot(tx - px_p, ty - py_p) <= 14.0
                for tx, ty, _, tp, *_ in cur_touches
            ):
                continue
            pside = str(p.get("side") or "").upper()
            cand_edge = _border_edge_for_port(el, pside, px_p, py_p, w, h, border_reach)
            if cand_edge is None:
                continue
            eside, ex_b, ey_b = cand_edge
            if any(math.hypot(ex_b - fx, ey_b - fy) <= 24.0 for fx, fy in ext_pts_existing):
                continue
            ray_cov = _border_ray_ink_coverage(
                eside, px_p, py_p, ex_b, ey_b, solid_u8, other_body_mask, dotted_mask
            )
            if ray_cov is None or ray_cov < 0.55:
                continue
            new_sid = state.new_node()
            orient_s = "V" if eside in ("T", "B") else "H"
            trace_segs.append(
                TraceSegment(
                    new_sid,
                    orient_s,
                    round(px_p, 1),
                    round(py_p, 1),
                    round(ex_b, 1),
                    round(ey_b, 1),
                    max(1.0, 0.5 * stroke_w),
                )
            )
            raw_touches[c_idx].append((px_p, py_p, new_sid, pname, eside, 0, True))
            if seam_side.get(eside):
                continue
            side_cnt_extra[eside] += 1
            ename = f"EXT_{eside}{side_cnt_extra[eside]}"
            while ename.upper() in used_ext_names:
                side_cnt_extra[eside] += 1
                ename = f"EXT_{eside}{side_cnt_extra[eside]}"
            used_ext_names.add(ename.upper())
            flag_to_root[len(flags_list) + len(promoted_boundary_flags)] = new_sid
            promoted_boundary_flags.append(
                {
                    "name": ename,
                    "cx": round(float(ex_b), 1),
                    "cy": round(float(ey_b), 1),
                    "is_ground": False,
                    "is_external_port": True,
                    "edge_side": eside,
                    "kind": "boundary_wire",
                    "auto_boundary": True,
                }
            )
            ext_pts_existing.append((ex_b, ey_b))


def _assign_net_names(
    all_flags_list: Sequence[Dict[str, Any]],
    flag_to_root: Dict[int, int],
    trace_segs: Sequence[TraceSegment],
    state: _TraceState,
) -> Dict[int, str]:
    """
    Deterministic net names per Union-Find root: "0" for ground, global rail flag names,
    unique non-global flag names, then N001.. ordered by top-left-most member position.
    """
    uf = state.uf
    gnd_root = uf.find(state.gnd_node_id)
    root_to_name: Dict[int, str] = {gnd_root: "0"}
    used_net_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_global_rail_flag_name(fname, bool(nf.get("is_ground"))):
            if fname not in used_net_names:
                root_to_name[r] = fname
                used_net_names.add(fname)

    non_global_counts: Dict[str, int] = defaultdict(int)
    for nf in all_flags_list:
        fn = str(nf["name"]).strip()
        if not _is_global_rail_flag_name(fn, bool(nf.get("is_ground"))):
            non_global_counts[fn.upper()] += 1
    for nf_idx, nf in enumerate(all_flags_list):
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
    for c_idx, tlist in state.raw_touches.items():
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
    return root_to_name


def _annotate_junctions_and_crossings(
    raw_junctions: Sequence[Tuple[float, float, int, int, str]],
    raw_crossings: Sequence[Tuple[float, float, int, int, str]],
    root_to_name: Dict[int, str],
    surviving_px_nets: Set[str],
    uf: _IntUnionFind,
) -> Tuple[List[TracedJunction], List[TracedCrossing]]:
    """Deduplicate (8px) and name junctions/crossings on surviving electrical nets."""
    traced_junctions: List[TracedJunction] = []
    for jx, jy, deg, sid, src in raw_junctions:
        jnet = root_to_name[uf.find(sid)]
        if jnet not in surviving_px_nets:
            continue
        if any(math.hypot(jx - tj.x, jy - tj.y) <= 8.0 for tj in traced_junctions):
            continue
        traced_junctions.append(
            TracedJunction(x=jx, y=jy, degree=deg, net_name=jnet, source=src)
        )

    traced_crossings: List[TracedCrossing] = []
    for cx_p, cy_p, hsid, vsid, src in raw_crossings:
        hnet = root_to_name[uf.find(hsid)]
        vnet = root_to_name[uf.find(vsid)]
        if hnet not in surviving_px_nets and vnet not in surviving_px_nets:
            continue
        if any(math.hypot(cx_p - tc.x, cy_p - tc.y) <= 8.0 for tc in traced_crossings):
            continue
        traced_crossings.append(
            TracedCrossing(
                x=cx_p,
                y=cy_p,
                h_net=hnet,
                v_net=vnet,
                source=src,
            )
        )
    return traced_junctions, traced_crossings


def _collect_pin_touches(
    comp_elements: Sequence[DetectedElement],
    root_to_name: Dict[int, str],
    state: _TraceState,
) -> Tuple[Dict[int, List[PinTouch]], Dict[str, Set[int]], Dict[str, Dict[str, str]]]:
    """Resolve raw touches into named PinTouch lists, net->components and per-element pin nets."""
    uf = state.uf
    comp_touches: Dict[int, List[PinTouch]] = {}
    net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    element_pin_nets: Dict[str, Dict[str, str]] = {}
    for c_idx, el in enumerate(comp_elements):
        tlist: List[PinTouch] = []
        pdict: Dict[str, str] = {}
        for rx, ry, nid, pname, pside, dist, from_kp in state.raw_touches.get(c_idx, []):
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
    return comp_touches, net_to_comp_indices, element_pin_nets


@dataclass
class _TraceMasks:
    """Image masks and element partitions prepared for wire tracing."""
    solid_bin: np.ndarray
    dt: np.ndarray
    dot_bin: Optional[np.ndarray]
    dt_dot: Optional[np.ndarray]
    comp_elements: List[DetectedElement]
    valid_gnds: List[DetectedElement]
    border_tracks: List[Any]
    comp_body_mask: np.ndarray
    el_masks: List[np.ndarray]
    two_pin_is_horiz: Dict[int, bool]
    dotted_mask: Optional[np.ndarray]
    dotted_counts: Dict[str, int]
    gnd_seed_mask: np.ndarray
    wire_only_bin: np.ndarray


def _build_trace_masks(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    elements: List[DetectedElement],
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    stroke_w: float,
    *,
    core_bar_mask: Optional[np.ndarray] = None,
) -> _TraceMasks:
    """Solid ink, dot-ink, borders, component bodies, dotted outlines, ground seeds and wire-only ink."""
    h, w = no_text_bin.shape[:2]
    solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)
    dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    comp_elements = [el for el in elements if el.comp_type != "gnd"]
    raw_gnds = [el for el in elements if el.comp_type == "gnd"]
    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_bin, comp_elements)]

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
    gnd_seed_mask = _build_gnd_seed_mask(h, w, valid_gnds, stroke_w)
    wire_only_bin = _build_wire_only_mask(
        solid_bin, comp_body_mask, dotted_mask, gnd_seed_mask, vg, ocr_tokens, stroke_w
    )
    if core_bar_mask is not None and core_bar_mask.shape == wire_only_bin.shape and np.any(core_bar_mask):
        wire_only_bin = wire_only_bin.copy()
        wire_only_bin[core_bar_mask > 0] = 0
    return _TraceMasks(
        solid_bin=solid_bin,
        dt=dt,
        dot_bin=dot_bin,
        dt_dot=dt_dot,
        comp_elements=comp_elements,
        valid_gnds=valid_gnds,
        border_tracks=border_tracks,
        comp_body_mask=comp_body_mask,
        el_masks=el_masks,
        two_pin_is_horiz=two_pin_is_horiz,
        dotted_mask=dotted_mask,
        dotted_counts=dotted_counts,
        gnd_seed_mask=gnd_seed_mask,
        wire_only_bin=wire_only_bin,
    )


def _vector_dot_points(vg: VectorGraph) -> List[Tuple[float, float, float]]:
    """Solid-dot junctions from the vector graph as (x, y, conf=1.0)."""
    return [
        (float(j.x), float(j.y), 1.0)
        for j in (getattr(vg, "junctions", []) or [])
        if getattr(j, "kind", "dot") == "dot" and getattr(j, "has_dot", True)
    ]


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
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    promote_boundary_ports: bool = True,
    prune_unanchored_segments: bool = True,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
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
    # 1. Ink masks, component bodies, dotted outlines, ground seeds, wire-only ink
    m = _build_trace_masks(
        no_text_bin, vg, elements, gray, bgr, ocr_tokens, stroke_w, core_bar_mask=core_bar_mask
    )
    solid_bin, comp_elements, valid_gnds = m.solid_bin, m.comp_elements, m.valid_gnds
    comp_body_mask, el_masks, dotted_mask = m.comp_body_mask, m.el_masks, m.dotted_mask
    border_tracks = m.border_tracks

    # 2. Orthogonal wire segments
    trace_segs = _extract_trace_wire_segments(m.wire_only_bin, border_tracks, stroke_w)
    h_segs = [s for s in trace_segs if s.orient == "H"]
    v_segs = [s for s in trace_segs if s.orient == "V"]
    uf = _IntUnionFind()
    for s in trace_segs:
        uf.add(s.id)

    # 3. Collinear merging, hollow terminal rings, H x V classification, transistor rim tees
    _merge_collinear_wire_segments(h_segs, v_segs, solid_bin, comp_body_mask, border_tracks, stroke_w, uf)
    _unify_hollow_terminal_circles(trace_segs, vg, comp_body_mask, h, w, uf)
    raw_junctions, raw_crossings, crossing_zones = _classify_hv_intersections(
        h_segs, v_segs, solid_bin, m.dt, comp_body_mask, stroke_w,
        _vector_dot_points(vg), _normalize_xyc_list(yolo_junctions), _normalize_xyc_list(yolo_crossings),
        uf, dot_bin=m.dot_bin, dt_dot=m.dt_dot,
    )
    _recover_transistor_rim_tees(
        comp_elements, h_segs, v_segs, m.dot_bin if m.dot_bin is not None else solid_bin, uf, raw_junctions
    )

    # 4. Owner images and pin probing
    seg_owner_img = _build_seg_owner_image(h, w, trace_segs, crossing_zones)
    comp_owner_img = _build_comp_owner_image(h, w, el_masks)
    border_px_mask = _build_border_px_mask(h, w, border_tracks, dotted_mask, seg_owner_img)
    gnd_node_id = len(trace_segs)
    uf.add(gnd_node_id)
    state = _TraceState(uf=uf, next_node_id=gnd_node_id + 1, gnd_node_id=gnd_node_id)
    walkable_bin = (m.wire_only_bin > 0) & (border_px_mask == 0)
    prober = _PinProber(seg_owner_img, comp_owner_img, walkable_bin, m.gnd_seed_mask)

    _unify_ground_symbols(valid_gnds, prober, stroke_w, state)
    _probe_all_component_pins(comp_elements, el_masks, m.two_pin_is_horiz, trace_segs, prober, stroke_w, state)
    _materialize_direct_bridges(state)

    # 5. Wire/pin repair, net flags, boundary port promotion
    repair_stats, repaired_seg_unions = _apply_wire_repair(
        trace_segs,
        comp_elements,
        gray=gray,
        solid_bin=solid_bin,
        dotted_mask=dotted_mask,
        comp_body_mask=comp_body_mask,
        el_masks=el_masks,
        ocr_tokens=ocr_tokens,
        external_ports=external_ports,
        stroke_w=stroke_w,
        state=state,
    )
    flags_list = net_flags or []
    flag_to_root = _attach_net_flags(flags_list, trace_segs, state)
    comp_roots = _component_net_roots(comp_elements, state)
    promoted_boundary_flags = (
        _promote_boundary_edge_ports(
            trace_segs, state.raw_touches, flags_list, valid_gnds, comp_roots, uf, flag_to_root, w, h,
            seam_margins_px=seam_margins_px,
        )
        if (promote_boundary_ports and comp_elements and trace_segs and comp_roots)
        else []
    )
    if promote_boundary_ports and comp_elements:
        _promote_border_exiting_leads(
            comp_elements, trace_segs, flags_list, promoted_boundary_flags, valid_gnds, flag_to_root,
            solid_bin, comp_body_mask, el_masks, dotted_mask, stroke_w, state,
            seam_margins_px=seam_margins_px,
        )
    all_flags_list = list(flags_list) + promoted_boundary_flags

    # 6. Net naming, pruning and result assembly
    root_to_name = _assign_net_names(all_flags_list, flag_to_root, trace_segs, state)
    for s in trace_segs:
        s.net_name = root_to_name[uf.find(s.id)]

    if prune_unanchored_segments and comp_elements and trace_segs:
        trace_segs, surviving_px_nets = _prune_unanchored_pixel_segments(
            trace_segs, state.raw_touches, flag_to_root, valid_gnds, repaired_seg_unions, comp_roots,
            root_to_name, stroke_w, seam_margins_px=seam_margins_px, img_wh=(w, h),
        )
    else:
        surviving_px_nets = set(root_to_name.values())

    traced_junctions, traced_crossings = _annotate_junctions_and_crossings(
        raw_junctions, raw_crossings, root_to_name, surviving_px_nets, uf
    )
    comp_touches, net_to_comp_indices, element_pin_nets = _collect_pin_touches(
        comp_elements, root_to_name, state
    )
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
        two_pin_is_horiz=m.two_pin_is_horiz,
        repair_stats=repair_stats,
        dotted_counts=m.dotted_counts,
        promoted_boundary_flags=promoted_boundary_flags,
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


def _ic_pins_by_side(
    el: DetectedElement,
    ic_pins: Sequence[Dict[str, Any]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pin_track_targets: Optional[Dict[Tuple[str, str], int]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Project IC pins to the grid and group them by package side (snapping onto known wire tracks)."""
    bx, by, bw, bh = el.bbox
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
        has_wire_target = False
        if pin_track_targets:
            t_coord = pin_track_targets.get((side, raw_pin))
            if t_coord is not None:
                if side in ("T", "B") and abs(t_coord - rx) <= 48:
                    rx = snap_to_grid(t_coord)
                    has_wire_target = True
                elif side in ("L", "R") and abs(t_coord - ry) <= 48:
                    ry = snap_to_grid(t_coord)
                    has_wire_target = True
        by_side[side].append({
            "name": raw_pin,
            "order": order,
            "raw_x": rx,
            "raw_y": ry,
            "side": side,
            "connected": bool(ip.get("connected", True)),
            "has_wire_target": has_wire_target,
        })
    return by_side


def _triangle_apex_dir(
    el: DetectedElement, comp: ComponentModel, by_side: Dict[str, List[Dict[str, Any]]]
) -> str:
    """Apex direction (R/L/U/D) from annotations, else the single-pin side, else rotation."""
    ann_el_pre = el.annotations or {}
    ann_c_pre = comp.annotations if isinstance(comp.annotations, dict) else {}
    tri_apex_dir = str(ann_el_pre.get("apex_dir") or ann_c_pre.get("apex_dir") or "").upper()
    if tri_apex_dir in ("R", "L", "U", "D"):
        return tri_apex_dir
    n_l, n_r = len(by_side["L"]), len(by_side["R"])
    n_t, n_b = len(by_side["T"]), len(by_side["B"])
    if n_r == 1 and n_l >= 1:
        return "R"
    if n_l == 1 and n_r >= 1:
        return "L"
    if n_b == 1 and n_t >= 1:
        return "D"
    if n_t == 1 and n_b >= 1:
        return "U"
    rot_u = (el.rotation or "R0").upper()
    return {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get(rot_u, "R")


_Box = Tuple[int, int, int, int]  # (wx0, wy0, wx1, wy1)


def _fit_triangle_box(
    el: DetectedElement,
    by_side: Dict[str, List[Dict[str, Any]]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    box: _Box,
) -> _Box:
    """Triangle box from fitted vertices when known, else shrunk to the outermost pins."""
    wx0, wy0, wx1, wy1 = box
    tri_verts_img = (el.annotations or {}).get("tri_vertices")
    if isinstance(tri_verts_img, (list, tuple)) and len(tri_verts_img) == 3:
        sch_vs = [px_to_sch(float(v[0]), float(v[1])) for v in tri_verts_img]
        return (
            min(v[0] for v in sch_vs),
            min(v[1] for v in sch_vs),
            max(v[0] for v in sch_vs),
            max(v[1] for v in sch_vs),
        )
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
    return wx0, wy0, wx1, wy1


def _choose_edge_step(side_a: List[Dict[str, Any]], side_b: List[Dict[str, Any]], axis_key: str, span: int) -> int:
    """Pin pitch (16 or 32) for a pair of opposite package edges."""
    max_n = max(len(side_a), len(side_b))
    if max_n < 2:
        return 16
    if span < (max_n - 1) * 32 + 32:
        return 16
    raw_gaps: List[int] = []
    has_anchored = False
    for grp in (side_a, side_b):
        if any(p.get("has_wire_target") for p in grp):
            has_anchored = True
        if len(grp) >= 2:
            vals = sorted(p[axis_key] for p in grp)
            raw_gaps.extend(vals[i + 1] - vals[i] for i in range(len(vals) - 1))
    if has_anchored and raw_gaps:
        # With known wire tracks, keep 16u if any two real pins sit < 32u apart
        nz_gaps = [g for g in raw_gaps if g > 0]
        if nz_gaps and min(nz_gaps) < 32:
            return 16
    if raw_gaps and float(np.median(raw_gaps)) >= 28.0:
        return 32
    return 16


def _grow_ic_box(
    by_side: Dict[str, List[Dict[str, Any]]],
    box: _Box,
    anchored: bool,
) -> Tuple[_Box, int, int]:
    """
    Enforce a 64u minimum, widen up to 32u for anchored tracks at the margin, choose edge
    pitches, and pre-widen so opposite sides share bounds. Returns (box, step_h, step_v).
    """
    wx0, wy0, wx1, wy1 = box
    if (wx1 - wx0) < 64:
        pad = snap_to_grid((64 - (wx1 - wx0)) * 0.5)
        wx0 -= pad
        wx1 = wx0 + max(64, (wx1 - wx0) + pad)
    if (wy1 - wy0) < 64:
        pad = snap_to_grid((64 - (wy1 - wy0)) * 0.5)
        wy0 -= pad
        wy1 = wy0 + max(64, (wy1 - wy0) + pad)

    if anchored:
        tb_targets = [p["raw_x"] for s in ("T", "B") for p in by_side[s] if p.get("has_wire_target")]
        if tb_targets:
            min_tx, max_tx = min(tb_targets), max(tb_targets)
            if min_tx < wx0 + 16 and (wx0 + 16 - min_tx) <= 32:
                wx0 = snap_to_grid(min_tx - 16)
            if max_tx > wx1 - 16 and (max_tx - (wx1 - 16)) <= 32:
                wx1 = snap_to_grid(max_tx + 16)
        lr_targets = [p["raw_y"] for s in ("L", "R") for p in by_side[s] if p.get("has_wire_target")]
        if lr_targets:
            min_ty, max_ty = min(lr_targets), max(lr_targets)
            if min_ty < wy0 + 16 and (wy0 + 16 - min_ty) <= 32:
                wy0 = snap_to_grid(min_ty - 16)
            if max_ty > wy1 - 16 and (max_ty - (wy1 - 16)) <= 32:
                wy1 = snap_to_grid(max_ty + 16)

    step_h = _choose_edge_step(by_side["T"], by_side["B"], "raw_x", wx1 - wx0)
    step_v = _choose_edge_step(by_side["L"], by_side["R"], "raw_y", wy1 - wy0)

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
    return (wx0, wy0, wx1, wy1), step_h, step_v


def _place_ic_pins_on_edges(
    by_side: Dict[str, List[Dict[str, Any]]],
    box: _Box,
    step_h: int,
    step_v: int,
) -> Tuple[List[Dict[str, Any]], _Box]:
    """Spread each side's pins on the grid along its edge (may grow the box)."""
    wx0, wy0, wx1, wy1 = box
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
    return placed_world, (wx0, wy0, wx1, wy1)


def _snap_pins_to_triangle_walls(placed_world: List[Dict[str, Any]], box: _Box, tri_apex_dir: str) -> None:
    """
    Triangular op-amps: base & apex pins on their straight/apex edges, sloped-edge pins
    on/outside the diagonal wall (16u-snapped) so they never project into neighbours.
    """
    wx0, wy0, wx1, wy1 = box
    if tri_apex_dir in ("R", "L"):
        apex_side = "R" if tri_apex_dir == "R" else "L"
        apex_pins = [p for p in placed_world if p["side"] == apex_side]
        apex_y = int(apex_pins[0]["wy"]) if len(apex_pins) == 1 else snap_to_grid(0.5 * (wy0 + wy1))
        apex_y = max(wy0 + 16, min(wy1 - 16, apex_y))
        base_x_tri = wx0 if tri_apex_dir == "R" else wx1
        apex_x_tri = wx1 if tri_apex_dir == "R" else wx0
        denom_x = float(apex_x_tri - base_x_tri) if apex_x_tri != base_x_tri else 1.0
        for p in placed_world:
            sd = p["side"]
            if sd == "L":
                p["wx"] = wx0
                if apex_side == "L" and len(apex_pins) == 1:
                    p["wy"] = apex_y
            elif sd == "R":
                p["wx"] = wx1
                if apex_side == "R" and len(apex_pins) == 1:
                    p["wy"] = apex_y
            elif sd == "T":
                t = max(0.05, min(0.92, (float(p["wx"]) - base_x_tri) / denom_x))
                y_wall = wy0 + t * (apex_y - wy0)
                p["wy"] = max(wy0, min(apex_y - 16, int(math.floor(y_wall / 16.0)) * 16))
            elif sd == "B":
                t = max(0.05, min(0.92, (float(p["wx"]) - base_x_tri) / denom_x))
                y_wall = wy1 + t * (apex_y - wy1)
                p["wy"] = min(wy1, max(apex_y + 16, int(math.ceil(y_wall / 16.0)) * 16))
    else:
        apex_side = "D" if tri_apex_dir == "D" else "U"
        apex_pins = [p for p in placed_world if p["side"] == ("B" if apex_side == "D" else "T")]
        apex_x = int(apex_pins[0]["wx"]) if len(apex_pins) == 1 else snap_to_grid(0.5 * (wx0 + wx1))
        apex_x = max(wx0 + 16, min(wx1 - 16, apex_x))
        base_y_tri = wy0 if tri_apex_dir == "D" else wy1
        apex_y_tri = wy1 if tri_apex_dir == "D" else wy0
        denom_y = float(apex_y_tri - base_y_tri) if apex_y_tri != base_y_tri else 1.0
        for p in placed_world:
            sd = p["side"]
            if sd == "T":
                p["wy"] = wy0
                if apex_side == "U" and len(apex_pins) == 1:
                    p["wx"] = apex_x
            elif sd == "B":
                p["wy"] = wy1
                if apex_side == "D" and len(apex_pins) == 1:
                    p["wx"] = apex_x
            elif sd == "L":
                t = max(0.05, min(0.92, (float(p["wy"]) - base_y_tri) / denom_y))
                x_wall = wx0 + t * (apex_x - wx0)
                p["wx"] = max(wx0, min(apex_x - 16, int(math.floor(x_wall / 16.0)) * 16))
            elif sd == "R":
                t = max(0.05, min(0.92, (float(p["wy"]) - base_y_tri) / denom_y))
                x_wall = wx1 + t * (apex_x - wx1)
                p["wx"] = min(wx1, max(apex_x + 16, int(math.ceil(x_wall / 16.0)) * 16))


def _snap_pins_to_box_edges(placed_world: List[Dict[str, Any]], box: _Box) -> None:
    wx0, wy0, wx1, wy1 = box
    for p in placed_world:
        if p["side"] == "T":
            p["wy"] = wy0
        elif p["side"] == "B":
            p["wy"] = wy1
        elif p["side"] == "L":
            p["wx"] = wx0
        elif p["side"] == "R":
            p["wx"] = wx1


def _custom_pins_from_placed(
    placed_world: List[Dict[str, Any]], cx_sch: int, cy_sch: int
) -> List[Dict[str, Any]]:
    """`custom_pins` relative to the package center, sorted by pin order with unique names."""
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
    return custom_pins


def _build_grid_aligned_ic_geometry(
    el: DetectedElement,
    comp: ComponentModel,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    pin_track_targets: Optional[Dict[Tuple[str, str], int]] = None,
) -> bool:
    """
    Build exact 16-unit schematic-grid `custom_bbox` and `custom_pins` on `comp`
    for every multi-pin `ic` (and multi-pin `opamp`/`opamp2` with `>= 4` extracted
    `ic_pins`).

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
    box: _Box = (wx0, wy0, wx1, wy1)
    by_side = _ic_pins_by_side(el, ic_pins, px_to_sch, pin_track_targets)

    is_tri_opamp = (
        comp.type in ("opamp", "opamp2")
        or str((el.annotations or {}).get("ic_shape") or "").lower() == "triangle"
        or str((comp.annotations or {}).get("ic_shape") or "").lower() == "triangle"
    )
    tri_apex_dir = ""
    if is_tri_opamp:
        # Resolve apex early so sloped-edge pins sit on the diagonal walls, not the bbox corners
        tri_apex_dir = _triangle_apex_dir(el, comp, by_side)
        box = _fit_triangle_box(el, by_side, px_to_sch, box)

    box, step_h, step_v = _grow_ic_box(by_side, box, bool(pin_track_targets))
    placed_world, box = _place_ic_pins_on_edges(by_side, box, step_h, step_v)
    if not placed_world:
        return False
    if is_tri_opamp and tri_apex_dir in ("R", "L", "U", "D"):
        _snap_pins_to_triangle_walls(placed_world, box, tri_apex_dir)
    else:
        _snap_pins_to_box_edges(placed_world, box)

    wx0, wy0, wx1, wy1 = box
    cx_sch = snap_to_grid(0.5 * (wx0 + wx1))
    cy_sch = snap_to_grid(0.5 * (wy0 + wy1))
    comp.x = int(cx_sch)
    comp.y = int(cy_sch)
    comp.rotation = "R0"
    comp.custom_bbox = [int(wx0 - cx_sch), int(wy0 - cy_sch), int(wx1 - cx_sch), int(wy1 - cy_sch)]
    comp.custom_pins = _custom_pins_from_placed(placed_world, cx_sch, cy_sch)
    if is_tri_opamp:
        ann_el = el.annotations or {}
        ann_c = comp.annotations if isinstance(comp.annotations, dict) else {}
        ann_c["ic_shape"] = "triangle"
        ann_c["apex_dir"] = tri_apex_dir
        if "invert_polarity_flipped" in ann_el and "invert_polarity_flipped" not in ann_c:
            ann_c["invert_polarity_flipped"] = ann_el["invert_polarity_flipped"]
        comp.annotations = ann_c
    return True


IcObstacle = Tuple[int, int, int, int, Optional[str], Optional[int]]


def _get_ic_world_boxes(
    components: Sequence[ComponentModel],
    *,
    include_magnetic_cores: bool = True,
) -> List[IcObstacle]:
    """
    Return world IC/op-amp obstacle descriptors `(ix0, iy0, ix1, iy1, tri_apex_dir, tri_apex_coord)`.
    For rectangular DIP ICs, `tri_apex_dir` is `None`. For triangular op-amps, `tri_apex_dir`
    is `'R'|'L'|'U'|'D'` and `tri_apex_coord` is `apex_y` (for R/L) or `apex_x` (for U/D),
    so empty corners outside the sloped triangle edges NEVER clip neighboring wires!
    Tapped inductors (`ind`/`ind_tapped`) are excluded here (their axial body span is indexed
    in `two_pin_bodies` instead of a giant 64x80 IC wall), and coupled magnetic core corridors
    are appended cleanly when `include_magnetic_cores=True`.
    """
    boxes: List[IcObstacle] = []
    for comp in components:
        if comp.type in ("ind", "ind_tapped"):
            continue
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
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ann = comp.annotations or {}
        is_tri = (
            comp.type in ("opamp", "opamp2")
            or str(ann.get("ic_shape") or "").lower() == "triangle"
        )
        if is_tri:
            apex_dir = str(ann.get("apex_dir") or "R").upper()
            if apex_dir not in ("R", "L", "U", "D"):
                apex_dir = "R"
            apex_coord: int
            if apex_dir in ("R", "L"):
                ap_side = "R" if apex_dir == "R" else "L"
                ap_pins = [p for p in (comp.custom_pins or ()) if str(p.get("side", "")).upper() == ap_side]
                if len(ap_pins) == 1:
                    _, pdy = transform_point(int(ap_pins[0]["dx"]), int(ap_pins[0]["dy"]), comp.rotation)
                    apex_coord = int(comp.y) + pdy
                else:
                    apex_coord = int(round(0.5 * (iy0 + iy1)))
            else:
                ap_side = "B" if apex_dir == "D" else "T"
                ap_pins = [p for p in (comp.custom_pins or ()) if str(p.get("side", "")).upper() == ap_side]
                if len(ap_pins) == 1:
                    pdx, _ = transform_point(int(ap_pins[0]["dx"]), int(ap_pins[0]["dy"]), comp.rotation)
                    apex_coord = int(comp.x) + pdx
                else:
                    apex_coord = int(round(0.5 * (ix0 + ix1)))
            boxes.append((ix0, iy0, ix1, iy1, apex_dir, apex_coord))
        else:
            boxes.append((ix0, iy0, ix1, iy1, None, None))
    if include_magnetic_cores:
        from .magnetic_grouping import get_magnetic_core_obstacles

        boxes.extend(get_magnetic_core_obstacles(components))
    return boxes


def _ic_obstacle_horiz_span(box: Tuple[Any, ...], y: int) -> Optional[Tuple[int, int]]:
    """Return strict-interior X span `(x_lo, x_hi)` of `box` at row `y`, or `None` if outside."""
    ix0, iy0, ix1, iy1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if not (iy0 < y < iy1):
        return None
    tri_dir = box[4] if len(box) >= 6 else None
    if not tri_dir:
        return (ix0, ix1)
    apex_c = int(box[5]) if box[5] is not None else int(round(0.5 * (iy0 + iy1) if tri_dir in ("R", "L") else 0.5 * (ix0 + ix1)))
    if tri_dir == "R":
        frac = (y - iy0) / max(1.0, float(apex_c - iy0)) if y <= apex_c else (iy1 - y) / max(1.0, float(iy1 - apex_c))
        x_hi = int(math.floor(ix0 + max(0.0, min(1.0, frac)) * (ix1 - ix0)))
        return (ix0, x_hi) if x_hi > ix0 else None
    if tri_dir == "L":
        frac = (y - iy0) / max(1.0, float(apex_c - iy0)) if y <= apex_c else (iy1 - y) / max(1.0, float(iy1 - apex_c))
        x_lo = int(math.ceil(ix1 - max(0.0, min(1.0, frac)) * (ix1 - ix0)))
        return (x_lo, ix1) if ix1 > x_lo else None
    if tri_dir == "D":
        t = (y - iy0) / max(1.0, float(iy1 - iy0))
        x_lo = int(math.ceil(ix0 + t * (apex_c - ix0)))
        x_hi = int(math.floor(ix1 + t * (apex_c - ix1)))
        return (x_lo, x_hi) if x_hi > x_lo else None
    # "U"
    t = (iy1 - y) / max(1.0, float(iy1 - iy0))
    x_lo = int(math.ceil(ix0 + t * (apex_c - ix0)))
    x_hi = int(math.floor(ix1 + t * (apex_c - ix1)))
    return (x_lo, x_hi) if x_hi > x_lo else None


def _ic_obstacle_vert_span(box: Tuple[Any, ...], x: int) -> Optional[Tuple[int, int]]:
    """Return strict-interior Y span `(y_lo, y_hi)` of `box` at col `x`, or `None` if outside."""
    ix0, iy0, ix1, iy1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if not (ix0 < x < ix1):
        return None
    tri_dir = box[4] if len(box) >= 6 else None
    if not tri_dir:
        return (iy0, iy1)
    apex_c = int(box[5]) if box[5] is not None else int(round(0.5 * (iy0 + iy1) if tri_dir in ("R", "L") else 0.5 * (ix0 + ix1)))
    if tri_dir == "R":
        t = (x - ix0) / max(1.0, float(ix1 - ix0))
        y_lo = int(math.ceil(iy0 + t * (apex_c - iy0)))
        y_hi = int(math.floor(iy1 + t * (apex_c - iy1)))
        return (y_lo, y_hi) if y_hi > y_lo else None
    if tri_dir == "L":
        t = (ix1 - x) / max(1.0, float(ix1 - ix0))
        y_lo = int(math.ceil(iy0 + t * (apex_c - iy0)))
        y_hi = int(math.floor(iy1 + t * (apex_c - iy1)))
        return (y_lo, y_hi) if y_hi > y_lo else None
    if tri_dir == "D":
        frac = (x - ix0) / max(1.0, float(apex_c - ix0)) if x <= apex_c else (ix1 - x) / max(1.0, float(ix1 - apex_c))
        y_hi = int(math.floor(iy0 + max(0.0, min(1.0, frac)) * (iy1 - iy0)))
        return (iy0, y_hi) if y_hi > iy0 else None
    # "U"
    frac = (x - ix0) / max(1.0, float(apex_c - ix0)) if x <= apex_c else (ix1 - x) / max(1.0, float(ix1 - apex_c))
    y_lo = int(math.ceil(iy1 - max(0.0, min(1.0, frac)) * (iy1 - iy0)))
    return (y_lo, iy1) if iy1 > y_lo else None


def _pt_in_ic_interior(px: int, py: int, ic_boxes: Sequence[Tuple[Any, ...]]) -> bool:
    for box in ic_boxes:
        sp = _ic_obstacle_horiz_span(box, py)
        if sp is not None and sp[0] < px < sp[1]:
            return True
    return False


def _seg_hits_ic_interior(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[Any, ...]],
) -> bool:
    """Return True if an orthogonal wire segment enters the strict interior of any IC/op-amp body."""
    if not ic_boxes:
        return False
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        for box in ic_boxes:
            sp = _ic_obstacle_horiz_span(box, y1)
            if sp is not None and lo < sp[1] and hi > sp[0]:
                return True
    elif x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        for box in ic_boxes:
            sp = _ic_obstacle_vert_span(box, x1)
            if sp is not None and lo < sp[1] and hi > sp[0]:
                return True
    return False


def _subtract_open_intervals(
    lo: int, hi: int, blockers: Sequence[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    """Subtract open intervals `(b0, b1)` from `[lo, hi]`, returning remaining spans `[a, b]` with `b > a`."""
    pieces: List[Tuple[int, int]] = [(lo, hi)]
    for b0, b1 in blockers:
        nxt: List[Tuple[int, int]] = []
        for a, b in pieces:
            if b <= b0 or a >= b1:
                nxt.append((a, b))
            else:
                if a < b0:
                    nxt.append((a, b0))
                if b > b1:
                    nxt.append((b1, b))
        pieces = nxt
        if not pieces:
            break
    return [(a, b) for a, b in pieces if b > a]


def _clip_seg_outside_ic_boxes(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[Any, ...]],
) -> List[Tuple[int, int, int, int]]:
    """
    Clip an orthogonal wire segment against the strict interiors of all `ic_boxes`
    (respecting exact triangle slopes on triangular op-amps!) so wires terminate cleanly
    ON the IC/op-amp perimeter and NEVER cross through the body interior.
    """
    if not ic_boxes:
        return [(x1, y1, x2, y2)]
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        blockers = [sp for box in ic_boxes if (sp := _ic_obstacle_horiz_span(box, y1)) is not None]
        return [(a, y1, b, y1) for a, b in _subtract_open_intervals(lo, hi, blockers)] if blockers else [(x1, y1, x2, y2)]
    if x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        blockers = [sp for box in ic_boxes if (sp := _ic_obstacle_vert_span(box, x1)) is not None]
        return [(x1, a, x1, b) for a, b in _subtract_open_intervals(lo, hi, blockers)] if blockers else [(x1, y1, x2, y2)]
    return [(x1, y1, x2, y2)]


def _clip_seg_outside_2pin_bodies(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    h_bodies_by_y: Dict[int, List[Tuple[int, int]]],
    v_bodies_by_x: Dict[int, List[Tuple[int, int]]],
) -> List[Tuple[int, int, int, int]]:
    """
    Clip an orthogonal wire segment against collinear 2-pin component body spans `(blo, bhi)`
    so long dense-sheet wires whose endpoints intrude past a scaled 64-80u LTspice symbol
    terminate cleanly ON the pin coordinate instead of being dropped whole.
    """
    if y1 == y2:
        blockers = h_bodies_by_y.get(y1)
        if not blockers:
            return [(x1, y1, x2, y2)]
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        return [(a, y1, b, y1) for a, b in _subtract_open_intervals(lo, hi, blockers)]
    if x1 == x2:
        blockers = v_bodies_by_x.get(x1)
        if not blockers:
            return [(x1, y1, x2, y2)]
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        return [(x1, a, x1, b) for a, b in _subtract_open_intervals(lo, hi, blockers)]
    return [(x1, y1, x2, y2)]


def _set_rotation_preserving_pin_midpoint(
    comp: ComponentModel,
    el: DetectedElement,
    new_rot: str,
) -> None:
    """Update `comp.rotation` (and sync `el.rotation`) while preserving the schematic pin midpoint."""
    new_rot_u = (new_rot or "R0").upper()
    if (comp.rotation or "R0").upper() == new_rot_u:
        el.rotation = new_rot_u
        return
    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    new_pins = get_world_pins(comp.type, comp.x, comp.y, new_rot_u, custom_pins=comp.custom_pins)
    if old_pins and new_pins:
        old_mx = 0.5 * (min(p["x"] for p in old_pins) + max(p["x"] for p in old_pins))
        old_my = 0.5 * (min(p["y"] for p in old_pins) + max(p["y"] for p in old_pins))
        new_mx = 0.5 * (min(p["x"] for p in new_pins) + max(p["x"] for p in new_pins))
        new_my = 0.5 * (min(p["y"] for p in new_pins) + max(p["y"] for p in new_pins))
        comp.x = int(comp.x + snap_to_grid(old_mx - new_mx))
        comp.y = int(comp.y + snap_to_grid(old_my - new_my))
    comp.rotation = new_rot_u
    el.rotation = new_rot_u


def _is_anchored_net(net_name: str, c_idx: int, net_to_comp_set: Dict[str, Set[int]]) -> bool:
    """Return True if `net_name` connects to GND, another component, or a named rail/external port."""
    if not net_name:
        return False
    if net_name == "0":
        return True
    if len(net_to_comp_set.get(net_name, set()) - {c_idx}) > 0:
        return True
    return not bool(re.fullmatch(r"N\d{3,}", net_name))


_FLIP_180: Dict[str, str] = {
    "R0": "R180",
    "R180": "R0",
    "R90": "R270",
    "R270": "R90",
    "M0": "M180",
    "M180": "M0",
    "M90": "M270",
    "M270": "M90",
}


def _align_two_pin_orientation(
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    touches: Sequence[PinTouch],
    wpins: List[Dict[str, Any]],
    trace: GraphTraceResult,
) -> None:
    """
    Snap a 2-pin part's axis to decisive physical wire entry, and flip an unverified
    polcap 180 degrees when its traced `+`/`-` keypoints oppose the placed polarity.
    """
    phys_h = trace.two_pin_is_horiz.get(c_idx)
    ann = comp.annotations or {}
    el_ann = el.annotations or {}
    has_verified_pol = bool(
        ann.get("plus_mark")
        or el_ann.get("plus_mark")
        or ann.get("diode_verified")
        or el_ann.get("diode_verified")
        or comp.type in ("diode", "zener")
        or (
            comp.type == "ind"
            and sum(
                1
                for p in (el.ports or ())
                if p.get("source") == "vision" and str(p.get("name", "")).lower() in ("p0", "p1")
            )
            >= 2
        )
    )
    p0, p1 = wpins[0], wpins[1]
    wdx = float(p1["x"] - p0["x"])
    wdy = float(p1["y"] - p0["y"])
    rot_is_horiz = abs(wdx) > abs(wdy)

    if phys_h is not None and rot_is_horiz != phys_h and not has_verified_pol:
        xs = [t.x for t in touches]
        ys = [t.y for t in touches]
        spread_x = max(xs) - min(xs)
        spread_y = max(ys) - min(ys)
        if (phys_h and spread_x > max(8.0, spread_y * 1.25)) or (
            (not phys_h) and spread_y > max(8.0, spread_x * 1.25)
        ):
            pos_t = next(
                (t for t in touches if str(t.port_name or "").lower() in ("pos", "+")),
                None,
            )
            if phys_h:
                new_rot = "R90" if (pos_t is not None and pos_t.x > el.cx) else "R270"
            else:
                new_rot = "R180" if (pos_t is not None and pos_t.y > el.cy) else "R0"
            _set_rotation_preserving_pin_midpoint(comp, el, new_rot)
            wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
            p0, p1 = wpins[0], wpins[1]
            wdx = float(p1["x"] - p0["x"])
            wdy = float(p1["y"] - p0["y"])

    if comp.type == "polcap" and not (ann.get("plus_mark") or el_ann.get("plus_mark")):
        wlen = math.hypot(wdx, wdy) or 1.0
        wux, wuy = wdx / wlen, wdy / wlen
        pos_t = next(
            (t for t in touches if t.from_keypoint and str(t.port_name or "").lower() in ("pos", "+")),
            None,
        )
        neg_t = next(
            (t for t in touches if t.from_keypoint and str(t.port_name or "").lower() in ("neg", "-")),
            None,
        )
        if pos_t is not None and neg_t is not None and pos_t.net_name != neg_t.net_name:
            dot = (neg_t.x - pos_t.x) * wux + (neg_t.y - pos_t.y) * wuy
            if dot < -4.0:
                _set_rotation_preserving_pin_midpoint(
                    comp, el, _FLIP_180.get((comp.rotation or "R0").upper(), "R180")
                )


def _bind_transistor_pins(
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    touches: Sequence[PinTouch],
    trace: GraphTraceResult,
) -> Dict[str, str]:
    """Identity-based traced net per transistor pin + chirality-matched orientation (all 8 transforms)
    plus inline-collector / inline-emitter custom pin geometry when traced leads exit opposite Base."""
    tr_size = float(max(1, min(el.bbox[2], el.bbox[3])))
    ring = (el.annotations or {}).get("body_ring")
    pin_nets, rot = resolve_transistor_pins(
        comp.type,
        (float(el.cx), float(el.cy)),
        tr_size,
        touches,
        el.ports or (),
        lambda n: _is_anchored_net(n, c_idx, trace.net_to_comp_indices),
        (comp.rotation or "R0").upper(),
        ring=ring,
    )
    _set_rotation_preserving_pin_midpoint(comp, el, rot)

    inline_c, inline_e = detect_inline_transistor_pins(
        comp.type,
        comp.rotation,
        (float(el.cx), float(el.cy)),
        tr_size,
        pin_nets,
        touches,
        trace.traced_segments,
        ring=ring,
    )
    if inline_c or inline_e:
        cpins, cbbox = build_inline_transistor_custom_pins(comp.type, inline_c=inline_c, inline_e=inline_e)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        if comp.annotations is None:
            comp.annotations = {}
        comp.annotations["bjt_inline_c"] = bool(inline_c)
        comp.annotations["bjt_inline_e"] = bool(inline_e)
        el.annotations["bjt_inline_c"] = bool(inline_c)
        el.annotations["bjt_inline_e"] = bool(inline_e)
    return pin_nets


def _align_component_orientations_to_trace(
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
) -> Dict[int, Dict[str, str]]:
    """
    Reconcile placed schematic orientations against traced image-space wire entries BEFORE
    pin assignment so:
      1. 2-pin components whose rotation axis contradicts decisive physical wire entry
         (`phys_is_horiz`) snap to the physical axis (never 90 degrees off their wires).
      2. Unverified `polcap` components whose traced `+` side opposes placed `rotation`
         flip 180 degrees so symbol polarity and wire sides agree without crossing.
      3. 3-pin transistors bind traced nets to pins by identity (named keypoints, then lead
         direction) and select the matching LTspice orientation across all 8 transforms.
    Returns the transistor pin bindings {c_idx: {pin name: traced net}}.
    """
    tr_pins: Dict[int, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if getattr(comp, "custom_pins", None):
            continue
        touches = trace.comp_touches.get(c_idx, [])
        if not touches:
            continue
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
        if len(wpins) == 2 and comp.type in (_SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES):
            _align_two_pin_orientation(c_idx, el, comp, touches, wpins, trace)
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3:
            tr_pins[c_idx] = _bind_transistor_pins(c_idx, el, comp, touches, trace)
    return tr_pins


def _assign_2pin_along_world_axis(
    el: DetectedElement,
    p0: Dict[str, Any],
    p1: Dict[str, Any],
    touches: List[PinTouch],
    name_map: Dict[str, str],
    *,
    is_polarized: bool = False,
) -> Dict[str, str]:
    """
    Assign image-space `touches` onto 2 world pins (`p0`, `p1`) strictly along the
    EXACT SIGNED world-pin vector `(p1 - p0)`. Guarantees left-to-left, right-to-right,
    top-to-top, and bottom-to-bottom binding across ALL rotations (`R0`, `R90`, `R180`, `R270`).
    """
    wdx = float(p1["x"] - p0["x"])
    wdy = float(p1["y"] - p0["y"])
    wlen = math.hypot(wdx, wdy) or 1.0
    ux, uy = wdx / wlen, wdy / wlen

    kp_ts = [t for t in touches if t.from_keypoint]
    if len(kp_ts) >= 2:
        kp_projs = [(t.x - el.cx) * ux + (t.y - el.cy) * uy for t in kp_ts]
        if (max(kp_projs) - min(kp_projs)) >= max(8.0, 0.30 * min(el.bbox[2], el.bbox[3])):
            ref_cx = 0.5 * (min(t.x for t in kp_ts) + max(t.x for t in kp_ts))
            ref_cy = 0.5 * (min(t.y for t in kp_ts) + max(t.y for t in kp_ts))
        else:
            ref_cx, ref_cy = float(el.cx), float(el.cy)
    else:
        ref_cx, ref_cy = float(el.cx), float(el.cy)

    p0_name, p1_name = str(p0["name"]), str(p1["name"])
    neg_side: List[Tuple[int, float, int, float, str]] = []
    pos_side: List[Tuple[int, float, int, float, str]] = []
    for t in touches:
        proj = (t.x - ref_cx) * ux + (t.y - ref_cy) * uy
        perp = abs(-(t.x - ref_cx) * uy + (t.y - ref_cy) * ux)
        mapped_pn = name_map.get(str(t.port_name or ""), str(t.port_name or ""))
        if proj <= 0.0:
            prio = 0 if (is_polarized and mapped_pn == p0_name) else (1 if t.from_keypoint else 2)
            neg_side.append((prio, perp, t.dist, -abs(proj), t.net_name))
        else:
            prio = 0 if (is_polarized and mapped_pn == p1_name) else (1 if t.from_keypoint else 2)
            pos_side.append((prio, perp, t.dist, -abs(proj), t.net_name))

    net0 = min(neg_side)[4] if neg_side else None
    net1 = min(pos_side)[4] if pos_side else None

    distinct_nets: List[str] = []
    for t in sorted(touches, key=lambda it: (it.x - ref_cx) * ux + (it.y - ref_cy) * uy):
        if t.net_name not in distinct_nets:
            distinct_nets.append(t.net_name)

    if net0 is None and net1 is None and len(distinct_nets) >= 1:
        net0 = distinct_nets[0]
    elif net0 is None and len(distinct_nets) >= 2:
        net0 = next((n for n in distinct_nets if n != net1), None)
    if net1 is None and len(distinct_nets) >= 2:
        net1 = next((n for n in reversed(distinct_nets) if n != net0), None)
    if net0 is not None and net0 == net1 and len(distinct_nets) >= 2:
        other = next(n for n in distinct_nets if n != net0)
        if pos_side and any(it[4] == other for it in pos_side):
            net1 = other
        elif neg_side and any(it[4] == other for it in neg_side):
            net0 = other

    # When both assigned nets came from fallback on the same side of ref_c (one side was empty),
    # align their order along the signed world-pin axis (ux, uy) so dot(img_vec, world_vec) >= 0!
    if net0 is not None and net1 is not None and net0 != net1 and (not neg_side or not pos_side):
        p0_ts = [(t.x - ref_cx) * ux + (t.y - ref_cy) * uy for t in touches if t.net_name == net0]
        p1_ts = [(t.x - ref_cx) * ux + (t.y - ref_cy) * uy for t in touches if t.net_name == net1]
        if p0_ts and p1_ts and (sum(p0_ts) / len(p0_ts)) > (sum(p1_ts) / len(p1_ts)):
            net0, net1 = net1, net0

    out: Dict[str, str] = {}
    if net0 is not None:
        out[p0_name] = net0
    if net1 is not None:
        out[p1_name] = net1
    return out


def _assign_axial_plus_side_pins(
    el: DetectedElement,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    side_pin_names: Sequence[str],
    name_map: Dict[str, str],
) -> Dict[str, str]:
    """
    Unified pin matcher for 3+-pin axial + perpendicular side-pin components:
      - Variable resistors (`varres`: pins `1`, `2`, `W`)
      - Middle-tapped coils (`ind` with `custom_pins` / `ind_tapped`: pins `1`, `2`, `TAP`/`TAP1`/`TAP2`)
    Matches side pin(s) directly by port name or port proximity, then assigns axial pins
    `1` and `2` strictly along the SIGNED world-pin axis `p1 - p0`.
    """
    pin_assign: Dict[str, str] = {}
    wpin_by_name = {str(wp["name"]): wp for wp in wpins}
    side_set = {s.upper() for s in side_pin_names}

    for sp_name in side_pin_names:
        if sp_name not in wpin_by_name:
            continue
        sp_up = sp_name.upper()
        named_hits = [
            t
            for t in touches
            if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() == sp_up
            or (sp_up == "TAP" and str(t.port_name or "").lower().startswith("tap"))
        ]
        if named_hits:
            best_s = min(named_hits, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
            pin_assign[sp_name] = best_s.net_name
            continue
        sp_ports = [
            p
            for p in (el.ports or ())
            if "x" in p
            and "y" in p
            and (
                name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() == sp_up
                or (sp_up == "TAP" and bool(p.get("is_middle_tap")))
            )
        ]
        if sp_ports:
            wx_p, wy_p = float(sp_ports[0]["x"]), float(sp_ports[0]["y"])
            cand_s = [
                t for t in touches if not (t.from_keypoint and str(t.port_name or "") in ("p0", "p1", "1", "2"))
            ] or touches
            best_s = min(cand_s, key=lambda t: math.hypot(t.x - wx_p, t.y - wy_p))
            if math.hypot(best_s.x - wx_p, best_s.y - wy_p) <= max(24.0, 0.48 * float(max(el.bbox[2], el.bbox[3]))):
                pin_assign[sp_name] = best_s.net_name

    p0, p1 = wpin_by_name.get("1"), wpin_by_name.get("2")
    if p0 is not None and p1 is not None:
        is_ind_like = el.comp_type in ("ind", "ind_tapped")
        tap_used_nets = {pin_assign[s] for s in side_pin_names if s in pin_assign}
        distinct_touch_nets = {t.net_name for t in touches if t.net_name}

        def _is_side_touch(t: PinTouch) -> bool:
            raw_pn = str(t.port_name or "").strip()
            mapped_up = name_map.get(raw_pn, raw_pn).upper()
            if mapped_up in side_set:
                return True
            if is_ind_like and (raw_pn.lower().startswith("tap") or raw_pn.upper() == "CT"):
                return True
            return False

        axial_touches = [t for t in touches if not _is_side_touch(t)]
        if is_ind_like and tap_used_nets and len(distinct_touch_nets - tap_used_nets) >= 2:
            # Prefer non-tap nets for end pins when at least 2 distinct end nets exist
            non_tap_ax = [
                t for t in axial_touches
                if (t.net_name not in tap_used_nets)
                or (t.from_keypoint and str(t.port_name or "").lower() in ("p0", "p1", "1", "2"))
            ]
            if non_tap_ax:
                axial_touches = non_tap_ax
        if not axial_touches:
            axial_touches = list(touches)
        pin_assign.update(_assign_2pin_along_world_axis(el, p0, p1, axial_touches, name_map, is_polarized=False))

    # For 2-terminal rheostat/preset variable resistors (`varres` like VR101/VR701 where YOLO has
    # only 2 end keypoints and no 3rd perpendicular wiper wire exists), connect wiper 'W' cleanly:
    # first check for a 3rd perpendicular touch net, else tie 'W' to end pin '2' (rheostat tie).
    if el.comp_type == "varres" and "W" in wpin_by_name and "W" not in pin_assign:
        used_end_nets = {pin_assign.get("1"), pin_assign.get("2")} - {None}
        third_hits = [
            t for t in touches
            if t.net_name and t.net_name not in used_end_nets
            and math.hypot(t.x - el.cx, t.y - el.cy) <= max(28.0, 0.55 * float(max(el.bbox[2], el.bbox[3])))
        ]
        if third_hits:
            best_w = min(third_hits, key=lambda t: math.hypot(t.x - el.cx, t.y - el.cy))
            pin_assign["W"] = best_w.net_name
        else:
            has_explicit_w_kp = any(
                name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() == "W"
                for p in (el.ports or ())
            )
            if (not has_explicit_w_kp) and pin_assign.get("2"):
                pin_assign["W"] = pin_assign["2"]
            elif (not has_explicit_w_kp) and pin_assign.get("1"):
                pin_assign["W"] = pin_assign["1"]

    return pin_assign


def _assign_3pin_crystal_pins(
    el: DetectedElement,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    name_map: Dict[str, str],
) -> Dict[str, str]:
    """
    Exact pin assignment for 3-pin ceramic crystal filters (`Z101 10.7MM` style:
    split-side pins `"1"`, `"2"` + opposite center `"GND"` across all 4 rotations):
      1. Matches `"GND"` by explicit `gnd` keypoint / port proximity / projection along
         the vector `mid(1, 2) -> GND`.
      2. Matches `"1"` and `"2"` strictly along the signed split-side vector `(p2 - p1)`.
    """
    pin_assign: Dict[str, str] = {}
    wpin_by_name = {str(wp["name"]): wp for wp in wpins}
    p1 = wpin_by_name.get("1")
    p2 = wpin_by_name.get("2")
    pg = wpin_by_name.get("GND") or wpin_by_name.get("3")
    if pg is None or p1 is None or p2 is None:
        return {}

    g_name = str(pg["name"])
    # 1. Assign GND pin first (explicit keypoint -> port proximity -> directional projection)
    gnd_named = [
        t
        for t in touches
        if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() in ("GND", "3")
    ]
    used_gnd_touch: Optional[PinTouch] = None
    if gnd_named:
        used_gnd_touch = min(gnd_named, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
        pin_assign[g_name] = used_gnd_touch.net_name
    else:
        g_ports = [
            p
            for p in (el.ports or ())
            if "x" in p
            and "y" in p
            and name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() in ("GND", "3")
        ]
        if g_ports:
            gx, gy = float(g_ports[0]["x"]), float(g_ports[0]["y"])
            cand_g = [
                t for t in touches if not (t.from_keypoint and str(t.port_name or "") in ("p0", "p1", "1", "2"))
            ] or touches
            best_g = min(cand_g, key=lambda t: math.hypot(t.x - gx, t.y - gy))
            if math.hypot(best_g.x - gx, best_g.y - gy) <= max(26.0, 0.55 * float(max(el.bbox[2], el.bbox[3]))):
                used_gnd_touch = best_g
                pin_assign[g_name] = best_g.net_name
        if g_name not in pin_assign and touches:
            # Project touches along the world vector mid(1, 2) -> GND
            mx = 0.5 * (float(p1["x"]) + float(p2["x"]))
            my = 0.5 * (float(p1["y"]) + float(p2["y"]))
            gdx, gdy = float(pg["x"]) - mx, float(pg["y"]) - my
            glen = math.hypot(gdx, gdy) or 1.0
            gux, guy = gdx / glen, gdy / glen
            pos_g = [
                t for t in touches if ((t.x - el.cx) * gux + (t.y - el.cy) * guy) > 0.0
            ]
            if pos_g:
                used_gnd_touch = max(
                    pos_g,
                    key=lambda t: ((t.x - el.cx) * gux + (t.y - el.cy) * guy) - 0.35 * abs(-(t.x - el.cx) * guy + (t.y - el.cy) * gux),
                )
                pin_assign[g_name] = used_gnd_touch.net_name

    # 2. Assign split-side pins `"1"` and `"2"` along signed vector `(p2 - p1)`.
    #    Strictly exclude ALL touches sitting on the GND half of the 3-pin crystal
    #    (not just `used_gnd_touch` itself — a 3-pin filter often has BOTH a keypoint touch
    #    and a perimeter rim touch on the bottom GND lead; leaving the rim touch in
    #    `split_touches` caused Z101.1 & CF101.1 to snap to GND net '0'!).
    mx_s = 0.5 * (float(p1["x"]) + float(p2["x"]))
    my_s = 0.5 * (float(p1["y"]) + float(p2["y"]))
    gdx_s, gdy_s = float(pg["x"]) - mx_s, float(pg["y"]) - my_s
    glen_s = math.hypot(gdx_s, gdy_s) or 1.0
    gux_s, guy_s = gdx_s / glen_s, gdy_s / glen_s
    gnd_ref_x = used_gnd_touch.x if used_gnd_touch is not None else None
    gnd_ref_y = used_gnd_touch.y if used_gnd_touch is not None else None
    gnd_span = float(max(el.bbox[2], el.bbox[3]))

    def _is_gnd_side_touch(t: PinTouch) -> bool:
        if used_gnd_touch is not None and t is used_gnd_touch:
            return True
        if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() in ("GND", "3"):
            return True
        if t.from_keypoint and name_map.get(str(t.port_name or ""), str(t.port_name or "")) in ("1", "2"):
            return False
        # Exclude rim touches closely adjacent to the matched GND lead
        if gnd_ref_x is not None and gnd_ref_y is not None:
            if math.hypot(t.x - gnd_ref_x, t.y - gnd_ref_y) <= max(28.0, 0.32 * gnd_span):
                return True
        # Exclude touches lying strongly on the GND half past the crystal center along (mid -> GND)
        proj_g = (t.x - el.cx) * gux_s + (t.y - el.cy) * guy_s
        if proj_g > max(12.0, 0.16 * gnd_span):
            return True
        return False

    split_touches = [t for t in touches if not _is_gnd_side_touch(t)]
    if split_touches:
        pin_assign.update(
            _assign_2pin_along_world_axis(el, p1, p2, split_touches, name_map, is_polarized=False)
        )
    return pin_assign


def _pt_to_segment_dist(px_f: float, py_f: float, seg: TraceSegment) -> float:
    dx = seg.x2 - seg.x1
    dy = seg.y2 - seg.y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px_f - seg.x1, py_f - seg.y1)
    t_param = max(0.0, min(1.0, ((px_f - seg.x1) * dx + (py_f - seg.y1) * dy) / l2))
    return math.hypot(px_f - (seg.x1 + t_param * dx), py_f - (seg.y1 + t_param * dy))


def _assign_custom_ic_pins(
    el: DetectedElement,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    ic_pins_meta: Sequence[Dict[str, Any]],
    traced_segments: Optional[Sequence[TraceSegment]],
) -> Dict[str, str]:
    """Multi-pin IC / hybrid op-amp: named touches, else nearest touch / wire to the ic_pin port."""
    pin_assign_ic: Dict[str, str] = {}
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
            ix = float(ip.get("port_x", ip.get("x", el.cx)))
            iy = float(ip.get("port_y", ip.get("y", el.cy)))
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
                    d = _pt_to_segment_dist(ix, iy, seg)
                    if d < best_d:
                        best_d = d
                        best_s = seg
                if best_s is not None:
                    pin_assign_ic[pname] = best_s.net_name
                    continue
        elif touches:
            wx_p, wy_p = float(wp["x"]), float(wp["y"])
            best_t = min(touches, key=lambda t: math.hypot(t.x - wx_p, t.y - wy_p))
            if math.hypot(best_t.x - wx_p, best_t.y - wy_p) <= 32.0:
                pin_assign_ic[pname] = best_t.net_name
    return pin_assign_ic


def _assign_named_keypoint_touches(
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    net_to_comp_set: Dict[str, Set[int]],
    name_map: Dict[str, str],
    wpin_dir: Dict[str, Tuple[float, float]],
    connected_touch_nets: Set[str],
) -> Dict[str, str]:
    """Bind named vision keypoint touches, rejecting dead-end specks."""
    pin_assign: Dict[str, str] = {}
    valid_pin_names = {wp["name"] for wp in wpins}
    near_real_rad = max(32.0, 0.42 * float(max(el.bbox[2], el.bbox[3])))
    used_kp_nets: Set[str] = set()
    for t in touches:
        if t.from_keypoint and t.port_name:
            lt_name = name_map.get(t.port_name, t.port_name)
            if lt_name in valid_pin_names and lt_name not in pin_assign:
                if comp.type in ("opamp", "opamp2", "ic") and t.net_name in used_kp_nets:
                    continue
                if t.net_name not in connected_touch_nets:
                    # Reject dead-end fragments whenever real connected nets are available
                    if len(connected_touch_nets) >= len(wpins):
                        continue
                    has_nearby_real = any(
                        (ot.net_name in connected_touch_nets)
                        and (ot.net_name not in used_kp_nets)
                        and math.hypot(ot.x - t.x, ot.y - t.y) <= near_real_rad
                        for ot in touches
                    )
                    if has_nearby_real:
                        continue
                # Transistors never reach here (identity binding in `_bind_transistor_pins`)
                pin_assign[lt_name] = t.net_name
                used_kp_nets.add(t.net_name)
    return pin_assign


def _assign_remaining_pins_by_geometry(
    c_idx: int,
    el: DetectedElement,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    net_to_comp_set: Dict[str, Set[int]],
    wpin_dir: Dict[str, Tuple[float, float]],
    pin_assign: Dict[str, str],
) -> None:
    """Hungarian assignment of unassigned pins to unused touch-net centroids (in place)."""
    el_rx = max(1.0, 0.5 * el.bbox[2])
    el_ry = max(1.0, 0.5 * el.bbox[3])
    remaining_wpins = [wp for wp in wpins if wp["name"] not in pin_assign]
    already_used_nets = set(pin_assign.values())

    by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for t in touches:
        if t.net_name not in already_used_nets:
            by_net[t.net_name].append((t.x, t.y))

    net_items: List[Tuple[str, float, float]] = [
        (tnet, sum(p[0] for p in pts_n) / float(len(pts_n)), sum(p[1] for p in pts_n) / float(len(pts_n)))
        for tnet, pts_n in by_net.items()
    ]
    if not net_items or not remaining_wpins:
        return

    if len(net_items) > len(remaining_wpins):
        # Keep the most informative nets: anchored, new neighbours, most neighbours, ground
        chosen: List[Tuple[str, float, float]] = []
        covered_neighbors: Set[int] = set()
        for un in already_used_nets:
            covered_neighbors |= (net_to_comp_set.get(un, set()) - {c_idx})
        rem = list(net_items)
        while len(chosen) < len(remaining_wpins) and rem:
            rem.sort(
                key=lambda it: (
                    1 if _is_anchored_net(it[0], c_idx, net_to_comp_set) else 0,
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

    cost = np.zeros((len(net_items), len(remaining_wpins)), dtype=np.float64)
    for ni, (_, mx, my) in enumerate(net_items):
        nx = (mx - el.cx) / el_rx
        ny = (my - el.cy) / el_ry
        nlen = math.hypot(nx, ny) or 1.0
        nux, nuy = nx / nlen, ny / nlen
        for pi, wp in enumerate(remaining_wpins):
            wx_n, wy_n = wpin_dir[wp["name"]]
            wlen_n = math.hypot(wx_n, wy_n) or 1.0
            pos_d = math.hypot(nx - wx_n, ny - wy_n)
            ang_d = 1.0 - (nux * (wx_n / wlen_n) + nuy * (wy_n / wlen_n))
            cost[ni, pi] = pos_d + 0.5 * ang_d
    r_ind, c_ind = linear_sum_assignment(cost)
    for ri, ci in zip(r_ind, c_ind):
        pin_assign[remaining_wpins[ci]["name"]] = net_items[ri][0]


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
    Map traced image touches for component ``el`` onto exact LTspice world pins:
      - Multi-pin IC / hybrid op-amp (`custom_pins` on `ic`/`opamp*` or `ic_pins` metadata)
      - Axial + side-pin components (`varres` with `W`; tapped `ind`/`ind_tapped` with `TAP*`)
      - 2-pin components: the SIGNED world-pin vector `(p1 - p0)` binds left wires to the
        left pin, right to right, top to top, bottom to bottom across all rotations.
      - 3+ pin components (transistors, 3-pin op-amps, transformers): named vision keypoints
        (filtering dead-end noise specks) + unit-normalized Hungarian geometric assignment.
    """
    if not wpins:
        return {}

    name_map = _VISION_PIN_TO_LTSPICE.get(comp.type, {})
    ic_pins_meta = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []

    # Tapped coils with custom pins skip this and use the axial+side matcher below
    if getattr(comp, "custom_pins", None) and (
        comp.type in ("ic", "opamp", "opamp2") or bool(ic_pins_meta)
    ):
        return _assign_custom_ic_pins(el, wpins, touches, ic_pins_meta, traced_segments)

    if not touches:
        return {}

    if comp.type == "crystal" and len(wpins) >= 3:
        return _assign_3pin_crystal_pins(el, wpins, touches, name_map)
    if comp.type == "varres":
        return _assign_axial_plus_side_pins(el, wpins, touches, ("W",), name_map)
    if comp.type == "ind_tapped" or (comp.type == "ind" and len(wpins) >= 3):
        side_names = tuple(
            str(wp["name"]) for wp in wpins if str(wp["name"]) not in ("1", "2")
        ) or ("TAP",)
        return _assign_axial_plus_side_pins(el, wpins, touches, side_names, name_map)

    if len(wpins) == 1:
        ordered = sorted(touches, key=lambda t: (-len(net_to_comp_set.get(t.net_name, set())), t.dist))
        return {wpins[0]["name"]: ordered[0].net_name}

    if len(wpins) == 2:
        return _assign_2pin_along_world_axis(
            el,
            wpins[0],
            wpins[1],
            touches,
            name_map,
            is_polarized=(comp.type in _POLARIZED_2PIN_TYPES),
        )

    # 3+ pin components
    connected_touch_nets: Set[str] = {
        t.net_name for t in touches if _is_anchored_net(t.net_name, c_idx, net_to_comp_set)
    }
    px_mean = sum(p["x"] for p in wpins) / float(len(wpins))
    py_mean = sum(p["y"] for p in wpins) / float(len(wpins))
    p_rad = max(1.0, max(math.hypot(p["x"] - px_mean, p["y"] - py_mean) for p in wpins))
    wpin_dir: Dict[str, Tuple[float, float]] = {
        wp["name"]: ((wp["x"] - px_mean) / p_rad, (wp["y"] - py_mean) / p_rad) for wp in wpins
    }
    pin_assign = _assign_named_keypoint_touches(
        c_idx, el, comp, wpins, touches, net_to_comp_set, name_map, wpin_dir, connected_touch_nets
    )
    if len(pin_assign) == len(wpins):
        return pin_assign
    _assign_remaining_pins_by_geometry(c_idx, el, wpins, touches, net_to_comp_set, wpin_dir, pin_assign)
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
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel], GraphTraceResult]:
    """
    Run deterministic crossing-aware wire graph tracing and project onto the
    LTspice 16-unit schematic grid with a strict topology-preservation guarantee:
      1. Aligns component orientations (2-pin physical axes & 8-way transistor chirality).
      2. Never crosses 2-pin opposite-side pins, foreign pins, crossing wires, or IC interiors.
      3. Resolves accidental cross-net pin collisions on the 16-unit grid.
      4. Projects multi-pin ICs & hybrid op-amps onto grid-aligned `custom_bbox`/`custom_pins`.
      5. Enforces strict zero-dangling / component-anchored wires and verifies final topology.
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
        bgr=bgr,
        external_ports=external_ports,
        seam_margins_px=seam_margins_px,
        core_bar_mask=core_bar_mask,
    )
    sch_wires, sch_junctions, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=comp_elements,
        components=components,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        px_to_sch=px_to_sch,
        seam_sch_bounds=seam_sch_bounds,
    )
    return sch_wires, sch_junctions, labels, trace


# ---------------------------------------------------------------------------
# Shared Orthogonal Planarization, Merging & Spatial Wire-Index Helpers
# ---------------------------------------------------------------------------

def _merge_1d_intervals(ivals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge sorted/unsorted overlapping or touching closed 1D intervals `[a, b]`."""
    if not ivals:
        return []
    ivals.sort()
    out: List[Tuple[int, int]] = []
    c0, c1 = ivals[0]
    for n0, n1 in ivals[1:]:
        if n0 <= c1:
            if n1 > c1:
                c1 = n1
        else:
            out.append((c0, c1))
            c0, c1 = n0, n1
    out.append((c0, c1))
    return out


def _planarize_net_segments(
    segs: Sequence[Tuple[int, int, int, int]],
    anchor_by_y: Dict[int, List[int]],
    anchor_by_x: Dict[int, List[int]],
    *,
    anchor_tol: int = 0,
) -> Tuple[Dict[Tuple[int, int], Set[Tuple[int, int]]], Set[Tuple[int, int]]]:
    """
    Merge collinear orthogonal segments of one net, split at every same-net HxV
    intersection and every anchor point (within `anchor_tol`), and return
    `(adjacency_graph, snapped_anchors_on_net)`. Runs in O(W log W).
    """
    h_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2 in segs:
        if y1 == y2:
            h_raw[y1].append((x1, x2) if x1 <= x2 else (x2, x1))
        elif x1 == x2:
            v_raw[x1].append((y1, y2) if y1 <= y2 else (y2, y1))

    merged_h: List[Tuple[int, int, int]] = []
    for y, ivals in sorted(h_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            merged_h.append((c0, c1, y))

    merged_v: List[Tuple[int, int, int]] = []
    v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for x, ivals in sorted(v_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            vi = len(merged_v)
            merged_v.append((x, c0, c1))
            v_by_x[x].append((c0, c1, vi))

    h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in merged_h]
    v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in merged_v]
    net_anchors: Set[Tuple[int, int]] = set()
    sorted_vx = sorted(v_by_x.keys())
    tol_offsets = range(-anchor_tol, anchor_tol + 1)

    for hi, (x0, x1, y) in enumerate(merged_h):
        for vx in sorted_vx[bisect_left(sorted_vx, x0) : bisect_right(sorted_vx, x1)]:
            for vy0, vy1, vi in v_by_x[vx]:
                if vy0 <= y <= vy1:
                    h_splits[hi].add(vx)
                    v_splits[vi].add(y)
        for dy in tol_offsets:
            for px in anchor_by_y.get(y + dy, ()):
                if x0 - anchor_tol <= px <= x1 + anchor_tol:
                    cx = min(max(px, x0), x1)
                    h_splits[hi].add(cx)
                    net_anchors.add((cx, y))

    for vi, (x, y0, y1) in enumerate(merged_v):
        for dx in tol_offsets:
            for py in anchor_by_x.get(x + dx, ()):
                if y0 - anchor_tol <= py <= y1 + anchor_tol:
                    cy = min(max(py, y0), y1)
                    v_splits[vi].add(cy)
                    net_anchors.add((x, cy))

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

    return adj, net_anchors


def _reconstruct_maximal_wires(
    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
    net_name: str,
    surviving_nodes: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int, int, int, str]]:
    """Collapse planar orthogonal adjacency edges back into maximal collinear wire segments."""
    h_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    nodes = surviving_nodes if surviving_nodes is not None else adj.keys()
    for u in nodes:
        for v in adj.get(u, ()):
            if (surviving_nodes is None or v in surviving_nodes) and u < v:
                if u[1] == v[1]:
                    h_edges[u[1]].append((u[0], v[0]))
                elif u[0] == v[0]:
                    v_edges[u[0]].append((u[1], v[1]))

    out: List[Tuple[int, int, int, int, str]] = []
    for y, ivals in sorted(h_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((c0, y, c1, y, net_name))
    for x, ivals in sorted(v_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((x, c0, x, c1, net_name))
    return out


class _GridWireIndex:
    """
    O(1) spatial index for grid-aligned orthogonal wires, enforcing zero cross-net
    shorts, zero IC-interior crossings, and zero 2-pin component body crossings.
    """

    def __init__(
        self,
        *,
        pins_by_y: Dict[int, List[Tuple[int, str]]],
        pins_by_x: Dict[int, List[Tuple[int, str]]],
        ic_world_boxes: Sequence[Tuple[Any, ...]],
        h_bodies_by_y: Dict[int, List[Tuple[int, int]]],
        v_bodies_by_x: Dict[int, List[Tuple[int, int]]],
    ) -> None:
        self.pins_by_y = pins_by_y
        self.pins_by_x = pins_by_x
        self.ic_world_boxes = ic_world_boxes
        self.h_bodies_by_y = h_bodies_by_y
        self.v_bodies_by_x = v_bodies_by_x

        self.h_wires_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.v_wires_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.h_endpoints_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.v_endpoints_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        self.accepted_wires: List[Tuple[int, int, int, int, str]] = []
        self.wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        self.seen_wire_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def conflicts(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        if x1 == x2 and y1 == y2:
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return True
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            for yy in (y1 - 2, y1 - 1, y1, y1 + 1, y1 + 2):
                for px, pnet in self.pins_by_y.get(yy, ()):
                    if pnet != net_name and lo - 2 <= px <= hi + 2:
                        return True
                for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                    if fnet != net_name and min(hi, fx_hi) + 2 >= max(lo, fx_lo):
                        return True
                for fx, fnet in self.v_endpoints_by_y.get(yy, ()):
                    if fnet != net_name and lo - 2 <= fx <= hi + 2:
                        return True
            # Strictly forbid collinear intrusion across any 2-pin component body span (blo, bhi)
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_x in (lo, hi):
                for xx in (end_x - 2, end_x - 1, end_x, end_x + 1, end_x + 2):
                    for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                        if fnet != net_name and fy_lo - 2 <= y1 <= fy_hi + 2:
                            return True
            return False
        if x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            for xx in (x1 - 2, x1 - 1, x1, x1 + 1, x1 + 2):
                for py, pnet in self.pins_by_x.get(xx, ()):
                    if pnet != net_name and lo - 2 <= py <= hi + 2:
                        return True
                for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                    if fnet != net_name and min(hi, fy_hi) + 2 >= max(lo, fy_lo):
                        return True
                for fy, fnet in self.h_endpoints_by_x.get(xx, ()):
                    if fnet != net_name and lo - 2 <= fy <= hi + 2:
                        return True
            for blo, bhi in self.v_bodies_by_x.get(x1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_y in (lo, hi):
                for yy in (end_y - 2, end_y - 1, end_y, end_y + 1, end_y + 2):
                    for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                        if fnet != net_name and fx_lo - 2 <= x1 <= fx_hi + 2:
                            return True
            return False
        return True

    def try_add(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return False
        key = (a, b) if a <= b else (b, a)
        if key in self.seen_wire_keys:
            return False
        if self.conflicts(a[0], a[1], b[0], b[1], net_name):
            return False
        self.seen_wire_keys.add(key)
        self.accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
        self.wires_by_net[net_name].append((a[0], a[1], b[0], b[1]))
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            self.h_wires_by_y[a[1]].append((lo, hi, net_name))
            self.h_endpoints_by_x[lo].append((a[1], net_name))
            self.h_endpoints_by_x[hi].append((a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            self.v_wires_by_x[a[0]].append((lo, hi, net_name))
            self.v_endpoints_by_y[lo].append((a[0], net_name))
            self.v_endpoints_by_y[hi].append((a[0], net_name))
        return True

    def point_has_foreign(self, pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in self.h_wires_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in self.v_wires_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    def point_on_wire(self, pt: Tuple[int, int], net_name: Optional[str] = None) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, wnet in self.h_wires_by_y.get(yy, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, wnet in self.v_wires_by_x.get(xx, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= py <= hi + 2:
                    return True
        return False


# ---------------------------------------------------------------------------
# Junction Overshoot Stub Trimmer & Clean Same-Net Junction Emitter
# ---------------------------------------------------------------------------

class _NetStubTrimmer:
    """Priority-ordered dead-end pruning on one net's planar wire graph."""

    def __init__(
        self,
        net_name: str,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_protected: Set[Tuple[int, int]],
        touches_foreign: Callable[[Tuple[int, int], str], bool],
        is_body_intrusion: Callable[[Tuple[int, int], Tuple[int, int]], bool],
        pin_set: Set[Tuple[int, int]],
        max_overshoot_len: int,
        max_whisker_len: int,
        max_crossbar_arm_len: int,
        max_pin_overshoot_len: int,
    ) -> None:
        self.net_name = net_name
        self.adj = adj
        self.net_protected = net_protected
        self.touches_foreign = touches_foreign
        self.is_body_intrusion = is_body_intrusion
        self.pin_set = pin_set
        self.max_overshoot_len = max_overshoot_len
        self.max_whisker_len = max_whisker_len
        self.max_crossbar_arm_len = max_crossbar_arm_len
        self.max_pin_overshoot_len = max_pin_overshoot_len
        # Axes ("H"/"V") that had a collinear overshoot trimmed at each vertex
        self.trimmed_axes: Dict[Tuple[int, int], Set[str]] = defaultdict(set)

    def maybe_contract(self, node: Tuple[int, int]) -> None:
        """Merge an unprotected collinear degree-2 vertex into a single edge."""
        adj = self.adj
        if node in self.net_protected or len(adj.get(node, ())) != 2:
            return
        a, b = tuple(adj[node])
        if (a[0] == node[0] == b[0]) or (a[1] == node[1] == b[1]):
            adj[a].discard(node)
            adj[b].discard(node)
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
            del adj[node]
            self.trimmed_axes.pop(node, None)

    def walk_unprotected_chain(
        self, prev_pt: Tuple[int, int], cur_pt: Tuple[int, int], init_len: int
    ) -> Tuple[Tuple[int, int], Tuple[int, int], int]:
        """Walk through unprotected degree-2 vertices while total length <= max_overshoot_len."""
        adj = self.adj
        total = init_len
        while cur_pt not in self.net_protected and len(adj.get(cur_pt, ())) == 2 and total <= self.max_overshoot_len:
            n_a, n_b = tuple(adj[cur_pt])
            nxt_pt = n_b if n_a == prev_pt else n_a
            total += abs(nxt_pt[0] - cur_pt[0]) + abs(nxt_pt[1] - cur_pt[1])
            prev_pt, cur_pt = cur_pt, nxt_pt
        return prev_pt, cur_pt, total

    def classify_leaf(
        self,
        u: Tuple[int, int],
    ) -> Optional[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]]:
        """
        Heap item (length, category, leaf, anchor, category) if leaf `u` is a trimmable stub:
        0 body intrusion, 1 collinear overshoot past a junction, 2 crossbar hat arm,
        3 short whisker on a straight run, 4 overshoot past a pin, 5 dead-end L-hook chain.
        """
        adj = self.adj
        net_protected = self.net_protected
        max_overshoot_len = self.max_overshoot_len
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
        dx, dy = u[0] - v[0], u[1] - v[1]
        has_opposite = any((o[0] - v[0]) * dx + (o[1] - v[1]) * dy < 0 for o in vnbrs if o != u)

        if not self.touches_foreign(v, self.net_name):
            if seg_len <= max_overshoot_len and self.is_body_intrusion(v, u):
                return (seg_len, 0, u, v, 0)
            if len(vnbrs) >= 3 and has_opposite and seg_len <= max_overshoot_len:
                return (seg_len, 1, u, v, 1)
            if axis in self.trimmed_axes.get(v, ()) and (not has_opposite) and seg_len <= self.max_crossbar_arm_len:
                return (seg_len, 2, u, v, 2)
            if len(vnbrs) >= 3 and (not has_opposite) and seg_len <= self.max_whisker_len:
                others = [o for o in vnbrs if o != u]
                if any(
                    (a[0] == v[0] == b[0] and (a[1] - v[1]) * (b[1] - v[1]) < 0)
                    or (a[1] == v[1] == b[1] and (a[0] - v[0]) * (b[0] - v[0]) < 0)
                    for i_o, a in enumerate(others)
                    for b in others[i_o + 1 :]
                ):
                    return (seg_len, 3, u, v, 3)
            if v in self.pin_set and len(vnbrs) == 2 and has_opposite and seg_len <= self.max_pin_overshoot_len:
                return (seg_len, 4, u, v, 4)

        if len(vnbrs) == 2 and v not in net_protected and seg_len < max_overshoot_len:
            prev_pt, cur_pt, total_len = self.walk_unprotected_chain(u, v, seg_len)
            if total_len <= max_overshoot_len:
                bnbrs = adj.get(cur_pt, ())
                if len(bnbrs) >= 3 and not self.touches_foreign(cur_pt, self.net_name):
                    bdx, bdy = prev_pt[0] - cur_pt[0], prev_pt[1] - cur_pt[1]
                    if any((o[0] - cur_pt[0]) * bdx + (o[1] - cur_pt[1]) * bdy < 0 for o in bnbrs if o != prev_pt):
                        return (total_len, 5, u, cur_pt, 5)
        return None

    def collect_reachable_leaves(self, start: Tuple[int, int]) -> List[Tuple[int, int]]:
        adj = self.adj
        if start not in adj:
            return []
        out: List[Tuple[int, int]] = [start]
        for nb in list(adj.get(start, ())):
            out.append(nb)
            if nb not in self.net_protected and len(adj.get(nb, ())) == 2:
                _, end_pt, _ = self.walk_unprotected_chain(start, nb, abs(nb[0] - start[0]) + abs(nb[1] - start[1]))
                if end_pt in adj and len(adj[end_pt]) == 1:
                    out.append(end_pt)
        return out

    def _remove_stub(self, u: Tuple[int, int], v: Tuple[int, int], cat: int) -> None:
        adj = self.adj
        trimmed_axes = self.trimmed_axes
        if cat == 5:
            # Prune the entire unprotected dead-end L-hook chain from u back to branch v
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

    def prune(self) -> None:
        """Iteratively trim stubs, shortest first (deterministic), re-classifying neighbours."""
        adj = self.adj
        heap: List[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]] = []
        for node in list(adj.keys()):
            item = self.classify_leaf(node)
            if item is not None:
                heapq.heappush(heap, item)

        while heap:
            item = heapq.heappop(heap)
            _, _, u, v, cat = item
            cur = self.classify_leaf(u)
            if cur != item:
                continue
            self._remove_stub(u, v, cat)

            recheck_seeds = list(adj.get(v, ()))
            recheck_seeds.append(v)
            self.maybe_contract(v)

            seen_cands: Set[Tuple[int, int]] = set()
            for seed in recheck_seeds:
                for cand in self.collect_reachable_leaves(seed):
                    if cand not in seen_cands and cand in adj:
                        seen_cands.add(cand)
                        nxt = self.classify_leaf(cand)
                        if nxt is not None:
                            heapq.heappush(heap, nxt)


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
    - Every true 4-wire connected junction keeps all 4 arms intact.
    - Dead-end collinear overshoots (<= `max_overshoot_len`) past intersections,
      dead-end crossbar hats, short perpendicular whiskers (<= `max_whisker_len`),
      and dead-end 2-pin body intrusions are trimmed back to the junction or pin,
      and collinear same-net edges are merged into maximal segments.
    - O(W log W) via per-net bisect spatial indexing + priority heap.
    """
    if not accepted_wires:
        return []

    # Global foreign-wire index (trimming never exposes an endpoint on a foreign-net wire)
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

    prot_by_y: Dict[int, List[int]] = defaultdict(list)
    prot_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in protected_points:
        prot_by_y[py].append(px)
        prot_by_x[px].append(py)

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
    for net_name, segs in wires_by_net.items():
        adj, net_protected = _planarize_net_segments(segs, prot_by_y, prot_by_x, anchor_tol=2)
        _NetStubTrimmer(
            net_name, adj, net_protected, _touches_foreign, _is_body_intrusion, pin_set,
            max_overshoot_len, max_whisker_len, max_crossbar_arm_len, max_pin_overshoot_len,
        ).prune()
        trimmed_output.extend(_reconstruct_maximal_wires(adj, net_name))

    trimmed_output.extend(passthrough_diag)
    return trimmed_output


def _project_pt_to_orth_seg(px: int, py: int, x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
    """Return the grid-snapped closest point on orthogonal segment (x1,y1)-(x2,y2) to (px,py)."""
    if y1 == y2:
        return (snap_to_grid(min(max(px, min(x1, x2)), max(x1, x2))), y1)
    return (x1, snap_to_grid(min(max(py, min(y1, y2)), max(y1, y2))))


def _pt_on_same_wires(pt: Tuple[int, int], segs: Sequence[Tuple[int, int, int, int]]) -> bool:
    px, py = pt
    return any(
        (y1 == y2 == py and min(x1, x2) - 2 <= px <= max(x1, x2) + 2)
        or (x1 == x2 == px and min(y1, y2) - 2 <= py <= max(y1, y2) + 2)
        for x1, y1, x2, y2 in segs
    )


class _GridPairRouter:
    """Conflict-checked same-net routing between two grid points (straight, L, dogleg, detour)."""

    def __init__(
        self,
        conflicts_fn: Callable[[int, int, int, int, str], bool],
        try_add_fn: Callable[[int, int, int, int, str], bool],
    ) -> None:
        self.conflicts_fn = conflicts_fn
        self.try_add_fn = try_add_fn

    def try_add_legs(self, legs: Sequence[Tuple[int, int, int, int]], tnet: str, min_legs: int = 1) -> bool:
        nz = [lg for lg in legs if (lg[0], lg[1]) != (lg[2], lg[3])]
        if len(nz) < min_legs or any(self.conflicts_fn(*lg, tnet) for lg in nz):
            return False
        added = False
        for lg in nz:
            added = self.try_add_fn(*lg, tnet) or added
        return added or len(nz) >= 2

    def route(
        self,
        ax: int,
        ay: int,
        bx: int,
        by: int,
        tnet: str,
        *,
        pside: Optional[str] = None,
        is_ic_pin: bool = False,
        allow_detour: bool = True,
    ) -> bool:
        conflicts_fn = self.conflicts_fn
        try_add_fn = self.try_add_fn
        if (ax, ay) == (bx, by):
            return True
        # 1. Straight segment (+ +-16u/+-32u U-detour around a blocking pin/body)
        if ax == bx or ay == by:
            if try_add_fn(ax, ay, bx, by, tnet):
                return True
            if allow_detour and abs(ax - bx) + abs(ay - by) <= 80:
                for off in (16, -16, 32, -32):
                    legs = (
                        [(ax, ay, ax, ay + off), (ax, ay + off, bx, ay + off), (bx, ay + off, bx, by)]
                        if ay == by
                        else [(ax, ay, ax + off, ay), (ax + off, ay, ax + off, by), (ax + off, by, bx, by)]
                    )
                    if self.try_add_legs(legs, tnet):
                        return True
            return False

        # 2. Both 2-segment L-bends (outward-first for side pins)
        elbows = ((ax, by), (bx, ay)) if pside in ("T", "B") else ((bx, ay), (ax, by))
        for ex, ey in elbows:
            if (not conflicts_fn(ax, ay, ex, ey, tnet)) and (not conflicts_fn(ex, ey, bx, by, tnet)):
                try_add_fn(ax, ay, ex, ey, tnet)
                try_add_fn(ex, ey, bx, by, tnet)
                return True

        # 3. 3-segment outward step-out dogleg, then mid-point Z detours
        if pside in ("T", "B", "L", "R") and (is_ic_pin or allow_detour):
            for step in (16, 32):
                p1, p2 = {
                    "T": ((ax, ay - step), (bx, ay - step)),
                    "B": ((ax, ay + step), (bx, ay + step)),
                    "L": ((ax - step, ay), (ax - step, by)),
                    "R": ((ax + step, ay), (ax + step, by)),
                }[pside]
                if self.try_add_legs([(ax, ay, p1[0], p1[1]), (p1[0], p1[1], p2[0], p2[1]), (p2[0], p2[1], bx, by)], tnet):
                    return True
        if allow_detour and abs(ax - bx) + abs(ay - by) <= 80:
            mid_x, mid_y = snap_to_grid(0.5 * (ax + bx)), snap_to_grid(0.5 * (ay + by))
            for legs in (
                [(ax, ay, mid_x, ay), (mid_x, ay, mid_x, by), (mid_x, by, bx, by)],
                [(ax, ay, ax, mid_y), (ax, mid_y, bx, mid_y), (bx, mid_y, bx, by)],
            ):
                if self.try_add_legs(legs, tnet, min_legs=2):
                    return True
        return False


def _route_pins_to_net_wires(
    router: _GridPairRouter,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    pin_coord_to_side: Dict[Tuple[int, int], str],
    custom_connected_pin_coords: Dict[Tuple[int, int], str],
    outward_set: Set[Tuple[int, int]],
) -> None:
    """Pass 1: route each off-wire pin to one of its 6 best same-net wire targets."""
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = wires_by_net.get(tnet)
        if not same_wires:
            continue
        for px, py in pcoords:
            if _pt_on_same_wires((px, py), same_wires):
                continue
            pside = pin_coord_to_side.get((px, py))
            is_ic_pin = (px, py) in custom_connected_pin_coords
            is_outward_pin = is_ic_pin or ((px, py) in outward_set)
            max_search_d = 208.0 if is_ic_pin else (144.0 if is_outward_pin else 112.0)
            cands: List[Tuple[float, int, int]] = []
            for x1, y1, x2, y2 in same_wires:
                tx, ty = _project_pt_to_orth_seg(px, py, x1, y1, x2, y2)
                d = math.hypot(px - tx, py - ty)
                if d >= max_search_d:
                    continue
                score = d
                if is_outward_pin and pside:
                    outward = (
                        (pside == "T" and ty <= py)
                        or (pside == "B" and ty >= py)
                        or (pside == "L" and tx <= px)
                        or (pside == "R" and tx >= px)
                    )
                    if not outward:
                        score += 48.0 if is_ic_pin else 24.0
                    if (pside in ("T", "B") and tx == px) or (pside in ("L", "R") and ty == py):
                        score -= 8.0
                cands.append((score, tx, ty))
            cands.sort(key=lambda it: it[0])
            tried_targets: Set[Tuple[int, int]] = set()
            for _, tx, ty in cands:
                if (tx, ty) in tried_targets:
                    continue
                tried_targets.add((tx, ty))
                if router.route(px, py, tx, ty, tnet, pside=pside, is_ic_pin=is_ic_pin, allow_detour=True):
                    break
                if len(tried_targets) >= 6:
                    break


def _net_wire_clusters(
    same_wires: Sequence[Tuple[int, int, int, int]],
    pin_list: Sequence[Tuple[int, int]],
) -> Tuple[_IntUnionFind, Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int, int, int]]], Dict[int, bool]]:
    """
    Connected clusters of one net's wires and pins (wire i -> node i, pin j -> node n_w + j).
    Returns (union-find, cluster points, cluster segments, cluster has-pin).
    """
    n_w, n_p = len(same_wires), len(pin_list)
    uf = _IntUnionFind()
    for k in range(n_w + n_p):
        uf.add(k)

    h_list: List[Tuple[int, int, int, int]] = []
    v_by_x_c: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    h_by_y_c: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for idx, (x1, y1, x2, y2) in enumerate(same_wires):
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            h_list.append((lo, hi, y1, idx))
            h_by_y_c[y1].append((lo, hi, idx))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            v_by_x_c[x1].append((lo, hi, idx))

    for axis_map in (h_by_y_c, v_by_x_c):
        for ivals in axis_map.values():
            if len(ivals) < 2:
                continue
            ivals.sort()
            prev_hi, prev_idx = ivals[0][1], ivals[0][2]
            for lo, hi, idx in ivals[1:]:
                if lo <= prev_hi + 2:
                    uf.union(prev_idx, idx)
                if hi > prev_hi:
                    prev_hi, prev_idx = hi, idx

    sorted_vx_c = sorted(v_by_x_c.keys())
    for hx0, hx1, hy, hidx in h_list:
        for vx in sorted_vx_c[bisect_left(sorted_vx_c, hx0 - 2) : bisect_right(sorted_vx_c, hx1 + 2)]:
            for vy0, vy1, vidx in v_by_x_c[vx]:
                if vy0 - 2 <= hy <= vy1 + 2:
                    uf.union(hidx, vidx)

    for p_i, (px, py) in enumerate(pin_list):
        p_node = n_w + p_i
        for lo, hi, hidx in h_by_y_c.get(py, ()):
            if lo - 2 <= px <= hi + 2:
                uf.union(p_node, hidx)
        for lo, hi, vidx in v_by_x_c.get(px, ()):
            if lo - 2 <= py <= hi + 2:
                uf.union(p_node, vidx)

    cluster_pts: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    cluster_segs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    cluster_has_pin: Dict[int, bool] = defaultdict(bool)
    for idx, seg in enumerate(same_wires):
        r = uf.find(idx)
        cluster_segs[r].append(seg)
        cluster_pts[r].extend(((seg[0], seg[1]), (seg[2], seg[3])))
    for p_i, pt in enumerate(pin_list):
        r = uf.find(n_w + p_i)
        cluster_pts[r].append(pt)
        cluster_has_pin[r] = True
    return uf, cluster_pts, cluster_segs, cluster_has_pin


def _cluster_bridge_candidates(
    roots: Sequence[int],
    cluster_pts: Dict[int, List[Tuple[int, int]]],
    cluster_segs: Dict[int, List[Tuple[int, int, int, int]]],
    cluster_has_pin: Dict[int, bool],
) -> List[Tuple[int, int, int, Tuple[int, int], Tuple[int, int]]]:
    """Shortest Manhattan bridge (point-point or point-segment) per cluster pair, sorted by length."""
    bridge_cands: List[Tuple[int, int, int, Tuple[int, int], Tuple[int, int]]] = []
    for i, ra in enumerate(roots):
        pts_a, segs_a = cluster_pts[ra], cluster_segs.get(ra, ())
        for rb in roots[i + 1 :]:
            pts_b, segs_b = cluster_pts[rb], cluster_segs.get(rb, ())
            max_d = 128 if (cluster_has_pin[ra] and cluster_has_pin[rb]) else 96
            best_pair: Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]] = None
            for pa in pts_a:
                for pb in pts_b:
                    md = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, pa, pb)
                for seg in segs_b[:24]:
                    tp = _project_pt_to_orth_seg(pa[0], pa[1], *seg)
                    md = abs(pa[0] - tp[0]) + abs(pa[1] - tp[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, pa, tp)
            for pb in pts_b:
                for seg in segs_a[:24]:
                    tp = _project_pt_to_orth_seg(pb[0], pb[1], *seg)
                    md = abs(pb[0] - tp[0]) + abs(pb[1] - tp[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, tp, pb)
            if best_pair is not None:
                bridge_cands.append((best_pair[0], ra, rb, best_pair[1], best_pair[2]))
    bridge_cands.sort(key=lambda it: it[0])
    return bridge_cands


def _close_net_cluster_gaps(
    router: _GridPairRouter,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
) -> None:
    """
    Pass 2: heal 16..128u grid quantization splits between same-net clusters; nets with
    no wires get direct short (<= 96u) pin-to-pin bridges.
    """
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = wires_by_net.get(tnet, [])
        pin_list = list(dict.fromkeys(pcoords))
        n_w, n_p = len(same_wires), len(pin_list)
        if n_w == 0 and n_p < 2:
            continue
        if n_w == 0 and 2 <= n_p <= 6:
            for i in range(n_p):
                for j in range(i + 1, n_p):
                    ax, ay = pin_list[i]
                    bx, by = pin_list[j]
                    if abs(ax - bx) + abs(ay - by) <= 96:
                        router.route(ax, ay, bx, by, tnet, allow_detour=True)
            continue

        uf, cluster_pts, cluster_segs, cluster_has_pin = _net_wire_clusters(same_wires, pin_list)
        roots = list(cluster_pts.keys())
        if len(roots) < 2:
            continue
        # Cap per-cluster candidate points (pins first, then a stride sample)
        for r in roots:
            pts_u = list(dict.fromkeys(cluster_pts[r]))
            if len(pts_u) > 28:
                p_in = [pt for i_p, pt in enumerate(pin_list) if uf.find(n_w + i_p) == r]
                pts_u = list(dict.fromkeys(p_in + pts_u[:: max(1, len(pts_u) // 24)]))[:32]
            cluster_pts[r] = pts_u

        bridge_cands = _cluster_bridge_candidates(roots, cluster_pts, cluster_segs, cluster_has_pin)
        c_uf = _IntUnionFind()
        for r in roots:
            c_uf.add(r)
        merges_done = 0
        max_merges = min(len(roots) - 1, 14)
        for md, ra, rb, pa, pb in bridge_cands:
            if merges_done >= max_merges:
                break
            if c_uf.find(ra) == c_uf.find(rb):
                continue
            if router.route(pa[0], pa[1], pb[0], pb[1], tnet, allow_detour=(md <= 80)):
                c_uf.union(ra, rb)
                merges_done += 1


def _reconnect_projected_net_wires(
    *,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    pin_coord_to_side: Dict[Tuple[int, int], str],
    custom_connected_pin_coords: Dict[Tuple[int, int], str],
    conflicts_fn: Callable[[int, int, int, int, str], bool],
    try_add_fn: Callable[[int, int, int, int, str], bool],
    outward_pin_coords: Optional[Set[Tuple[int, int]]] = None,
) -> None:
    """
    Layout-following grid-space reconnection pass (runs BEFORE dead-end pruning):
      1. Multi-candidate pin-to-wire routing (straight, 2-seg L-bend, 3-seg outward/detour
         dogleg across the top-6 nearest same-net wire targets) for shifted grid pins.
      2. Same-net grid cluster gap closing (heals 16..128u quantization breaks via conflict-free
         straight bridges, L-bends, or +-16u/+-32u detours).
      3. Direct short same-net pin-to-pin bridge (<=96u) when a traced net has no projected wires.
    """
    router = _GridPairRouter(conflicts_fn, try_add_fn)
    _route_pins_to_net_wires(
        router, wires_by_net, tnet_to_pin_coords, pin_coord_to_side, custom_connected_pin_coords,
        outward_pin_coords or set(),
    )
    _close_net_cluster_gaps(router, wires_by_net, tnet_to_pin_coords)


def enforce_strictly_connected_wires(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    *,
    comp_pin_points: Set[Tuple[int, int]],
    labels: Sequence[NetLabelModel],
    require_component_anchor: bool = True,
    extra_anchors: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """
    Enforce the strict zero-dangling / component-anchored schematic wire invariant in
    O(W log W) time via exact per-net planarization:

      1. Iterative unbounded degree-1 dead-end peeling: removes EVERY wire tip of planar
         degree 1 that is NOT anchored on a component pin or external/rail/ground label.
         (No dangling lines or dead branches of ANY length can survive.)
      2. Component-anchored connected-component survival: every surviving wire tree MUST
         contain at least 1 component pin (`require_component_anchor=True`) AND connect at
         least 2 distinct anchor points (e.g. >=2 component pins, or >=1 component pin and
         >=1 external edge connection / GND / power rail flag). Eliminates 100% of 0-pin
         floating wire fragments, stray boxes/rectangles, and 1-pin dead self-loops!
      3. Maximal collinear interval re-merging for crisp schematic wire segments.
      4. Orphan label cleanup: drops any floating NetLabelModel that lies on neither a
         component pin nor any surviving connected wire.
    """
    if not accepted_wires:
        if require_component_anchor and comp_pin_points:
            kept_lbls = [l for l in labels if (int(l.x), int(l.y)) in comp_pin_points]
            return [], kept_lbls
        return [], list(labels)

    label_points: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    extra_set: Set[Tuple[int, int]] = set(extra_anchors) if extra_anchors else set()
    all_anchors: Set[Tuple[int, int]] = set(comp_pin_points) | label_points | extra_set

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for x1, y1, x2, y2, net_name in accepted_wires:
        if x1 == x2 and y1 == y2:
            continue
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            wires_by_net.setdefault(net_name, []).append((lo, y1, hi, y1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            wires_by_net.setdefault(net_name, []).append((x1, lo, x1, hi))

    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in all_anchors:
        anc_by_y[py].append(px)
        anc_by_x[px].append(py)

    clean_output: List[Tuple[int, int, int, int, str]] = []

    for net_name, segs in wires_by_net.items():
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)

        # 3. Phase 1: Unbounded iterative degree-1 dead-end peeling of ALL unanchored tips
        peel_q: deque[Tuple[int, int]] = deque(
            pt for pt, nbrs in adj.items() if len(nbrs) == 1 and pt not in all_anchors
        )
        while peel_q:
            u = peel_q.popleft()
            nbrs = adj.get(u)
            if not nbrs or len(nbrs) != 1 or u in all_anchors:
                continue
            v = next(iter(nbrs))
            adj[v].discard(u)
            del adj[u]
            if not adj[v]:
                del adj[v]
            elif len(adj[v]) == 1 and v not in all_anchors:
                peel_q.append(v)

        if not adj:
            continue

        # 4. Phase 2: Component-anchored connected-component survival filter
        visited: Set[Tuple[int, int]] = set()
        surviving_nodes: Set[Tuple[int, int]] = set()
        for start in list(adj.keys()):
            if start in visited or not adj.get(start):
                continue
            cc: List[Tuple[int, int]] = []
            bfs_q: deque[Tuple[int, int]] = deque([start])
            visited.add(start)
            while bfs_q:
                cur = bfs_q.popleft()
                cc.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        bfs_q.append(nb)

            cc_comp_pins = [p for p in cc if p in comp_pin_points]
            cc_anchors = [p for p in cc if p in all_anchors]
            if require_component_anchor:
                ok_cc = len(cc_comp_pins) >= 1 and len(cc_anchors) >= 2
                if not ok_cc and extra_set:
                    cc_extra = [p for p in cc if p in extra_set]
                    if len(cc_extra) >= 2:
                        xs_cc = [p[0] for p in cc_extra]
                        ys_cc = [p[1] for p in cc_extra]
                        if (max(xs_cc) - min(xs_cc) >= 64) or (max(ys_cc) - min(ys_cc) >= 64):
                            ok_cc = True
                if not ok_cc:
                    continue
            else:
                if len(cc_anchors) < 2:
                    continue
            surviving_nodes.update(cc)

        if not surviving_nodes:
            continue

        # 5. Phase 3: Reconstruct maximal clean orthogonal wires from surviving nodes
        clean_output.extend(_reconstruct_maximal_wires(adj, net_name, surviving_nodes))

    # 6. Phase 4: Prune orphan NetLabelModels sitting on neither any component pin nor any surviving wire
    out_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    out_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, _ in clean_output:
        if y1 == y2:
            out_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            out_v_by_x[x1].append((min(y1, y2), max(y1, y2)))

    def _on_surviving_wire(pt: Tuple[int, int]) -> bool:
        px, py = pt
        for lo, hi in out_h_by_y.get(py, ()):
            if lo - 2 <= px <= hi + 2:
                return True
        for lo, hi in out_v_by_x.get(px, ()):
            if lo - 2 <= py <= hi + 2:
                return True
        return False

    kept_labels: List[NetLabelModel] = []
    for lbl in labels:
        lpt = (int(lbl.x), int(lbl.y))
        if lpt in comp_pin_points or _on_surviving_wire(lpt):
            kept_labels.append(lbl)
        elif not require_component_anchor:
            kept_labels.append(lbl)

    return clean_output, kept_labels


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


def _resolve_grid_pin_collisions(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> None:
    """
    Nudge discrete components minimally on the 16-unit grid if two distinct-net pins
    landed on the exact same `(x, y)` coordinate (keeping custom multi-pin ICs anchored).
    """
    occupied_pin_net: Dict[Tuple[int, int], str] = {}
    collision_order = sorted(
        components,
        key=lambda c: (0 if (c.custom_pins or (c.annotations or {}).get("magnetic_group_id")) else 1),
    )
    for comp in collision_order:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)

        def _collides(dx_off: int, dy_off: int) -> bool:
            for wp in wpins:
                pt = (int(wp["x"]) + dx_off, int(wp["y"]) + dy_off)
                my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                if pt in occupied_pin_net and occupied_pin_net[pt] != my_net:
                    return True
            return False

        if _collides(0, 0):
            for step in (16, 32, 48):
                moved = False
                for dx_o, dy_o in (
                    (step, 0), (-step, 0), (0, step), (0, -step),
                    (step, step), (-step, step), (step, -step), (-step, -step),
                ):
                    if not _collides(dx_o, dy_o):
                        comp.x += dx_o
                        comp.y += dy_o
                        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                        moved = True
                        break
                if moved:
                    break

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            occupied_pin_net[pt] = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")


def _build_snapped_wire_tracks(
    traced_segments: Sequence[TraceSegment],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    collinear_px_tol: float = 7.5,
) -> Dict[int, Tuple[int, int, int, int]]:
    """
    Cluster nearly-collinear same-net pixel segments onto unified 16-unit schematic
    grid tracks (weighted by physical wire length so long bus rails win) BEFORE
    component alignment & wire projection.

    Prevents a single physical wire with +/-3..7px scan wobble from splitting across
    two adjacent 16u tracks (e.g. y=144 on the left, y=160 on the right), and snaps
    same-net corner endpoints cleanly onto their intersecting unified tracks.
    """
    seg_grid: Dict[int, Tuple[int, int, int, int]] = {}
    if not traced_segments:
        return seg_grid

    by_net_h: Dict[str, List[TraceSegment]] = defaultdict(list)
    by_net_v: Dict[str, List[TraceSegment]] = defaultdict(list)

    for s in traced_segments:
        gx1, gy1 = px_to_sch(s.x1, s.y1)
        gx2, gy2 = px_to_sch(s.x2, s.y2)
        seg_grid[s.id] = (gx1, gy1, gx2, gy2)
        if not s.net_name:
            continue
        if s.orient == "H" or (gy1 == gy2 and gx1 != gx2):
            by_net_h[s.net_name].append(s)
        elif s.orient == "V" or (gx1 == gx2 and gy1 != gy2):
            by_net_v[s.net_name].append(s)

    def _cluster_axis(segs: List[TraceSegment], is_h: bool) -> None:
        if len(segs) < 2:
            return
        items = []
        for s in segs:
            coord = 0.5 * (s.y1 + s.y2) if is_h else 0.5 * (s.x1 + s.x2)
            span = max(1.0, abs(s.x2 - s.x1) if is_h else abs(s.y2 - s.y1))
            g = seg_grid[s.id]
            g_coord = g[1] if is_h else g[0]
            items.append((coord, span, g_coord, s))
        items.sort(key=lambda it: it[0])

        clusters: List[List[Tuple[float, float, int, TraceSegment]]] = [[items[0]]]
        for it in items[1:]:
            prev_c = clusters[-1]
            # Merge into cluster if raw pixel coordinate is within collinear_px_tol of the
            # previous segment AND total cluster pixel spread stays bounded (<= 11px).
            if (it[0] - prev_c[-1][0]) <= collinear_px_tol and (it[0] - prev_c[0][0]) <= 11.0:
                prev_c.append(it)
            else:
                clusters.append([it])

        for cl in clusters:
            if len(cl) < 2:
                continue
            # Pick length-weighted dominant 16u grid coordinate (tie-break to length-weighted mean)
            w_by_g: Dict[int, float] = defaultdict(float)
            tot_w = 0.0
            w_sum = 0.0
            for coord, span, gc, _ in cl:
                w_by_g[gc] += span
                tot_w += span
                w_sum += span * gc
            mean_g = snap_to_grid(w_sum / max(1.0, tot_w))
            best_g = max(w_by_g.keys(), key=lambda g_val: (w_by_g[g_val], -abs(g_val - mean_g)))
            for _, _, _, s in cl:
                gx1, gy1, gx2, gy2 = seg_grid[s.id]
                if is_h:
                    seg_grid[s.id] = (gx1, best_g, gx2, best_g)
                else:
                    seg_grid[s.id] = (best_g, gy1, best_g, gy2)

    all_nets = set(by_net_h.keys()) | set(by_net_v.keys())
    for net_nm in all_nets:
        h_segs = by_net_h.get(net_nm, [])
        v_segs = by_net_v.get(net_nm, [])
        _cluster_axis(h_segs, True)
        _cluster_axis(v_segs, False)

        # Snap H/V corner endpoints within <= 16u onto intersecting same-net orthogonal tracks
        if h_segs and v_segs:
            v_tracks = []
            for vs in v_segs:
                vx1, vy1, vx2, vy2 = seg_grid[vs.id]
                if vx1 == vx2:
                    v_tracks.append((vx1, min(vy1, vy2), max(vy1, vy2)))
            h_tracks = []
            for hs in h_segs:
                hx1, hy1, hx2, hy2 = seg_grid[hs.id]
                if hy1 == hy2:
                    h_tracks.append((hy1, min(hx1, hx2), max(hx1, hx2)))

            for hs in h_segs:
                hx1, hy1, hx2, hy2 = seg_grid[hs.id]
                if hy1 != hy2:
                    continue
                lo_x, hi_x = (hx1, hx2) if hx1 <= hx2 else (hx2, hx1)
                new_lo, new_hi = lo_x, hi_x
                for vx, vlo, vhi in v_tracks:
                    if vlo - 16 <= hy1 <= vhi + 16:
                        if 0 < abs(vx - lo_x) <= 16 and vx < hi_x:
                            new_lo = vx
                        if 0 < abs(vx - hi_x) <= 16 and vx > new_lo:
                            new_hi = vx
                if new_lo != lo_x or new_hi != hi_x:
                    seg_grid[hs.id] = (new_lo, hy1, new_hi, hy1)

            for vs in v_segs:
                vx1, vy1, vx2, vy2 = seg_grid[vs.id]
                if vx1 != vx2:
                    continue
                lo_y, hi_y = (vy1, vy2) if vy1 <= vy2 else (vy2, vy1)
                new_lo, new_hi = lo_y, hi_y
                for hy, hlo, hhi in h_tracks:
                    if hlo - 16 <= vx1 <= hhi + 16:
                        if 0 < abs(hy - lo_y) <= 16 and hy < hi_y:
                            new_lo = hy
                        if 0 < abs(hy - hi_y) <= 16 and hy > new_lo:
                            new_hi = hy
                if new_lo != lo_y or new_hi != hi_y:
                    seg_grid[vs.id] = (vx1, new_lo, vx1, new_hi)

    return seg_grid


class _WireTrackAligner:
    """Shared state for wire-track-first component placement (track index + pin locks)."""

    def __init__(
        self,
        trace: GraphTraceResult,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    ) -> None:
        self.trace = trace
        self.comp_pin_tnet = comp_pin_tnet
        # Traced segments by net, with both image-space and unified grid coordinates
        self.net_h_segs: Dict[str, List[Tuple[TraceSegment, Tuple[int, int, int, int]]]] = defaultdict(list)
        self.net_v_segs: Dict[str, List[Tuple[TraceSegment, Tuple[int, int, int, int]]]] = defaultdict(list)
        for s in trace.traced_segments:
            if not s.net_name:
                continue
            g = seg_grid_map.get(s.id)
            if g is None:
                continue
            gx1, gy1, gx2, gy2 = g
            if gy1 == gy2 and gx1 != gx2:
                self.net_h_segs[s.net_name].append((s, (min(gx1, gx2), gy1, max(gx1, gx2), gy1)))
            elif gx1 == gx2 and gy1 != gy2:
                self.net_v_segs[s.net_name].append((s, (gx1, min(gy1, gy2), gx1, max(gy1, gy2))))
        self.ic_world_boxes: List[IcObstacle] = []
        self.locked_pin_net: Dict[Tuple[int, int], str] = {}
        self.locked_ext_port_pts: Set[Tuple[int, int]] = set()

    @staticmethod
    def _pt_to_img_seg_dist(px: float, py: float, s: TraceSegment) -> float:
        if s.orient == "H":
            qx = min(max(px, min(s.x1, s.x2)), max(s.x1, s.x2))
            return math.hypot(px - qx, py - 0.5 * (s.y1 + s.y2))
        qy = min(max(py, min(s.y1, s.y2)), max(s.y1, s.y2))
        return math.hypot(px - 0.5 * (s.x1 + s.x2), py - qy)

    def best_track_for_pin(
        self,
        net_nm: str,
        img_x: float,
        img_y: float,
        cur_g_coord: int,
        *,
        want_v: bool,
        max_img_d: float = 48.0,
        max_grid_shift: int = 48,
        max_perp: Optional[float] = None,
    ) -> Optional[Tuple[int, float]]:
        """Best unified grid track (`gx` if want_v else `gy`) for a pin touch, with its score.
        `max_perp` bounds the image offset between the touch and the wire's axis coordinate."""
        pool = self.net_v_segs.get(net_nm, ()) if want_v else self.net_h_segs.get(net_nm, ())
        if not pool:
            return None
        best_g: Optional[int] = None
        best_score = 1e9
        for s, (g0, g1, g2, g3) in pool:
            if max_perp is not None:
                coord = 0.5 * (s.x1 + s.x2) if want_v else 0.5 * (s.y1 + s.y2)
                if abs(coord - (img_x if want_v else img_y)) > max_perp:
                    continue
            track = g0 if want_v else g1
            g_shift = abs(track - cur_g_coord)
            if g_shift > max_grid_shift:
                continue
            d_img = self._pt_to_img_seg_dist(img_x, img_y, s)
            if d_img > max_img_d:
                continue
            # Prefer close in image space, small grid shift, and longer wires
            seg_len = float((g3 - g1) if want_v else (g2 - g0))
            score = d_img + 0.35 * g_shift - min(10.0, 0.04 * seg_len)
            if score < best_score:
                best_score = score
                best_g = track
        if best_g is None:
            return None
        return best_g, best_score

    def start_locking(self, components: Sequence[ComponentModel]) -> None:
        """Snapshot IC obstacles and lock pins of all fixed multi-pin components (leaving
        coupled magnetic-group windings unlocked until `align_magnetic_groups_on_grid` runs)."""
        self.ic_world_boxes = _get_ic_world_boxes(components, include_magnetic_cores=False)
        for comp in components:
            if comp.type in ("ind", "ind_tapped") and (comp.annotations or {}).get("magnetic_group_id"):
                continue
            if (comp.custom_pins and not is_inline_transistor(comp)) or comp.type in (
                "ic", "opamp", "opamp2", "transformer", "ind_tapped"
            ):
                self.lock_comp_pins(comp)

    def lock_comp_pins(self, comp: ComponentModel) -> None:
        pa = self.comp_pin_tnet.get(comp.id, {})
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            pt = (int(wp["x"]), int(wp["y"]))
            self.locked_pin_net[pt] = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            if comp.type == "ext_port":
                self.locked_ext_port_pts.add(pt)

    def is_safe_shift(self, comp: ComponentModel, dx: int, dy: int, pa: Dict[str, str]) -> bool:
        if dx == 0 and dy == 0:
            return True
        locked_pin_net = self.locked_pin_net
        wpins = get_world_pins(comp.type, comp.x + dx, comp.y + dy, comp.rotation, custom_pins=comp.custom_pins)
        if not wpins:
            return False
        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            if _pt_in_ic_interior(pt[0], pt[1], self.ic_world_boxes):
                return False
            if comp.type == "ext_port" and pt in self.locked_ext_port_pts:
                return False
            my_net = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            if pt in locked_pin_net and locked_pin_net[pt] != my_net:
                return False
        # 2-pin components: the shifted body span must not swallow an already-locked foreign pin
        if len(wpins) == 2:
            p0 = (int(wpins[0]["x"]), int(wpins[0]["y"]))
            p1 = (int(wpins[1]["x"]), int(wpins[1]["y"]))
            if p0[1] == p1[1]:
                lo_x, hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
                for (lx, ly) in locked_pin_net:
                    if ly == p0[1] and lo_x < lx < hi_x:
                        return False
            elif p0[0] == p1[0]:
                lo_y, hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
                for (lx, ly) in locked_pin_net:
                    if lx == p0[0] and lo_y < ly < hi_y:
                        return False
        return True

    def pin_img_pos(
        self,
        c_idx: int,
        el: DetectedElement,
        comp: ComponentModel,
        pname: str,
        tnet: Optional[str],
    ) -> Tuple[float, float]:
        """Image-space position of a pin: mean of its traced touches, else its port, else center."""
        name_map = _VISION_PIN_TO_LTSPICE.get(comp.type, {})
        touches = self.trace.comp_touches.get(c_idx, [])
        if tnet:
            matched = [t for t in touches if t.net_name == tnet]
            named = [t for t in matched if name_map.get(str(t.port_name or ""), str(t.port_name or "")) == pname]
            use = named or matched
            if use:
                return (
                    sum(t.x for t in use) / float(len(use)),
                    sum(t.y for t in use) / float(len(use)),
                )
        for p in (el.ports or ()):
            if "x" in p and "y" in p and name_map.get(str(p.get("name") or ""), str(p.get("name") or "")) == pname:
                return float(p["x"]), float(p["y"])
        return el.cx, el.cy

    def apply_best_shift(self, comp: ComponentModel, dx: int, dy: int, pa: Dict[str, str]) -> None:
        """Apply the grid-snapped (dx, dy) shift, else its single-axis parts, if conflict-free."""
        dx, dy = snap_to_grid(dx), snap_to_grid(dy)
        for cdx, cdy in ((dx, dy), (dx, 0), (0, dy)):
            if (cdx != 0 or cdy != 0) and self.is_safe_shift(comp, cdx, cdy, pa):
                comp.x = int(comp.x + cdx)
                comp.y = int(comp.y + cdy)
                return

    def best_vote(
        self,
        c_idx: int,
        el: DetectedElement,
        comp: ComponentModel,
        pa: Dict[str, str],
        pin_names: Sequence[str],
        cur_coord: int,
        *,
        want_v: bool,
        max_img_d: float,
        max_grid_shift: int,
        max_perp: Optional[float] = None,
    ) -> Optional[int]:
        """Lowest-score track among the named pins' tracks (all compared against `cur_coord`)."""
        votes: List[Tuple[float, int]] = []
        for pnm in pin_names:
            tn = pa.get(pnm)
            if tn:
                ix, iy = self.pin_img_pos(c_idx, el, comp, pnm, tn)
                hit = self.best_track_for_pin(
                    tn, ix, iy, cur_coord, want_v=want_v, max_img_d=max_img_d, max_grid_shift=max_grid_shift,
                    max_perp=max_perp,
                )
                if hit is not None:
                    votes.append((hit[1], hit[0]))
        if not votes:
            return None
        votes.sort(key=lambda it: it[0])
        return votes[0][1]


def _anchor_ic_pins_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """Anchor each connected IC / op-amp pin's `custom_pins` coordinate onto its wire's track."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if not comp.custom_pins or comp.type not in ("ic", "opamp", "opamp2"):
            continue
        ic_pins_meta = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []
        if not ic_pins_meta:
            continue
        pin_assign = al.comp_pin_tnet.get(comp.id, {})
        touches = al.trace.comp_touches.get(c_idx, [])
        bx, by, bw, bh = el.bbox
        pin_targets: Dict[Tuple[str, str], int] = {}

        for idx_p, ip in enumerate(ic_pins_meta, start=1):
            if ip.get("connected") is False:
                continue
            pname = str(ip.get("pin", "")).strip() or str(idx_p)
            ix = float(ip.get("port_x", ip.get("x", el.cx)))
            iy = float(ip.get("port_y", ip.get("y", el.cy)))
            side = str(ip.get("side") or "").upper()
            if side not in ("T", "B", "L", "R"):
                dists = {"T": abs(iy - by), "B": abs(iy - (by + bh)), "L": abs(ix - bx), "R": abs(ix - (bx + bw))}
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            tnet = pin_assign.get(pname)
            if not tnet and touches:
                near_t = min(touches, key=lambda t: math.hypot(t.x - ix, t.y - iy))
                if math.hypot(near_t.x - ix, near_t.y - iy) <= 28.0:
                    tnet = near_t.net_name
            if not tnet:
                continue
            raw_gx, raw_gy = px_to_sch(float(ip.get("x", ix)), float(ip.get("y", iy)))
            want_v = side in ("T", "B")
            hit = al.best_track_for_pin(
                tnet,
                ix,
                iy,
                raw_gx if want_v else raw_gy,
                want_v=want_v,
                max_img_d=42.0,
                max_grid_shift=48,
            )
            if hit is not None:
                pin_targets[(side, pname)] = hit[0]

        if pin_targets:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch, pin_track_targets=pin_targets)


def _transistor_track_shift(
    al: _WireTrackAligner,
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    pa: Dict[str, str],
    ctrl_nm: str,
    pair_nms: Tuple[str, str],
    p_ctrl: Tuple[int, int],
    p_a: Tuple[int, int],
    p_b: Tuple[int, int],
    lock_ax: int,
) -> Tuple[int, int]:
    """
    Decoupled transistor shift. `lock_ax` is the coordinate C/E (D/S) share (0 = x for a
    vertical pair). Returns (shift along lock_ax from the C/E wires, shift along the other
    axis from the B/G wire, falling back to a C/E rail within +-32u).
    """
    ctrl_ax = 1 - lock_ax
    d_lock = 0
    d_ctrl = 0
    # A wire the symbol snaps to must continue straight out of the lead touch: a lead that leaves
    # the body sideways (e.g. collector exiting right from the top-right) must not drag the body along.
    max_perp = max(8.0, 0.12 * max(el.bbox[2], el.bbox[3]))
    g_lock = al.best_vote(
        c_idx, el, comp, pa, pair_nms, p_a[lock_ax], want_v=(lock_ax == 0), max_img_d=52.0, max_grid_shift=48,
        max_perp=max_perp,
    )
    if g_lock is not None:
        d_lock = g_lock - p_a[lock_ax]

    b_tn = pa.get(ctrl_nm)
    b_hit = None
    if b_tn:
        ix, iy = al.pin_img_pos(c_idx, el, comp, ctrl_nm, b_tn)
        b_hit = al.best_track_for_pin(
            b_tn, ix, iy, p_ctrl[ctrl_ax], want_v=(ctrl_ax == 0), max_img_d=52.0, max_grid_shift=48,
            max_perp=max_perp,
        )
    if b_hit is not None:
        d_ctrl = b_hit[0] - p_ctrl[ctrl_ax]
    else:
        rail_votes: List[Tuple[float, int]] = []
        for pnm, ppt in ((pair_nms[0], p_a), (pair_nms[1], p_b)):
            tn = pa.get(pnm)
            if tn:
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                rh = al.best_track_for_pin(
                    tn, ix, iy, ppt[ctrl_ax], want_v=(ctrl_ax == 0), max_img_d=40.0, max_grid_shift=32
                )
                if rh is not None:
                    rail_votes.append((rh[1], rh[0] - ppt[ctrl_ax]))
        if rail_votes:
            rail_votes.sort(key=lambda it: it[0])
            d_ctrl = rail_votes[0][1]
    return d_lock, d_ctrl


def _align_transistors_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
) -> None:
    """3-pin transistors: lock C/E (D/S) onto their wire track and B (G) onto its orthogonal track
    (including inline-collector / inline-emitter custom-pin BJTs/JFETs)."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type not in _TRANSISTOR_TYPES:
            continue
        is_inl = is_inline_transistor(comp)
        if comp.custom_pins and not is_inl:
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) != 3 or not pa:
            al.lock_comp_pins(comp)
            continue
        if is_inl:
            # Inline-pin transistor: each pin's transformed `side` directly gives its wire track axis!
            dx, dy = 0, 0
            best_dx_score = -1.0
            best_dy_score = -1.0
            for wp in wpins:
                pnm = str(wp["name"])
                tn = pa.get(pnm)
                if not tn:
                    continue
                sd = str(wp.get("side") or "").upper()
                px, py = int(wp["x"]), int(wp["y"])
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                if sd in ("T", "B"):
                    hit = al.best_track_for_pin(tn, ix, iy, px, want_v=True, max_img_d=46.0, max_grid_shift=32)
                    if hit is not None and hit[1] > best_dx_score:
                        dx, best_dx_score = hit[0] - px, hit[1]
                elif sd in ("L", "R"):
                    hit = al.best_track_for_pin(tn, ix, iy, py, want_v=False, max_img_d=46.0, max_grid_shift=32)
                    if hit is not None and hit[1] > best_dy_score:
                        dy, best_dy_score = hit[0] - py, hit[1]
            al.apply_best_shift(comp, dx, dy, pa)
            al.lock_comp_pins(comp)
            continue
        wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
        ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
        pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
        if ctrl_nm not in wmap or pair_nms[0] not in wmap or pair_nms[1] not in wmap:
            al.lock_comp_pins(comp)
            continue

        p_ctrl = wmap[ctrl_nm]
        p_a = wmap[pair_nms[0]]
        p_b = wmap[pair_nms[1]]
        dx, dy = 0, 0
        if p_a[0] == p_b[0]:
            # Vertical C-E: X from vertical C/E wires, Y from horizontal B wire
            dx, dy = _transistor_track_shift(al, c_idx, el, comp, pa, ctrl_nm, pair_nms, p_ctrl, p_a, p_b, 0)
        elif p_a[1] == p_b[1]:
            # Horizontal C-E: Y from horizontal C/E wires, X from vertical B wire
            dy, dx = _transistor_track_shift(al, c_idx, el, comp, pa, ctrl_nm, pair_nms, p_ctrl, p_a, p_b, 1)
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _two_pin_track_shift(
    al: _WireTrackAligner,
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    pa: Dict[str, str],
    wpins: Sequence[Dict[str, Any]],
    lock_ax: int,
) -> Tuple[int, int]:
    """
    2-pin / varres shift. `lock_ax` is the coordinate both pins share (0 = x for a vertical
    part). Returns (transverse lock from axial wires, gentle along-axis shift from the
    wiper wire or a +-16u perpendicular rail).
    """
    cross_ax = 1 - lock_ax
    p0, p1 = wpins[0], wpins[1]
    p0_pt = (int(p0["x"]), int(p0["y"]))
    p1_pt = (int(p1["x"]), int(p1["y"]))
    p0_nm, p1_nm = str(p0["name"]), str(p1["name"])
    d_lock = 0
    d_cross = 0
    g_lock = al.best_vote(
        c_idx, el, comp, pa, (p0_nm, p1_nm), p0_pt[lock_ax], want_v=(lock_ax == 0), max_img_d=44.0, max_grid_shift=32
    )
    if g_lock is not None:
        d_lock = g_lock - p0_pt[lock_ax]

    if comp.type == "varres" and len(wpins) >= 3 and "W" in pa:
        w_pt = (int(wpins[2]["x"]), int(wpins[2]["y"]))
        ix, iy = al.pin_img_pos(c_idx, el, comp, "W", pa["W"])
        wh = al.best_track_for_pin(
            pa["W"], ix, iy, w_pt[cross_ax], want_v=(cross_ax == 0), max_img_d=44.0, max_grid_shift=32
        )
        if wh is not None:
            d_cross = wh[0] - w_pt[cross_ax]
    else:
        # Shift +-16u along the body if that puts a pin onto a perpendicular rail without
        # pulling the other pin off an already-aligned rail.
        shifts: List[Optional[int]] = []
        for pnm, ppt in ((p0_nm, p0_pt), (p1_nm, p1_pt)):
            tn = pa.get(pnm)
            if tn:
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                rh = al.best_track_for_pin(
                    tn, ix, iy, ppt[cross_ax], want_v=(cross_ax == 0), max_img_d=34.0, max_grid_shift=16
                )
                shifts.append((rh[0] - ppt[cross_ax]) if rh is not None else None)
            else:
                shifts.append(None)
        if shifts[0] is not None and shifts[1] is not None:
            if shifts[0] == shifts[1]:
                d_cross = shifts[0]
        elif shifts[0] is not None and shifts[0] != 0:
            d_cross = shifts[0]
        elif shifts[1] is not None and shifts[1] != 0:
            d_cross = shifts[1]
    return d_lock, d_cross


def _align_two_pins_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    locked_indices: Optional[Set[int]] = None,
) -> None:
    """2-pin passives & varres: lock the transverse axis onto their traced axial wires."""
    two_pin_or_var = _SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES | {"varres"}
    skip_idxs = locked_indices or set()
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if c_idx in skip_idxs or comp.custom_pins or comp.type not in two_pin_or_var:
            continue
        if (comp.annotations or {}).get("magnetic_group_id"):
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
        if len(wpins) < 2 or not pa:
            al.lock_comp_pins(comp)
            continue
        p0_pt = (int(wpins[0]["x"]), int(wpins[0]["y"]))
        p1_pt = (int(wpins[1]["x"]), int(wpins[1]["y"]))
        dx, dy = 0, 0
        if p0_pt[0] == p1_pt[0]:
            dx, dy = _two_pin_track_shift(al, c_idx, el, comp, pa, wpins, 0)
        elif p0_pt[1] == p1_pt[1]:
            dy, dx = _two_pin_track_shift(al, c_idx, el, comp, pa, wpins, 1)
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _align_ext_ports_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
) -> None:
    """1-pin ext_ports: snap pin "1" onto the line or corner of its incoming wire(s)."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type != "ext_port":
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        tn = pa.get("1")
        if not tn:
            al.lock_comp_pins(comp)
            continue
        cx_g, cy_g = int(comp.x), int(comp.y)
        h_hit = al.best_track_for_pin(tn, el.cx, el.cy, cy_g, want_v=False, max_img_d=54.0, max_grid_shift=48)
        v_hit = al.best_track_for_pin(tn, el.cx, el.cy, cx_g, want_v=True, max_img_d=54.0, max_grid_shift=48)
        dx, dy = 0, 0
        if h_hit is not None and v_hit is not None:
            # Both tracks: use the corner unless it is far, then the closer single track
            dx = v_hit[0] - cx_g
            dy = h_hit[0] - cy_g
            if abs(dx) + abs(dy) > 64:
                if h_hit[1] <= v_hit[1]:
                    dx, dy = 0, h_hit[0] - cy_g
                else:
                    dx, dy = v_hit[0] - cx_g, 0
        elif h_hit is not None:
            dy = h_hit[0] - cy_g
        elif v_hit is not None:
            dx = v_hit[0] - cx_g
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _align_components_to_wire_tracks(
    trace: GraphTraceResult,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """
    Wire-track-first component placement: snap ICs/op-amps, transistors, 2-pin
    passives/varres and 1-pin ext_ports onto the unified 16u tracks of their attached
    traced wires before wire projection, using only conflict-free discrete shifts.
    """
    if not components:
        return
    from .magnetic_grouping import align_magnetic_groups_on_grid

    al = _WireTrackAligner(trace, comp_pin_tnet, seg_grid_map)
    if trace.traced_segments:
        _anchor_ic_pins_to_tracks(al, comp_elements, components, px_to_sch)
    al.start_locking(components)
    mag_locked = align_magnetic_groups_on_grid(al, comp_elements, components, comp_pin_tnet)
    if trace.traced_segments:
        _align_transistors_to_tracks(al, comp_elements, components)
        _align_two_pins_to_tracks(al, comp_elements, components, locked_indices=mag_locked)
        _align_ext_ports_to_tracks(al, comp_elements, components)


def _index_pin_outward_axes(
    components: Sequence[ComponentModel],
) -> Tuple[
    Dict[Tuple[int, int], List[ComponentModel]],
    Dict[Tuple[int, int], str],
    Set[Tuple[int, int]],
    List[ComponentModel],
]:
    """Return (components by pin point, expected outward pin axis, all pin points, ext_port comps)."""
    comp_by_pin: Dict[Tuple[int, int], List[ComponentModel]] = defaultdict(list)
    pin_out_axis: Dict[Tuple[int, int], str] = {}
    all_pin_pts: Set[Tuple[int, int]] = set()
    ext_port_comps: List[ComponentModel] = []
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if comp.type == "ext_port":
            ext_port_comps.append(comp)
        if len(wpins) == 2:
            ax2 = "H" if int(wpins[0]["y"]) == int(wpins[1]["y"]) else "V"
            for wp in wpins:
                pin_out_axis[(int(wp["x"]), int(wp["y"]))] = ax2
        elif comp.custom_pins:
            for wp in wpins:
                sd = str(wp.get("side") or "").upper()
                if sd in ("T", "B"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "V"
                elif sd in ("L", "R"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "H"
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
            pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
            if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
                pa_pt, pb_pt, pc_pt = wmap[pair_nms[0]], wmap[pair_nms[1]], wmap[ctrl_nm]
                if pa_pt[0] == pb_pt[0]:
                    pin_out_axis[pa_pt] = "V"
                    pin_out_axis[pb_pt] = "V"
                    pin_out_axis[pc_pt] = "H"
                elif pa_pt[1] == pb_pt[1]:
                    pin_out_axis[pa_pt] = "H"
                    pin_out_axis[pb_pt] = "H"
                    pin_out_axis[pc_pt] = "V"
        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            all_pin_pts.add(pt)
            comp_by_pin[pt].append(comp)
    return comp_by_pin, pin_out_axis, all_pin_pts, ext_port_comps


def _pt_on_same_net_adj(pt: Tuple[int, int], adj: Dict[Tuple[int, int], Set[Tuple[int, int]]]) -> bool:
    """True if `pt` is a node of, or lies on an edge of, the planar net graph `adj`."""
    if pt in adj:
        return True
    px, py = pt
    for u, nbrs in adj.items():
        for v in nbrs:
            if u < v:
                if u[1] == v[1] == py and min(u[0], v[0]) <= px <= max(u[0], v[0]):
                    return True
                if u[0] == v[0] == px and min(u[1], v[1]) <= py <= max(u[1], v[1]):
                    return True
    return False


def _axis_of(a: Tuple[int, int], b: Tuple[int, int]) -> str:
    return "H" if a[1] == b[1] else "V"


class _ElbowStraightener:
    """Per-net planar wire graphs plus a foreign-wire/pin index for conflict-free edits."""

    def __init__(
        self,
        accepted_wires: List[Tuple[int, int, int, int, str]],
        components: Sequence[ComponentModel],
        labels: List[NetLabelModel],
        ic_world_boxes: Sequence[Tuple[int, int, int, int]],
        two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
        pin_coord_to_tnet: Dict[Tuple[int, int], str],
    ) -> None:
        self.ic_world_boxes = ic_world_boxes
        self.pin_coord_to_tnet = pin_coord_to_tnet
        self.components = components
        self.labels = labels
        self.two_pin_bodies = two_pin_bodies
        (
            self.comp_by_pin,
            self.pin_out_axis,
            self.all_pin_pts,
            self.ext_port_comps,
        ) = _index_pin_outward_axes(components)

        self.h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (x1, y1), (x2, y2) in two_pin_bodies:
            if y1 == y2:
                self.h_bodies_by_y[y1].append((min(x1, x2), max(x1, x2)))
            elif x1 == x2:
                self.v_bodies_by_x[x1].append((min(y1, y2), max(y1, y2)))

        segs_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for x1, y1, x2, y2, wn in accepted_wires:
            if (x1, y1) != (x2, y2):
                segs_by_net[wn].append((x1, y1, x2, y2))

        self.label_pts: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
        self.special_by_y: Dict[int, List[int]] = defaultdict(list)
        self.special_by_x: Dict[int, List[int]] = defaultdict(list)
        for pt in (self.all_pin_pts | self.label_pts):
            self.special_by_y[pt[1]].append(pt[0])
            self.special_by_x[pt[0]].append(pt[1])

        self.net_adjs: Dict[str, Dict[Tuple[int, int], Set[Tuple[int, int]]]] = {}
        for net_nm, nsegs in segs_by_net.items():
            adj, _ = _planarize_net_segments(nsegs, self.special_by_y, self.special_by_x, anchor_tol=0)
            self.net_adjs[net_nm] = adj
        self._build_foreign_index()

    def _build_foreign_index(self) -> None:
        self.fh_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.fv_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.fp_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.fp_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for pt, tn in self.pin_coord_to_tnet.items():
            self.fp_y[pt[1]].append((pt[0], tn))
            self.fp_x[pt[0]].append((pt[1], tn))
        for nm, adj in self.net_adjs.items():
            for u, nbrs in adj.items():
                for v in nbrs:
                    if u < v:
                        if u[1] == v[1]:
                            self.fh_y[u[1]].append((u[0], v[0], nm))
                        elif u[0] == v[0]:
                            self.fv_x[u[0]].append((u[1], v[1], nm))

    def seg_conflicts_strict(self, a: Tuple[int, int], b: Tuple[int, int], net_nm: str) -> bool:
        """True if a new wire a->b would touch a foreign pin/wire, an IC interior or a 2-pin body."""
        fh_y, fv_x, fp_y, fp_x = self.fh_y, self.fv_x, self.fp_y, self.fp_x
        x1, y1 = a
        x2, y2 = b
        if a == b or (x1 != x2 and y1 != y2):
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return True
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            for yy in (y1 - 2, y1 - 1, y1, y1 + 1, y1 + 2):
                for px, pnet in fp_y.get(yy, ()):
                    if pnet != net_nm and lo - 2 <= px <= hi + 2:
                        return True
                for flo, fhi, fnet in fh_y.get(yy, ()):
                    if fnet != net_nm and min(hi, fhi) + 2 >= max(lo, flo):
                        return True
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if lo < bhi and hi > blo:
                    return True
            # Reject new segment endpoints landing on a foreign perpendicular wire
            for end_x in (lo, hi):
                for xx in (end_x - 2, end_x - 1, end_x, end_x + 1, end_x + 2):
                    for flo, fhi, fnet in fv_x.get(xx, ()):
                        if fnet != net_nm and flo - 2 <= y1 <= fhi + 2:
                            return True
            return False
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        for xx in (x1 - 2, x1 - 1, x1, x1 + 1, x1 + 2):
            for py, pnet in fp_x.get(xx, ()):
                if pnet != net_nm and lo - 2 <= py <= hi + 2:
                    return True
            for flo, fhi, fnet in fv_x.get(xx, ()):
                if fnet != net_nm and min(hi, fhi) + 2 >= max(lo, flo):
                    return True
        for blo, bhi in self.v_bodies_by_x.get(x1, ()):
            if lo < bhi and hi > blo:
                return True
        for end_y in (lo, hi):
            for yy in (end_y - 2, end_y - 1, end_y, end_y + 1, end_y + 2):
                for flo, fhi, fnet in fh_y.get(yy, ()):
                    if fnet != net_nm and flo - 2 <= x1 <= fhi + 2:
                        return True
        return False

    def point_has_foreign_wire(self, pt: Tuple[int, int], net_nm: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for flo, fhi, fnet in self.fh_y.get(yy, ()):
                if fnet != net_nm and flo - 2 <= px <= fhi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for flo, fhi, fnet in self.fv_x.get(xx, ()):
                if fnet != net_nm and flo - 2 <= py <= fhi + 2:
                    return True
        return False

    def add_edge(
        self, adj: Dict[Tuple[int, int], Set[Tuple[int, int]]], u: Tuple[int, int], v: Tuple[int, int], net_nm: str
    ) -> None:
        if u == v:
            return
        adj[u].add(v)
        adj[v].add(u)
        if u[1] == v[1]:
            self.fh_y[u[1]].append((min(u[0], v[0]), max(u[0], v[0]), net_nm))
        elif u[0] == v[0]:
            self.fv_x[u[0]].append((min(u[1], v[1]), max(u[1], v[1]), net_nm))

    @staticmethod
    def remove_edge(adj: Dict[Tuple[int, int], Set[Tuple[int, int]]], u: Tuple[int, int], v: Tuple[int, int]) -> None:
        if u in adj:
            adj[u].discard(v)
            if not adj[u]:
                del adj[u]
        if v in adj:
            adj[v].discard(u)
            if not adj[v]:
                del adj[v]

    def snap_ext_ports_to_corners(
        self,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
        labels: List[NetLabelModel],
    ) -> bool:
        """Pass 1: move an ext_port sitting on a <=32u stub onto the stub's wire corner K."""
        changed = False
        comp_by_pin = self.comp_by_pin
        pin_coord_to_tnet = self.pin_coord_to_tnet
        for ep in self.ext_port_comps:
            old_pt = (int(ep.x), int(ep.y))
            if len(comp_by_pin.get(old_pt, ())) > 1:
                continue
            tnet = comp_pin_tnet.get(ep.id, {}).get("1")
            if not tnet or tnet not in self.net_adjs:
                continue
            adj = self.net_adjs[tnet]
            nbrs = adj.get(old_pt)
            if not nbrs or len(nbrs) != 1:
                continue
            k_pt = next(iter(nbrs))
            stub_len = abs(k_pt[0] - old_pt[0]) + abs(k_pt[1] - old_pt[1])
            if stub_len > 32:
                continue
            if (
                k_pt in self.all_pin_pts
                or _pt_in_ic_interior(k_pt[0], k_pt[1], self.ic_world_boxes)
                or self.point_has_foreign_wire(k_pt, tnet)
            ):
                continue
            k_nbrs = adj.get(k_pt, set())
            if len(k_nbrs) < 2:
                continue
            # Only snap if K actually turns perpendicular (a real stub elbow)
            stub_ax = _axis_of(k_pt, old_pt)
            has_perp = any(_axis_of(nb, k_pt) != stub_ax for nb in k_nbrs if nb != old_pt)
            if not has_perp:
                continue

            ep.x, ep.y = int(k_pt[0]), int(k_pt[1])
            self.remove_edge(adj, old_pt, k_pt)
            self.all_pin_pts.discard(old_pt)
            self.all_pin_pts.add(k_pt)
            comp_by_pin[old_pt] = [c for c in comp_by_pin[old_pt] if c is not ep]
            comp_by_pin[k_pt].append(ep)
            if pin_coord_to_tnet.get(old_pt) == tnet and not comp_by_pin[old_pt]:
                del pin_coord_to_tnet[old_pt]
            pin_coord_to_tnet[k_pt] = tnet
            if tnet in tnet_to_pin_coords:
                tnet_to_pin_coords[tnet] = [k_pt if p == old_pt else p for p in tnet_to_pin_coords[tnet]]
            for lbl in labels:
                if (int(lbl.x), int(lbl.y)) == old_pt:
                    lbl.x, lbl.y = int(k_pt[0]), int(k_pt[1])
                    self.label_pts.discard(old_pt)
                    self.label_pts.add(k_pt)
            changed = True
        return changed

    def _try_collapse_l_elbow(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """
        Pattern A: short off-axis L-elbow P -> K (<=32u) -> Q, where P->K leaves P
        perpendicular to its natural outward axis and Q meets a perpendicular wire.
        Rewires as P -> Q' (+ Q -> Q'). Valid on-axis leads are never collapsed.
        """
        out_ax = self.pin_out_axis.get(p_pt)
        is_ext_pin = any(c.type == "ext_port" for c in self.comp_by_pin.get(p_pt, ()))
        is_off_axis = is_ext_pin or ((out_ax is not None) and (ax_pk != out_ax))
        if not (is_off_axis and len_pk <= 32 and len_kq >= 16):
            return False
        q_nbrs = adj.get(q_pt, set())
        q_has_perp = any(_axis_of(nb, q_pt) == ax_pk for nb in q_nbrs if nb != k_pt)
        if not q_has_perp:
            # Pattern A2: Q is a pure degree-1 NetLabelModel (e.g. GND '0' or 'EXT_*') with
            # no component pin — slide Q onto P's natural outward axis (e.g. R103 -> GND!)
            if (
                len(q_nbrs) == 1
                and q_pt in self.label_pts
                and q_pt not in self.all_pin_pts
            ):
                q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
                if (
                    q_prime != p_pt
                    and q_prime != q_pt
                    and q_prime not in self.all_pin_pts
                    and q_prime not in self.label_pts
                    and not _pt_in_ic_interior(q_prime[0], q_prime[1], self.ic_world_boxes)
                    and not _pt_on_same_net_adj(q_prime, adj)
                    and not self.seg_conflicts_strict(p_pt, q_prime, net_nm)
                ):
                    self.remove_edge(adj, p_pt, k_pt)
                    self.remove_edge(adj, k_pt, q_pt)
                    self.add_edge(adj, p_pt, q_prime, net_nm)
                    for lbl in self.labels:
                        if (int(lbl.x), int(lbl.y)) == q_pt:
                            lbl.x, lbl.y = int(q_prime[0]), int(q_prime[1])
                    self.label_pts.discard(q_pt)
                    self.label_pts.add(q_prime)
                    self.special_by_y[q_prime[1]].append(q_prime[0])
                    self.special_by_x[q_prime[0]].append(q_prime[1])
                    return True
            return False
        q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
        if q_prime == p_pt or q_prime == q_pt or self.seg_conflicts_strict(p_pt, q_prime, net_nm):
            return False
        q_to_qp_on_net = _pt_on_same_net_adj(q_prime, adj)
        q_to_qp_ok = q_to_qp_on_net or (not self.seg_conflicts_strict(q_pt, q_prime, net_nm))
        if not q_to_qp_ok:
            return False
        self.remove_edge(adj, p_pt, k_pt)
        self.remove_edge(adj, k_pt, q_pt)
        self.add_edge(adj, p_pt, q_prime, net_nm)
        if not q_to_qp_on_net:
            self.add_edge(adj, q_pt, q_prime, net_nm)
        return True

    def _try_collapse_z_dogleg(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """Pattern B: Z-dogleg P -> K1 (<=48u) -> K2 (<=32u sideways) -> F (parallel to P->K1)."""
        if not (len_pk <= 48 and len_kq <= 32 and q_pt not in self.all_pin_pts and q_pt not in self.label_pts):
            return False
        q_nbrs = adj.get(q_pt, set())
        if len(q_nbrs) != 2:
            return False
        far_pt = next(o for o in q_nbrs if o != k_pt)
        if _axis_of(far_pt, q_pt) != ax_pk:
            return False
        far_nbrs = adj.get(far_pt, set())
        far_has_perp = any(_axis_of(nb, far_pt) == ax_kq for nb in far_nbrs if nb != q_pt)
        if not far_has_perp:
            return False
        f_prime = (far_pt[0], p_pt[1]) if ax_pk == "H" else (p_pt[0], far_pt[1])
        if f_prime == p_pt or f_prime == far_pt or self.seg_conflicts_strict(p_pt, f_prime, net_nm):
            return False
        f_on_net = _pt_on_same_net_adj(f_prime, adj)
        if not (f_on_net or not self.seg_conflicts_strict(far_pt, f_prime, net_nm)):
            return False
        self.remove_edge(adj, p_pt, k_pt)
        self.remove_edge(adj, k_pt, q_pt)
        self.remove_edge(adj, q_pt, far_pt)
        self.add_edge(adj, p_pt, f_prime, net_nm)
        if not f_on_net:
            self.add_edge(adj, far_pt, f_prime, net_nm)
        return True

    def collapse_pin_elbows(self) -> bool:
        """Pass 2: collapse pin-attached micro L-elbows & Z-doglegs (up to 2 sweeps per net)."""
        changed = False
        for net_nm, adj in self.net_adjs.items():
            for _iter in range(2):
                iter_changed = False
                net_pins = [p for p in self.all_pin_pts if p in adj and self.pin_coord_to_tnet.get(p) == net_nm]
                for p_pt in net_pins:
                    if p_pt not in adj:
                        continue
                    for k_pt in list(adj.get(p_pt, ())):
                        if k_pt not in adj or k_pt in self.all_pin_pts or k_pt in self.label_pts:
                            continue
                        k_nbrs = adj.get(k_pt, set())
                        if len(k_nbrs) != 2:
                            continue
                        len_pk = abs(k_pt[0] - p_pt[0]) + abs(k_pt[1] - p_pt[1])
                        ax_pk = _axis_of(k_pt, p_pt)
                        q_pt = next(o for o in k_nbrs if o != p_pt)
                        ax_kq = _axis_of(q_pt, k_pt)
                        if ax_kq == ax_pk:
                            continue
                        len_kq = abs(q_pt[0] - k_pt[0]) + abs(q_pt[1] - k_pt[1])
                        args = (adj, net_nm, p_pt, k_pt, q_pt, ax_pk, ax_kq, len_pk, len_kq)
                        if self._try_collapse_l_elbow(*args) or self._try_collapse_z_dogleg(*args):
                            iter_changed = True
                            changed = True
                            break
                if not iter_changed:
                    break
        return changed

    def _two_pin_body_span_clear(
        self,
        p0_new: Tuple[int, int],
        p1_new: Tuple[int, int],
        p0_old: Tuple[int, int],
        p1_old: Tuple[int, int],
    ) -> bool:
        """True if shifting a 2-pin body to (p0_new..p1_new) avoids ICs, other bodies, pins, labels, and wires."""
        x1, y1 = p0_new
        x2, y2 = p1_new
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return False
        old_lo_x, old_hi_x = min(p0_old[0], p1_old[0]), max(p0_old[0], p1_old[0])
        old_lo_y, old_hi_y = min(p0_old[1], p1_old[1]), max(p0_old[1], p1_old[1])
        if y1 == y2:
            lo, hi = min(x1, x2), max(x1, x2)
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if y1 == p0_old[1] and blo == old_lo_x and bhi == old_hi_x:
                    continue
                if lo <= bhi and hi >= blo:
                    return False
            for px in self.special_by_y.get(y1, ()):
                if lo < px < hi:
                    return False
            for flo, fhi, _fnet in self.fh_y.get(y1, ()):
                if lo < fhi and hi > flo:
                    return False
            return True
        if x1 == x2:
            lo, hi = min(y1, y2), max(y1, y2)
            for blo, bhi in self.v_bodies_by_x.get(x1, ()):
                if x1 == p0_old[0] and blo == old_lo_y and bhi == old_hi_y:
                    continue
                if lo <= bhi and hi >= blo:
                    return False
            for py in self.special_by_x.get(x1, ()):
                if lo < py < hi:
                    return False
            for flo, fhi, _fnet in self.fv_x.get(x1, ()):
                if lo < fhi and hi > flo:
                    return False
            return True
        return False

    def shift_two_pin_off_axis_bodies(
        self,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    ) -> bool:
        """
        Pass 3: Shift a 2-pin passive transversely by +-16u when one pin leaves via a
        1-step (16u) off-axis micro-elbow and the other pin either has a matching +-16u
        elbow, slides cleanly along a perpendicular rail, or is unconnected — strictly
        conflict-free and zero-dangling!
        """
        two_pin_types = _SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES
        changed = False
        for comp in self.components:
            if comp.custom_pins or comp.type not in two_pin_types:
                continue
            if (comp.annotations or {}).get("magnetic_group_id"):
                continue
            wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
            if len(wpins) != 2:
                continue
            pa = comp_pin_tnet.get(comp.id, {})
            pts = [(int(wpins[0]["x"]), int(wpins[0]["y"])), (int(wpins[1]["x"]), int(wpins[1]["y"]))]
            pnms = [str(wpins[0]["name"]), str(wpins[1]["name"])]
            if pts[0][0] == pts[1][0]:
                ax = "V"
            elif pts[0][1] == pts[1][1]:
                ax = "H"
            else:
                continue

            applied = False
            for i_lead in (0, 1):
                i_other = 1 - i_lead
                p0, p1 = pts[i_lead], pts[i_other]
                nm0, nm1 = pnms[i_lead], pnms[i_other]
                net0 = pa.get(nm0)
                if not net0 or net0 not in self.net_adjs:
                    continue
                if len(self.comp_by_pin.get(p0, ())) != 1 or p0 in self.label_pts:
                    continue
                if len(self.comp_by_pin.get(p1, ())) != 1 or p1 in self.label_pts:
                    continue
                adj0 = self.net_adjs[net0]
                nbrs0 = adj0.get(p0)
                if not nbrs0 or len(nbrs0) != 1:
                    continue
                k0 = next(iter(nbrs0))
                if _axis_of(k0, p0) == ax:
                    continue
                dx, dy = k0[0] - p0[0], k0[1] - p0[1]
                if abs(dx) + abs(dy) != 16:
                    continue
                # K0 must continue axially (genuinely a 1-step micro-elbow onto an axial wire)
                k0_nbrs = adj0.get(k0, set())
                if not any(_axis_of(nb, k0) == ax for nb in k0_nbrs if nb != p0):
                    continue
                if (
                    k0 in self.all_pin_pts
                    or k0 in self.label_pts
                    or _pt_in_ic_interior(k0[0], k0[1], self.ic_world_boxes)
                    or self.point_has_foreign_wire(k0, net0)
                ):
                    continue

                p1_new = (p1[0] + dx, p1[1] + dy)
                if (
                    p1_new in self.all_pin_pts
                    or p1_new in self.label_pts
                    or _pt_in_ic_interior(p1_new[0], p1_new[1], self.ic_world_boxes)
                ):
                    continue
                if not self._two_pin_body_span_clear(k0, p1_new, p0, p1):
                    continue

                net1 = pa.get(nm1)
                adj1 = self.net_adjs.get(net1) if net1 else None
                p1_mode = None
                p1_edge_nb: Optional[Tuple[int, int]] = None
                if not net1 or adj1 is None or p1 not in adj1:
                    if not self.point_has_foreign_wire(p1_new, net1 or f"__NC_{comp.id}_{nm1}"):
                        p1_mode = "unconnected"
                else:
                    if self.point_has_foreign_wire(p1_new, net1):
                        continue
                    nbrs1 = adj1.get(p1, set())
                    if len(nbrs1) == 1 and p1_new in nbrs1:
                        # Double micro-elbow: P1 also steps by the exact same (dx, dy) onto P1_new!
                        if len(adj1.get(p1_new, set())) >= 2:
                            p1_mode = "double_elbow"
                    elif nbrs1 and all(_axis_of(nb, p1) != ax for nb in nbrs1):
                        # P1 sits purely on a perpendicular rail; check if P1_new lies on an incident rail edge
                        for nb in nbrs1:
                            if ax == "V":
                                if nb[1] == p1[1] and min(p1[0], nb[0]) <= p1_new[0] <= max(p1[0], nb[0]) and p1_new != p1:
                                    p1_edge_nb = nb
                                    break
                            else:
                                if nb[0] == p1[0] and min(p1[1], nb[1]) <= p1_new[1] <= max(p1[1], nb[1]) and p1_new != p1:
                                    p1_edge_nb = nb
                                    break
                        if p1_edge_nb is not None:
                            if len(nbrs1) == 1:
                                p1_mode = "rail_trim"
                            elif len(nbrs1) == 2:
                                p1_mode = "rail_slide"

                if p1_mode is None:
                    continue

                # Commit the conflict-free +-16u transverse shift!
                self.remove_edge(adj0, p0, k0)
                if p1_mode == "double_elbow" and adj1 is not None:
                    self.remove_edge(adj1, p1, p1_new)
                elif p1_mode == "rail_trim" and adj1 is not None and p1_edge_nb is not None:
                    self.remove_edge(adj1, p1, p1_edge_nb)
                    if p1_new != p1_edge_nb:
                        self.add_edge(adj1, p1_new, p1_edge_nb, net1)  # type: ignore[arg-type]
                elif p1_mode == "rail_slide" and adj1 is not None and p1_edge_nb is not None:
                    if p1_new != p1_edge_nb:
                        self.remove_edge(adj1, p1, p1_edge_nb)
                        self.add_edge(adj1, p1, p1_new, net1)  # type: ignore[arg-type]
                        self.add_edge(adj1, p1_new, p1_edge_nb, net1)  # type: ignore[arg-type]

                # Update component position, pin maps, and body span index
                old_lo_x, old_hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
                old_lo_y, old_hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
                if ax == "H":
                    self.h_bodies_by_y[p0[1]] = [
                        b for b in self.h_bodies_by_y.get(p0[1], []) if b != (old_lo_x, old_hi_x)
                    ]
                    self.h_bodies_by_y[k0[1]].append((min(k0[0], p1_new[0]), max(k0[0], p1_new[0])))
                else:
                    self.v_bodies_by_x[p0[0]] = [
                        b for b in self.v_bodies_by_x.get(p0[0], []) if b != (old_lo_y, old_hi_y)
                    ]
                    self.v_bodies_by_x[k0[0]].append((min(k0[1], p1_new[1]), max(k0[1], p1_new[1])))
                if isinstance(self.two_pin_bodies, list):
                    for bi, (ba, bb) in enumerate(self.two_pin_bodies):
                        if (ba == p0 and bb == p1) or (ba == p1 and bb == p0):
                            self.two_pin_bodies[bi] = (k0, p1_new)
                            break

                comp.x = int(comp.x + dx)
                comp.y = int(comp.y + dy)
                for old_p, new_p, tn in ((p0, k0, net0), (p1, p1_new, net1)):
                    self.all_pin_pts.discard(old_p)
                    self.all_pin_pts.add(new_p)
                    self.comp_by_pin[old_p] = [c for c in self.comp_by_pin.get(old_p, []) if c is not comp]
                    self.comp_by_pin[new_p].append(comp)
                    if old_p in self.pin_out_axis:
                        self.pin_out_axis[new_p] = self.pin_out_axis.pop(old_p)
                    if old_p in self.pin_coord_to_tnet and not self.comp_by_pin[old_p]:
                        del self.pin_coord_to_tnet[old_p]
                    if tn:
                        self.pin_coord_to_tnet[new_p] = tn
                        if tn in tnet_to_pin_coords:
                            tnet_to_pin_coords[tn] = [new_p if p == old_p else p for p in tnet_to_pin_coords[tn]]
                    self.special_by_y[new_p[1]].append(new_p[0])
                    self.special_by_x[new_p[0]].append(new_p[1])

                self._build_foreign_index()
                changed = True
                applied = True
                break
            if applied:
                continue
        return changed

    def rebuild_wires(self) -> List[Tuple[int, int, int, int, str]]:
        """Maximal collinear wires per net, re-planarized at any newly created T-intersections."""
        rebuilt: List[Tuple[int, int, int, int, str]] = []
        for net_nm, adj in self.net_adjs.items():
            raw_segs = _reconstruct_maximal_wires(adj, net_nm)
            clean_adj, _ = _planarize_net_segments(
                [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in raw_segs],
                self.special_by_y,
                self.special_by_x,
                anchor_tol=0,
            )
            rebuilt.extend(_reconstruct_maximal_wires(clean_adj, net_nm))
        return rebuilt


def _straighten_pin_micro_elbows(
    accepted_wires: List[Tuple[int, int, int, int, str]],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    labels: List[NetLabelModel],
    ic_world_boxes: Sequence[Tuple[int, int, int, int]],
    two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    pin_coord_to_tnet: Dict[Tuple[int, int], str],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
) -> List[Tuple[int, int, int, int, str]]:
    """
    Post-projection topology-preserving micro-elbow straightener:
      1. ext_port corner-snap: an ext_port on a 16u/32u stub ending at a wire corner K
         moves onto K (with its net label), removing the stub.
      2. Pin-attached <=32u L-elbows and Z-doglegs meeting a perpendicular same-net wire
         collapse into a single straight wire when strictly conflict-free.
    Mutates `components`, `labels`, `pin_coord_to_tnet` and `tnet_to_pin_coords` in place.
    """
    if not accepted_wires or not components:
        return accepted_wires
    st = _ElbowStraightener(
        accepted_wires, components, labels, ic_world_boxes, two_pin_bodies, pin_coord_to_tnet
    )
    changed = st.snap_ext_ports_to_corners(comp_pin_tnet, tnet_to_pin_coords, labels)
    changed = st.collapse_pin_elbows() or changed
    if st.shift_two_pin_off_axis_bodies(comp_pin_tnet, tnet_to_pin_coords):
        changed = True
        st.collapse_pin_elbows()
    if not changed:
        return accepted_wires
    return st.rebuild_wires()


@dataclass
class _ProjectedPinIndex:
    """Grid-space pin lookups built once components are placed."""
    pin_coord_to_tnet: Dict[Tuple[int, int], str] = field(default_factory=dict)
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    pins_by_y: Dict[int, List[Tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))
    pins_by_x: Dict[int, List[Tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))
    pin_coord_to_side: Dict[Tuple[int, int], str] = field(default_factory=dict)
    custom_connected_pin_coords: Dict[Tuple[int, int], str] = field(default_factory=dict)
    outward_pin_coords: Set[Tuple[int, int]] = field(default_factory=set)
    pin_coord_counts: Dict[Tuple[int, int], int] = field(default_factory=lambda: defaultdict(int))
    two_pin_bodies: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)
    h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))


def _index_projected_pins(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> _ProjectedPinIndex:
    """Index world pins by coordinate / traced net / side and collect 2-pin body spans."""
    ix = _ProjectedPinIndex()
    for comp in components:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        has_custom = bool(comp.custom_pins)
        is_tr = comp.type in _TRANSISTOR_TYPES
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) == 2 or (comp.type in ("ind", "ind_tapped") and len(wpins) >= 2):
            p1_w = next((p for p in wpins if str(p.get("name")) == "1"), wpins[0])
            p2_w = next((p for p in wpins if str(p.get("name")) == "2"), wpins[1])
            px1, py1 = int(p1_w["x"]), int(p1_w["y"])
            px2, py2 = int(p2_w["x"]), int(p2_w["y"])
            ix.two_pin_bodies.append(((px1, py1), (px2, py2)))
            if py1 == py2:
                ix.h_bodies_by_y[py1].append((min(px1, px2), max(px1, px2)))
            elif px1 == px2:
                ix.v_bodies_by_x[px1].append((min(py1, py2), max(py1, py2)))

        tr_mx = sum(int(p["x"]) for p in wpins) / float(len(wpins)) if (is_tr and wpins) else 0.0
        tr_my = sum(int(p["y"]) for p in wpins) / float(len(wpins)) if (is_tr and wpins) else 0.0

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            pname = wp["name"]
            if wp.get("connected", True) is not False:
                ix.pin_coord_counts[pt] += 1
            if wp.get("side") in ("T", "B", "L", "R"):
                ix.pin_coord_to_side[pt] = str(wp["side"])
                if is_tr:
                    ix.outward_pin_coords.add(pt)
            elif is_tr:
                dx_p, dy_p = pt[0] - tr_mx, pt[1] - tr_my
                tr_side = ("R" if dx_p >= 0 else "L") if abs(dx_p) >= abs(dy_p) else ("B" if dy_p >= 0 else "T")
                ix.pin_coord_to_side.setdefault(pt, tr_side)
                ix.outward_pin_coords.add(pt)
            if pname in pin_assign:
                tn = pin_assign[pname]
                ix.pin_coord_to_tnet[pt] = tn
                ix.tnet_to_pin_coords[tn].append(pt)
                if has_custom and wp.get("connected", True) is not False:
                    ix.custom_connected_pin_coords[pt] = tn
            else:
                tn = ix.pin_coord_to_tnet.setdefault(pt, f"__NC_{comp.id}_{pname}")
            ix.pins_by_y[pt[1]].append((pt[0], tn))
            ix.pins_by_x[pt[0]].append((pt[1], tn))
    return ix


def _assign_component_pin_nets(
    trace: GraphTraceResult,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    tr_pins: Optional[Dict[int, Dict[str, str]]] = None,
) -> Dict[str, Dict[str, str]]:
    """Traced net per LTspice / custom pin name for every component (transistors: identity binding)."""
    comp_pin_tnet: Dict[str, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if tr_pins is not None and c_idx in tr_pins:
            comp_pin_tnet[comp.id] = dict(tr_pins[c_idx])
            continue
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        comp_pin_tnet[comp.id] = _assign_touches_to_world_pins(
            c_idx,
            el,
            comp,
            wpins,
            trace.comp_touches.get(c_idx, []),
            trace.net_to_comp_indices,
            phys_is_horiz=trace.two_pin_is_horiz.get(c_idx),
            traced_segments=trace.traced_segments,
        )
    return comp_pin_tnet


def _project_segments_onto_grid(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: List[IcObstacle],
    valid_proj_nets: Set[str],
) -> _GridWireIndex:
    """Project traced segments (longest first) onto the grid, clipped around IC boxes and 2-pin bodies."""
    wire_idx = _GridWireIndex(
        pins_by_y=pins.pins_by_y,
        pins_by_x=pins.pins_by_x,
        ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y,
        v_bodies_by_x=pins.v_bodies_by_x,
    )
    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        net_name = s.net_name
        if components and net_name not in valid_proj_nets:
            continue
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if gx1 == gx2 and gy1 == gy2:
            continue
        for icx1, icy1, icx2, icy2 in _clip_seg_outside_ic_boxes(gx1, gy1, gx2, gy2, ic_world_boxes):
            for cx1, cy1, cx2, cy2 in _clip_seg_outside_2pin_bodies(
                icx1, icy1, icx2, icy2, pins.h_bodies_by_y, pins.v_bodies_by_x
            ):
                if wire_idx.try_add(cx1, cy1, cx2, cy2, net_name):
                    continue
                # Retry with one or both ends pulled in by one grid step
                is_h = cy1 == cy2
                if is_h or cx1 == cx2:
                    lo, hi = (min(cx1, cx2), max(cx1, cx2)) if is_h else (min(cy1, cy2), max(cy1, cy2))
                    for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                        if hi - d_hi > lo + d_lo:
                            seg = (lo + d_lo, cy1, hi - d_hi, cy1) if is_h else (cx1, lo + d_lo, cx1, hi - d_hi)
                            if wire_idx.try_add(*seg, net_name):
                                break
    return wire_idx


class _LabelEmitter:
    """Deduplicating NetLabelModel factory (one label per (name, grid point))."""

    def __init__(self) -> None:
        self.labels: List[NetLabelModel] = []
        self.placed_keys: Set[Tuple[str, int, int]] = set()
        self.next_id = 1

    def add(self, name: str, x: int, y: int) -> Optional[str]:
        gx, gy = snap_to_grid(x), snap_to_grid(y)
        key = (name, gx, gy)
        if key in self.placed_keys:
            return None
        lid = f"lbl{self.next_id}"
        self.next_id += 1
        self.labels.append(NetLabelModel(id=lid, name=name, x=gx, y=gy))
        self.placed_keys.add(key)
        return lid

    def reset(self, labels: List[NetLabelModel]) -> None:
        """Adopt a new label list (ids keep counting up)."""
        self.labels = labels
        self.placed_keys = {(l.name, int(l.x), int(l.y)) for l in labels}


def _emit_ground_labels(
    trace: GraphTraceResult,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """GND "0" label per valid ground symbol, snapped onto a nearby ground wire end or pin."""
    gnd_wires = wire_idx.wires_by_net.get("0", [])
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
        if not wire_idx.point_on_wire(best_pt, "0"):
            best_d = 64.0
            for x1, y1, x2, y2 in gnd_wires:
                for pt in ((x1, y1), (x2, y2)):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
            if not wire_idx.point_on_wire(best_pt, "0"):
                for pt in pins.tnet_to_pin_coords.get("0", []):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
        if pins.pin_coord_to_tnet.get(best_pt, "0") == "0" and not wire_idx.point_has_foreign(best_pt, "0"):
            emitter.add("0", best_pt[0], best_pt[1])
        elif wire_idx.point_on_wire((gx, gy + 16), "0"):
            emitter.add("0", gx, gy + 16)


def _snap_flag_label_point(
    lx: int,
    ly: int,
    target_tnet: Optional[str],
    is_ext: bool,
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
) -> Tuple[int, int]:
    """Snap a flag label onto its net's nearest wire end (dangling ends preferred for ext ports) or pin."""
    cand_wires = wire_idx.wires_by_net.get(target_tnet, []) if target_tnet is not None else []
    best_pt = (lx, ly)
    if wire_idx.point_on_wire(best_pt, target_tnet):
        return best_pt
    ep_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for x1, y1, x2, y2 in cand_wires:
        ep_counts[(x1, y1)] += 1
        ep_counts[(x2, y2)] += 1
    max_snap = 96.0 if (is_ext or target_tnet in valid_proj_nets) else 64.0
    best_score = max_snap
    for x1, y1, x2, y2 in cand_wires:
        for pt in ((x1, y1), (x2, y2)):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d >= max_snap:
                continue
            sc = d - (14.0 if (is_ext and ep_counts[pt] == 1) else 0.0)
            if sc < best_score:
                best_score = sc
                best_pt = pt
    if best_pt == (lx, ly) and target_tnet is not None:
        for pt in pins.tnet_to_pin_coords.get(target_tnet, ()):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d < best_score:
                best_score = d
                best_pt = pt
    # External ports: extend the wire straight out to the flag position when possible
    if is_ext and best_pt != (lx, ly) and target_tnet is not None and not wire_idx.point_on_wire((lx, ly), target_tnet):
        if (lx == best_pt[0] or ly == best_pt[1]) and abs(lx - best_pt[0]) + abs(ly - best_pt[1]) <= 48:
            if wire_idx.try_add(best_pt[0], best_pt[1], lx, ly, target_tnet):
                best_pt = (lx, ly)
    return best_pt


def _emit_net_flag_labels(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """
    Labels for OCR net flags and external edge ports on component-anchored nets.
    External-port labels anchor onto matching wired `ext_port` pins.
    """
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    ext_port_pin_locs: List[Tuple[int, int, str]] = [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(all_net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if is_ext and ext_port_pin_locs:
            near_eps = [
                (math.hypot(ex - lx, ey - ly), ex, ey, enet)
                for ex, ey, enet in ext_port_pin_locs
                if (target_tnet is None or not enet or enet == target_tnet)
                and math.hypot(ex - lx, ey - ly) <= 64.0
            ]
            if near_eps:
                near_eps.sort(key=lambda it: it[0])
                lx, ly = near_eps[0][1], near_eps[0][2]
                if target_tnet is None and near_eps[0][3]:
                    target_tnet = near_eps[0][3]

        if components and (target_tnet is None or target_tnet not in valid_proj_nets):
            if (lx, ly) not in pin_coord_to_tnet or pin_coord_to_tnet[(lx, ly)].startswith("__NC_"):
                continue

        if not is_glob:
            if lname.upper() in used_non_global_flag_names:
                continue
            used_non_global_flag_names.add(lname.upper())

        best_pt = _snap_flag_label_point(lx, ly, target_tnet, is_ext, valid_proj_nets, wire_idx, pins)

        collides_foreign = (
            target_tnet is not None
            and (
                (best_pt in pin_coord_to_tnet and pin_coord_to_tnet[best_pt] != target_tnet)
                or wire_idx.point_has_foreign(best_pt, target_tnet)
            )
        )
        if collides_foreign:
            best_pt = (lx, ly)
            if wire_idx.point_on_wire(best_pt, None) or best_pt in pin_coord_to_tnet:
                continue

        lid = emitter.add(lname, best_pt[0], best_pt[1])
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


def _seam_anchor_points(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]],
) -> Set[Tuple[int, int]]:
    if seam_sch_bounds is None:
        return set()
    sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
    out: Set[Tuple[int, int]] = set()
    for x1, y1, x2, y2, _ in accepted_wires:
        for px, py in ((x1, y1), (x2, y2)):
            if (
                (sx_lo is not None and px <= sx_lo)
                or (sx_hi is not None and px >= sx_hi)
                or (sy_lo is not None and py <= sy_lo)
                or (sy_hi is not None and py >= sy_hi)
            ):
                out.add((px, py))
    return out


def _trim_and_enforce_connected(
    accepted_wires: List[Tuple[int, int, int, int, str]],
    labels: List[NetLabelModel],
    components: Sequence[ComponentModel],
    pins: _ProjectedPinIndex,
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """Trim overshoot stubs past junctions/corners, then enforce the component-anchored wire invariant."""
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    real_comp_pins: Set[Tuple[int, int]] = {
        pt for pt, tn in pin_coord_to_tnet.items() if not tn.startswith("__NC_")
    }
    seam_anchors = _seam_anchor_points(accepted_wires, seam_sch_bounds)
    protected_points: Set[Tuple[int, int]] = set(pin_coord_to_tnet.keys()) | {
        (int(lbl.x), int(lbl.y)) for lbl in labels
    } | seam_anchors
    accepted_wires = _trim_junction_overshoot_stubs(
        accepted_wires,
        protected_points,
        two_pin_bodies=pins.two_pin_bodies,
        pin_points=set(pin_coord_to_tnet.keys()),
    )
    seam_anchors = _seam_anchor_points(accepted_wires, seam_sch_bounds)
    return enforce_strictly_connected_wires(
        accepted_wires,
        comp_pin_points=real_comp_pins if components else set(),
        labels=labels,
        require_component_anchor=bool(components),
        extra_anchors=seam_anchors or None,
    )


def _drop_net_merging_labels(
    components: Sequence[ComponentModel],
    sch_wires: List[WireModel],
    sch_junctions: List[JunctionModel],
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> Dict[Tuple[int, int], str]:
    """
    Remove labels that short distinct traced nets together in the schematic topology.
    Returns the (possibly recomputed) point -> topology net map.
    """
    labels = emitter.labels
    point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, labels)
    topo_net_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pins.pin_coord_to_tnet.items():
        if not tn.startswith("__NC_"):
            t_net = point_to_net.get(pt)
            if t_net is not None:
                topo_net_to_tnets[t_net].add(tn)

    merged_topo_nets = {k for k, v in topo_net_to_tnets.items() if len(v) > 1}
    if merged_topo_nets:
        bad_lbl_ids = {
            l.id
            for l in labels
            if point_to_net.get((int(l.x), int(l.y))) in merged_topo_nets
            and pins.pin_coord_to_tnet.get((int(l.x), int(l.y))) not in (None, l.name)
        }
        if bad_lbl_ids:
            emitter.reset([l for l in labels if l.id not in bad_lbl_ids])
            point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, emitter.labels)
    return point_to_net


def _choose_emit_net_names(
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    labels: Sequence[NetLabelModel],
    point_to_net: Dict[Tuple[int, int], str],
) -> Tuple[Dict[str, str], int]:
    """
    Label name per traced net that needs one; auto/conflicting names become NETnnn.
    Returns (traced net -> emitted name, next NETnnn index).
    """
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
        conflict_lbl = bool(re.fullmatch(r"N\d{3,}", cand_name))
        if not conflict_lbl:
            my_topo_nets = {point_to_net.get(pt) for pt in pcoords}
            for l in labels:
                if l.name == cand_name and point_to_net.get((int(l.x), int(l.y))) not in my_topo_nets:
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
    return tnet_to_emit_name, safe_idx


def _label_split_net_clusters(
    tnet_to_emit_name: Dict[str, str],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    point_to_net: Dict[Tuple[int, int], str],
    emitter: _LabelEmitter,
) -> None:
    """Rejoin traced nets split across several topology clusters (and ground) with labels."""
    for tnet, emit_name in tnet_to_emit_name.items():
        pcoords = sorted(set(tnet_to_pin_coords[tnet]))
        if not pcoords:
            continue
        by_topo_cluster: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for pt in pcoords:
            by_topo_cluster[point_to_net.get(pt, f"__solo_{pt}")].append(pt)
        if emit_name == "0" or len(by_topo_cluster) > 1:
            for cluster_net, pts_in_c in by_topo_cluster.items():
                if emit_name == "0" and cluster_net == "0":
                    continue
                if cluster_net == emit_name and len(by_topo_cluster) == 1:
                    continue
                emitter.add(emit_name, pts_in_c[0][0], pts_in_c[0][1])


def _label_floating_custom_pins(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    tnet_to_emit_name: Dict[str, str],
    safe_idx: int,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Guarantee no connected custom IC / tapped-coil pin is left floating (labels pin + nearest wire end)."""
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
        return any(lo - 2 <= px_c <= hi + 2 for lo, hi in final_h_by_y.get(py_c, ())) or any(
            lo - 2 <= py_c <= hi + 2 for lo, hi in final_v_by_x.get(px_c, ())
        )

    labels = emitter.labels
    lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
    for pt, tnet in sorted(pins.custom_connected_pin_coords.items()):
        if _pt_on_final_wire(pt) or (pt in lbl_pts_now) or (pins.pin_coord_counts.get(pt, 0) > 1):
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
        if emitter.add(emit_name, pt[0], pt[1]) is not None:
            lbl_pts_now.add(pt)
        net_wire_pts = final_wires_by_net.get(tnet)
        if net_wire_pts:
            near_wpt = min(net_wire_pts, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
            if pins.pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                if emitter.add(emit_name, near_wpt[0], near_wpt[1]) is not None:
                    lbl_pts_now.add(near_wpt)


def _attach_extra_ind_spine_taps(
    trace: GraphTraceResult,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
) -> int:
    """
    Rare 5+ pin coil fallback (3+ middle taps beyond NN's 4-keypoint `(p0, p1, tap1, tap2)`
    capacity): when a 4-pin `ind` (already carrying `tap1` & `tap2`) has an additional traced
    wire terminating perpendicularly on its interior spine between `p0` and `p1` away from
    existing taps, attach it as `TAP3+` (with computed fractional `t` and local `"L"`/`"R"` side),
    rebuild `custom_pins`/`custom_bbox`, and bind its `PinTouch` before schematic projection.
    """
    from ..vintage_library import build_tapped_ind_custom_pins, transform_point, transform_side

    if not trace.traced_segments or not comp_elements:
        return 0

    attached_total = 0
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if el.comp_type != "ind" or comp.type != "ind":
            continue
        el_ann = el.annotations or {}
        existing_taps = list(el_ann.get("coil_taps") or [])
        if len(existing_taps) < 2:
            # 2-pin and 3-pin coils are already within NN's 4-kpt capacity; only fire for 5+ pin fallback
            continue

        rot = str(comp.rotation or el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        is_horiz = rot in ("R90", "R270")
        perp_orient = "V" if is_horiz else "H"

        bx, by, bw, bh = el.bbox
        coil_thick = float(max(6, bh if is_horiz else bw))
        coil_len = float(max(12, bw if is_horiz else bh))

        # Locate end leads p0 -> p1
        p0_port = next((p for p in (el.ports or ()) if str(p.get("name", "")).lower() in ("p0", "1") and "x" in p and "y" in p), None)
        p1_port = next((p for p in (el.ports or ()) if str(p.get("name", "")).lower() in ("p1", "2") and "x" in p and "y" in p), None)
        if p0_port is not None and p1_port is not None:
            p0 = (float(p0_port["x"]), float(p0_port["y"]))
            p1 = (float(p1_port["x"]), float(p1_port["y"]))
        else:
            ux_r, uy_r = transform_point(0, 1, rot)
            p0 = (el.cx - 0.5 * coil_len * ux_r, el.cy - 0.5 * coil_len * uy_r)
            p1 = (el.cx + 0.5 * coil_len * ux_r, el.cy + 0.5 * coil_len * uy_r)

        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        span = math.hypot(dx, dy)
        if span < 12.0:
            continue
        ux, uy = dx / span, dy / span
        bx_n, by_n = uy, -ux  # Canonical local "R" bulge normal across R0/R90/R180/R270

        # Nets already claimed by explicit keypoints on this coil
        touches = trace.comp_touches.get(c_idx, [])
        claimed_nets: Set[str] = {
            t.net_name for t in touches if t.from_keypoint and t.net_name
        }
        # Existing tap fractions & coordinates
        ex_tap_info: List[Tuple[float, str, float, float]] = []
        for et in existing_taps:
            et_t = float(et.get("t", et.get("tap_fraction", 0.5)))
            et_side = str(et.get("side", "R")).upper()
            et_x = float(et.get("x", p0[0] + et_t * dx))
            et_y = float(et.get("y", p0[1] + et_t * dy))
            ex_tap_info.append((et_t, et_side, et_x, et_y))

        wall_tol = max(12.0, 0.42 * coil_thick)
        min_seg_len = max(10.0, 0.30 * coil_thick)
        min_end_clear = max(8.0, 0.10 * span)

        # Gather all perpendicular segments approaching either side of the coil body
        approaches: List[Dict[str, Any]] = []
        for seg in trace.traced_segments:
            if seg.orient != perp_orient or not seg.net_name:
                continue
            if perp_orient == "H":
                seg_len = abs(seg.x2 - seg.x1)
                if seg_len < min_seg_len:
                    continue
                sy = 0.5 * (seg.y1 + seg.y2)
                if sy < by or sy > by + bh:
                    continue
                x_lo, x_hi = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
                # Skip single continuous pass-through wire crossing both sides
                if x_lo < bx - 4.0 and x_hi > bx + bw + 4.0:
                    continue
                if x_lo < bx - 4.0 and (bx - wall_tol) <= x_hi <= (bx + 0.70 * bw):
                    near_pt, far_pt = (x_hi, sy), (x_lo, sy)
                    wall_gap = max(0.0, bx - x_hi)
                elif x_hi > bx + bw + 4.0 and (bx + 0.30 * bw) <= x_lo <= (bx + bw + wall_tol):
                    near_pt, far_pt = (x_lo, sy), (x_hi, sy)
                    wall_gap = max(0.0, x_lo - (bx + bw))
                else:
                    continue
            else:
                seg_len = abs(seg.y2 - seg.y1)
                if seg_len < min_seg_len:
                    continue
                sx = 0.5 * (seg.x1 + seg.x2)
                if sx < bx or sx > bx + bw:
                    continue
                y_lo, y_hi = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
                if y_lo < by - 4.0 and y_hi > by + bh + 4.0:
                    continue
                if y_lo < by - 4.0 and (by - wall_tol) <= y_hi <= (by + 0.70 * bh):
                    near_pt, far_pt = (sx, y_hi), (sx, y_lo)
                    wall_gap = max(0.0, by - y_hi)
                elif y_hi > by + bh + 4.0 and (by + 0.30 * bh) <= y_lo <= (by + bh + wall_tol):
                    near_pt, far_pt = (sx, y_lo), (sx, y_hi)
                    wall_gap = max(0.0, y_lo - (by + bh))
                else:
                    continue

            t_raw = ((near_pt[0] - p0[0]) * ux + (near_pt[1] - p0[1]) * uy) / span
            if not (0.12 <= t_raw <= 0.88):
                continue
            if (
                math.hypot(near_pt[0] - p0[0], near_pt[1] - p0[1]) < min_end_clear
                or math.hypot(near_pt[0] - p1[0], near_pt[1] - p1[1]) < min_end_clear
            ):
                continue
            out_x, out_y = far_pt[0] - near_pt[0], far_pt[1] - near_pt[1]
            local_side = "R" if (out_x * bx_n + out_y * by_n) > 0.0 else "L"
            approaches.append({
                "seg": seg,
                "net_name": seg.net_name,
                "near_pt": near_pt,
                "t_raw": t_raw,
                "t": max(0.10, min(0.90, t_raw)),
                "local_side": local_side,
                "world_side": transform_side(local_side, rot),
                "wall_gap": wall_gap,
                "seg_len": seg_len,
            })

        if not approaches:
            continue

        # Filter out pass-through wires split across the body mask (same net exiting both sides at same t)
        new_cands: List[Dict[str, Any]] = []
        seen_nets: Set[str] = set(claimed_nets)
        for cand in sorted(approaches, key=lambda a: (a["wall_gap"], -a["seg_len"])):
            net_nm = cand["net_name"]
            if net_nm in seen_nets:
                continue
            is_pass_through = any(
                other is not cand
                and other["net_name"] == net_nm
                and other["local_side"] != cand["local_side"]
                and abs(other["t_raw"] - cand["t_raw"]) <= 0.07
                for other in approaches
            )
            if is_pass_through:
                continue
            # Ensure clear separation from every existing tap
            nx, ny = cand["near_pt"]
            too_close = False
            for et_t, et_side, et_x, et_y in ex_tap_info:
                if et_side == cand["local_side"] and abs(cand["t_raw"] - et_t) < 0.08:
                    too_close = True
                    break
                if math.hypot(nx - et_x, ny - et_y) < min_end_clear:
                    too_close = True
                    break
            if too_close:
                continue
            seen_nets.add(net_nm)
            ex_tap_info.append((cand["t_raw"], cand["local_side"], nx, ny))
            new_cands.append(cand)
            if len(existing_taps) + len(new_cands) >= 4:
                break

        if not new_cands:
            continue

        # Merge existing taps + new spine taps in monotonic axial order p0 -> p1
        combined: List[Dict[str, Any]] = []
        for idx_e, et in enumerate(existing_taps):
            entry = dict(et)
            entry["_orig_name"] = str(et.get("name") or f"tap{idx_e + 1}")
            entry["_is_new"] = False
            combined.append(entry)
        for cand in new_cands:
            nx, ny = cand["near_pt"]
            combined.append({
                "name": "",
                "t": round(float(cand["t"]), 3),
                "side": cand["local_side"],
                "world_side": cand["world_side"],
                "x": round(float(nx), 1),
                "y": round(float(ny), 1),
                "conf": 0.85,
                "source": "spine_wire_fallback",
                "_orig_name": None,
                "_is_new": True,
                "_net_name": cand["net_name"],
            })

        combined.sort(key=lambda item: float(item.get("t", 0.5)))

        # Build rename map for any existing taps whose axial index shifted
        rename_map: Dict[str, str] = {}
        final_taps: List[Dict[str, Any]] = []
        for idx_f, item in enumerate(combined):
            new_name = f"tap{idx_f + 1}"
            orig_nm = item.get("_orig_name")
            if orig_nm and orig_nm != new_name:
                rename_map[orig_nm] = new_name
            item["name"] = new_name
            final_taps.append({
                k: v for k, v in item.items() if not k.startswith("_")
            })

        # Update existing tap port names & append new spine-fallback port(s)
        new_ports: List[Dict[str, Any]] = []
        for p in (el.ports or ()):
            p_copy = dict(p)
            pn = str(p_copy.get("name", ""))
            if pn in rename_map:
                p_copy["name"] = rename_map[pn]
            new_ports.append(p_copy)
        for item in combined:
            if item.get("_is_new"):
                new_ports.append({
                    "name": item["name"],
                    "x": item["x"],
                    "y": item["y"],
                    "conf": item["conf"],
                    "side": item["world_side"],
                    "lead_exit_dir": item["world_side"],
                    "local_side": item["side"],
                    "tap_fraction": item["t"],
                    "is_middle_tap": True,
                    "source": "spine_wire_fallback",
                })
        el.ports = new_ports

        # Sync existing PinTouches & add new PinTouch(es) for spine-fallback tap(s)
        if rename_map:
            for t_obj in touches:
                if t_obj.port_name in rename_map:
                    t_obj.port_name = rename_map[t_obj.port_name]
        for item in combined:
            if item.get("_is_new"):
                net_nm = str(item["_net_name"])
                touches.append(
                    PinTouch(
                        x=float(item["x"]),
                        y=float(item["y"]),
                        net_name=net_nm,
                        port_name=str(item["name"]),
                        side=str(item["world_side"]),
                        dist=0,
                        from_keypoint=True,
                    )
                )
                trace.net_to_comp_indices.setdefault(net_nm, set()).add(c_idx)
        trace.comp_touches[c_idx] = touches

        # Update annotations & rebuild custom_pins / custom_bbox for 5+ pin rendering & SPICE
        cpins, cbbox = build_tapped_ind_custom_pins(final_taps)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        if comp.annotations is None:
            comp.annotations = {}
        for tgt_ann in (el.annotations, comp.annotations, el.vector_evidence):
            if tgt_ann is not None:
                tgt_ann["is_tapped_coil"] = True
                tgt_ann["has_center_tap"] = True
                tgt_ann["coil_taps"] = [dict(t) for t in final_taps]

        attached_total += len(new_cands)

    return attached_total


attach_extra_ind_spine_taps = _attach_extra_ind_spine_taps


def project_trace_to_schematic_grid(
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
    components: List[ComponentModel],
    net_flags: List[Dict[str, Any]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[WireModel], List[JunctionModel], List[NetLabelModel]]:
    """
    Unified spatially-indexed O(N) projection of a traced (or stitched multi-tile)
    `GraphTraceResult` onto the LTspice 16-unit schematic grid with strict zero-false-short,
    zero-2pin-crossover, chirality-matched transistor placement, and zero-grid-split guarantees.
    """
    # 0. Grid-aligned IC geometry, 5+ pin coil spine tap fallback, 2-pin axes & transistor chirality
    for el, comp in zip(comp_elements, components):
        if not comp.custom_pins:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch)
    _attach_extra_ind_spine_taps(trace, comp_elements, components)
    tr_pins = _align_component_orientations_to_trace(trace, comp_elements, components)

    # 1. Traced nets per pin, wire-track-first placement, pin collision resolution
    comp_pin_tnet = _assign_component_pin_nets(trace, comp_elements, components, tr_pins)
    seg_grid_map = _build_snapped_wire_tracks(trace.traced_segments, px_to_sch)
    _align_components_to_wire_tracks(trace, comp_elements, components, comp_pin_tnet, seg_grid_map, px_to_sch)
    _resolve_grid_pin_collisions(components, comp_pin_tnet)
    pins = _index_projected_pins(components, comp_pin_tnet)
    valid_proj_nets: Set[str] = set(pins.tnet_to_pin_coords.keys())
    if seam_sch_bounds is not None:
        sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
        net_sides: Dict[str, Set[str]] = defaultdict(set)
        for s in trace.traced_segments:
            if s.net_name in valid_proj_nets:
                continue
            gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
            for px, py in ((gx1, gy1), (gx2, gy2)):
                if sx_lo is not None and px <= sx_lo:
                    net_sides[s.net_name].add("L")
                if sx_hi is not None and px >= sx_hi:
                    net_sides[s.net_name].add("R")
                if sy_lo is not None and py <= sy_lo:
                    net_sides[s.net_name].add("T")
                if sy_hi is not None and py >= sy_hi:
                    net_sides[s.net_name].add("B")
        for net_nm, sides in net_sides.items():
            if len(sides) >= 2:
                valid_proj_nets.add(net_nm)

    # 2. Project wires, then connect pins and heal grid-quantization splits
    ic_world_boxes = _get_ic_world_boxes(components)
    wire_idx = _project_segments_onto_grid(
        trace, components, seg_grid_map, px_to_sch, pins, ic_world_boxes, valid_proj_nets
    )
    _reconnect_projected_net_wires(
        wires_by_net=wire_idx.wires_by_net,
        tnet_to_pin_coords=pins.tnet_to_pin_coords,
        pin_coord_to_side=pins.pin_coord_to_side,
        custom_connected_pin_coords=pins.custom_connected_pin_coords,
        conflicts_fn=wire_idx.conflicts,
        try_add_fn=wire_idx.try_add,
        outward_pin_coords=pins.outward_pin_coords,
    )

    # 3. Ground / net-flag / external-port labels (before pruning)
    all_net_flags = list(net_flags) + list(getattr(trace, "promoted_boundary_flags", ()) or ())
    emitter = _LabelEmitter()
    if (not components) or ("0" in valid_proj_nets):
        _emit_ground_labels(trace, px_to_sch, wire_idx, pins, emitter)
    _emit_net_flag_labels(
        trace, components, all_net_flags, comp_pin_tnet, ocr_tokens, px_to_sch,
        valid_proj_nets, wire_idx, pins, emitter,
    )

    # 4. Trim / enforce connectivity, straighten micro-elbows, then trim / enforce again
    accepted_wires, labels = _trim_and_enforce_connected(
        wire_idx.accepted_wires, emitter.labels, components, pins, seam_sch_bounds=seam_sch_bounds
    )
    accepted_wires = _straighten_pin_micro_elbows(
        accepted_wires,
        components=components,
        comp_pin_tnet=comp_pin_tnet,
        labels=labels,
        ic_world_boxes=ic_world_boxes,
        two_pin_bodies=pins.two_pin_bodies,
        pin_coord_to_tnet=pins.pin_coord_to_tnet,
        tnet_to_pin_coords=pins.tnet_to_pin_coords,
    )
    accepted_wires, labels = _trim_and_enforce_connected(
        accepted_wires, labels, components, pins, seam_sch_bounds=seam_sch_bounds
    )
    emitter.reset(labels)
    sch_wires = [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted_wires, start=1)
    ]
    sch_junctions = _emit_clean_same_net_junctions(accepted_wires, pins.pin_coord_to_tnet)

    # 5. Topology verification: drop shorting labels, rejoin split nets, label floating custom pins
    point_to_net = _drop_net_merging_labels(components, sch_wires, sch_junctions, pins, emitter)
    tnet_to_emit_name, safe_idx = _choose_emit_net_names(pins.tnet_to_pin_coords, emitter.labels, point_to_net)
    _label_split_net_clusters(tnet_to_emit_name, pins.tnet_to_pin_coords, point_to_net, emitter)
    if pins.custom_connected_pin_coords:
        _label_floating_custom_pins(accepted_wires, tnet_to_emit_name, safe_idx, pins, emitter)

    return sch_wires, sch_junctions, emitter.labels
