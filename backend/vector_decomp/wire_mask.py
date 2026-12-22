"""
Raster wire-mask preparation, cropped component body masking, orthogonal H/V run
extraction, collinear wire merging, and 4-way HxV crossing vs junction classification.

Core dataclasses (`TraceSegment`, `TracedJunction`, `TracedCrossing`, `PinTouch`,
`GraphTraceResult`) also live here as the DAG base shared across `pin_tracer`,
`grid_layout`, `magnetic_grouping`, and `graph_tracer`.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.color import chromatic_mask
from ..common.geometry import UnionFind
from ..common.scale import param as _sp, px as _spx
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import detect_dotted_dashed_outlines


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


class _IntUnionFind(UnionFind[int]):
    """Deterministic int Union-Find attaching larger roots under smaller roots."""

    def __init__(self) -> None:
        super().__init__(prefer_min=True)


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

def _vg_border_tracks(vg: VectorGraph) -> List[Tuple[str, float, float, float]]:
    """Convert VectorGraph ``border_segments`` into ``(orient, coord, start, end)`` tracks."""
    tracks: List[Tuple[str, float, float, float]] = []
    for bs in getattr(vg, "border_segments", []) or []:
        if bs.orient == "H":
            tracks.append(("H", 0.5 * (bs.y1 + bs.y2), min(bs.x1, bs.x2), max(bs.x1, bs.x2)))
        elif bs.orient == "V":
            tracks.append(("V", 0.5 * (bs.x1 + bs.x2), min(bs.y1, bs.y2), max(bs.y1, bs.y2)))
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


class _CroppedMask:
    """Compact bbox-cropped uint8 mask supporting full-image ``(H, W)`` slicing & numpy ops.

    Stores only the ``(y1 - y0, x1 - x0)`` crop instead of a full ``(H, W)`` image,
    slashing ``el_masks`` peak RAM from ``O(N * H * W)`` to ``O(sum(bbox_area))``
    while keeping pixel-exact ``.shape``, slicing ``m[y0:y1, x0:x1]``, pixel lookup
    ``m[y, x]``, ``np.count_nonzero(m)``, and ``np.any(m)``.
    """

    __slots__ = ("h", "w", "x0", "y0", "x1", "y1", "crop")

    def __init__(self, h: int, w: int, x0: int, y0: int, crop: np.ndarray) -> None:
        self.h = int(h)
        self.w = int(w)
        if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
            self.x0 = 0
            self.y0 = 0
            self.x1 = 0
            self.y1 = 0
            self.crop = np.empty((0, 0), dtype=np.uint8)
        else:
            ch, cw = crop.shape[:2]
            self.x0 = int(x0)
            self.y0 = int(y0)
            self.x1 = int(x0) + int(cw)
            self.y1 = int(y0) + int(ch)
            self.crop = crop if crop.dtype == np.uint8 else crop.astype(np.uint8, copy=False)

    @classmethod
    def empty(cls, h: int, w: int) -> "_CroppedMask":
        return cls(h, w, 0, 0, np.empty((0, 0), dtype=np.uint8))

    @classmethod
    def from_rect(cls, h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> "_CroppedMask":
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(int(w), int(x1)), min(int(h), int(y1))
        if cx1 <= cx0 or cy1 <= cy0:
            return cls.empty(h, w)
        return cls(h, w, cx0, cy0, np.full((cy1 - cy0, cx1 - cx0), 255, dtype=np.uint8))

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.h, self.w)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @property
    def size(self) -> int:
        return self.h * self.w

    @property
    def nbytes(self) -> int:
        return int(self.crop.nbytes)

    def stamp_or(self, dst: np.ndarray) -> None:
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1] = cv2.bitwise_or(
                dst[self.y0 : self.y1, self.x0 : self.x1], self.crop
            )

    def stamp_value(self, dst: np.ndarray, value: int) -> None:
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1][self.crop > 0] = value

    def to_dense(self) -> np.ndarray:
        out = np.zeros((self.h, self.w), dtype=np.uint8)
        if self.crop.size:
            out[self.y0 : self.y1, self.x0 : self.x1] = self.crop
        return out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self.to_dense()
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        if func is np.count_nonzero and len(args) >= 1 and args[0] is self:
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            keepdims = args[2] if len(args) > 2 else kwargs.get("keepdims", False)
            if axis is None and not keepdims:
                return int(np.count_nonzero(self.crop))
        if func is np.any and len(args) >= 1 and args[0] is self:
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            out = kwargs.get("out", None)
            keepdims = kwargs.get("keepdims", False)
            where = kwargs.get("where", True)
            if axis is None and out is None and not keepdims and where is True:
                return bool(np.any(self.crop))
        return NotImplemented

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, tuple) and len(key) == 2:
            ky, kx = key
            if isinstance(ky, (int, np.integer)) and isinstance(kx, (int, np.integer)):
                yi = int(ky) + self.h if int(ky) < 0 else int(ky)
                xi = int(kx) + self.w if int(kx) < 0 else int(kx)
                if not (0 <= yi < self.h and 0 <= xi < self.w):
                    raise IndexError(f"index ({ky}, {kx}) out of bounds for shape {(self.h, self.w)}")
                if self.y0 <= yi < self.y1 and self.x0 <= xi < self.x1:
                    return self.crop[yi - self.y0, xi - self.x0]
                return np.uint8(0)
            if isinstance(ky, slice) and isinstance(kx, slice):
                ry0, ry1, sy = ky.indices(self.h)
                rx0, rx1, sx = kx.indices(self.w)
                if sy == 1 and sx == 1:
                    oh = max(0, ry1 - ry0)
                    ow = max(0, rx1 - rx0)
                    out = np.zeros((oh, ow), dtype=np.uint8)
                    if self.crop.size and oh > 0 and ow > 0:
                        iy0 = max(ry0, self.y0)
                        iy1 = min(ry1, self.y1)
                        ix0 = max(rx0, self.x0)
                        ix1 = min(rx1, self.x1)
                        if iy1 > iy0 and ix1 > ix0:
                            out[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = self.crop[
                                iy0 - self.y0 : iy1 - self.y0, ix0 - self.x0 : ix1 - self.x0
                            ]
                    return out
        return self.to_dense()[key]


_MaskLike = Any


def _ic_pin_badges_bounds(el: DetectedElement, h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    """Return clipped ``(x0, y0, x1, y1)`` covering all circled IC pin badges, or ``None``."""
    bx0, by0, bx1, by1 = w, h, 0, 0
    found = False
    for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
        br = float(pin_d.get("badge_radius", 0.0) or 0.0)
        if br > 0.0 and "x" in pin_d and "y" in pin_d:
            cx_b = int(round(float(pin_d["x"])))
            cy_b = int(round(float(pin_d["y"])))
            rad_b = int(round(br + 2.0))
            bx0 = min(bx0, max(0, cx_b - rad_b - 1))
            by0 = min(by0, max(0, cy_b - rad_b - 1))
            bx1 = max(bx1, min(w, cx_b + rad_b + 2))
            by1 = max(by1, min(h, cy_b + rad_b + 2))
            found = True
    if not found or bx1 <= bx0 or by1 <= by0:
        return None
    return (bx0, by0, bx1, by1)


def _paint_ic_pin_badges(m: np.ndarray, el: DetectedElement, *, x_off: int = 0, y_off: int = 0) -> None:
    """Mask circled pin badges ``(x, y, badge_radius)`` so touching badge outlines never short pins."""
    for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
        br = float(pin_d.get("badge_radius", 0.0) or 0.0)
        if br > 0.0 and "x" in pin_d and "y" in pin_d:
            cv2.circle(
                m,
                (int(round(float(pin_d["x"]))) - x_off, int(round(float(pin_d["y"]))) - y_off),
                int(round(br + 2.0)),
                255,
                -1,
            )


def _triangle_body_polygon(el: DetectedElement) -> np.ndarray:
    """Op-amp triangle: annotated vertices, else bbox triangle by rotation."""
    bx, by, bw, bh = el.bbox
    tri_verts_ann = (el.annotations or {}).get("tri_vertices")
    if isinstance(tri_verts_ann, (list, tuple)) and len(tri_verts_ann) == 3:
        return np.round(np.asarray(tri_verts_ann, dtype=np.float32)).astype(np.int32)
    rot = (el.rotation or "R0").upper()
    if rot == "R180":
        return np.array([[bx + bw, by], [bx + bw, by + bh], [bx, int(round(el.cy))]], dtype=np.int32)
    if rot == "R90":
        return np.array([[bx, by], [bx + bw, by], [int(round(el.cx)), by + bh]], dtype=np.int32)
    if rot == "R270":
        return np.array([[bx, by + bh], [bx + bw, by + bh], [int(round(el.cx)), by]], dtype=np.int32)
    return np.array([[bx, by], [bx, by + bh], [bx + bw, int(round(el.cy))]], dtype=np.int32)


def _paint_triangle_body(h: int, w: int, el: DetectedElement, stroke_w: float) -> _CroppedMask:
    """Filled op-amp triangle, dilated past thick borders, plus circled pin badges."""
    pts = _triangle_body_polygon(el)
    # Clear thick triangle borders completely so no sliver can short IN+ to IN-
    dk = max(7, int(math.ceil(stroke_w * 3.2)) | 1)
    dk = min(13, dk | 1)
    dil_pad = dk // 2 + 1
    x0 = max(0, int(np.min(pts[:, 0])) - dil_pad)
    y0 = max(0, int(np.min(pts[:, 1])) - dil_pad)
    x1 = min(w, int(np.max(pts[:, 0])) + dil_pad + 1)
    y1 = min(h, int(np.max(pts[:, 1])) + dil_pad + 1)
    badge_bb = _ic_pin_badges_bounds(el, h, w)
    if badge_bb is not None:
        x0 = min(x0, badge_bb[0])
        y0 = min(y0, badge_bb[1])
        x1 = max(x1, badge_bb[2])
        y1 = max(y1, badge_bb[3])
    if x1 <= x0 or y1 <= y0:
        return _CroppedMask.empty(h, w)
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(crop, pts - np.array([[x0, y0]], dtype=np.int32), 255)
    crop = cv2.dilate(crop, np.ones((dk, dk), dtype=np.uint8))
    _paint_ic_pin_badges(crop, el, x_off=x0, y_off=y0)
    return _CroppedMask(h, w, x0, y0, crop)


def _paint_round_body(
    h: int, w: int, el: DetectedElement, pad_stroke: int
) -> _CroppedMask:
    """Transistors and voltage/current sources: inscribed ellipse, circle, or bbox."""
    bx, by, bw, bh = el.bbox
    ctype = el.comp_type
    circled = bool((el.vector_evidence or {}).get("circled", False))
    is_tr = ctype in _TRANSISTOR_TYPES
    edge_clipped = (
        is_tr
        and (bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2))
    )
    if edge_clipped:
        # Tile-edge-clipped transistor: cover the visible bbox so half-circles never
        # leak fake arc segments, leaving external leads intact.
        return _CroppedMask.from_rect(h, w, bx, by, bx + max(2, bw) + 1, by + max(2, bh) + 1)
    if is_tr and (circled or (min(bw, bh) >= 24 and abs(bw - bh) <= max(16, int(0.35 * max(bw, bh))))):
        # Tight inscribed ellipse covers the round body without choking exiting leads
        cx_i, cy_i = int(round(el.cx)), int(round(el.cy))
        rx = max(2, int(round(0.5 * bw)) + 2)
        ry = max(2, int(round(0.5 * bh)) + 2)
        x0, y0 = max(0, cx_i - rx - 1), max(0, cy_i - ry - 1)
        x1, y1 = min(w, cx_i + rx + 2), min(h, cy_i + ry + 2)
        if x1 <= x0 or y1 <= y0:
            return _CroppedMask.empty(h, w)
        crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.ellipse(crop, (cx_i - x0, cy_i - y0), (rx, ry), 0, 0, 360, 255, -1)
        return _CroppedMask(h, w, x0, y0, crop)
    if circled and min(bw, bh) >= 20:
        cx_i, cy_i = int(round(el.cx)), int(round(el.cy))
        rad = int(math.ceil(0.5 * min(bw, bh))) + pad_stroke + 1
        x0, y0 = max(0, cx_i - rad - 1), max(0, cy_i - rad - 1)
        x1, y1 = min(w, cx_i + rad + 2), min(h, cy_i + rad + 2)
        if x1 <= x0 or y1 <= y0:
            return _CroppedMask.empty(h, w)
        crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(crop, (cx_i - x0, cy_i - y0), rad, 255, -1)
        return _CroppedMask(h, w, x0, y0, crop)
    return _CroppedMask.from_rect(h, w, bx, by, bx + max(2, bw), by + max(2, bh))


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
    el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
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
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_axial_body(
    el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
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
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _is_3pin_crystal(el: DetectedElement) -> bool:
    return (
        int((el.annotations or {}).get("crystal_terminals", 0) or 0) == 3
        or any(str(p.get("name", "")).strip().lower() in ("gnd", "3") for p in (el.ports or ()))
    )


def _paint_crystal_body(
    h: int, w: int, el: DetectedElement, is_horiz: Optional[bool], pad_stroke: int
) -> _CroppedMask:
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
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_ic_box_body(
    el: DetectedElement, solid_bin: np.ndarray, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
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
    badge_bb = _ic_pin_badges_bounds(el, h, w)
    if badge_bb is None:
        return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)
    cx0 = min(x0, badge_bb[0])
    cy0 = min(y0, badge_bb[1])
    cx1 = max(x1, badge_bb[2])
    cy1 = max(y1, badge_bb[3])
    if cx1 <= cx0 or cy1 <= cy0:
        return _CroppedMask.empty(h, w)
    crop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        crop[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = 255
    _paint_ic_pin_badges(crop, el, x_off=cx0, y_off=cy0)
    return _CroppedMask(h, w, cx0, cy0, crop)


def _build_component_body_masks(
    h: int,
    w: int,
    comp_elements: List[DetectedElement],
    valid_gnds: List[DetectedElement],
    vg: VectorGraph,
    solid_bin: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, List[_CroppedMask], Dict[int, bool]]:
    """
    Build the union component-body exclusion mask ``comp_body_mask``, compact per-component
    cropped masks ``el_masks``, and 2-terminal lead orientation map ``two_pin_is_horiz``.

    - Capacitor / electrolytic plates are fully covered so plates never become fake wires.
    - Op-amp triangles use a stroke-aware dilation so thick edges never bridge pins.
    - DIP IC outlines are fully covered so box frames never short pins.
    - ext_port bodies stay empty so wires through the terminal post are never severed.
    """
    comp_body_mask = np.zeros((h, w), dtype=np.uint8)
    el_masks: List[_CroppedMask] = []
    two_pin_is_horiz: Dict[int, bool] = {}
    pad_stroke = max(2, int(round(stroke_w * 0.65)))

    for idx, el in enumerate(comp_elements):
        bx, by, bw, bh = el.bbox
        ctype = el.comp_type
        if ctype in ("opamp", "opamp2") or (
            ctype == "ic" and str((el.annotations or {}).get("ic_shape") or "").lower() == "triangle"
        ):
            m = _paint_triangle_body(h, w, el, stroke_w)
        elif ctype in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "voltage", "current"):
            m = _paint_round_body(h, w, el, pad_stroke)
        elif ctype in ("cap", "varcap", "polcap"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            two_pin_is_horiz[idx] = is_horiz
            m = _paint_capacitor_body(el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype in ("res", "varres", "ind", "ind_tapped", "diode", "zener"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            if ctype != "varres" and not _is_tapped_coil(el):
                two_pin_is_horiz[idx] = is_horiz
            m = _paint_axial_body(el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype == "crystal":
            crystal_horiz: Optional[bool] = None
            if not _is_3pin_crystal(el):
                crystal_horiz = _infer_2pin_is_horiz(el, solid_bin)
                two_pin_is_horiz[idx] = crystal_horiz
            m = _paint_crystal_body(h, w, el, crystal_horiz, pad_stroke)
        elif ctype == "antenna":
            m = _CroppedMask.from_rect(h, w, bx - 1, by - 1, bx + bw + 1, by + max(1, bh - 4))
        elif ctype == "ic":
            m = _paint_ic_box_body(el, solid_bin, stroke_w, pad_stroke)
        else:
            m = _CroppedMask.empty(h, w)
        el_masks.append(m)
        m.stamp_or(comp_body_mask)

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
    yolo_juncs: Sequence[Tuple[float, float, float]],
    yolo_crossings: Sequence[Tuple[float, float, float]],
) -> Tuple[bool, str]:
    """
    Decide whether a verified 4-arm '+' intersection is a TRUE JUNCTION or an
    INSULATED CROSSING by fusing:
      1. Analytical Euclidean distance-transform inscribed-circle excess over a bare cross
         (R_bare = sqrt(h_eff^2 + v_eff^2)), centered accurately on the local DT peak (px, py).
      2. Re-centered 4-armpit diagonal ink fill check strictly outside the bare cross rectangle.
      3. YOLOv11n-pose junction & crossing confidences.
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

    # 3. Moderate image dot corroborated by YOLO junction
    mod_dt_thr = max(0.85, 0.28 * stroke_w)
    if dt_excess >= mod_dt_thr and armpit_hits >= 2 and has_solid_armpit_support:
        if j_conf >= 0.30 and not (c_conf > j_conf + 0.25):
            return True, "dot_yolo"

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
                            dot_bin, d_px, d_py, d_rp, d_ht, d_hb, d_vl, d_vr, stroke_w, y_juncs, y_cross
                        )
                    else:
                        is_junc, src_tag = _classify_4way_intersection(
                            solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, y_juncs, y_cross
                        )
                else:
                    is_junc, src_tag = _classify_4way_intersection(
                        solid_bin, px, py, r_peak, h_top, h_bot, v_left, v_right, stroke_w, y_juncs, y_cross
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


def _build_wire_only_mask(
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    gnd_seed_mask: np.ndarray,
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    stroke_w: float,
) -> np.ndarray:
    """Ink mask with component bodies, dotted outlines, bezels and text remnants removed."""
    wire_only_bin = solid_bin.copy()
    wire_only_bin[comp_body_mask > 0] = 0
    if dotted_mask is not None and dotted_mask.shape == wire_only_bin.shape:
        wire_only_bin[dotted_mask > 0] = 0
    _strip_bezel_frames(wire_only_bin, stroke_w)
    return _strip_floating_text_remnants(
        wire_only_bin, comp_body_mask, gnd_seed_mask, ocr_tokens, stroke_w
    )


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
    el_masks: List[_CroppedMask]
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
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    dotted_counts: Optional[Dict[str, int]] = None,
    detect_dotted_fn: Optional[Callable[..., Any]] = None,
) -> _TraceMasks:
    """Solid ink, dot-ink, borders, component bodies, dotted outlines, ground seeds and wire-only ink."""
    h, w = no_text_bin.shape[:2]
    solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)
    dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    comp_elements = [el for el in elements if el.comp_type != "gnd"]
    raw_gnds = [el for el in elements if el.comp_type == "gnd"]
    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_bin, comp_elements)]

    comp_body_mask, el_masks, two_pin_is_horiz = _build_component_body_masks(
        h, w, comp_elements, valid_gnds, vg, solid_bin, stroke_w
    )
    vg_tracks = _vg_border_tracks(vg)
    if dotted_tracks is not None:
        # Reuse Layer 1's dotted/dashed detection directly instead of re-running it per tile.
        border_tracks: List[Tuple[str, float, float, float]] = list(dotted_tracks)
        for t in vg_tracks:
            if t not in border_tracks:
                border_tracks.append(t)
        resolved_dotted_mask: Optional[np.ndarray] = (
            dotted_mask
            if (dotted_mask is not None and dotted_mask.shape[:2] == (h, w))
            else None
        )
        resolved_dotted_counts: Dict[str, int] = dict(dotted_counts or {})
    else:
        # Direct unit-test callers of trace_pin_connectivity without Layer 1.
        _detect_fn = detect_dotted_fn if detect_dotted_fn is not None else detect_dotted_dashed_outlines
        dd_res = _detect_fn(
            solid_bin,
            stroke_w=stroke_w,
            vg=vg,
            exclude_mask=comp_body_mask,
        )
        resolved_dotted_mask = dd_res.mask
        if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
            resolved_dotted_mask = (
                cv2.bitwise_or(resolved_dotted_mask, dotted_mask)
                if resolved_dotted_mask is not None
                else dotted_mask
            )
        resolved_dotted_counts = dict(dd_res.counts_by_kind or {})
        border_tracks = list(vg_tracks) + list(dd_res.tracks or ())

    gnd_seed_mask = _build_gnd_seed_mask(h, w, valid_gnds, stroke_w)
    wire_only_bin = _build_wire_only_mask(
        solid_bin, comp_body_mask, resolved_dotted_mask, gnd_seed_mask, ocr_tokens, stroke_w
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
        dotted_mask=resolved_dotted_mask,
        dotted_counts=resolved_dotted_counts,
        gnd_seed_mask=gnd_seed_mask,
        wire_only_bin=wire_only_bin,
    )

