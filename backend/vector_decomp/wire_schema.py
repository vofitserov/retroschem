"""
Shared wire-tracing data structures, component body masks, GND validation,
and the plug-in `WireCostField` + analytical soft-cost provider for the wire tracer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.color import chromatic_mask, non_neutral_ink_mask
from ..common.geometry import UnionFind
from ..common.scale import param as _sp, px as _spx
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import detect_dotted_dashed_outlines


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


# ---------------------------------------------------------------------------
# Unified Plug-In Cost Field (Stage 1 Analytical & Stage 3 Neural)
# ---------------------------------------------------------------------------

_INF_COST: float = 1e4
_BODY_COST: float = 1e5
_HALO_COST: float = 25.0
_OCR_BRIDGE_COST: float = 3.5


@dataclass
class WireCostField:
    """Lattice-resolution soft traversal costs and topology priors for the wire tracer.

    Stage 1 constructs this analytically via `build_analytical_wire_cost_field(...)`.
    Stage 3 drops in neural predictions from `wire_field.onnx` with the exact same
    core fields (`cost_h`, `cost_v`, `cost_d`, `p_junc`, `p_cross`, `ink_support`,
    `text_mask_lat`, `comp_body_lat`, `origin_hw`, `stride`).
    """

    cost_h: np.ndarray            # (lh, lw) float32
    cost_v: np.ndarray            # (lh, lw) float32
    cost_d: np.ndarray            # (lh, lw) float32
    p_junc: np.ndarray            # (lh, lw) float32 in [0, 1]
    p_cross: np.ndarray           # (lh, lw) float32 in [0, 1]
    ink_support: np.ndarray       # (lh, lw) float32 in [0, 1]
    text_mask_lat: np.ndarray     # (lh, lw) bool
    comp_body_lat: np.ndarray     # (lh, lw) bool
    origin_hw: Tuple[int, int]
    stride: int

    # Optional auxiliary fields populated by analytical/neural builders (None for legacy callers)
    p_outline: Optional[np.ndarray] = None  # (lh, lw) float32 in [0, 1] (6-ch neural ch 5)
    blocked_lat: Optional[np.ndarray] = None
    seam_h_cost: Optional[np.ndarray] = None
    seam_v_cost: Optional[np.ndarray] = None
    diag_zone_lat: Optional[np.ndarray] = None
    crossing_zones: List[Tuple[int, int, int, int]] = field(default_factory=list)
    junction_priors: List[Tuple[float, float, int, str]] = field(default_factory=list)
    crossing_priors: List[Tuple[float, float, str]] = field(default_factory=list)
    solid_bin: Optional[np.ndarray] = None
    ink_px: Optional[np.ndarray] = None
    raw_dark_px: Optional[np.ndarray] = None
    text_box_px: Optional[np.ndarray] = None
    blocked_px: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.cost_h.shape[0]), int(self.cost_h.shape[1]))


# ---------------------------------------------------------------------------
# Lattice Coordinate & Pooling Helpers
# ---------------------------------------------------------------------------

def compute_lattice_stride(stroke_w: float) -> int:
    """Choose lattice stride in `[2, 4]` matching wire stroke thickness."""
    return max(2, min(4, int(round(float(stroke_w) * 0.85))))


def px_to_lat(x: float, y: float, stride: int, lh: int, lw: int) -> Tuple[int, int]:
    """Map full-resolution pixel `(x, y)` to clamped lattice `(r, c)`."""
    r = int(y) // stride
    c = int(x) // stride
    if r < 0:
        r = 0
    elif r >= lh:
        r = lh - 1
    if c < 0:
        c = 0
    elif c >= lw:
        c = lw - 1
    return r, c


def lat_to_px(r: int, c: int, stride: int, h: int, w: int) -> Tuple[float, float]:
    """Map lattice `(r, c)` to full-resolution pixel block center `(x, y)`."""
    off = 0.5 * (stride - 1)
    x = min(float(w - 1), float(c * stride) + off)
    y = min(float(h - 1), float(r * stride) + off)
    return x, y


def _pad_to_stride(arr: np.ndarray, stride: int, pad_val: Any = 0) -> np.ndarray:
    h, w = arr.shape[:2]
    ph = (stride - (h % stride)) % stride
    pw = (stride - (w % stride)) % stride
    if ph == 0 and pw == 0:
        return arr
    return np.pad(arr, ((0, ph), (0, pw)), mode="constant", constant_values=pad_val)


def _block_max_2d(arr: np.ndarray, stride: int) -> np.ndarray:
    """Fast vectorized `(lh, lw)` block-max downsampling by `stride`."""
    padded = _pad_to_stride(arr, stride, pad_val=0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    return padded.reshape(lh, stride, lw, stride).max(axis=(1, 3))


def _ink_to_cost_and_support(
    ink: np.ndarray,
    *,
    strong_thr: float = 0.72,
    faint_thr: float = 0.24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map neutral ink darkness in `[0, 1]` -> `(cost, support)` arrays.

    - Strong dark ink (`>= strong_thr`): `cost = 1.0`, `support = 1.0`
    - Faint / anti-aliased ink (`faint_thr .. strong_thr`): smooth ramp
      `cost = 8.0 .. 1.0`, `support = 0.25 .. 0.95`
    - Background (`< faint_thr`): `cost = _INF_COST`, `support = 0.0`
    """
    cost = np.full(ink.shape, _INF_COST, dtype=np.float32)
    support = np.zeros(ink.shape, dtype=np.float32)

    strong = ink >= strong_thr
    cost[strong] = 1.0
    support[strong] = 1.0

    faint = (ink >= faint_thr) & (~strong)
    if np.any(faint):
        t = (ink[faint] - faint_thr) / max(1e-4, strong_thr - faint_thr)
        cost[faint] = (8.0 - 7.0 * t).astype(np.float32)
        support[faint] = (0.25 + 0.70 * t).astype(np.float32)
    return cost, support


def _compute_bezel_mask(solid_bin: np.ndarray, comp_body_mask: np.ndarray, stroke_w: float) -> np.ndarray:
    """Detect heavy mechanical bezel frames without mutating `solid_bin`."""
    probe = solid_bin.copy()
    probe[comp_body_mask > 0] = 0
    before = probe > 0
    _strip_bezel_frames(probe, stroke_w)
    return before & (probe == 0)


def _build_text_box_mask(
    h: int,
    w: int,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
) -> np.ndarray:
    """Boolean pixel mask of OCR text boxes (`refdes`/`value`/`part_number`/`other`/`net`)."""
    mask = np.zeros((h, w), dtype=np.bool_)
    if not ocr_tokens:
        return mask
    for tok in ocr_tokens:
        if tok.role not in ("refdes", "value", "part_number", "other", "net"):
            continue
        tx, ty, tw, th = (int(v) for v in tok.bbox)
        # Skip degenerate slivers and giant title-block frames
        if tw < 6 or th < 6 or tw > 260 or th > 160:
            continue
        x0 = max(0, tx)
        y0 = max(0, ty)
        x1 = min(w, tx + tw)
        y1 = min(h, ty + th)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _is_diagonal_element(el: DetectedElement) -> bool:
    """Return True if a diode/zener is oriented diagonally (~45 deg bridge arm)."""
    if (el.annotations or {}).get("diagonal_bridge_diode"):
        return True
    pts = [(float(p["x"]), float(p["y"])) for p in (el.ports or ()) if "x" in p and "y" in p]
    if len(pts) >= 2:
        dx = abs(pts[1][0] - pts[0][0])
        dy = abs(pts[1][1] - pts[0][1])
        if max(dx, dy) >= 10.0 and min(dx, dy) >= 0.35 * max(dx, dy):
            return True
    return False


def _build_diag_zone_mask(
    h: int,
    w: int,
    comp_elements: Sequence[DetectedElement],
    stride: int,
    lh: int,
    lw: int,
) -> np.ndarray:
    """Lattice boolean mask tight around BJT/FET rims and 45-deg tilted diodes.

    Strictly avoids orthogonal H/V diodes, rotary switches, terminal posts, and
    distant neighboring wires/resistors so diagonal edges never short parallel
    orthogonal rails or bypass crossing armpits.
    """
    zone = np.zeros((lh, lw), dtype=np.bool_)
    for el in comp_elements:
        ct = el.comp_type
        if ct in _TRANSISTOR_TYPES:
            pad = max(6, min(14, int(round(0.14 * max(el.bbox[2], el.bbox[3])))))
        elif ct in ("diode", "zener") and _is_diagonal_element(el):
            pad = max(12, min(22, int(round(0.38 * max(el.bbox[2], el.bbox[3])))))
        else:
            continue
        bx, by, bw, bh = el.bbox
        r0, c0 = px_to_lat(bx - pad, by - pad, stride, lh, lw)
        r1, c1 = px_to_lat(bx + bw + pad, by + bh + pad, stride, lh, lw)
        zone[r0 : r1 + 1, c0 : c1 + 1] = True
    return zone


def _detect_hv_crossings_and_junctions(
    solid_bin: np.ndarray,
    dt: np.ndarray,
    dot_bin: Optional[np.ndarray],
    dt_dot: Optional[np.ndarray],
    comp_body_mask: np.ndarray,
    blocked_px: np.ndarray,
    stroke_w: float,
    stride: int,
    y_juncs: Sequence[Tuple[float, float, float]],
    y_cross: Sequence[Tuple[float, float, float]],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, int, str]],
    List[Tuple[float, float, str]],
]:
    """Non-destructive 4-arm crossing & junction prior builder at lattice resolution.

    Combines YOLO `yolo_junctions`/`yolo_crossings` with fast local DT + 4-armpit
    pixel analysis on candidate HxV intersections (without eroding or deleting any
    wires from the tracing graph!).
    """
    h, w = solid_bin.shape[:2]
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride
    p_junc = np.zeros((lh, lw), dtype=np.float32)
    p_cross = np.zeros((lh, lw), dtype=np.float32)
    crossing_zones: List[Tuple[int, int, int, int]] = []
    junction_priors: List[Tuple[float, float, int, str]] = []
    crossing_priors: List[Tuple[float, float, str]] = []

    # Read-only directional axis run extraction SOLELY to enumerate every individual
    # H x V crossing candidate with its true wire half-width (never erodes or removes
    # any pixel from the actual tracing cost field!).
    # Run primary `k_arm` FIRST so thick stubs never fuse long buses past `max_bus_t`,
    # then run a supplementary short-run `k_cand` pass ONLY for short-segment crossings
    # (e.g. 20-35px wires between a dot and a coil tap) not already covered!
    wire_clean = np.where((solid_bin > 0) & (comp_body_mask == 0) & (~blocked_px), 255, 0).astype(np.uint8)
    k_arm = max(
        int(_spx("trace_min_run_floor")),
        min(int(_spx("trace_min_run_cap")), int(round(stroke_w * _sp("trace_min_run_k")))),
    )
    k_cand = max(12, min(20, int(round(stroke_w * 4.5))))
    max_bus_t = max(int(_spx("trace_max_bus_floor")), int(round(stroke_w * _sp("trace_max_bus_k"))))
    int_tol = max(_spx("trace_int_tol_floor"), stroke_w * _sp("trace_int_tol_k"))
    # Candidate tuples: (ix, iy, h_hw, v_hw, hx0, hx1, vy0, vy1)
    cand_pts: List[Tuple[int, int, float, float, float, float, float, float]] = []
    fallback_hw = max(0.8, 0.5 * stroke_w)
    dedup_r2 = float(max(7, int(round(stroke_w * 3.0)))) ** 2

    from bisect import bisect_left, bisect_right

    def _append_axis_candidates(k_len: int, dedup_existing: bool) -> None:
        if h <= k_len or w <= k_len or not np.any(wire_clean):
            return
        h_open = cv2.morphologyEx(
            wire_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
        )
        h_open = cv2.morphologyEx(h_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1)))
        v_open = cv2.morphologyEx(
            wire_clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_len))
        )
        v_open = cv2.morphologyEx(v_open, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2)))
        h_runs, next_id = _extract_runs_from_axis_mask(h_open, "H", k_len, max_bus_t, [], 0, stroke_w=stroke_w)
        v_runs, _ = _extract_runs_from_axis_mask(v_open, "V", k_len, max_bus_t, [], next_id, stroke_w=stroke_w)

        if not dedup_existing:
            # Also catch edge-hugging thick border bars (e.g. y <= 8 on cropped tiles) so vertical
            # wires terminating into a cropped tile-edge rail are classified as boundary-clipped crossings!
            for edge_y0, edge_y1 in ((0, min(h, 14)), (max(0, h - 14), h)):
                if edge_y1 > edge_y0 and np.any(h_open[edge_y0:edge_y1, :]):
                    n_ec, _, st_e, ce_e = cv2.connectedComponentsWithStats(h_open[edge_y0:edge_y1, :], connectivity=8)
                    for cid in range(1, n_ec):
                        ew = int(st_e[cid, cv2.CC_STAT_WIDTH])
                        eh = int(st_e[cid, cv2.CC_STAT_HEIGHT])
                        if ew >= k_len and eh <= max_bus_t:
                            ex0 = float(st_e[cid, cv2.CC_STAT_LEFT])
                            eyc = float(edge_y0) + float(ce_e[cid][1])
                            if not any(abs(hs.y1 - eyc) <= 4.0 and min(hs.x2, ex0 + ew) > max(hs.x1, ex0) for hs in h_runs):
                                h_runs.append(TraceSegment(-1, "H", ex0, eyc, ex0 + ew - 1.0, eyc, max(0.5, 0.5 * eh)))

        v_runs.sort(key=lambda seg: seg.x1)
        v_xs = [seg.x1 for seg in v_runs]
        for hs in h_runs:
            hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            hy = hs.y1
            lo_v = bisect_left(v_xs, hx0 - int_tol)
            hi_v = bisect_right(v_xs, hx1 + int_tol)
            for vs in v_runs[lo_v:hi_v]:
                vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                vx = vs.x1
                if not (vy0 - int_tol <= hy <= vy1 + int_tol):
                    continue
                ix, iy = int(round(vx)), int(round(hy))
                if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
                    continue
                if dedup_existing and any((ix - cx) * (ix - cx) + (iy - cy) * (iy - cy) <= dedup_r2 for cx, cy, *_ in cand_pts):
                    continue
                chk_r = max(2, int(math.ceil(max(hs.hw, vs.hw))) + 1)
                if not np.any(
                    solid_bin[max(0, iy - chk_r) : min(h, iy + chk_r + 1), max(0, ix - chk_r) : min(w, ix + chk_r + 1)] > 0
                ):
                    continue
                cand_pts.append((ix, iy, hs.hw, vs.hw, hx0, hx1, vy0, vy1))

    _append_axis_candidates(k_arm, dedup_existing=False)
    if k_cand < k_arm:
        _append_axis_candidates(k_cand, dedup_existing=True)

    # Add YOLO crossing & junction candidates not already covered
    for pts_src in (y_cross, y_juncs):
        for fx, fy, conf in pts_src:
            if conf < 0.25:
                continue
            ix, iy = int(round(fx)), int(round(fy))
            if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
                continue
            if any((ix - cx) * (ix - cx) + (iy - cy) * (iy - cy) <= dedup_r2 for cx, cy, *_ in cand_pts):
                continue
            cand_pts.append((ix, iy, fallback_hw, fallback_hw, float(ix), float(ix), float(iy), float(iy)))

    search_r = max(4, int(round(stroke_w * 1.6)))
    arm_span = max(7, int(round(stroke_w * 2.5)))

    def _has_arm(
        px: int, py: int, dx0: int, dx1: int, dy0: int, dy1: int, is_h_arm: bool, arm_dir: int, arm_hw: float
    ) -> bool:
        xa, xb = max(0, min(w, px + dx0)), max(0, min(w, px + dx1))
        ya, yb = max(0, min(h, py + dy0)), max(0, min(h, py + dy1))
        if xb <= xa or yb <= ya:
            return False
        axis = 0 if is_h_arm else 1
        if float(np.mean(np.any(solid_bin[ya:yb, xa:xb] > 0, axis=axis))) < 0.55:
            return False
        c_pad = max(2, int(math.ceil(arm_hw)) + 1)
        if is_h_arm:
            cy0, cy1 = max(0, py - c_pad), min(h, py + c_pad + 1)
            cx0 = max(0, min(px, xb - 1)) if arm_dir > 0 else max(0, xa)
            cx1 = min(w, max(px + 1, xb)) if arm_dir > 0 else min(w, px + 1)
        else:
            cx0, cx1 = max(0, px - c_pad), min(w, px + c_pad + 1)
            cy0 = max(0, min(py, yb - 1)) if arm_dir > 0 else max(0, ya)
            cy1 = min(h, max(py + 1, yb)) if arm_dir > 0 else min(h, py + 1)
        if cx1 > cx0 and cy1 > cy0:
            if _max_zero_run(np.any(solid_bin[cy0:cy1, cx0:cx1] > 0, axis=axis)) >= 3:
                return False
        return True

    def _arms_share_track(
        px: int,
        py: int,
        arm_s: int,
        arm_e: int,
        cpad: int,
        is_h: bool,
        dilate_1px: bool = False,
    ) -> bool:
        """Return True iff the two opposing arms share at least one aligned track
        (row for H-arms, column for V-arms) carrying continuous wire ink (>=40% fill).
        Immune to nearby parallel wires or T-branches while rejecting offset double-Ts."""
        span_end = min(arm_e, arm_s + 10)
        if is_h:
            ya, yb = max(0, py - cpad), min(h, py + cpad + 1)
            xa0, xa1 = max(0, px - span_end), max(0, px - arm_s + 1)
            xb0, xb1 = min(w, px + arm_s), min(w, px + span_end + 1)
            if yb <= ya or xa1 <= xa0 or xb1 <= xb0:
                return True
            fa = (solid_bin[ya:yb, xa0:xa1] > 0).mean(axis=1) >= 0.40
            fb = (solid_bin[ya:yb, xb0:xb1] > 0).mean(axis=1) >= 0.40
        else:
            xa, xb = max(0, px - cpad), min(w, px + cpad + 1)
            ya0, ya1 = max(0, py - span_end), max(0, py - arm_s + 1)
            yb0, yb1 = min(h, py + arm_s), min(h, py + span_end + 1)
            if xb <= xa or ya1 <= ya0 or yb1 <= yb0:
                return True
            fa = (solid_bin[ya0:ya1, xa:xb] > 0).mean(axis=0) >= 0.40
            fb = (solid_bin[yb0:yb1, xa:xb] > 0).mean(axis=0) >= 0.40
        if not np.any(fa) or not np.any(fb):
            return True
        if dilate_1px and fb.size >= 2:
            fb_d = fb.copy()
            fb_d[:-1] |= fb[1:]
            fb_d[1:] |= fb[:-1]
            return bool(np.any(fa & fb_d))
        return bool(np.any(fa & fb))

    thin_wire = stroke_w <= 2.2

    # Prioritize main wire crossings (longest min(h_len, v_len)) before tiny stubs
    # so a small stub offset by 2-3px can never claim `visited_peaks` ahead of a true
    # H x V crossing (e.g. thick bus crossed by thin vertical wire)!
    cand_pts.sort(key=lambda t: min(t[5] - t[4], t[7] - t[6]), reverse=True)

    visited_peaks: List[Tuple[int, int]] = []
    for ix, iy, hs_hw, vs_hw, hx0, hx1, vy0, vy1 in cand_pts:
        px, py, r_peak = _find_local_dt_peak(dt, ix, iy, search_r=search_r)
        if r_peak < 0.5:
            continue
        if comp_body_mask[py, px] > 0 or blocked_px[py, px]:
            continue
        if any((px - vx) * (px - vx) + (py - vy) * (py - vy) <= 16 for vx, vy in visited_peaks):
            continue

        cap_h = max(hs_hw + 1.5, 5.5)
        cap_v = max(vs_hw + 1.5, 5.5)
        d_sample = max(9, int(math.ceil(r_peak)) + 5, int(round(max(hs_hw, vs_hw) * 2.2)) + 5)
        h_top, h_bot = _measure_continuous_arm_halfwidths(solid_bin, px, py, True, d_sample, hs_hw)
        v_left, v_right = _measure_continuous_arm_halfwidths(solid_bin, px, py, False, d_sample, vs_hw)
        h_top, h_bot = min(h_top, cap_h), min(h_bot, cap_h)
        v_left, v_right = min(v_left, cap_v), min(v_right, cap_v)
        h_hw = max(0.5, 0.5 * (h_top + h_bot))
        v_hw = max(0.5, 0.5 * (v_left + v_right))

        dot_clear = int(math.ceil(r_peak)) + 2
        arm_s_h = max(4, int(math.ceil(max(v_left, v_right))) + 2, dot_clear)
        arm_s_v = max(4, int(math.ceil(max(h_top, h_bot))) + 2, dot_clear)
        arm_e_h, arm_e_v = arm_s_h + arm_span, arm_s_v + arm_span
        pad_h = max(1, int(math.ceil(max(h_top, h_bot))) + 1)
        pad_v = max(1, int(math.ceil(max(v_left, v_right))) + 1)

        fat_dot = r_peak >= max(3.5, stroke_w * 1.6)
        arm_l = (
            (hx0 <= (px - arm_s_h - 1 if fat_dot else ix - arm_s_h - 1))
            or _has_arm(px, py, -arm_e_h, -arm_s_h + 1, -pad_h, pad_h + 1, True, -1, h_hw)
        )
        arm_r = (
            (hx1 >= (px + arm_s_h + 1 if fat_dot else ix + arm_s_h + 1))
            or _has_arm(px, py, arm_s_h, arm_e_h + 1, -pad_h, pad_h + 1, True, 1, h_hw)
        )
        arm_u = (
            (vy0 <= (py - arm_s_v - 1 if fat_dot else iy - arm_s_v - 1))
            or _has_arm(px, py, -pad_v, pad_v + 1, -arm_e_v, -arm_s_v + 1, False, -1, v_hw)
        )
        arm_d = (
            (vy1 >= (py + arm_s_v + 1 if fat_dot else iy + arm_s_v + 1))
            or _has_arm(px, py, -pad_v, pad_v + 1, arm_s_v, arm_e_v + 1, False, 1, v_hw)
        )
        n_arms = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)

        boundary_clipped_tee = (n_arms == 3) and (
            ((not arm_u) and py <= max(arm_s_v, 10))
            or ((not arm_d) and py >= h - 1 - max(arm_s_v, 10))
            or ((not arm_l) and px <= max(arm_s_h, 10))
            or ((not arm_r) and px >= w - 1 - max(arm_s_h, 10))
        )

        if n_arms >= 4 or boundary_clipped_tee:
            visited_peaks.append((px, py))
            if dot_bin is not None and dt_dot is not None:
                d_px, d_py, d_rp = _find_local_dt_peak(dt_dot, ix, iy, search_r=search_r)
                if d_rp >= 1.0:
                    d_samp = max(9, int(math.ceil(d_rp)) + 5, int(round(max(hs_hw, vs_hw) * 2.2)) + 5)
                    d_ht, d_hb = _measure_continuous_arm_halfwidths(
                        dot_bin, d_px, d_py, True, d_samp, min(hs_hw, 3.0)
                    )
                    d_vl, d_vr = _measure_continuous_arm_halfwidths(
                        dot_bin, d_px, d_py, False, d_samp, min(vs_hw, 3.0)
                    )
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
                jr = max(int(math.ceil(r_peak)) + 1, stride + 1)
                r0, c0 = px_to_lat(px - jr, py - jr, stride, lh, lw)
                r1, c1 = px_to_lat(px + jr, py + jr, stride, lh, lw)
                p_junc[r0 : r1 + 1, c0 : c1 + 1] = 1.0
                junction_priors.append((float(px), float(py), n_arms, src_tag))
            else:
                # Verify opposing arms share an aligned wire track before stamping an
                # insulated 4-way crossing barrier! Two offset T-junctions / Z-jogs have
                # disjoint opposing arms (zero shared row/col) and are NEVER bare crossings.
                arms_aligned = True
                if src_tag != "yolo_crossing":
                    cpad_h = pad_h + 2
                    cpad_v = pad_v + 2
                    if arm_l and arm_r and not _arms_share_track(px, py, arm_s_h, arm_e_h, cpad_h, True, dilate_1px=thin_wire):
                        arms_aligned = False
                    if arms_aligned and arm_u and arm_d and not _arms_share_track(px, py, arm_s_v, arm_e_v, cpad_v, False, dilate_1px=thin_wire):
                        arms_aligned = False
                if not arms_aligned:
                    continue
                # Cover full H & V wire band width + 1 lattice cell margin so H<->V switch
                # cannot leak anywhere inside the crossing intersection!
                rx_z = max(int(math.ceil(max(v_left, v_right))) + stride + 1, stride + 2, 4)
                ry_z = max(int(math.ceil(max(h_top, h_bot))) + stride + 1, stride + 2, 4)
                r0, c0 = px_to_lat(ix - rx_z, iy - ry_z, stride, lh, lw)
                r1, c1 = px_to_lat(ix + rx_z, iy + ry_z, stride, lh, lw)
                p_cross[r0 : r1 + 1, c0 : c1 + 1] = 1.0
                crossing_zones.append((ix, iy, rx_z, ry_z))
                crossing_priors.append((float(ix), float(iy), src_tag))
        elif n_arms == 3:
            visited_peaks.append((px, py))
            # Stamp T-junction only at its single center lattice cell (0.7) so it never
            # wipes out an adjacent bare 4-way crossing zone!
            rt, ct = px_to_lat(px, py, stride, lh, lw)
            p_junc[rt, ct] = max(float(p_junc[rt, ct]), 0.7)
            junction_priors.append((float(px), float(py), 3, "tee"))

    # Any high-confidence YOLO crossing not yet stamped (e.g. slightly faded arm)
    for fx, fy, conf in y_cross:
        if conf < 0.55:
            continue
        ix, iy = int(round(fx)), int(round(fy))
        if not (0 <= ix < w and 0 <= iy < h) or comp_body_mask[iy, ix] > 0:
            continue
        if any(math.hypot(fx - jx, fy - jy) <= max(8.0, stroke_w * 3.5) for jx, jy, _, _ in junction_priors):
            continue
        if any(math.hypot(fx - cx, fy - cy) <= max(8.0, stroke_w * 3.5) for cx, cy, _ in crossing_priors):
            continue
        rx_z = max(int(round(stroke_w * 1.5)) + stride + 1, stride + 2, 4)
        ry_z = rx_z
        r0, c0 = px_to_lat(ix - rx_z, iy - ry_z, stride, lh, lw)
        r1, c1 = px_to_lat(ix + rx_z, iy + ry_z, stride, lh, lw)
        p_cross[r0 : r1 + 1, c0 : c1 + 1] = 1.0
        crossing_zones.append((ix, iy, rx_z, ry_z))
        crossing_priors.append((float(ix), float(iy), "yolo_crossing"))

    # Only confirmed 4-way solid DOT junctions (p_junc >= 0.95) override p_cross;
    # a nearby 3-arm tee (0.7) must NEVER erase a bare 4-way crossing barrier!
    p_cross[p_junc >= 0.95] = 0.0
    p_junc[(p_cross > 0.5) & (p_junc < 0.95)] = 0.0
    return p_junc, p_cross, crossing_zones, junction_priors, crossing_priors


def _compute_seam_costs(
    ink_px: np.ndarray,
    text_mask_lat: np.ndarray,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel-level seam continuity across adjacent lattice cell boundaries.

    Prevents closely spaced parallel wires (separated by >= 1 white pixel right
    on a lattice boundary) from leaking across the seam at `cost = 1.0`.
    """
    padded = _pad_to_stride(ink_px, stride, pad_val=0.0)
    lh = padded.shape[0] // stride
    lw = padded.shape[1] // stride
    ph, pw = padded.shape

    # Horizontal seams between col-block c and c+1 -> shape (lh, lw - 1)
    if lw >= 2:
        col_l_idx = np.arange(1, lw) * stride - 1
        col_r_idx = np.arange(1, lw) * stride
        strip_l = padded[:, col_l_idx]  # (ph, lw - 1)
        strip_r = padded[:, col_r_idx]  # (ph, lw - 1)
        # Allow 8-connected +/-1px vertical skew across seam
        strip_r_dil = strip_r.copy()
        if ph >= 2:
            strip_r_dil[1:, :] = np.maximum(strip_r_dil[1:, :], strip_r[:-1, :])
            strip_r_dil[:-1, :] = np.maximum(strip_r_dil[:-1, :], strip_r[1:, :])
        seam_h_ink = np.minimum(strip_l, strip_r_dil).reshape(lh, stride, lw - 1).max(axis=1)
        seam_h_cost, _ = _ink_to_cost_and_support(seam_h_ink)
        seam_h_cost = np.minimum(seam_h_cost, _HALO_COST)
        in_ocr_h = text_mask_lat[:, :-1] | text_mask_lat[:, 1:]
        seam_h_cost[in_ocr_h] = np.minimum(seam_h_cost[in_ocr_h], _OCR_BRIDGE_COST)
    else:
        seam_h_cost = np.empty((lh, 0), dtype=np.float32)

    # Vertical seams between row-block r and r+1 -> shape (lh - 1, lw)
    if lh >= 2:
        row_t_idx = np.arange(1, lh) * stride - 1
        row_b_idx = np.arange(1, lh) * stride
        strip_t = padded[row_t_idx, :]  # (lh - 1, pw)
        strip_b = padded[row_b_idx, :]  # (lh - 1, pw)
        # Allow 8-connected +/-1px horizontal skew across seam
        strip_b_dil = strip_b.copy()
        if pw >= 2:
            strip_b_dil[:, 1:] = np.maximum(strip_b_dil[:, 1:], strip_b[:, :-1])
            strip_b_dil[:, :-1] = np.maximum(strip_b_dil[:, :-1], strip_b[:, 1:])
        seam_v_ink = np.minimum(strip_t, strip_b_dil).reshape(lh - 1, lw, stride).max(axis=2)
        seam_v_cost, _ = _ink_to_cost_and_support(seam_v_ink)
        seam_v_cost = np.minimum(seam_v_cost, _HALO_COST)
        in_ocr_v = text_mask_lat[:-1, :] | text_mask_lat[1:, :]
        seam_v_cost[in_ocr_v] = np.minimum(seam_v_cost[in_ocr_v], _OCR_BRIDGE_COST)
    else:
        seam_v_cost = np.empty((0, lw), dtype=np.float32)

    return seam_h_cost, seam_v_cost


def build_analytical_wire_cost_field(
    no_text_bin: np.ndarray,
    *,
    stroke_w: float,
    comp_elements: Sequence[DetectedElement],
    comp_body_mask: np.ndarray,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    solid_bin: Optional[np.ndarray] = None,
    dt: Optional[np.ndarray] = None,
    dot_bin: Optional[np.ndarray] = None,
    dt_dot: Optional[np.ndarray] = None,
) -> WireCostField:
    """Build Stage 1's zero-ML analytical `WireCostField` at lattice resolution `(lh, lw)`.

    Key properties:
    - Uses continuous neutral grayscale ink (`gray` chroma-stripped via `color.py`)
      alongside `no_text_bin` — zero destructive `MORPH_OPEN(min_run)` or `<42px`
      OCR-box wire chopping!
    - Strong dark neutral ink: `cost = 1.0`, `ink_support = 1.0`.
    - Faint / anti-aliased gray ink: smooth ramp `cost = 1.0..8.0`, `ink_support = 0.25..0.95`.
    - Inside OCR boxes where text was erased: axis-aligned straight traversal cost `3.5`
      (turn penalty raised in the 2-layer graph) while real un-erased wire ink inside
      OCR boxes keeps `cost = 1.0` and normal corner turns!
    - Narrow white halo (`<= 3.5 * stroke_w` gap): `cost = 25.0`, suppressed in the
      4 armpits of bare crossings to prevent halo corner-cutting.
    - Dotted outlines, magnetic core bars, heavy bezel frames: blocked (`1e4`).
    - Component interior body mask: impassable (`1e5`).
    """
    h, w = no_text_bin.shape[:2]
    stride = compute_lattice_stride(stroke_w)
    lh = (h + stride - 1) // stride
    lw = (w + stride - 1) // stride

    if solid_bin is None:
        solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    if dt is None:
        dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)
    if dot_bin is None and bgr is not None:
        dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    # 1. Blocked pixel mask: dotted outlines + core bars + heavy mechanical bezels
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    bezel_px = _compute_bezel_mask(solid_bin, comp_body_mask, stroke_w)
    if np.any(bezel_px):
        blocked_px |= bezel_px

    # Strip clipped border-hugging frame bars running right along the outermost tile crop
    # edge (e.g. 8-12px thick PCB/module border lines at y=0..9) while strictly protecting
    # perpendicular solid wires arriving at the border.
    if stroke_w >= 2.0 and h >= 64 and w >= 64 and np.any(solid_bin):
        edge_band = max(6, min(16, int(round(stroke_w * 3.8))))
        min_bar_w = max(80, int(0.18 * w))
        min_bar_h = max(80, int(0.18 * h))
        perp_k = max(12, int(round(stroke_w * 4.0)))
        for is_top, y0_e, y1_e in ((True, 0, edge_band), (False, h - edge_band, h)):
            outer_strip = solid_bin[0:3, :] if is_top else solid_bin[h - 3 : h, :]
            if float(np.mean(np.any(outer_strip > 0, axis=0))) >= 0.18:
                sub_e = solid_bin[y0_e:y1_e, :]
                h_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((1, min_bar_w), dtype=np.uint8))
                if np.any(h_bar):
                    # Expand vertically across full bar thickness inside edge_band, strictly protecting V wires
                    v_prot_roi = solid_bin[0 : min(h, edge_band + perp_k + 4), :] if is_top else solid_bin[max(0, h - edge_band - perp_k - 4) : h, :]
                    v_prot = cv2.morphologyEx(v_prot_roi, cv2.MORPH_OPEN, np.ones((perp_k, 1), dtype=np.uint8))
                    v_prot_sub = v_prot[:edge_band, :] if is_top else v_prot[-edge_band:, :]
                    bar_dil = cv2.dilate(h_bar, np.ones((edge_band * 2 + 1, 1), dtype=np.uint8))
                    blocked_px[y0_e:y1_e, :] |= (bar_dil > 0) & (sub_e > 0) & (v_prot_sub == 0)
        for is_left, x0_e, x1_e in ((True, 0, edge_band), (False, w - edge_band, w)):
            outer_strip = solid_bin[:, 0:3] if is_left else solid_bin[:, w - 3 : w]
            if float(np.mean(np.any(outer_strip > 0, axis=1))) >= 0.18:
                sub_e = solid_bin[:, x0_e:x1_e]
                v_bar = cv2.morphologyEx(sub_e, cv2.MORPH_OPEN, np.ones((min_bar_h, 1), dtype=np.uint8))
                if np.any(v_bar):
                    h_prot_roi = solid_bin[:, 0 : min(w, edge_band + perp_k + 4)] if is_left else solid_bin[:, max(0, w - edge_band - perp_k - 4) : w]
                    h_prot = cv2.morphologyEx(h_prot_roi, cv2.MORPH_OPEN, np.ones((1, perp_k), dtype=np.uint8))
                    h_prot_sub = h_prot[:, :edge_band] if is_left else h_prot[:, -edge_band:]
                    bar_dil = cv2.dilate(v_bar, np.ones((1, edge_band * 2 + 1), dtype=np.uint8))
                    blocked_px[:, x0_e:x1_e] |= (bar_dil > 0) & (sub_e > 0) & (h_prot_sub == 0)

    # 2. OCR box pixel & lattice masks
    text_box_px = _build_text_box_mask(h, w, ocr_tokens)
    text_mask_lat = _block_max_2d(text_box_px, stride)

    # 3. Continuous neutral grayscale ink map in [0, 1]
    solid_wire = (solid_bin > 0) & (~blocked_px)
    # Remove isolated small floating text/polarity/halftone-stipple specks not touching any
    # component body (never touches any wire connected to a component or >= max_speck_dim).
    if np.any(solid_wire):
        max_speck_dim = max(14, int(round(stroke_w * 5.0)))
        comp_guard = cv2.dilate(comp_body_mask, np.ones((9, 9), dtype=np.uint8)) > 0
        n_sp, sp_lbl, sp_st, _ = cv2.connectedComponentsWithStats(solid_wire.astype(np.uint8), connectivity=8)
        drop_sp: List[int] = []
        for cid in range(1, n_sp):
            sw_c = int(sp_st[cid, cv2.CC_STAT_WIDTH])
            sh_c = int(sp_st[cid, cv2.CC_STAT_HEIGHT])
            if max(sw_c, sh_c) >= max_speck_dim:
                continue
            sx_c = int(sp_st[cid, cv2.CC_STAT_LEFT])
            sy_c = int(sp_st[cid, cv2.CC_STAT_TOP])
            roi_l = sp_lbl[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] == cid
            if not np.any(comp_guard[sy_c : sy_c + sh_c, sx_c : sx_c + sw_c] & roi_l):
                drop_sp.append(cid)
        if drop_sp:
            lut = np.zeros(n_sp, dtype=np.bool_)
            lut[drop_sp] = True
            solid_wire = solid_wire & (~lut[sp_lbl])
    # Snapshot speckle-cleaned solid binary (BEFORE OCR remnant thinning, NEVER filling
    # hollow component interiors!) for crossing/junction 4-arm classification.
    solid_despeckled_u8 = np.where(solid_wire | ((solid_bin > 0) & (comp_body_mask > 0)), 255, 0).astype(np.uint8)

    # Softly deprioritize short un-erased glyph fragments inside RefDes/Value/PN OCR boxes
    # (e.g. 'R21' grazing a vertical rail) while keeping ALL genuine straight wire runs
    # (>= 16px, including L3-Q4's 28px L-corner inside 470n!) at full cost=1.0!
    ocr_glyph_remnant_px = np.zeros((h, w), dtype=np.bool_)
    if ocr_tokens and np.any(solid_wire):
        comp_guard_ocr = cv2.dilate(comp_body_mask, np.ones((13, 13), dtype=np.uint8)) > 0
        prot_k = max(16, min(28, int(round(stroke_w * 6.2))))
        for tok in ocr_tokens:
            if tok.role not in ("refdes", "value", "part_number"):
                continue
            tx, ty, tw, th = (int(v) for v in tok.bbox)
            if tw < 12 or th < 12 or tw > 220 or th > 120:
                continue
            ix0, iy0 = max(0, tx + 1), max(0, ty + 1)
            ix1, iy1 = min(w, tx + tw - 1), min(h, ty + th - 1)
            if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
                continue
            if not np.any(solid_wire[iy0:iy1, ix0:ix1]):
                continue
            pad_r = prot_k + 4
            rx0, ry0 = max(0, ix0 - pad_r), max(0, iy0 - pad_r)
            rx1, ry1 = min(w, ix1 + pad_r), min(h, iy1 + pad_r)
            roi = solid_wire[ry0:ry1, rx0:rx1].astype(np.uint8) * 255
            rh, rw = roi.shape
            prot_l = np.zeros_like(roi)
            if rw >= prot_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((1, prot_k), dtype=np.uint8)))
            if rh >= prot_k:
                prot_l = cv2.bitwise_or(prot_l, cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((prot_k, 1), dtype=np.uint8)))
            prot_l = cv2.dilate(prot_l, np.ones((3, 3), dtype=np.uint8))
            sub_prot = prot_l[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] > 0
            sub_guard = comp_guard_ocr[iy0:iy1, ix0:ix1]
            rem_here = solid_wire[iy0:iy1, ix0:ix1] & (~sub_prot) & (~sub_guard)
            if np.any(rem_here):
                ocr_glyph_remnant_px[iy0:iy1, ix0:ix1] |= rem_here
        if np.any(ocr_glyph_remnant_px):
            solid_wire = solid_wire & (~ocr_glyph_remnant_px)

    ink_px = solid_wire.astype(np.float32)
    raw_dark_px: Optional[np.ndarray] = None

    if gray is not None and gray.shape[:2] == (h, w):
        g_sub = gray[:: max(1, h // 256), :: max(1, w // 256)]
        bg_lum = float(np.clip(np.percentile(g_sub, 85), 180.0, 255.0))
        ink_lum = float(np.clip(np.percentile(g_sub, 2), 0.0, min(110.0, bg_lum - 60.0)))
        denom = max(40.0, bg_lum - ink_lum)
        raw_dark_px = np.clip((bg_lum - gray.astype(np.float32)) / denom, 0.0, 1.0)
        if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w):
            is_colored = non_neutral_ink_mask(bgr, sensitivity="default", gray=gray)
            if np.any(is_colored):
                raw_dark_px[is_colored] = 0.0
        raw_dark_px[blocked_px] = 0.0

        text_erased_guard = (
            cv2.dilate(text_box_px.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
            if np.any(text_box_px)
            else text_box_px
        )

        # Recover pitch-black neutral wires accidentally erased by Layer 2 outside any
        # OCR box (e.g. a small U-wire between two resistors & a junction dot that looked
        # glyph-like to morphological text erasure) ONLY when the erased dark component
        # bridges >= 2 separate anchors (component bodies or solid wires), so isolated
        # un-OCR'd text glyphs are never resurrected!
        dark_erased = (solid_bin == 0) & (~blocked_px) & (~text_erased_guard) & (comp_body_mask == 0) & (raw_dark_px >= 0.72)
        if np.any(dark_erased):
            n_de, de_lbl, de_st, _ = cv2.connectedComponentsWithStats(dark_erased.astype(np.uint8), connectivity=8)
            if n_de > 1:
                sw_dil = cv2.dilate(solid_wire.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
                cb_dil = cv2.dilate((comp_body_mask > 0).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
                keep_de = np.zeros(n_de, dtype=np.bool_)
                for cid in range(1, n_de):
                    dw = int(de_st[cid, cv2.CC_STAT_WIDTH])
                    dh = int(de_st[cid, cv2.CC_STAT_HEIGHT])
                    area_d = int(de_st[cid, cv2.CC_STAT_AREA])
                    if area_d < 8 or max(dw, dh) > 220:
                        continue
                    dx_c = int(de_st[cid, cv2.CC_STAT_LEFT])
                    dy_c = int(de_st[cid, cv2.CC_STAT_TOP])
                    roi_d = de_lbl[dy_c : dy_c + dh, dx_c : dx_c + dw] == cid
                    touches_sw = bool(np.any(sw_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                    touches_cb = bool(np.any(cb_dil[dy_c : dy_c + dh, dx_c : dx_c + dw] & roi_d))
                    if touches_sw and touches_cb:
                        keep_de[cid] = True
                if np.any(keep_de):
                    rec_mask = keep_de[de_lbl]
                    ink_px[rec_mask] = np.maximum(ink_px[rec_mask], 0.85)

        # Recover moderately dark faint / anti-aliased gray wire strokes outside OCR boxes
        # (raw_dark in [0.42, 0.72), scaled to 0.30..0.54 so they stay soft-bridge Pass-2
        # edges and NEVER let blurry scan halos or gray shading bands short in Pass 1!).
        faint_cand = (solid_bin == 0) & (~blocked_px) & (~text_erased_guard) & (raw_dark_px >= 0.42) & (raw_dark_px < 0.72)
        if np.any(faint_cand):
            supp_cnt = cv2.boxFilter(
                ((raw_dark_px >= 0.42) & (~blocked_px)).astype(np.uint8),
                ddepth=cv2.CV_16S,
                ksize=(3, 3),
                normalize=False,
            )
            faint_keep = faint_cand & (supp_cnt >= 2)
            ink_px[faint_keep] = np.maximum(ink_px[faint_keep], (raw_dark_px[faint_keep] * 0.75).astype(np.float32))

    # Clear component interiors from ink_px for clean seam & lattice pooling
    comp_body_px = comp_body_mask > 0
    ink_px_outside_body = ink_px.copy()
    ink_px_outside_body[comp_body_px] = 0.0

    # 4. Pool masks & ink to lattice resolution (lh, lw)
    comp_body_lat = _block_max_2d(comp_body_px, stride)
    # A lattice cell is blocked only if it carries blocked ink and NO non-blocked solid wire
    blocked_lat = _block_max_2d(blocked_px, stride) & (~_block_max_2d(solid_wire, stride))
    ink_lat = _block_max_2d(ink_px_outside_body, stride)
    base_cost, ink_support = _ink_to_cost_and_support(ink_lat)

    cost_h = base_cost.copy()
    cost_v = base_cost.copy()
    cost_d = np.full((lh, lw), _INF_COST, dtype=np.float32)

    # 5. OCR text-box axis-aligned straight bridge cost (3.5) where text was erased
    ocr_erased = text_mask_lat & (ink_lat < 0.40) & (~comp_body_lat) & (~blocked_lat)
    cost_h[ocr_erased] = np.minimum(cost_h[ocr_erased], _OCR_BRIDGE_COST)
    cost_v[ocr_erased] = np.minimum(cost_v[ocr_erased], _OCR_BRIDGE_COST)

    # 6. Narrow white halo (bridges tiny sub-stroke scan gaps <= 3.5 * stroke_w)
    halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(stride)))))
    has_ink_lat = (ink_lat >= 0.25).astype(np.uint8)
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
    halo_lat = (cv2.dilate(has_ink_lat, k_halo) > 0) & (ink_lat < 0.24) & (~text_mask_lat) & (~comp_body_lat) & (~blocked_lat)
    cost_h[halo_lat] = np.minimum(cost_h[halo_lat], _HALO_COST)
    cost_v[halo_lat] = np.minimum(cost_v[halo_lat], _HALO_COST)

    # 7. Crossing & junction priors (YOLO + local 4-arm DT/armpit analysis).
    # Pass `solid_despeckled_u8` (floating halftone stipple specks removed, hollow
    # component ink preserved!) so stipple dots grazing an L-corner NEVER fake 4-way
    # arms while every real dot/crossing stays exact!
    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    dt_wire = cv2.distanceTransform(solid_despeckled_u8, cv2.DIST_L2, 5)
    p_junc, p_cross, crossing_zones, junction_priors, crossing_priors = _detect_hv_crossings_and_junctions(
        solid_bin=solid_despeckled_u8,
        dt=dt_wire,
        dot_bin=dot_bin,
        dt_dot=dt_dot,
        comp_body_mask=comp_body_mask,
        blocked_px=blocked_px,
        stroke_w=stroke_w,
        stride=stride,
        y_juncs=y_juncs,
        y_cross=y_cross,
    )

    # Suppress white halo in the 4 armpits of every bare crossing so no path can
    # cut the corner through white space around a bare 4-way crossing!
    if crossing_zones:
        armpit_pad = max(8, int(round(4.0 * stroke_w)))
        for cx_z, cy_z, rx_z, ry_z in crossing_zones:
            r0, c0 = px_to_lat(cx_z - rx_z - armpit_pad, cy_z - ry_z - armpit_pad, stride, lh, lw)
            r1, c1 = px_to_lat(cx_z + rx_z + armpit_pad, cy_z + ry_z + armpit_pad, stride, lh, lw)
            sub_halo = (ink_support[r0 : r1 + 1, c0 : c1 + 1] < 0.20) & (~text_mask_lat[r0 : r1 + 1, c0 : c1 + 1])
            cost_h[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST
            cost_v[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST

    # 8. Diagonal traversal costs STRICTLY inside tight BJT/FET & tilted-diode rim zones
    #    requiring strong solid ink (>= 0.70, never blurry scan halos or armpit smudges!)
    diag_zone_lat = _build_diag_zone_mask(h, w, comp_elements, stride, lh, lw)
    diag_ok = (~comp_body_lat) & (~blocked_lat) & (~text_mask_lat) & (p_cross <= 0.5)
    in_rim_ink = diag_zone_lat & diag_ok & (ink_lat >= 0.70)
    cost_d[in_rim_ink] = base_cost[in_rim_ink]

    # 9. Pixel-level seam continuity costs across lattice cell boundaries
    seam_h_cost, seam_v_cost = _compute_seam_costs(ink_px_outside_body, text_mask_lat, stride)

    # 10. Enforce hard barriers for blocked cells & component interiors
    cost_h[blocked_lat] = _INF_COST
    cost_v[blocked_lat] = _INF_COST
    cost_d[blocked_lat] = _INF_COST
    ink_support[blocked_lat] = 0.0

    cost_h[comp_body_lat] = _BODY_COST
    cost_v[comp_body_lat] = _BODY_COST
    cost_d[comp_body_lat] = _BODY_COST
    ink_support[comp_body_lat] = 0.0

    return WireCostField(
        cost_h=cost_h,
        cost_v=cost_v,
        cost_d=cost_d,
        p_junc=p_junc,
        p_cross=p_cross,
        ink_support=ink_support,
        text_mask_lat=text_mask_lat,
        comp_body_lat=comp_body_lat,
        origin_hw=(h, w),
        stride=stride,
        blocked_lat=blocked_lat,
        seam_h_cost=seam_h_cost,
        seam_v_cost=seam_v_cost,
        diag_zone_lat=diag_zone_lat,
        crossing_zones=crossing_zones,
        junction_priors=junction_priors,
        crossing_priors=crossing_priors,
        solid_bin=solid_bin,
        ink_px=ink_px,
        raw_dark_px=raw_dark_px,
        text_box_px=text_box_px,
        blocked_px=blocked_px,
    )


__all__ = [
    "GraphTraceResult",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "WireCostField",
    "_CroppedMask",
    "_DIR_VECS",
    "_IntUnionFind",
    "_MaskLike",
    "_POLARIZED_2PIN_TYPES",
    "_SYMMETRIC_2PIN_TYPES",
    "_TRANSISTOR_TYPES",
    "_VISION_PIN_TO_LTSPICE",
    "_best_nearby_conf",
    "_build_component_body_masks",
    "_build_dot_ink_mask",
    "_classify_4way_intersection",
    "_expand_plate_edges",
    "_extract_runs_from_axis_mask",
    "_fill_small_pinholes",
    "_find_local_dt_peak",
    "_gnd_anchor_px",
    "_ic_pin_badges_bounds",
    "_infer_2pin_is_horiz",
    "_is_3pin_crystal",
    "_is_global_rail_flag_name",
    "_is_on_border_track",
    "_is_tapped_coil",
    "_is_valid_gnd_element",
    "_line_hits_mask",
    "_max_zero_run",
    "_measure_continuous_arm_halfwidths",
    "_normalize_xyc_list",
    "_paint_axial_body",
    "_paint_capacitor_body",
    "_paint_crystal_body",
    "_paint_ic_box_body",
    "_paint_ic_pin_badges",
    "_paint_round_body",
    "_paint_triangle_body",
    "_strip_bezel_frames",
    "_triangle_body_polygon",
    "_vg_border_tracks",
    "_vision_pin_points",
    "build_analytical_wire_cost_field",
    "compute_lattice_stride",
    "detect_dotted_dashed_outlines",
    "lat_to_px",
    "px_to_lat",
]
