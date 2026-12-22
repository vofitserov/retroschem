"""Shared low-level geometry, graph, & raster helpers.

Single home for small utilities that were previously copy-pasted across modules
(stroke-width estimators, IoU variants, disjoint-set Union-Find, point-to-segment
distance, 1D interval subtraction, auto grid scale, and base64 PNG encoding).
Heavy dependencies (`cv2`, `numpy`) are imported lazily inside raster helpers so
cold-startup callers such as `backend.netlist` stay pure-stdlib at import time.
"""
from __future__ import annotations

import base64
import math
import statistics
from typing import TYPE_CHECKING, Any, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar

if TYPE_CHECKING:
    import numpy as np

BBoxXYWH = Tuple[int, int, int, int]
T = TypeVar("T")

_AUTO_GRID_SCALE_TYPES = frozenset({"res", "varres", "ind", "npn", "pnp", "voltage"})


# ---------------------------------------------------------------------------
# Disjoint-set Union-Find
# ---------------------------------------------------------------------------


class UnionFind(Generic[T]):
    """Path-compressing disjoint-set (Union-Find) for arbitrary hashable elements.

    When `prefer_min=True`, `union(a, b)` attaches the larger root under the
    smaller root (requires comparable keys such as ints or coordinate tuples)
    for deterministic canonical root selection.
    """

    def __init__(self, *, prefer_min: bool = False) -> None:
        self.parent: Dict[T, T] = {}
        self._prefer_min = prefer_min

    def add(self, x: T) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: T) -> T:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        curr = x
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, a: T, b: T) -> T:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self._prefer_min and rb < ra:  # type: ignore[operator]
            ra, rb = rb, ra
        self.parent[rb] = ra
        return ra


# ---------------------------------------------------------------------------
# Segment distance, 1D intervals & schematic grid scale
# ---------------------------------------------------------------------------


def point_to_segment_dist(
    px: float,
    py: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Euclidean distance from point `(px, py)` to closed line segment `(x1, y1)-(x2, y2)`."""
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def subtract_open_intervals(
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


def auto_grid_scale(elements: Sequence[Any], width: int) -> float:
    """Default image-px -> schematic-grid scale from median passive/BJT span (shared by layers & tiled_layered)."""
    spans = [
        max(el.bbox[2], el.bbox[3])
        for el in elements
        if el.comp_type in _AUTO_GRID_SCALE_TYPES
    ]
    if spans:
        med_span = float(statistics.median(spans))
        return float(min(2.2, max(0.75, 80.0 / max(24.0, med_span))))
    return float(min(2.0, max(0.75, 800.0 / max(320.0, float(width)))))


# ---------------------------------------------------------------------------
# Stroke width & raster encoding (lazy cv2/numpy imports)
# ---------------------------------------------------------------------------


def stroke_width(
    binary: Optional["np.ndarray"],
    *,
    percentile: Optional[float] = None,
    offset: float = -0.15,
    lo: float = 1.2,
    hi: float = 6.0,
    default: float = 2.0,
    mask_size: int = 3,
) -> float:
    """
    Distance-transform stroke-width estimate over all foreground ink.

    `percentile=None` uses the median; result is `clamp(2 * stat + offset, lo, hi)`.
    """
    import cv2
    import numpy as np

    if binary is None or binary.size == 0 or not np.any(binary > 0):
        return default
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    dt = cv2.distanceTransform(bin_u8, cv2.DIST_L2, mask_size)
    nz = dt[bin_u8 > 0]
    if nz.size == 0:
        return default
    stat = float(np.median(nz)) if percentile is None else float(np.percentile(nz, percentile))
    return float(max(lo, min(hi, 2.0 * stat + offset)))


def local_stroke_width(
    ink: "np.ndarray",
    bbox: BBoxXYWH,
    *,
    default: float = 2.5,
    round_pad: bool = False,
) -> float:
    """Stroke width (75th pct of distance transform) in a padded window around `bbox`."""
    import cv2
    import numpy as np

    h, w = ink.shape[:2]
    bx, by, bw, bh = bbox
    raw_pad = 0.35 * max(bw, bh)
    pad = max(12, int(round(raw_pad)) if round_pad else int(raw_pad))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    patch = ink[y0:y1, x0:x1]
    if patch.size == 0 or not np.any(patch):
        return default
    dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
    nz = dist[patch > 0]
    if nz.size < 10:
        return default
    return max(1.5, min(6.5, float(np.percentile(nz, 75)) * 2.0))


def encode_png_b64(img: "np.ndarray") -> str:
    """Encode an image array as a `data:image/png;base64,...` URI (empty string on failure)."""
    import cv2

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------


def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two `(x, y, w, h)` boxes; 0 for empty boxes."""
    ax0, ay0, aw, ah = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    return inter / max(1e-6, aw * ah + bw * bh - inter)


def iou_cover_xywh(a: BBoxXYWH, b: BBoxXYWH) -> Tuple[float, float, float]:
    """Return `(iou, inter/area_a, inter/area_b)` for integer `(x, y, w, h)` boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + max(0, aw), ay0 + max(0, ah)
    bx1, by1 = bx0 + max(0, bw), by0 + max(0, bh)
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0, 0.0
    inter = float(iw * ih)
    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    return inter / max(1.0, area_a + area_b - inter), inter / area_a, inter / area_b


def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two `(x0, y0, x1, y1)` boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-6 else 0.0
