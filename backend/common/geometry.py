"""Shared low-level geometry, graph, & raster helpers.

Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).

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

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).

    When `prefer_min=True`, `union(a, b)` attaches the larger root under the
    smaller root (requires comparable keys such as ints or coordinate tuples)
    for deterministic canonical root selection.
    """

    def __init__(self, *, prefer_min: bool = False) -> None:
        """Initialize an empty disjoint-set structure with optional deterministic root ordering.

        Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
        Inputs: `prefer_min` keyword boolean selecting smaller roots during `union()`.
        Outputs: None (initializes empty `self.parent` mapping and `_prefer_min` flag).
        """
        self.parent: Dict[T, T] = {}
        self._prefer_min = prefer_min

    def add(self, x: T) -> None:
        """Register element `x` as a singleton set if not already tracked.

        Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
        Inputs: Hashable element `x`.
        Outputs: None (mutates `self.parent` to map `x -> x` when absent).
        """
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: T) -> T:
        """Locate the canonical set representative for `x` using iterative path compression.

        Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
        Inputs: Hashable element `x` (auto-inserted as a singleton root if unseen).
        Outputs: Root element representing `x`'s disjoint set while flattening traversed links.
        """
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
        """Merge the disjoint sets containing `a` and `b` and return the surviving root.

        Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
        Inputs: Two hashable elements `a` and `b` (comparable if `prefer_min=True`).
        Outputs: Canonical root element shared by both `a` and `b` after merging.
        """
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
    """Compute the Euclidean distance from a point to a closed 2D line segment.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Query point `(px, py)` and segment endpoints `(x1, y1)` and `(x2, y2)`.
    Outputs: Non-negative float Euclidean distance, falling back to point-to-endpoint
        distance for degenerate segments with squared length `< 1e-6`.
    """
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
    """Subtract open blocker intervals from a 1D span `[lo, hi]`.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Integer span bounds `lo`, `hi` and sequence of `(b0, b1)` blocker intervals.
    Outputs: List of remaining non-empty `(a, b)` sub-intervals with `b > a`.
    """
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
    """Estimate the default image-pixel-to-schematic-grid scale factor from detected symbols.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Sequence of detected `elements` (with `comp_type` and `bbox`) and image `width`.
    Outputs: Float scale factor derived from the median passive/BJT/voltage bbox span
        (clamped to `[0.75, 2.2]`), or an image-width fallback in `[0.75, 2.0]`.
    """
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
    """Estimate global foreground ink stroke width via L2 distance transform.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Optional `binary` foreground mask, optional `percentile` (median when `None`),
        additive `offset`, clamp bounds `lo`/`hi`, empty-mask `default`, and `mask_size`.
    Outputs: Clamped float stroke width `clamp(2 * stat + offset, lo, hi)`, or `default`
        when `binary` is `None` or contains no foreground pixels.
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
    """Estimate local ink stroke width inside a padded window around a bounding box.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Binary `ink` image, integer `(x, y, w, h)` `bbox`, fallback `default`, and
        `round_pad` flag selecting rounded vs truncated padding.
    Outputs: Float local stroke width (`2 * p75(DT)` clamped to `[1.5, 6.5]`), or `default`
        if the padded patch contains fewer than 10 foreground pixels.
    """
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
    """Encode an OpenCV image array as a base64 PNG data URL.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: `img` (`np.ndarray`) image buffer accepted by `cv2.imencode(".png", ...)`.
    Outputs: `"data:image/png;base64,..."` URI string, or `""` if PNG encoding fails.
    """
    import cv2

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------


def iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute intersection-over-union for two `(x, y, w, h)` bounding boxes.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Two 4-element `(x, y, w, h)` box sequences `a` and `b`.
    Outputs: Float IoU in `[0.0, 1.0]`, returning `0.0` for empty or disjoint boxes.
    """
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
    """Compute IoU and bidirectional overlap coverage for two integer `(x, y, w, h)` boxes.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Two integer `(x, y, w, h)` tuples `a` and `b`.
    Outputs: Tuple `(iou, inter / area_a, inter / area_b)` of floats, or `(0.0, 0.0, 0.0)`
        when boxes do not intersect.
    """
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
    """Compute intersection-over-union for two `(x0, y0, x1, y1)` corner-format boxes.

    Algorithm stage: Shared Common Infrastructure (geometry, Union-Find, and raster utilities).
    Inputs: Two 4-element `(x0, y0, x1, y1)` coordinate sequences `a` and `b`.
    Outputs: Float IoU in `[0.0, 1.0]`, returning `0.0` for non-overlapping or zero-area boxes.
    """
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 1e-6 else 0.0
