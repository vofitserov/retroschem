"""Shared low-level geometry & raster helpers.

Single home for small utilities that were previously copy-pasted across modules
(stroke-width estimators, IoU variants). Behaviour of each former copy is preserved
exactly through explicit parameters at the call site.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

BBoxXYWH = Tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# Stroke width
# ---------------------------------------------------------------------------


def stroke_width(
    binary: Optional[np.ndarray],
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
    ink: np.ndarray,
    bbox: BBoxXYWH,
    *,
    default: float = 2.5,
    round_pad: bool = False,
) -> float:
    """Stroke width (75th pct of distance transform) in a padded window around `bbox`."""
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
