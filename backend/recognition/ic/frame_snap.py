"""IC frame wall measurement, snapping, and triangle/perimeter geometry helpers.

Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
Rank-0 leaf module in ``backend.recognition.ic`` (zero intra-package imports;
depends only on ``cv2``, ``numpy``, and ``backend.common``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from backend.common.color import chromatic_mask
from backend.common.geometry import point_to_segment_dist as _point_to_segment_dist
from backend.common.scale import px as _spx

# (vertex_a, vertex_b, apex, apex_dir) of a fitted op-amp / triangular IC outline.
_TriInfo = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]
_TriFitResult = Tuple[
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    str,
    float,
    Tuple[float, float, float],
    bool,
]
_ROTATION_TO_APEX_DIR: Dict[str, str] = {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}


@dataclass
class _IcGeomCache:
    """Per-image memoization cache for IC frame snapping and op-amp triangle fitting.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Attributes: `snaps` maps `(x, y, w, h)` `work_px` bboxes to `(snapped_bbox, is_valid)`;
    `tri_fits` maps `(x, y, w, h)` `work_px` bboxes to `_TriFitResult` tuples.
    """

    snaps: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], bool]] = field(default_factory=dict)
    tri_fits: Dict[Tuple[int, int, int, int], _TriFitResult] = field(default_factory=dict)


_SnapCache = Union[_IcGeomCache, Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], bool]]]


def _strip_chromatic_red_pink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray],
) -> np.ndarray:
    """Strip distinctly chromatic red/pink pixels from a binary schematic ink mask.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` foreground mask `(H, W)` and optional `bgr` color image `(H, W, 3)` in `work_px`.
    Outputs: Binary mask `(H, W)` with red/pink halftone shading and voltage callouts zeroed (or original `binary` if none).
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != binary.shape[:2]:
        return binary
    is_red_pink = chromatic_mask(bgr, "ic_red_pink")
    if not np.any(is_red_pink):
        return binary
    out = binary.copy()
    out[is_red_pink] = 0
    return out


def _sample_circular_ring_coverage(
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    *,
    band: float = 0.0,
    n_ang: Optional[int] = None,
    min_valid: int = 0,
    mean_over_valid: bool = False,
) -> Tuple[float, float, int]:
    """Sample circular rim ink coverage around `(cx, cy)` at radius `r`.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `bin_u8` binary image `(H, W)`, center `(cx, cy)` and radius `r` in `work_px`, radial `band`, sample count `n_ang`, `min_valid`, and `mean_over_valid`.
    Outputs: `(ring_cov, min_quadrant_cov, n_valid)` tuple (`0.0, 0.0, n_valid` if fewer than `min_valid` samples lie in-bounds).
    """
    h, w = bin_u8.shape[:2]
    n = int(n_ang) if n_ang is not None else max(32, min(72, int(round(2.0 * math.pi * r))))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    offsets = (-band, -0.5 * band, 0.0, 0.5 * band, band) if band > 0.0 else (0.0,)
    hit = np.zeros(n, dtype=np.bool_)
    any_valid = np.zeros(n, dtype=np.bool_)
    for dr in offsets:
        rr = max(1.0, r + dr) if band > 0.0 else r
        xs = np.round(cx + rr * cos_a).astype(np.int32)
        ys = np.round(cy + rr * sin_a).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        any_valid |= valid
        if np.any(valid):
            vi = np.nonzero(valid)[0]
            hit[vi] |= bin_u8[ys[vi], xs[vi]] > 0
    n_valid = int(any_valid.sum())
    if n_valid < min_valid or (mean_over_valid and n_valid == 0):
        return 0.0, 0.0, n_valid
    ring_cov = float(np.mean(hit[any_valid])) if mean_over_valid else float(np.mean(hit))
    q_step = max(1, n // 4)
    q_min = min(float(np.mean(hit[q * q_step : (q + 1) * q_step])) for q in range(4))
    return ring_cov, q_min, n_valid


def measure_ic_frame_walls(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> Tuple[float, float, float, float]:
    """Measure foreground ink coverage along all four walls of an IC bounding box.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)` and `frame` `(x, y, w, h)` in `work_px`.
    Outputs: `(top_cov, bot_cov, left_cov, right_cov)` ink-coverage ratios in `[0.0, 1.0]` (zeros if `frame` is too small).
    """
    ih, iw = binary.shape[:2]
    x0, y0, bw, bh = [int(v) for v in frame]
    if bw < 20 or bh < 20:
        return (0.0, 0.0, 0.0, 0.0)
    x1, y1 = min(iw - 1, x0 + bw), min(ih - 1, y0 + bh)
    ink = (binary > 0).astype(np.uint8)

    hx0, hx1 = max(0, x0 + max(3, int(bw * 0.08))), min(iw, x1 - max(3, int(bw * 0.08)))
    vy0, vy1 = max(0, y0 + max(3, int(bh * 0.08))), min(ih, y1 - max(3, int(bh * 0.08)))
    if hx1 <= hx0 + 4 or vy1 <= vy0 + 4:
        return (0.0, 0.0, 0.0, 0.0)

    # Scale wall-sampling half-band mildly with wall span so wide/tall DIP packages
    # (~800-1000 px) tolerate slight (~0.5 deg) scan skew without missing corners.
    tol_h = min(6, max(2, int(round(bw / 160.0))))
    tol_v = min(6, max(2, int(round(bh / 160.0))))
    t_cov = float(ink[max(0, y0 - tol_h) : min(ih, y0 + tol_h + 1), hx0:hx1].max(axis=0).mean())
    b_cov = float(ink[max(0, y1 - tol_h) : min(ih, y1 + tol_h + 1), hx0:hx1].max(axis=0).mean())
    l_cov = float(ink[vy0:vy1, max(0, x0 - tol_v) : min(iw, x0 + tol_v + 1)].max(axis=1).mean())
    r_cov = float(ink[vy0:vy1, max(0, x1 - tol_v) : min(iw, x1 + tol_v + 1)].max(axis=1).mean())
    return (t_cov, b_cov, l_cov, r_cov)


def has_valid_ic_frame(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> bool:
    """Verify that a snapped IC bounding box encloses a genuine drawn rectangular package.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)` and snapped `frame` `(x, y, w, h)` in `work_px`.
    Outputs: `True` when aspect/size and wall-coverage gates pass (4 solid walls interior, or `>= 3` on image border with opposing walls), else `False`.
    """
    ih, iw = binary.shape[:2]
    x0, y0, bw, bh = frame
    if min(bw, bh) < 34:
        return False
    if max(bw, bh) / float(max(1, min(bw, bh))) > 9.0:
        return False
    t_cov, b_cov, l_cov, r_cov = measure_ic_frame_walls(binary, frame)
    touches_edge = (x0 <= 5) or (y0 <= 5) or (x0 + bw >= iw - 6) or (y0 + bh >= ih - 6)
    solid_sides = sum(1 for c in (t_cov, b_cov, l_cov, r_cov) if c >= 0.52)
    opposing_ok = (t_cov >= 0.55 and b_cov >= 0.55) or (l_cov >= 0.55 and r_cov >= 0.55)
    if touches_edge:
        return solid_sides >= 3 and opposing_ok
    return solid_sides == 4 and opposing_ok


def _snap_row_band_peak(
    ink: np.ndarray,
    row_cov: np.ndarray,
    band_start: int,
    band_end: int,
    y0: int,
    mid_x0: int,
    mid_x1: int,
    default_y: int,
) -> Tuple[int, bool]:
    """Locate and refine the strongest horizontal IC wall row inside a vertical scan band.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `ink` binary mask `(H, W)`, dilated `row_cov` profile, slice `[band_start, band_end)`, ROI origin `y0`, horizontal span `[mid_x0, mid_x1)`, and `default_y` in `work_px`.
    Outputs: `(snapped_y, found)` tuple where `snapped_y` is refined on raw ink if peak coverage `>= 0.55`, else `(default_y, False)`.
    """
    if band_end <= band_start:
        return default_y, False
    band = row_cov[band_start:band_end]
    best_r = int(np.argmax(band))
    if float(band[best_r]) < 0.55:
        return default_y, False
    ih = ink.shape[0]
    r_abs = y0 + band_start + best_r
    raw_win = ink[max(0, r_abs - 2) : min(ih, r_abs + 3), mid_x0:mid_x1].mean(axis=1)
    return max(0, r_abs - 2) + int(np.argmax(raw_win)), True


def _trim_ic_wing(
    col_full: np.ndarray,
    top_3: np.ndarray,
    bot_3: np.ndarray,
    scan_lo: int,
    scan_hi: int,
    *,
    from_right: bool,
    span_x: int,
) -> Optional[int]:
    """Detect an inner vertical closing wall when an outer horizontal IC wing is open.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Per-column interior ink `col_full`, top/bottom border bands `top_3`/`bot_3`, scan range `[scan_lo, scan_hi]`, `from_right` direction flag, and `span_x` in `work_px`.
    Outputs: Relative x offset of the inner closing wall if the wing's top/bottom coverage drops `< 0.78`, otherwise `None`.
    """
    if scan_hi <= scan_lo:
        return None
    inner = np.where(col_full[scan_lo : scan_hi + 1] >= 0.88)[0]
    if inner.size == 0:
        return None
    wx_rel = scan_lo + int(inner[-1] if from_right else inner[0])
    wing_a, wing_b = (wx_rel + 4, span_x - 3) if from_right else (3, wx_rel - 4)
    if wing_b - wing_a < 8:
        return None
    if min(float(top_3[wing_a:wing_b].mean()), float(bot_3[wing_a:wing_b].mean())) < 0.78:
        return wx_rel
    return None


def _trace_horiz_wall_pair_extent(
    ink: np.ndarray,
    mid_x: int,
    x_min: int,
    x_max: int,
    y_top: int,
    y_bot: int,
    *,
    step: int,
    max_y_drift: int,
    max_gap: int = 10,
) -> int:
    """Walk outward from `mid_x` while both top and bottom IC walls remain present, tracking gentle scan skew.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Binary `ink` `(H, W)`, start `mid_x`, bounds `[x_min, x_max]`, initial wall rows `(y_top, y_bot)` in `work_px`, `step` (`-1` or `+1`), `max_y_drift` in px, and `max_gap` in px.
    Outputs: Outermost `x` coordinate in `[x_min, x_max]` where both walls were observed.
    """
    ih = ink.shape[0]
    cur_t = float(y_top)
    cur_b = float(y_bot)
    last_good = mid_x
    gap = 0
    x = mid_x
    while x_min <= x <= x_max:
        it = int(round(cur_t))
        ib = int(round(cur_b))
        t_hit = bool(np.any(ink[max(0, it - 2) : min(ih, it + 3), x]))
        b_hit = bool(np.any(ink[max(0, ib - 2) : min(ih, ib + 3), x]))
        if t_hit and b_hit:
            last_good = x
            gap = 0
            # Gently follow slow scan tilt only on clean horizontal wall pixels (not at vertical pin crossings)
            for is_top, cur_y, y_ref in ((True, cur_t, y_top), (False, cur_b, y_bot)):
                ic = int(round(cur_y))
                lo_c, hi_c = max(0, ic - 5), min(ih, ic + 6)
                if hi_c - lo_c >= 7 and ink[lo_c, x] == 0 and ink[hi_c - 1, x] == 0:
                    ys = np.nonzero(ink[lo_c:hi_c, x])[0]
                    if ys.size:
                        mid_local = float(lo_c) + 0.5 * float(ys[0] + ys[-1])
                        updated = 0.85 * cur_y + 0.15 * mid_local
                        updated = max(float(y_ref - max_y_drift), min(float(y_ref + max_y_drift), updated))
                        if is_top:
                            cur_t = updated
                        else:
                            cur_b = updated
        else:
            gap += 1
            if gap > max_gap:
                break
        x += step
    return last_good


def _refine_vertical_ic_wall(
    ink: np.ndarray,
    mid_y0: int,
    mid_y1: int,
    cand_x: int,
    x_lo: int,
    x_hi: int,
) -> int:
    """Refine a candidate left or right IC vertical wall x-coordinate using tilt-tolerant column coverage.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Binary `ink` `(H, W)`, interior vertical slice `[mid_y0, mid_y1)`, initial `cand_x`, and search window `[x_lo, x_hi]` in `work_px`.
    Outputs: Refined vertical wall x-coordinate in `work_px` (or unchanged `cand_x` if no wall >= 0.55 exists).
    """
    iw = ink.shape[1]
    xa, xb = max(0, x_lo), min(iw, x_hi + 1)
    if xb <= xa or mid_y1 <= mid_y0 + 4:
        return cand_x
    strip = ink[mid_y0:mid_y1, xa:xb]
    dil = cv2.dilate(strip, np.ones((1, 3), np.uint8)).mean(axis=0)
    if not dil.size or float(dil.max()) < 0.55:
        return cand_x
    best_x = xa + int(np.argmax(dil))
    raw_lo, raw_hi = max(xa, best_x - 2), min(xb, best_x + 3)
    raw_win = ink[mid_y0:mid_y1, raw_lo:raw_hi].mean(axis=0)
    if raw_win.size and float(raw_win.max()) >= 0.45:
        return raw_lo + int(np.argmax(raw_win))
    return best_x


def _snap_ic_lr_walls(
    ink: np.ndarray,
    bx: int,
    bw: int,
    x0: int,
    x1: int,
    snapped_y0: int,
    snapped_y1: int,
    top_found: bool,
    bot_found: bool,
) -> Tuple[int, int]:
    """Locate left and right IC walls by tracing contiguous top+bottom ink or scanning side bands.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `ink` mask `(H, W)`, original `(bx, bw)`, padded search bounds `(x0, x1)`, snapped rows `(snapped_y0, snapped_y1)` in `work_px`, and `(top_found, bot_found)` flags.
    Outputs: `(snapped_x0, snapped_x1)` left/right wall x coordinates in `work_px`.
    """
    ih, iw = ink.shape[:2]
    mid_x = max(x0, min(x1, bx + bw // 2))
    has_mid_both = (
        bool(np.any(ink[max(0, snapped_y0 - 2) : min(ih, snapped_y0 + 3), max(x0, mid_x - 5) : min(x1 + 1, mid_x + 6)]))
        and bool(np.any(ink[max(0, snapped_y1 - 2) : min(ih, snapped_y1 + 3), max(x0, mid_x - 5) : min(x1 + 1, mid_x + 6)]))
    )

    if top_found and bot_found and has_mid_both:
        max_y_drift = min(14, max(4, int(round(max(bw, 1) * 0.018))))
        cand_x0 = _trace_horiz_wall_pair_extent(
            ink, mid_x, x0, x1, snapped_y0, snapped_y1, step=-1, max_y_drift=max_y_drift
        )
        cand_x1 = _trace_horiz_wall_pair_extent(
            ink, mid_x, x0, x1, snapped_y0, snapped_y1, step=1, max_y_drift=max_y_drift
        )
        mid_y0 = max(0, snapped_y0 + max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        mid_y1 = min(ih, snapped_y1 - max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        if mid_y1 > mid_y0 + 8 and (cand_x1 - cand_x0) >= max(28, int(bw * 0.60)):
            cand_x0 = _refine_vertical_ic_wall(ink, mid_y0, mid_y1, cand_x0, cand_x0 - 10, cand_x0 + 10)
            cand_x1 = _refine_vertical_ic_wall(ink, mid_y0, mid_y1, cand_x1, cand_x1 - 10, cand_x1 + 10)
            span_x = cand_x1 - cand_x0
            if span_x >= 80:
                max_trim = min(72, int(span_x * 0.18))
                tol_h = min(6, max(2, int(round(span_x / 160.0))))
                col_full = ink[mid_y0:mid_y1, cand_x0 : cand_x1 + 1].mean(axis=0)
                top_band = ink[max(0, snapped_y0 - tol_h) : min(ih, snapped_y0 + tol_h + 1), cand_x0 : cand_x1 + 1].max(axis=0)
                bot_band = ink[max(0, snapped_y1 - tol_h) : min(ih, snapped_y1 + tol_h + 1), cand_x0 : cand_x1 + 1].max(axis=0)
                r_rel = _trim_ic_wing(col_full, top_band, bot_band, max(12, span_x - max_trim), span_x - 10, from_right=True, span_x=span_x)
                if r_rel is not None:
                    cand_x1 = cand_x0 + r_rel
                l_rel = _trim_ic_wing(col_full, top_band, bot_band, 10, min((cand_x1 - cand_x0) - 12, max_trim), from_right=False, span_x=span_x)
                if l_rel is not None:
                    cand_x0 = cand_x0 + l_rel
        return cand_x0, cand_x1

    snapped_x0, snapped_x1 = bx, bx + bw
    mid_y0 = max(0, snapped_y0 + max(3, int((snapped_y1 - snapped_y0) * 0.12)))
    mid_y1 = min(ih, snapped_y1 - max(3, int((snapped_y1 - snapped_y0) * 0.12)))
    if mid_y1 > mid_y0 + 8:
        col_cov = ink[mid_y0:mid_y1, x0 : x1 + 1].mean(axis=0)
        left_band_end = min(len(col_cov), max(8, (bx + int(bw * 0.24)) - x0))
        right_band_start = max(0, (bx + int(bw * 0.76)) - x0)
        if left_band_end > 0:
            l_slice = col_cov[:left_band_end]
            best_c = int(np.argmax(l_slice))
            if float(l_slice[best_c]) >= 0.55:
                snapped_x0 = x0 + best_c
        if right_band_start < len(col_cov):
            r_slice = col_cov[right_band_start:]
            best_c = int(np.argmax(r_slice))
            if float(r_slice[best_c]) >= 0.55:
                snapped_x1 = x0 + right_band_start + best_c
    return snapped_x0, snapped_x1


def snap_ic_bbox_to_frame(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """Snap a rectangular DIP/SIP IC bounding box directly onto its drawn black ink walls.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)` and initial `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: Snapped `(x, y, w, h)` bounding box in `work_px`, reverted per axis if expansion violates size sanity bounds.
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    if bw < _spx("ic_min_box_w") or bh < _spx("ic_min_box_h"):
        return bx, by, bw, bh

    perp_cap = int(_spx("ic_perp_pad_cap"))
    pad_x = max(18, int(bw * 0.85)) if bw >= bh else min(perp_cap, max(16, int(bw * 0.22)))
    pad_y = min(perp_cap, max(16, int(bh * 0.22))) if bw >= bh else max(18, int(bh * 0.85))
    x0, x1 = max(0, bx - pad_x), min(iw - 1, bx + bw + pad_x)
    y0, y1 = max(0, by - pad_y), min(ih - 1, by + bh + pad_y)

    ink = (binary > 0).astype(np.uint8)
    mid_x0, mid_x1 = max(0, bx + int(bw * 0.12)), min(iw, bx + int(bw * 0.88))
    if mid_x1 <= mid_x0 + 10:
        return bx, by, bw, bh

    row_cov = cv2.dilate(ink[y0 : y1 + 1, mid_x0:mid_x1], np.ones((3, 1), np.uint8)).mean(axis=1)
    top_band_end = min(len(row_cov), max(10, (by + int(bh * 0.44)) - y0))
    bot_band_start = max(0, (by + int(bh * 0.56)) - y0)

    snapped_y0, top_found = _snap_row_band_peak(ink, row_cov, 0, top_band_end, y0, mid_x0, mid_x1, by)
    snapped_y1, bot_found = _snap_row_band_peak(ink, row_cov, bot_band_start, len(row_cov), y0, mid_x0, mid_x1, by + bh)
    if snapped_y1 - snapped_y0 < max(24, int(bh * 0.38)):
        snapped_y0, snapped_y1 = by, by + bh
        top_found = bot_found = False

    snapped_x0, snapped_x1 = _snap_ic_lr_walls(ink, bx, bw, x0, x1, snapped_y0, snapped_y1, top_found, bot_found)
    if snapped_x1 - snapped_x0 < max(28, int(bw * 0.60)):
        snapped_x0, snapped_x1 = bx, bx + bw

    new_w, new_h = snapped_x1 - snapped_x0, snapped_y1 - snapped_y0
    if new_w > max(bw * 2.15, bw + 380) or new_w > int(iw * 0.85):
        snapped_x0, snapped_x1 = bx, bx + bw
    if new_h > max(bh * 2.15, bh + 200) or new_h > int(ih * 0.75):
        snapped_y0, snapped_y1 = by, by + bh
    return snapped_x0, snapped_y0, snapped_x1 - snapped_x0, snapped_y1 - snapped_y0


def _snap_ic_frame_cached(
    clean_bin: np.ndarray,
    bbox: Tuple[int, int, int, int],
    snap_cache: Optional[_SnapCache] = None,
) -> Tuple[Tuple[int, int, int, int], bool]:
    """Snap an IC frame and validate its walls with optional per-image memoization.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `clean_bin` ink mask `(H, W)`, `bbox` `(x, y, w, h)` in `work_px`, and optional `snap_cache` (`_IcGeomCache` or dict).
    Outputs: `(snapped_bbox, is_valid_frame)` tuple in `work_px`; stores the result in `snap_cache` when provided.
    """
    key = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    store = snap_cache.snaps if isinstance(snap_cache, _IcGeomCache) else snap_cache
    if store is not None and key in store:
        return store[key]
    snapped = snap_ic_bbox_to_frame(clean_bin, key)
    valid = has_valid_ic_frame(clean_bin, snapped)
    res = (snapped, valid)
    if store is not None:
        store[key] = res
    return res


def _fit_opamp_triangle_geom_cached(
    clean_bin: np.ndarray,
    bbox: Tuple[int, int, int, int],
    geom_cache: Optional[_SnapCache] = None,
) -> _TriFitResult:
    """Fit op-amp triangle geometry for `bbox` with optional `_IcGeomCache` memoization.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `clean_bin` ink mask `(H, W)`, `bbox` `(x, y, w, h)` in `work_px`, and optional `geom_cache`.
    Outputs: `_TriFitResult` `(va, vb, vapex, apex_dir, fill_ratio, wall_covs, fitted_ok)` in `work_px`; caches in `geom_cache.tri_fits` when `_IcGeomCache`.
    """
    key = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    if isinstance(geom_cache, _IcGeomCache) and key in geom_cache.tri_fits:
        return geom_cache.tri_fits[key]
    res = _fit_opamp_triangle_geom(clean_bin, key)
    if isinstance(geom_cache, _IcGeomCache):
        geom_cache.tri_fits[key] = res
    return res


def _measure_triangle_wall_coverage(
    binary: np.ndarray,
    v1: Tuple[float, float],
    v2: Tuple[float, float],
    v3: Tuple[float, float],
    tol: int = 2,
) -> Tuple[float, float, float]:
    """Sample foreground ink coverage along all three edges of a candidate triangle.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)`, triangle vertices `(v1, v2, v3)` in `work_px`, and search half-window `tol` in px.
    Outputs: 3-tuple `(cov_v1_v2, cov_v2_v3, cov_v3_v1)` of edge ink-hit ratios in `[0.0, 1.0]`.
    """
    ih, iw = binary.shape[:2]
    ink = (binary > 0).astype(np.uint8)
    covs: List[float] = []
    for a, b in ((v1, v2), (v2, v3), (v3, v1)):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 10.0:
            covs.append(0.0)
            continue
        n_steps = max(10, int(round(length * 0.85)))
        hits = 0
        valid = 0
        for k in range(max(1, int(n_steps * 0.08)), max(2, int(n_steps * 0.92))):
            t = k / float(n_steps)
            px = int(round(a[0] + t * dx))
            py = int(round(a[1] + t * dy))
            if px < 0 or px >= iw or py < 0 or py >= ih:
                continue
            valid += 1
            x0, x1 = max(0, px - tol), min(iw, px + tol + 1)
            y0, y1 = max(0, py - tol), min(ih, py + tol + 1)
            if np.any(ink[y0:y1, x0:x1]):
                hits += 1
        covs.append(hits / float(max(1, valid)))
    return (covs[0], covs[1], covs[2])


def _classify_triangle_vertices(
    pts: Sequence[Tuple[float, float]],
) -> _TriInfo:
    """Classify three triangle vertices into ordered flat base pair, apex, and apex direction.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `pts` sequence of 3 `(x, y)` vertex coordinates in `work_px`.
    Outputs: `_TriInfo` tuple `(v_base_a, v_base_b, v_apex, apex_dir)` with `apex_dir` in `("R", "L", "U", "D")`.
    """
    best_pair: Optional[Tuple[int, int, int, str, float]] = None
    for i in range(3):
        for j in range(i + 1, 3):
            k = 3 - i - j
            pa, pb, pk = pts[i], pts[j], pts[k]
            dx = abs(pa[0] - pb[0])
            dy = abs(pa[1] - pb[1])
            edge_len = math.hypot(dx, dy)
            if edge_len < 6.0:
                continue
            mid_x = 0.5 * (pa[0] + pb[0])
            mid_y = 0.5 * (pa[1] + pb[1])
            if dy >= dx:
                tilt = dx / max(1.0, dy)
                perp_dist = abs(pk[0] - mid_x)
                if perp_dist < 4.0:
                    continue
                apex_dir = "R" if pk[0] > mid_x else "L"
                score = tilt - 0.15 * min(1.5, perp_dist / max(1.0, dy))
            else:
                tilt = dy / max(1.0, dx)
                perp_dist = abs(pk[1] - mid_y)
                if perp_dist < 4.0:
                    continue
                apex_dir = "D" if pk[1] > mid_y else "U"
                score = tilt - 0.15 * min(1.5, perp_dist / max(1.0, dx))
            if best_pair is None or score < best_pair[4]:
                best_pair = (i, j, k, apex_dir, score)

    if best_pair is None:
        pts_sorted = sorted(pts, key=lambda p: p[0])
        base_pts = sorted(pts_sorted[:2], key=lambda p: p[1])
        return base_pts[0], base_pts[1], pts_sorted[2], "R"

    i, j, k, apex_dir, _ = best_pair
    if apex_dir in ("R", "L"):
        base_pts = sorted([pts[i], pts[j]], key=lambda p: p[1])
    else:
        base_pts = sorted([pts[i], pts[j]], key=lambda p: p[0])
    return base_pts[0], base_pts[1], pts[k], apex_dir


def _is_isosceles_opamp_triangle(
    va: Tuple[float, float],
    vb: Tuple[float, float],
    vapex: Tuple[float, float],
    apex_dir: str,
) -> bool:
    """Verify that three triangle vertices match axis-aligned isosceles op-amp proportions.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Base vertices `(va, vb)`, apex `vapex` in `work_px`, and `apex_dir` (`"R"|"L"|"U"|"D"`).
    Outputs: `True` if base alignment, size, base/altitude ratio, apex centering, and leg symmetry all pass, else `False`.
    """
    base_dx = abs(vb[0] - va[0])
    base_dy = abs(vb[1] - va[1])
    base_len = math.hypot(base_dx, base_dy)
    if base_len < 20.0:
        return False
    if apex_dir in ("R", "L"):
        if base_dy < 16.0 or (base_dx / base_dy) > 0.26:
            return False
        base_mid_x = 0.5 * (va[0] + vb[0])
        altitude = abs(vapex[0] - base_mid_x)
        y_lo, y_hi = min(va[1], vb[1]), max(va[1], vb[1])
        apex_proj = (vapex[1] - y_lo) / max(1.0, y_hi - y_lo)
    else:
        if base_dx < 16.0 or (base_dy / base_dx) > 0.26:
            return False
        base_mid_y = 0.5 * (va[1] + vb[1])
        altitude = abs(vapex[1] - base_mid_y)
        x_lo, x_hi = min(va[0], vb[0]), max(va[0], vb[0])
        apex_proj = (vapex[0] - x_lo) / max(1.0, x_hi - x_lo)

    if altitude < 18.0:
        return False
    ratio_ba = base_len / altitude
    if not (0.50 <= ratio_ba <= 1.95):
        return False
    if not (0.28 <= apex_proj <= 0.72):
        return False
    l1 = math.hypot(vapex[0] - va[0], vapex[1] - va[1])
    l2 = math.hypot(vapex[0] - vb[0], vapex[1] - vb[1])
    if min(l1, l2) / max(1.0, max(l1, l2)) < 0.78:
        return False
    return True


def _find_enclosed_triangle_interior(
    roi: np.ndarray,
    bbox: Tuple[int, int, int, int],
    rx0: int,
    ry0: int,
    edge_inks: Tuple[int, int, int, int],
) -> Tuple[int, Optional[np.ndarray], int]:
    """Locate the largest enclosed white connected component inside a candidate triangle ROI.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Binary `roi` `(rh, rw)`, element `bbox` `(bx, by, bw, bh)`, ROI origin `(rx0, ry0)` in `work_px`, and `edge_inks` 4-tuple.
    Outputs: `(interior_lbl, label_map, pad_dilate)` where `interior_lbl == 0` and `label_map is None` if no enclosed interior was found.
    """
    bx, by, bw, bh = bbox
    left_ink, right_ink, top_ink, bot_ink = edge_inks
    rh, rw = roi.shape[:2]
    min_area = 0.14 * bw * bh
    probe_centers = (
        (int(round((bx + (0.35 if left_ink >= right_ink else 0.65) * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + (0.35 if top_ink >= bot_ink else 0.65) * bh) - ry0))),
    )
    offsets = [(dx_s, dy_s) for dy_s in (0, -8, 8, -16, 16, -24, 24) for dx_s in (0, -8, 8, -16, 16)]

    interior_lbl = 0
    best_inner_area = 0
    best_w_lbl: Optional[np.ndarray] = None
    best_pad_dilate = 5
    for try_roi, dil_k in ((roi, 5), (cv2.dilate(roi, np.ones((3, 3), np.uint8)), 7)):
        white_roi = (try_roi == 0).astype(np.uint8) * 255
        _, w_lbl, w_stats, _ = cv2.connectedComponentsWithStats(white_roi, connectivity=4)
        for pcx, pcy in probe_centers:
            for dx_s, dy_s in offsets:
                sy, sx = pcy + dy_s, pcx + dx_s
                if not (0 <= sy < rh and 0 <= sx < rw):
                    continue
                lbl = int(w_lbl[sy, sx])
                if lbl <= 0:
                    continue
                st_x = int(w_stats[lbl, cv2.CC_STAT_LEFT])
                st_y = int(w_stats[lbl, cv2.CC_STAT_TOP])
                st_w = int(w_stats[lbl, cv2.CC_STAT_WIDTH])
                st_h = int(w_stats[lbl, cv2.CC_STAT_HEIGHT])
                st_a = int(w_stats[lbl, cv2.CC_STAT_AREA])
                if (
                    st_x > 1
                    and st_y > 1
                    and st_x + st_w < rw - 1
                    and st_y + st_h < rh - 1
                    and st_a >= min_area
                    and st_a > best_inner_area
                ):
                    best_inner_area = st_a
                    interior_lbl = lbl
                    best_w_lbl = w_lbl
                    best_pad_dilate = dil_k
        if interior_lbl > 0:
            break
    return interior_lbl, best_w_lbl, best_pad_dilate


def _fit_triangle_contour(
    best_w_lbl: np.ndarray,
    interior_lbl: int,
    pad_dilate: int,
    rx0: int,
    ry0: int,
    bw: int,
    bh: int,
) -> Tuple[Optional[List[Tuple[float, float]]], float]:
    """Fit a 3-vertex triangle polygon to a dilated enclosed interior contour.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Connected-component map `best_w_lbl`, `interior_lbl`, dilation kernel size `pad_dilate`, ROI origin `(rx0, ry0)`, and bbox size `(bw, bh)` in `work_px`.
    Outputs: `(vertices, fill_ratio)` with 3 `(x, y)` vertices in `work_px` and hull-to-triangle area ratio, or `(None, 0.0)` on failure.
    """
    inner_mask = (best_w_lbl == interior_lbl).astype(np.uint8) * 255
    inner_mask = cv2.dilate(inner_mask, np.ones((pad_dilate, pad_dilate), np.uint8))
    icnts, _ = cv2.findContours(inner_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not icnts:
        return None, 0.0
    hull = cv2.convexHull(max(icnts, key=cv2.contourArea))
    hull_area = float(cv2.contourArea(hull))
    perim = float(cv2.arcLength(hull, True))
    ret_area, tri_pts = cv2.minEnclosingTriangle(hull)
    if tri_pts is not None and ret_area > 0.15 * bw * bh:
        pts_2d = np.asarray(tri_pts, dtype=np.float32).reshape(-1, 2)
        if len(pts_2d) == 3:
            return [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d], hull_area / max(1.0, float(ret_area))
    for eps in (0.04, 0.06, 0.09, 0.12):
        approx = cv2.approxPolyDP(hull, eps * perim, True)
        if len(approx) != 3:
            continue
        pts_2d = np.asarray(approx, dtype=np.float32).reshape(-1, 2)
        tri_a = abs(
            0.5
            * (
                (pts_2d[1][0] - pts_2d[0][0]) * (pts_2d[2][1] - pts_2d[0][1])
                - (pts_2d[2][0] - pts_2d[0][0]) * (pts_2d[1][1] - pts_2d[0][1])
            )
        )
        return [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d], hull_area / max(1.0, float(tri_a))
    return None, 0.0


def _snap_edge_line(
    ink: np.ndarray,
    scan_lo: int,
    scan_hi: int,
    cross_lo: int,
    cross_hi: int,
    default_coord: float,
    *,
    vertical_line: bool,
) -> float:
    """Snap a candidate vertical or horizontal base edge onto its peak ink line.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `ink` binary mask `(H, W)`, scan span `[scan_lo, scan_hi)`, cross span `[cross_lo, cross_hi)`, `default_coord` in `work_px`, and `vertical_line` orientation flag.
    Outputs: Snapped float coordinate in `work_px` if peak mean coverage `>= 0.45`, else `default_coord`.
    """
    work = ink if vertical_line else ink.T
    h_w, w_w = work.shape[:2]
    a, b = max(0, scan_lo), min(w_w, scan_hi)
    ca, cb = max(0, cross_lo), min(h_w, cross_hi)
    if b > a and cb > ca:
        cov = work[ca:cb, a:b].mean(axis=0)
        if cov.size and float(cov.max()) >= 0.45:
            return float(a + int(np.argmax(cov)))
    return default_coord


def _fallback_canonical_triangle(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
    edge_inks: Tuple[int, int, int, int],
) -> _TriFitResult:
    """Select the best axis-aligned canonical triangle snapped to `bbox` walls when interior fit fails.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)`, `bbox` `(x, y, w, h)` in `work_px`, and `edge_inks` `(left, right, top, bot)` sums.
    Outputs: `_TriFitResult` `(va, vb, vapex, apex_dir, 0.0, wall_covs, False)` in `work_px` for the highest-scoring orientation.
    """
    bx, by, bw, bh = bbox
    left_ink, right_ink, top_ink, bot_ink = edge_inks
    ink = (binary > 0).astype(np.uint8)
    cx, cy = bx + 0.5 * bw, by + 0.5 * bh

    bx_l = _snap_edge_line(ink, bx - 8, bx + max(10, int(bw * 0.22)), by + 6, by + bh - 6, float(bx), vertical_line=True)
    bx_r = _snap_edge_line(ink, bx + bw - max(10, int(bw * 0.22)), bx + bw + 8, by + 6, by + bh - 6, float(bx + bw), vertical_line=True)
    by_t = _snap_edge_line(ink, by - 8, by + max(10, int(bh * 0.22)), bx + 6, bx + bw - 6, float(by), vertical_line=False)
    by_b = _snap_edge_line(ink, by + bh - max(10, int(bh * 0.22)), by + bh + 8, bx + 6, bx + bw - 6, float(by + bh), vertical_line=False)

    fb_cands = (
        ((bx_l, float(by)), (bx_l, float(by + bh)), (float(bx + bw), cy), "R", left_ink > right_ink * 1.15),
        ((bx_r, float(by)), (bx_r, float(by + bh)), (float(bx), cy), "L", right_ink > left_ink * 1.15),
        ((float(bx), by_t), (float(bx + bw), by_t), (cx, float(by + bh)), "D", top_ink > bot_ink * 1.15),
        ((float(bx), by_b), (float(bx + bw), by_b), (cx, float(by)), "U", bot_ink > top_ink * 1.15),
    )
    best_fb: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str, Tuple[float, float, float]]] = None
    best_score = -1e9
    for va_c, vb_c, vp_c, adir_c, has_edge_adv in fb_cands:
        covs = _measure_triangle_wall_coverage(binary, va_c, vb_c, vp_c)
        base_len_c, alt_len_c = (float(bh), float(bw)) if adir_c in ("R", "L") else (float(bw), float(bh))
        shape_prior = 0.12 * max(0.0, min(1.0, (base_len_c / max(1.0, alt_len_c) - 1.0) / 0.5))
        edge_bonus = 0.06 if has_edge_adv else 0.0
        sc_c = float(min(covs)) + 0.65 * (sum(covs) / 3.0) + 0.25 * float(covs[0]) + shape_prior + edge_bonus
        if sc_c > best_score:
            best_score = sc_c
            best_fb = (va_c, vb_c, vp_c, adir_c, covs)

    assert best_fb is not None
    va, vb, vapex, apex_dir, wall_covs = best_fb
    return va, vb, vapex, apex_dir, 0.0, wall_covs, False


def _fit_opamp_triangle_geom(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> _TriFitResult:
    """Fit an exact drawn op-amp triangle inside `bbox` across all four apex directions.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `binary` ink mask `(H, W)` and `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: `_TriFitResult` `(v_base_a, v_base_b, v_apex, apex_dir, fill_ratio, wall_covs, fitted_ok)` in `work_px` (falling back to canonical walls if contour fit fails).
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    pad = 10
    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
    rx1, ry1 = min(iw, bx + bw + pad), min(ih, by + bh + pad)
    roi = (binary[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    rh, rw = roi.shape[:2]

    lx_i, rx_i = max(0, bx - rx0), min(rw - 1, bx + bw - rx0)
    ty_i, by_i = max(0, by - ry0), min(rh - 1, by + bh - ry0)
    edge_inks = (
        int(roi[:, max(0, lx_i - 5) : min(rw, lx_i + 14)].sum()),
        int(roi[:, max(0, rx_i - 14) : min(rw, rx_i + 5)].sum()),
        int(roi[max(0, ty_i - 5) : min(rh, ty_i + 14), :].sum()),
        int(roi[max(0, by_i - 14) : min(rh, by_i + 5), :].sum()),
    )

    interior_lbl, best_w_lbl, pad_dilate = _find_enclosed_triangle_interior(roi, (bx, by, bw, bh), rx0, ry0, edge_inks)
    best_tri: Optional[List[Tuple[float, float]]] = None
    fill_ratio = 0.0
    if interior_lbl > 0 and best_w_lbl is not None:
        best_tri, fill_ratio = _fit_triangle_contour(best_w_lbl, interior_lbl, pad_dilate, rx0, ry0, bw, bh)

    if best_tri is not None:
        va, vb, vapex, apex_dir = _classify_triangle_vertices(best_tri)
        margin_v = max(24.0, 0.25 * max(bw, bh))
        verts_in_bounds = all(
            (bx - margin_v) <= p[0] <= (bx + bw + margin_v)
            and (by - margin_v) <= p[1] <= (by + bh + margin_v)
            for p in (va, vb, vapex)
        )
        if verts_in_bounds and _is_isosceles_opamp_triangle(va, vb, vapex, apex_dir):
            wall_covs = _measure_triangle_wall_coverage(binary, va, vb, vapex)
            return va, vb, vapex, apex_dir, fill_ratio, wall_covs, True

    return _fallback_canonical_triangle(binary, (bx, by, bw, bh), edge_inks)


def resolve_opamp_apex_dir(
    *,
    explicit: Optional[str] = None,
    keypoints: Optional[Sequence[Any]] = None,
    frame_size: Optional[Tuple[int, int]] = None,
    side_counts: Optional[Dict[str, int]] = None,
    rotation: Optional[str] = None,
    default: str = "R",
) -> str:
    """Resolve canonical op-amp apex direction (`"R"|"L"|"U"|"D"`) in priority order.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Optional `explicit` apex string, pose `keypoints` (`out`/`in_pos`/`in_neg`) with `frame_size` `(w, h)` in `work_px`, per-side `side_counts`, `rotation` code, and `default`.
    Outputs: Apex direction string `"R"`, `"L"`, `"U"`, or `"D"` (keypoints > explicit > single-pin side > rotation > `default`).
    """
    if keypoints and frame_size is not None:
        p_out = next(
            (
                p
                for p in keypoints
                if str(getattr(p, "name", None) or "").lower() == "out"
                and (1.0 if getattr(p, "conf", None) is None else float(p.conf)) >= 0.65
                and getattr(p, "x", None) is not None
                and getattr(p, "y", None) is not None
            ),
            None,
        )
        p_ins = [
            p
            for p in keypoints
            if str(getattr(p, "name", None) or "").lower() in ("in_pos", "in_neg")
            and (1.0 if getattr(p, "conf", None) is None else float(p.conf)) >= 0.65
            and getattr(p, "x", None) is not None
            and getattr(p, "y", None) is not None
        ]
        if p_out is not None and p_ins:
            in_mx = float(np.mean([float(p.x) for p in p_ins]))
            in_my = float(np.mean([float(p.y) for p in p_ins]))
            dx_k = float(p_out.x) - in_mx
            dy_k = float(p_out.y) - in_my
            if max(abs(dx_k), abs(dy_k)) >= 0.15 * float(min(frame_size[0], frame_size[1])):
                if abs(dx_k) >= abs(dy_k):
                    return "R" if dx_k > 0.0 else "L"
                return "D" if dy_k > 0.0 else "U"

    ap_d = str(explicit or "").upper()
    if ap_d in ("R", "L", "U", "D"):
        return ap_d

    if side_counts:
        n_l, n_r = side_counts.get("L", 0), side_counts.get("R", 0)
        n_t, n_b = side_counts.get("T", 0), side_counts.get("B", 0)
        if n_r == 1 and n_l >= 1:
            return "R"
        if n_l == 1 and n_r >= 1:
            return "L"
        if n_b == 1 and n_t >= 1:
            return "D"
        if n_t == 1 and n_b >= 1:
            return "U"

    if rotation is not None:
        return _ROTATION_TO_APEX_DIR.get(str(rotation or "R0").upper(), default)
    return default


def _canonical_opamp_triangle_for_bbox(
    bbox: Tuple[int, int, int, int],
    apex_dir: Optional[str] = None,
    rotation: Optional[str] = None,
) -> _TriInfo:
    """Build canonical isosceles triangle vertices spanning `bbox` for a given op-amp orientation.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `bbox` `(x, y, w, h)` in `work_px`, optional explicit `apex_dir`, and optional `rotation` code.
    Outputs: `_TriInfo` tuple `(va, vb, vapex, apex_dir)` in `work_px`.
    """
    bx, by, bw, bh = bbox
    x0f, y0f, x1f, y1f = float(bx), float(by), float(bx + bw), float(by + bh)
    ap_d = resolve_opamp_apex_dir(explicit=apex_dir, rotation=rotation or "R0")
    if ap_d == "R":
        return ((x0f, y0f), (x0f, y1f), (x1f, 0.5 * (y0f + y1f)), "R")
    if ap_d == "L":
        return ((x1f, y0f), (x1f, y1f), (x0f, 0.5 * (y0f + y1f)), "L")
    if ap_d == "D":
        return ((x0f, y0f), (x1f, y0f), (0.5 * (x0f + x1f), y1f), "D")
    return ((x0f, y1f), (x1f, y1f), (0.5 * (x0f + x1f), y0f), "U")


def _round_tri_vertices(va: Any, vb: Any, vapex: Any) -> List[List[float]]:
    """Round three triangle vertices to 0.1 px for annotation serialization.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Triangle vertex 2-sequences `(va, vb, vapex)` in `work_px`.
    Outputs: List of three `[x, y]` float lists rounded to 1 decimal place in `work_px`.
    """
    return [
        [round(float(va[0]), 1), round(float(va[1]), 1)],
        [round(float(vb[0]), 1), round(float(vb[1]), 1)],
        [round(float(vapex[0]), 1), round(float(vapex[1]), 1)],
    ]


def _point_to_bbox_edge_dist(px: float, py: float, bbox: Tuple[int, int, int, int]) -> float:
    """Compute Euclidean distance from a point to the nearest edge of a bounding box perimeter.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Point `(px, py)` and `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: Non-negative distance in `work_px` to the closest point on the rectangle perimeter.
    """
    bx, by, bw, bh = bbox
    x0, y0, x1, y1 = float(bx), float(by), float(bx + bw), float(by + bh)
    if x0 <= px <= x1 and y0 <= py <= y1:
        return min(px - x0, x1 - px, py - y0, y1 - py)
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _point_to_triangle_edge_dist(
    px: float,
    py: float,
    va: Tuple[float, float],
    vb: Tuple[float, float],
    vapex: Tuple[float, float],
) -> float:
    """Compute minimum distance from a point to the three edges of a triangle.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Point `(px, py)` and triangle vertices `(va, vb, vapex)` in `work_px`.
    Outputs: Non-negative minimum Euclidean distance in `work_px` across edges `va-vb`, `va-vapex`, and `vb-vapex`.
    """
    return min(
        _point_to_segment_dist(px, py, va[0], va[1], vb[0], vb[1]),
        _point_to_segment_dist(px, py, va[0], va[1], vapex[0], vapex[1]),
        _point_to_segment_dist(px, py, vb[0], vb[1], vapex[0], vapex[1]),
    )


def _expand_frame_to_leads(
    leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
    iw: int,
    ih: int,
) -> Tuple[int, int, int, int]:
    """Expand an IC frame bounding box to enclose all extracted lead positions with a 2 px margin.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: Non-empty `leads` dicts (`x, y` in `work_px`), `frame` `(x, y, w, h)` in `work_px`, and image bounds `(iw, ih)`.
    Outputs: Image-clamped expanded `(x, y, w, h)` frame tuple in `work_px`.
    """
    fx0, fy0, fw, fh = frame
    min_px = min(float(ld["x"]) for ld in leads)
    max_px = max(float(ld["x"]) for ld in leads)
    min_py = min(float(ld["y"]) for ld in leads)
    max_py = max(float(ld["y"]) for ld in leads)
    nfx0 = max(0, min(fx0, int(math.floor(min_px)) - 2))
    nfy0 = max(0, min(fy0, int(math.floor(min_py)) - 2))
    nfx1 = min(iw, max(fx0 + fw, int(math.ceil(max_px)) + 2))
    nfy1 = min(ih, max(fy0 + fh, int(math.ceil(max_py)) + 2))
    return (nfx0, nfy0, max(1, nfx1 - nfx0), max(1, nfy1 - nfy0))


def _median_pin_pitch(
    coords: Sequence[float],
    *,
    min_diff: float = 6.0,
    min_diffs: int = 1,
    default: float = 0.0,
    already_sorted: bool = False,
) -> float:
    """Compute median consecutive spacing exceeding `min_diff` along a 1D pin coordinate list.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `coords` sequence in `work_px`, minimum gap `min_diff`, minimum valid gap count `min_diffs`, `default` fallback, and `already_sorted` flag.
    Outputs: Median pitch in `work_px`, or `default` when fewer than `min_diffs` qualifying gaps exist.
    """
    if len(coords) < 2:
        return default
    vals = coords if already_sorted else sorted(float(c) for c in coords)
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1) if vals[i + 1] - vals[i] > min_diff]
    return float(np.median(diffs)) if len(diffs) >= min_diffs else default


def _estimate_side_pitches(
    leads: Sequence[Dict[str, Any]],
    *,
    default: float = 48.0,
    min_diff: float = 6.0,
) -> Dict[str, float]:
    """Estimate median lead pitch independently for each of the four IC sides.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `leads` dicts (`side`, `x`, `y` in `work_px`), `default` pitch fallback, and `min_diff` floor in `work_px`.
    Outputs: Dict mapping `"T"`, `"B"`, `"L"`, `"R"` to median pin pitch in `work_px`.
    """
    return {
        s: _median_pin_pitch(
            [float(ld["x"] if s in ("T", "B") else ld["y"]) for ld in leads if ld["side"] == s],
            min_diff=min_diff,
            default=default,
        )
        for s in ("T", "B", "L", "R")
    }


def _side_min_separations(
    leads: Sequence[Dict[str, Any]],
    lo: float,
    hi: float,
) -> Dict[str, float]:
    """Compute per-side minimum lead separation thresholds clamped to `[lo, hi]`.

    Stage: Stage 3 (IC Pins — Frame Snapping & Triangle Geometry).
    Inputs: `leads` dicts (`side`, `x`, `y` in `work_px`) and clamp bounds `(lo, hi)` in `work_px`.
    Outputs: Dict mapping `"T"`, `"B"`, `"L"`, `"R"` to `clamp(0.45 * median_pitch, lo, hi)` in `work_px`.
    """
    pitches = _estimate_side_pitches(leads, default=32.0)
    return {sd: max(lo, min(hi, 0.45 * p)) for sd, p in pitches.items()}


__all__ = [
    "_IcGeomCache",
    "_SnapCache",
    "_TriFitResult",
    "_TriInfo",
    "_canonical_opamp_triangle_for_bbox",
    "_classify_triangle_vertices",
    "_estimate_side_pitches",
    "_expand_frame_to_leads",
    "_fit_opamp_triangle_geom",
    "_fit_opamp_triangle_geom_cached",
    "_is_isosceles_opamp_triangle",
    "_measure_triangle_wall_coverage",
    "_median_pin_pitch",
    "_point_to_bbox_edge_dist",
    "_point_to_segment_dist",
    "_point_to_triangle_edge_dist",
    "_refine_vertical_ic_wall",
    "_round_tri_vertices",
    "_sample_circular_ring_coverage",
    "_side_min_separations",
    "_snap_ic_frame_cached",
    "_strip_chromatic_red_pink",
    "_trace_horiz_wall_pair_extent",
    "has_valid_ic_frame",
    "measure_ic_frame_walls",
    "resolve_opamp_apex_dir",
    "snap_ic_bbox_to_frame",
]
