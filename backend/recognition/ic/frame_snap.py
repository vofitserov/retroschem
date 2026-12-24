"""IC frame wall measurement, snapping, and triangle/perimeter geometry helpers.

Rank-0 leaf module in ``backend.recognition.ic`` (zero intra-package imports;
depends only on ``cv2``, ``numpy``, and ``backend.common``).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.color import chromatic_mask
from backend.common.geometry import point_to_segment_dist as _point_to_segment_dist
from backend.common.scale import px as _spx

# (vertex_a, vertex_b, apex, apex_dir) of a fitted op-amp / triangular IC outline.
_TriInfo = Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str]
_SnapCache = Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], bool]]


def _strip_chromatic_red_pink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray],
) -> np.ndarray:
    """
    Remove distinctly chromatic red/pink pixels (Toshiba pink IC halftone shading,
    red boxed DC voltage callouts/arrows, Yamaha red voltage numbers/rails) from
    `binary` while keeping 100% of neutral black/dark-gray schematic ink untouched.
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

    Returns `(ring_cov, min_quadrant_cov, n_valid)`.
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
    """Return `(top_cov, bot_cov, left_cov, right_cov)` ink coverage along the 4 edges of `frame`."""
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

    t_cov = float(ink[max(0, y0 - 2) : min(ih, y0 + 3), hx0:hx1].max(axis=0).mean())
    b_cov = float(ink[max(0, y1 - 2) : min(ih, y1 + 3), hx0:hx1].max(axis=0).mean())
    l_cov = float(ink[vy0:vy1, max(0, x0 - 2) : min(iw, x0 + 3)].max(axis=1).mean())
    r_cov = float(ink[vy0:vy1, max(0, x1 - 2) : min(iw, x1 + 3)].max(axis=1).mean())
    return (t_cov, b_cov, l_cov, r_cov)


def has_valid_ic_frame(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> bool:
    """
    Verify that a snapped `ic` box actually encloses a drawn rectangular IC package:
      - Complete interior DIP/SIP ICs must have all 4 walls drawn (`>= 0.52`).
      - An IC clipped by an image border may have 3 drawn walls (with both opposing
        unclipped walls `>= 0.55`).
      - Rejects ultra-thin wire strips and open 2- or 3-sided wire loops.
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


def snap_ic_bbox_to_frame(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """
    Snap a rectangular DIP/SIP IC bounding box directly onto its exact drawn black ink
    border lines, tracing the contiguous top/bottom (or left/right) ink walls outward
    so even a partially clipped wide DIP-16 prediction snaps to the complete physical IC package.
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    if bw < _spx("ic_min_box_w") or bh < _spx("ic_min_box_h"):
        return bx, by, bw, bh

    perp_cap = int(_spx("ic_perp_pad_cap"))
    pad_x = max(18, int(bw * 0.85)) if bw >= bh else min(perp_cap, max(16, int(bw * 0.22)))
    pad_y = min(perp_cap, max(16, int(bh * 0.22))) if bw >= bh else max(18, int(bh * 0.85))
    x0 = max(0, bx - pad_x)
    x1 = min(iw - 1, bx + bw + pad_x)
    y0 = max(0, by - pad_y)
    y1 = min(ih - 1, by + bh + pad_y)

    ink = (binary > 0).astype(np.uint8)

    mid_x0 = max(0, bx + int(bw * 0.12))
    mid_x1 = min(iw, bx + int(bw * 0.88))
    if mid_x1 <= mid_x0 + 10:
        return bx, by, bw, bh

    row_cov = cv2.dilate(ink[y0 : y1 + 1, mid_x0:mid_x1], np.ones((3, 1), np.uint8)).mean(axis=1)
    top_band_end = min(len(row_cov), max(10, (by + int(bh * 0.44)) - y0))
    bot_band_start = max(0, (by + int(bh * 0.56)) - y0)

    snapped_y0 = by
    top_found = False
    if top_band_end > 0:
        top_slice = row_cov[:top_band_end]
        best_r = int(np.argmax(top_slice))
        if float(top_slice[best_r]) >= 0.55:
            r_abs = y0 + best_r
            raw_win = ink[max(0, r_abs - 2) : min(ih, r_abs + 3), mid_x0:mid_x1].mean(axis=1)
            snapped_y0 = max(0, r_abs - 2) + int(np.argmax(raw_win))
            top_found = True

    snapped_y1 = by + bh
    bot_found = False
    if bot_band_start < len(row_cov):
        bot_slice = row_cov[bot_band_start:]
        best_r = int(np.argmax(bot_slice))
        if float(bot_slice[best_r]) >= 0.55:
            r_abs = y0 + bot_band_start + best_r
            raw_win = ink[max(0, r_abs - 2) : min(ih, r_abs + 3), mid_x0:mid_x1].mean(axis=1)
            snapped_y1 = max(0, r_abs - 2) + int(np.argmax(raw_win))
            bot_found = True

    if snapped_y1 - snapped_y0 < max(24, int(bh * 0.38)):
        snapped_y0, snapped_y1 = by, by + bh
        top_found = bot_found = False

    wall_top = ink[max(0, snapped_y0 - 2) : min(ih, snapped_y0 + 3), x0 : x1 + 1].max(axis=0)
    wall_bot = ink[max(0, snapped_y1 - 2) : min(ih, snapped_y1 + 3), x0 : x1 + 1].max(axis=0)
    wall_both = ((wall_top > 0) & (wall_bot > 0)).astype(np.uint8)
    wall_closed = cv2.morphologyEx(wall_both.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, 11), np.uint8)).ravel()
    mid_rel = max(0, min(len(wall_closed) - 1, (bx + bw // 2) - x0))

    snapped_x0, snapped_x1 = bx, bx + bw
    if top_found and bot_found and wall_closed[mid_rel] > 0:
        lx = mid_rel
        while lx > 0 and wall_closed[lx - 1] > 0:
            lx -= 1
        rx = mid_rel
        while rx + 1 < len(wall_closed) and wall_closed[rx + 1] > 0:
            rx += 1
        cand_x0, cand_x1 = x0 + lx, x0 + rx
        mid_y0 = max(0, snapped_y0 + max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        mid_y1 = min(ih, snapped_y1 - max(3, int((snapped_y1 - snapped_y0) * 0.14)))
        if mid_y1 > mid_y0 + 8 and (cand_x1 - cand_x0) >= max(28, int(bw * 0.60)):
            l_win = ink[mid_y0:mid_y1, max(0, cand_x0 - 4) : min(iw, cand_x0 + 8)].mean(axis=0)
            r_win = ink[mid_y0:mid_y1, max(0, cand_x1 - 8) : min(iw, cand_x1 + 5)].mean(axis=0)
            if l_win.size and float(l_win.max()) >= 0.55:
                cand_x0 = max(0, cand_x0 - 4) + int(np.argmax(l_win))
            if r_win.size and float(r_win.max()) >= 0.55:
                cand_x1 = max(0, cand_x1 - 8) + int(np.argmax(r_win))
            # Trim adjacent non-IC wings when a solid inner vertical wall closes the IC box
            span_x = cand_x1 - cand_x0
            if span_x >= 80:
                max_trim = min(72, int(span_x * 0.18))
                col_full = ink[mid_y0:mid_y1, cand_x0 : cand_x1 + 1].mean(axis=0)
                top_3 = ink[max(0, snapped_y0 - 1) : min(ih, snapped_y0 + 2), cand_x0 : cand_x1 + 1].max(axis=0)
                bot_3 = ink[max(0, snapped_y1 - 1) : min(ih, snapped_y1 + 2), cand_x0 : cand_x1 + 1].max(axis=0)
                r_scan_lo = max(12, span_x - max_trim)
                r_scan_hi = span_x - 10
                if r_scan_hi > r_scan_lo:
                    inner_r = np.where(col_full[r_scan_lo : r_scan_hi + 1] >= 0.88)[0]
                    if inner_r.size > 0:
                        wx_rel = r_scan_lo + int(inner_r[-1])
                        wing_a = wx_rel + 4
                        wing_b = span_x - 3
                        if wing_b - wing_a >= 8:
                            top_wc = float(top_3[wing_a:wing_b].mean())
                            bot_wc = float(bot_3[wing_a:wing_b].mean())
                            if min(top_wc, bot_wc) < 0.78:
                                cand_x1 = cand_x0 + wx_rel
                span_x2 = cand_x1 - cand_x0
                l_scan_lo = 10
                l_scan_hi = min(span_x2 - 12, max_trim)
                if l_scan_hi > l_scan_lo:
                    inner_l = np.where(col_full[l_scan_lo : l_scan_hi + 1] >= 0.88)[0]
                    if inner_l.size > 0:
                        wx_rel = l_scan_lo + int(inner_l[0])
                        wing_a = 3
                        wing_b = wx_rel - 4
                        if wing_b - wing_a >= 8:
                            top_wc = float(top_3[wing_a:wing_b].mean())
                            bot_wc = float(bot_3[wing_a:wing_b].mean())
                            if min(top_wc, bot_wc) < 0.78:
                                cand_x0 = cand_x0 + wx_rel
            snapped_x0, snapped_x1 = cand_x0, cand_x1
    else:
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

    if snapped_x1 - snapped_x0 < max(28, int(bw * 0.60)):
        snapped_x0, snapped_x1 = bx, bx + bw

    new_w = snapped_x1 - snapped_x0
    new_h = snapped_y1 - snapped_y0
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
    """Return `(snapped_bbox, is_valid_frame)` with optional per-call memoization."""
    key = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    if snap_cache is not None and key in snap_cache:
        return snap_cache[key]
    snapped = snap_ic_bbox_to_frame(clean_bin, key)
    valid = has_valid_ic_frame(clean_bin, snapped)
    res = (snapped, valid)
    if snap_cache is not None:
        snap_cache[key] = res
    return res


def _measure_triangle_wall_coverage(
    binary: np.ndarray,
    v1: Tuple[float, float],
    v2: Tuple[float, float],
    v3: Tuple[float, float],
    tol: int = 2,
) -> Tuple[float, float, float]:
    """Sample foreground ink coverage along all 3 triangle edges `(v1-v2, v2-v3, v3-v1)`."""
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
    """Identify flat base `(v_base_a, v_base_b)`, opposite `v_apex`, and `apex_dir in ('R','L','U','D')`."""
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
    """Verify genuine axis-aligned isosceles op-amp proportions for `(va, vb, vapex)`."""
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


def _fit_opamp_triangle_geom(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[
    Tuple[float, float],
    Tuple[float, float],
    Tuple[float, float],
    str,
    float,
    Tuple[float, float, float],
    bool,
]:
    """
    Fit an exact drawn triangle inside `bbox`, supporting ALL 4 apex directions (`R`, `L`, `U`, `D`).

    Returns `(v_base_a, v_base_b, v_apex, apex_dir, fill_ratio, wall_covs, fitted_ok)`.
    """
    ih, iw = binary.shape[:2]
    bx, by, bw, bh = [int(v) for v in bbox]
    pad = 10
    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
    rx1, ry1 = min(iw, bx + bw + pad), min(ih, by + bh + pad)
    roi = (binary[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    rh, rw = roi.shape[:2]

    lx_i = max(0, bx - rx0)
    rx_i = min(rw - 1, bx + bw - rx0)
    ty_i = max(0, by - ry0)
    by_i = min(rh - 1, by + bh - ry0)
    left_ink = int(roi[:, max(0, lx_i - 5) : min(rw, lx_i + 14)].sum())
    right_ink = int(roi[:, max(0, rx_i - 14) : min(rw, rx_i + 5)].sum())
    top_ink = int(roi[max(0, ty_i - 5) : min(rh, ty_i + 14), :].sum())
    bot_ink = int(roi[max(0, by_i - 14) : min(rh, by_i + 5), :].sum())
    points_right = left_ink >= right_ink

    interior_lbl = 0
    best_inner_area = 0
    best_w_lbl: Optional[np.ndarray] = None
    best_pad_dilate = 5
    probe_centers = [
        (int(round((bx + (0.35 if points_right else 0.65) * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + 0.50 * bh) - ry0))),
        (int(round((bx + 0.50 * bw) - rx0)), int(round((by + (0.35 if top_ink >= bot_ink else 0.65) * bh) - ry0))),
    ]
    for try_roi, dil_k in ((roi, 5), (cv2.dilate(roi, np.ones((3, 3), np.uint8)), 7)):
        white_roi = (try_roi == 0).astype(np.uint8) * 255
        _, w_lbl, w_stats, _ = cv2.connectedComponentsWithStats(white_roi, connectivity=4)
        for pcx, pcy in probe_centers:
            for dy_s in (0, -8, 8, -16, 16, -24, 24):
                for dx_s in (0, -8, 8, -16, 16):
                    sy, sx = pcy + dy_s, pcx + dx_s
                    if 0 <= sy < rh and 0 <= sx < rw:
                        lbl = int(w_lbl[sy, sx])
                        if lbl > 0:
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
                                and st_a >= 0.14 * bw * bh
                                and st_a > best_inner_area
                            ):
                                best_inner_area = st_a
                                interior_lbl = lbl
                                best_w_lbl = w_lbl
                                best_pad_dilate = dil_k
        if interior_lbl > 0:
            break

    best_tri: Optional[List[Tuple[float, float]]] = None
    fill_ratio = 0.0
    if interior_lbl > 0 and best_w_lbl is not None:
        inner_mask = (best_w_lbl == interior_lbl).astype(np.uint8) * 255
        inner_mask = cv2.dilate(inner_mask, np.ones((best_pad_dilate, best_pad_dilate), np.uint8))
        icnts, _ = cv2.findContours(inner_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if icnts:
            big = max(icnts, key=cv2.contourArea)
            hull = cv2.convexHull(big)
            hull_area = float(cv2.contourArea(hull))
            perim = float(cv2.arcLength(hull, True))
            ret_area, tri_pts = cv2.minEnclosingTriangle(hull)
            if tri_pts is not None and ret_area > 0.15 * bw * bh:
                pts_2d = np.asarray(tri_pts, dtype=np.float32).reshape(-1, 2)
                if len(pts_2d) == 3:
                    best_tri = [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d]
                    fill_ratio = hull_area / max(1.0, float(ret_area))
            if best_tri is None:
                for eps in (0.04, 0.06, 0.09, 0.12):
                    approx = cv2.approxPolyDP(hull, eps * perim, True)
                    if len(approx) == 3:
                        pts_2d = np.asarray(approx, dtype=np.float32).reshape(-1, 2)
                        best_tri = [(float(p[0] + rx0), float(p[1] + ry0)) for p in pts_2d]
                        tri_a = abs(
                            0.5
                            * (
                                (pts_2d[1][0] - pts_2d[0][0]) * (pts_2d[2][1] - pts_2d[0][1])
                                - (pts_2d[2][0] - pts_2d[0][0]) * (pts_2d[1][1] - pts_2d[0][1])
                            )
                        )
                        fill_ratio = hull_area / max(1.0, float(tri_a))
                        break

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

    ink = (binary > 0).astype(np.uint8)
    cy = by + 0.5 * bh
    cx = bx + 0.5 * bw

    def _snap_col(x_lo: int, x_hi: int, default_x: float) -> float:
        xa, xb = max(0, x_lo), min(iw, x_hi)
        ya, yb = max(0, by + 6), min(ih, by + bh - 6)
        if xb > xa and yb > ya:
            col_cov = ink[ya:yb, xa:xb].mean(axis=0)
            if col_cov.size and float(col_cov.max()) >= 0.45:
                return float(xa + int(np.argmax(col_cov)))
        return default_x

    def _snap_row(y_lo: int, y_hi: int, default_y: float) -> float:
        ya, yb = max(0, y_lo), min(ih, y_hi)
        xa, xb = max(0, bx + 6), min(iw, bx + bw - 6)
        if yb > ya and xb > xa:
            row_cov = ink[ya:yb, xa:xb].mean(axis=1)
            if row_cov.size and float(row_cov.max()) >= 0.45:
                return float(ya + int(np.argmax(row_cov)))
        return default_y

    bx_l = _snap_col(bx - 8, bx + max(10, int(bw * 0.22)), float(bx))
    bx_r = _snap_col(bx + bw - max(10, int(bw * 0.22)), bx + bw + 8, float(bx + bw))
    by_t = _snap_row(by - 8, by + max(10, int(bh * 0.22)), float(by))
    by_b = _snap_row(by + bh - max(10, int(bh * 0.22)), by + bh + 8, float(by + bh))

    fb_cands = [
        ((bx_l, float(by)), (bx_l, float(by + bh)), (float(bx + bw), cy), "R"),
        ((bx_r, float(by)), (bx_r, float(by + bh)), (float(bx), cy), "L"),
        ((float(bx), by_t), (float(bx + bw), by_t), (cx, float(by + bh)), "D"),
        ((float(bx), by_b), (float(bx + bw), by_b), (cx, float(by)), "U"),
    ]
    best_fb = None
    best_fb_score = -1e9
    for va_c, vb_c, vp_c, adir_c in fb_cands:
        covs = _measure_triangle_wall_coverage(binary, va_c, vb_c, vp_c)
        base_len_c = float(bh) if adir_c in ("R", "L") else float(bw)
        alt_len_c = float(bw) if adir_c in ("R", "L") else float(bh)
        base_ratio = base_len_c / max(1.0, alt_len_c)
        shape_prior = 0.12 * max(0.0, min(1.0, (base_ratio - 1.0) / 0.5))
        edge_bonus = 0.0
        if adir_c == "R" and left_ink > right_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "L" and right_ink > left_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "D" and top_ink > bot_ink * 1.15:
            edge_bonus = 0.06
        elif adir_c == "U" and bot_ink > top_ink * 1.15:
            edge_bonus = 0.06
        sc_c = float(min(covs)) + 0.65 * (sum(covs) / 3.0) + 0.25 * float(covs[0]) + shape_prior + edge_bonus
        if sc_c > best_fb_score:
            best_fb_score = sc_c
            best_fb = (va_c, vb_c, vp_c, adir_c, covs)

    assert best_fb is not None
    va, vb, vapex, apex_dir, wall_covs = best_fb
    return va, vb, vapex, apex_dir, 0.0, wall_covs, False


def _canonical_opamp_triangle_for_bbox(
    bbox: Tuple[int, int, int, int],
    apex_dir: Optional[str] = None,
    rotation: Optional[str] = None,
) -> _TriInfo:
    """Build canonical triangle `(va, vb, vapex, apex_dir)` from bbox and orientation."""
    bx, by, bw, bh = bbox
    x0f, y0f, x1f, y1f = float(bx), float(by), float(bx + bw), float(by + bh)
    ap_d = (apex_dir or "").upper()
    if ap_d not in ("R", "L", "D", "U"):
        ap_d = {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get((rotation or "R0").upper(), "R")
    if ap_d == "R":
        return ((x0f, y0f), (x0f, y1f), (x1f, 0.5 * (y0f + y1f)), "R")
    if ap_d == "L":
        return ((x1f, y0f), (x1f, y1f), (x0f, 0.5 * (y0f + y1f)), "L")
    if ap_d == "D":
        return ((x0f, y0f), (x1f, y0f), (0.5 * (x0f + x1f), y1f), "D")
    return ((x0f, y1f), (x1f, y1f), (0.5 * (x0f + x1f), y0f), "U")


def _round_tri_vertices(va: Any, vb: Any, vapex: Any) -> List[List[float]]:
    """Triangle vertices rounded to 0.1px for annotations."""
    return [
        [round(float(va[0]), 1), round(float(va[1]), 1)],
        [round(float(vb[0]), 1), round(float(vb[1]), 1)],
        [round(float(vapex[0]), 1), round(float(vapex[1]), 1)],
    ]


def _point_to_bbox_edge_dist(px: float, py: float, bbox: Tuple[int, int, int, int]) -> float:
    """Return distance from `(px, py)` to the nearest point on the perimeter of `bbox`."""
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
    """Return distance from `(px, py)` to the nearest of the 3 edges of triangle `(va, vb, vapex)`."""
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
    """Grow `frame` (x, y, w, h) to enclose every lead center with a 2px margin."""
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
    """Return median consecutive spacing (`> min_diff`) along a 1D pin coordinate list."""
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
    """Median lead pitch per side (`default` px fallback)."""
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
    """Per-side minimum lead separation: `clamp(0.45 * median_pitch, lo, hi)`."""
    pitches = _estimate_side_pitches(leads, default=32.0)
    return {sd: max(lo, min(hi, 0.45 * p)) for sd, p in pitches.items()}


__all__ = [
    "_SnapCache",
    "_TriInfo",
    "_canonical_opamp_triangle_for_bbox",
    "_classify_triangle_vertices",
    "_estimate_side_pitches",
    "_expand_frame_to_leads",
    "_fit_opamp_triangle_geom",
    "_is_isosceles_opamp_triangle",
    "_measure_triangle_wall_coverage",
    "_median_pin_pitch",
    "_point_to_bbox_edge_dist",
    "_point_to_segment_dist",
    "_point_to_triangle_edge_dist",
    "_round_tri_vertices",
    "_sample_circular_ring_coverage",
    "_side_min_separations",
    "_snap_ic_frame_cached",
    "_strip_chromatic_red_pink",
    "has_valid_ic_frame",
    "measure_ic_frame_walls",
    "snap_ic_bbox_to_frame",
]
