"""
Stage 1: Fast, 100% local offline raster-to-vector converter for analog schematics.

Converts a preprocessed grayscale + binary schematic image into a rich
``VectorGraph`` of geometric primitives:
  - Orthogonal wire segments (with 4-sided page-border filtering, parallel
    capacitor-plate / IEC-resistor / floating-core-bar / thick-base-bar /
    triangle-edge protection, and short rect pin-stub recovery)
  - Straight symbol segments (OpenCV LSD with ink-verified double-edge
    centerline merging, fused with skeleton Douglas-Peucker segments)
  - Traced 1px skeleton polylines (Zhang-Suen LUT thinning + branch-point tracing)
  - Circular arcs (pinhole-cleaned, smoothed-cusp-segmented Kasa algebraic
    circle fitting for inductor coils and transformer windings)
  - Circles (HOUGH_GRADIENT_ALT + radial-gradient-verified contour circularity +
    filled junction dots)
  - Axis-aligned rectangles (IEC resistors, hollow electrolytic plates, DIP ICs,
    and dashed module/shield frames with wire-loop rejection, pin count & continuity)
  - Triangles (hollow op-amps/grounds and full-binary morphologically isolated
    filled diodes/Zeners/LEDs)
  - Electrical junctions (T-junctions and dot-verified 4-way crossings)
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..common.scale import area as _sarea
from .schema import (
    VecArc,
    VecCircle,
    VecJunction,
    VecPolyline,
    VecRect,
    VecSegment,
    VecTriangle,
    VectorGraph,
)
from .wire_repair import detect_dotted_dashed_outlines

# ---------------------------------------------------------------------------
# Precomputed 256-entry lookup tables for vectorized Zhang-Suen thinning
# ---------------------------------------------------------------------------
# Neighbor bit order clockwise starting from North (P2..P9):
#   bit 0: N  (r-1, c)     bit 4: S  (r+1, c)
#   bit 1: NE (r-1, c+1)   bit 5: SW (r+1, c-1)
#   bit 2: E  (r,   c+1)   bit 6: W  (r,   c-1)
#   bit 3: SE (r+1, c+1)   bit 7: NW (r-1, c-1)
_ZS_KERNEL = np.array(
    [
        [128.0, 1.0, 2.0],
        [64.0, 0.0, 4.0],
        [32.0, 16.0, 8.0],
    ],
    dtype=np.float32,
)

_DEG_KERNEL = np.array(
    [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ],
    dtype=np.uint8,
)


def _build_zhang_suen_luts() -> Tuple[np.ndarray, np.ndarray]:
    lut1 = np.zeros(256, dtype=np.bool_)
    lut2 = np.zeros(256, dtype=np.bool_)
    for m in range(256):
        p = [(m >> i) & 1 for i in range(8)]
        b = sum(p)
        if b < 2 or b > 6:
            continue
        a = 0
        for i in range(8):
            if p[i] == 0 and p[(i + 1) & 7] == 1:
                a += 1
        if a != 1:
            continue
        # Sub-iteration 1: P2*P4*P6 == 0 and P4*P6*P8 == 0
        if (p[0] & p[2] & p[4]) == 0 and (p[2] & p[4] & p[6]) == 0:
            lut1[m] = True
        # Sub-iteration 2: P2*P4*P8 == 0 and P2*P6*P8 == 0
        if (p[0] & p[2] & p[6]) == 0 and (p[0] & p[4] & p[6]) == 0:
            lut2[m] = True
    return lut1, lut2


_ZS_LUT1, _ZS_LUT2 = _build_zhang_suen_luts()


def skeletonize_binary(binary: np.ndarray, *, max_iters: int = 25) -> np.ndarray:
    """
    Fast 1px Zhang-Suen skeletonization of white-on-black binary schematic ink.

    Uses OpenCV ``filter2D`` with a bit-weighted 3x3 correlation kernel and
    precomputed 256-entry lookup tables with early convergence termination.
    Runs in ~10-50ms on 1200x800 images.
    """
    if binary is None or binary.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    skel = (binary > 0).astype(np.uint8)
    if not np.any(skel):
        return np.zeros_like(binary, dtype=np.uint8)

    for _ in range(max(1, int(max_iters))):
        changed = False
        nb = cv2.filter2D(skel, cv2.CV_8U, _ZS_KERNEL, borderType=cv2.BORDER_CONSTANT)
        rem1 = (skel != 0) & _ZS_LUT1[nb]
        if np.any(rem1):
            skel[rem1] = 0
            changed = True

        nb = cv2.filter2D(skel, cv2.CV_8U, _ZS_KERNEL, borderType=cv2.BORDER_CONSTANT)
        rem2 = (skel != 0) & _ZS_LUT2[nb]
        if np.any(rem2):
            skel[rem2] = 0
            changed = True

        if not changed:
            break

    return (skel * 255).astype(np.uint8)


def _strip_halftone_stipple(binary: np.ndarray) -> np.ndarray:
    """
    Strip 2D halftone stipple shading dot arrays (common in vintage service manuals
    such as Pioneer schematics) without breaking thin 1px strokes, 1D dotted/dashed
    lines, or isolated component marks.

    A connected component is removed only if:
      - It is a tiny dot blob (area <= 10px, max(w, h) <= 4px, fill >= 0.45)
        AND sits inside a 2D cluster of >= 3 other tiny dots within 28px whose
        neighbor cloud spans at least 7px in BOTH X and Y (so 1D dotted lines
        and isolated decimal points are never touched).
    """
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_lbl <= 5:
        return binary

    tiny_ids: List[int] = []
    tiny_pts: List[Tuple[float, float]] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area <= 10 and bw <= 4 and bh <= 4 and (area / float(max(1, bw * bh))) >= 0.45:
            tiny_ids.append(i)
            tiny_pts.append((float(centroids[i][0]), float(centroids[i][1])))

    if len(tiny_ids) < 6:
        return binary

    cell = 28.0
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, (cx, cy) in enumerate(tiny_pts):
        grid[(int(cx // cell), int(cy // cell))].append(idx)

    remove_ids: List[int] = []
    r2 = 28.0 * 28.0
    for idx, (cx, cy) in enumerate(tiny_pts):
        gx, gy = int(cx // cell), int(cy // cell)
        nbr_xs = [cx]
        nbr_ys = [cy]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for j in grid.get((gx + dx, gy + dy), ()):
                    if j == idx:
                        continue
                    nx, ny = tiny_pts[j]
                    if (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy) <= r2:
                        nbr_xs.append(nx)
                        nbr_ys.append(ny)
        if len(nbr_xs) >= 4 and (max(nbr_xs) - min(nbr_xs)) >= 7.0 and (max(nbr_ys) - min(nbr_ys)) >= 7.0:
            remove_ids.append(tiny_ids[idx])

    if not remove_ids:
        return binary

    out = binary.copy()
    lut = np.zeros(n_lbl, dtype=np.uint8)
    lut[remove_ids] = 1
    out[lut[labels] > 0] = 0
    return out


def _fill_stroke_pinholes(binary: np.ndarray, max_hole_area: int = 8) -> np.ndarray:
    """
    Fill tiny isolated white background pinholes (<= max_hole_area px) trapped
    inside upscaled foreground strokes so skeletonization never creates spurious
    micro-loops on curved coils or bold lines, without bridging any gap between strokes.
    """
    inv = cv2.bitwise_not(binary)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_lbl <= 2:
        return binary
    small_ids = [
        i for i in range(1, n_lbl)
        if int(stats[i, cv2.CC_STAT_AREA]) <= max_hole_area
        and int(stats[i, cv2.CC_STAT_WIDTH]) <= 4
        and int(stats[i, cv2.CC_STAT_HEIGHT]) <= 4
    ]
    if not small_ids:
        return binary
    out = binary.copy()
    lut = np.zeros(n_lbl, dtype=np.uint8)
    lut[small_ids] = 255
    out[lut[labels] > 0] = 255
    return out


# ---------------------------------------------------------------------------
# Geometry & Sampling Utilities
# ---------------------------------------------------------------------------

def _angle_diff_deg(a1: float, a2: float) -> float:
    d = abs((a1 - a2) % 180.0)
    return min(d, 180.0 - d)


def _orient_from_angle(angle_deg: float, tol: float = 12.0) -> str:
    if angle_deg <= tol or angle_deg >= (180.0 - tol):
        return "H"
    if (90.0 - tol) <= angle_deg <= (90.0 + tol):
        return "V"
    return "D"


def _sample_line_ink_fraction(
    binary: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    pad: int = 1,
    n_samples: Optional[int] = None,
) -> float:
    """Fraction of sampled points along segment (x1,y1)-(x2,y2) that hit ink within +-pad px."""
    h, w = binary.shape
    length = math.hypot(x2 - x1, y2 - y1)
    if n_samples is None:
        n_samples = max(5, min(64, int(round(length)) + 1))
    xs = np.linspace(x1, x2, n_samples)
    ys = np.linspace(y1, y2, n_samples)
    hits = 0
    for xf, yf in zip(xs, ys):
        xi = int(round(xf))
        yi = int(round(yf))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            continue
        if pad <= 0:
            if binary[yi, xi] > 0:
                hits += 1
        else:
            x0 = max(0, xi - pad)
            x1i = min(w, xi + pad + 1)
            y0 = max(0, yi - pad)
            y1i = min(h, yi + pad + 1)
            if np.any(binary[y0:y1i, x0:x1i] > 0):
                hits += 1
    return hits / float(max(1, n_samples))


def _sample_line_width(
    dist: np.ndarray, x1: float, y1: float, x2: float, y2: float, default_w: float
) -> float:
    """Estimate ink stroke thickness along a segment from the distance transform."""
    h, w = dist.shape
    n = max(3, min(15, int(math.hypot(x2 - x1, y2 - y1) / 4.0) + 1))
    xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(np.int32), 0, w - 1)
    ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(np.int32), 0, h - 1)
    vals = dist[ys, xs]
    nz = vals[vals > 0]
    if nz.size == 0:
        return default_w
    med = float(np.median(nz))
    return max(1.0, min(10.0, 2.0 * med - 0.8))


def _rect_edge_continuities(
    binary: np.ndarray, x: int, y: int, rw: int, rh: int, pad: int = 2
) -> Tuple[float, float, float, float]:
    """
    Return (top, bottom, left, right) ink continuity fractions in [0, 1].
    Pads strictly PERPENDICULAR to each edge so slight stroke misalignment never
    penalizes solid walls while small gaps between dashes are never artificially closed!
    """
    h, w = binary.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w - 1, x + rw), min(h - 1, y + rh)

    # Top & bottom horizontal edges: check vertical band [ey-pad..ey+pad] at each exact x
    xs = np.arange(x0, x1 + 1, dtype=np.int32)
    if xs.size == 0:
        c_top = c_bot = 0.0
    else:
        band_t = binary[max(0, y0 - pad) : min(h, y0 + pad + 1), xs]
        band_b = binary[max(0, y1 - pad) : min(h, y1 + pad + 1), xs]
        c_top = float(np.mean(np.any(band_t > 0, axis=0))) if band_t.size > 0 else 0.0
        c_bot = float(np.mean(np.any(band_b > 0, axis=0))) if band_b.size > 0 else 0.0

    # Left & right vertical edges: check horizontal band [ex-pad..ex+pad] at each exact y
    ys = np.arange(y0, y1 + 1, dtype=np.int32)
    if ys.size == 0:
        c_left = c_right = 0.0
    else:
        band_l = binary[ys, max(0, x0 - pad) : min(w, x0 + pad + 1)]
        band_r = binary[ys, max(0, x1 - pad) : min(w, x1 + pad + 1)]
        c_left = float(np.mean(np.any(band_l > 0, axis=1))) if band_l.size > 0 else 0.0
        c_right = float(np.mean(np.any(band_r > 0, axis=1))) if band_r.size > 0 else 0.0

    return (c_top, c_bot, c_left, c_right)


def _circle_ring_metrics(
    binary: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    band: float,
) -> Tuple[float, float, float]:
    """
    Validate a circle circumference on foreground binary ink + gradient field.
    Returns:
      - coverage: fraction of angular samples hitting ink within r +- band
      - max_gap_deg: largest contiguous empty angular gap in degrees
      - radial_align: mean |cos(angle(gradient, radial_vector))| at circumference hits
    """
    h, w = binary.shape
    n_ang = max(36, min(96, int(round(2.0 * math.pi * r))))
    angles = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    offsets = [-band, -0.5 * band, 0.0, 0.5 * band, band] if band >= 1.2 else [-band, 0.0, band]
    hit = np.zeros(n_ang, dtype=np.bool_)
    best_align = np.zeros(n_ang, dtype=np.float32)

    for dr in offsets:
        rr = max(0.5, r + dr)
        xs = np.round(cx + rr * cos_a).astype(np.int32)
        ys = np.round(cy + rr * sin_a).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if not np.any(valid):
            continue
        v_idx = np.nonzero(valid)[0]
        vx = xs[v_idx]
        vy = ys[v_idx]
        ink_here = binary[vy, vx] > 0
        hit[v_idx] |= ink_here

        # Evaluate radial gradient alignment on edge neighborhood (dr within +-band)
        gxv = gx[vy, vx]
        gyv = gy[vy, vx]
        gmag = np.hypot(gxv, gyv)
        strong = gmag > 25.0
        if np.any(strong):
            s_idx = v_idx[strong]
            align = np.abs(gxv[strong] * cos_a[s_idx] + gyv[strong] * sin_a[s_idx]) / gmag[strong]
            best_align[s_idx] = np.maximum(best_align[s_idx], align)

    coverage = float(np.mean(hit))
    if coverage <= 0.0:
        return (0.0, 360.0, 0.0)

    # Compute largest contiguous zero-run on the circular boolean array
    if np.all(hit):
        max_gap_deg = 0.0
    else:
        doubled = np.concatenate([hit, hit])
        max_run = 0
        cur_run = 0
        for val in doubled:
            if not val:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                cur_run = 0
        max_gap_deg = min(360.0, max_run * (360.0 / float(n_ang)))

    hit_align = best_align[hit]
    nz_align = hit_align[hit_align > 0.0]
    radial_align = float(np.mean(nz_align)) if nz_align.size > 0 else 0.0
    return (coverage, max_gap_deg, radial_align)


def _circle_interior_fill(
    binary: np.ndarray, cx: float, cy: float, r: float, stroke_w: float
) -> float:
    """Measure foreground ink ratio inside the interior disk of a circle."""
    h, w = binary.shape
    r_in = max(1.0, r - max(1.0, stroke_w * 0.7)) if r > 4.0 else max(1.0, r * 0.75)
    ri = int(math.ceil(r_in))
    x0 = max(0, int(round(cx)) - ri)
    x1 = min(w, int(round(cx)) + ri + 1)
    y0 = max(0, int(round(cy)) - ri)
    y1 = min(h, int(round(cy)) + ri + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_in * r_in)
    cnt = int(np.sum(disk))
    if cnt == 0:
        return 0.0
    patch = binary[y0:y1, x0:x1]
    return float(np.sum((patch > 0) & disk)) / float(cnt)


def _triangle_apex_dir(vertices: Sequence[Tuple[float, float]]) -> str:
    """
    Determine exact apex direction ("L", "R", "U", "D") of a 3-vertex triangle.

    Identifies the flat H/V base edge (or most symmetric isosceles base edge)
    and computes the vector from the base midpoint to the opposite apex vertex.
    """
    pts = [(float(v[0]), float(v[1])) for v in vertices[:3]]
    best_idx = 0
    best_score = -1e9
    for apex_i in range(3):
        a = pts[apex_i]
        b = pts[(apex_i + 1) % 3]
        c = pts[(apex_i + 2) % 3]
        bx, by = c[0] - b[0], c[1] - b[1]
        base_len = math.hypot(bx, by)
        if base_len < 1e-3:
            continue
        side1 = math.hypot(a[0] - b[0], a[1] - b[1])
        side2 = math.hypot(a[0] - c[0], a[1] - c[1])
        max_side = max(side1, side2, 1e-3)
        hv_align = max(abs(bx), abs(by)) / base_len
        hv_bonus = 2.0 if hv_align >= 0.94 else (0.8 if hv_align >= 0.85 else 0.0)
        sym_score = 1.0 - abs(side1 - side2) / max_side
        mx, my = 0.5 * (b[0] + c[0]), 0.5 * (b[1] + c[1])
        h_vec = math.hypot(a[0] - mx, a[1] - my)
        score = hv_bonus + 1.5 * sym_score + 0.25 * (h_vec / max(base_len, 1.0))
        if score > best_score:
            best_score = score
            best_idx = apex_i

    apex = pts[best_idx]
    b = pts[(best_idx + 1) % 3]
    c = pts[(best_idx + 2) % 3]
    mx, my = 0.5 * (b[0] + c[0]), 0.5 * (b[1] + c[1])
    dx = apex[0] - mx
    dy = apex[1] - my
    if abs(dx) >= abs(dy):
        return "R" if dx >= 0 else "L"
    return "D" if dy >= 0 else "U"


# ---------------------------------------------------------------------------
# Triangle Detection (Hollow from binary contours + Filled via full-binary opening)
# ---------------------------------------------------------------------------

def _extract_hollow_triangles(
    binary: np.ndarray, stroke_w: float
) -> List[VecTriangle]:
    """Extract hollow 3-vertex triangles (op-amps, ground triangles, hollow diodes)."""
    h, w = binary.shape
    img_area = float(h * w)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]

    candidates: List[VecTriangle] = []
    for idx, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 30.0 or area > img_area * 0.20:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if max(bw, bh) < 9 or min(bw, bh) < 7:
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 2.6:
            continue

        perim = cv2.arcLength(cnt, True)
        if perim < 22.0:
            continue

        tri_pts: Optional[np.ndarray] = None
        for eps_f in (0.045, 0.065, 0.085):
            approx = cv2.approxPolyDP(cnt, eps_f * perim, True)
            if len(approx) == 3:
                tri_pts = approx.reshape(3, 2).astype(np.float64)
                break

        if tri_pts is None:
            hull = cv2.convexHull(cnt)
            h_area = cv2.contourArea(hull)
            if h_area > 0 and (h_area / area) <= 1.22:
                h_perim = cv2.arcLength(hull, True)
                for eps_f in (0.045, 0.065):
                    approx = cv2.approxPolyDP(hull, eps_f * h_perim, True)
                    if len(approx) == 3:
                        tri_pts = approx.reshape(3, 2).astype(np.float64)
                        break

        if tri_pts is None:
            continue

        tri_enc_area, _ = cv2.minEnclosingTriangle(cnt.astype(np.float32))
        if tri_enc_area <= 0 or (area / tri_enc_area) < 0.72:
            continue

        circ = 4.0 * math.pi * area / (perim * perim)
        if circ > 0.78:
            continue

        is_hole = (hier[idx][3] >= 0)
        cx = float(np.mean(tri_pts[:, 0]))
        cy = float(np.mean(tri_pts[:, 1]))
        if is_hole:
            expand = max(0.8, stroke_w * 0.55)
            expanded = []
            for vx, vy in tri_pts:
                dx, dy = vx - cx, vy - cy
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    expanded.append((vx + dx / d * expand, vy + dy / d * expand))
                else:
                    expanded.append((vx, vy))
            verts = expanded
        else:
            verts = [(float(vx), float(vy)) for vx, vy in tri_pts]

        pad = max(2, int(round(stroke_w)))
        edge_ok = True
        for i in range(3):
            p1 = verts[i]
            p2 = verts[(i + 1) % 3]
            if _sample_line_ink_fraction(binary, p1[0], p1[1], p2[0], p2[1], pad=pad) < 0.65:
                edge_ok = False
                break
        if not edge_ok:
            continue

        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        tx0, ty0 = max(0, int(math.floor(min(xs)))), max(0, int(math.floor(min(ys))))
        tx1, ty1 = min(w - 1, int(math.ceil(max(xs)))), min(h - 1, int(math.ceil(max(ys))))
        tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
        tri_poly = np.array(verts, dtype=np.float32)
        t_area = float(cv2.contourArea(tri_poly))
        if t_area < 40.0:
            continue

        mask_local = np.zeros((th + 2, tw + 2), dtype=np.uint8)
        shifted = np.round(tri_poly - np.array([tx0 - 1, ty0 - 1], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(mask_local, shifted, 255)
        ek = max(3, int(round(stroke_w * 1.5)) | 1)
        eroded = cv2.erode(mask_local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
        er_cnt = int(np.sum(eroded > 0))
        if er_cnt > 4:
            roi = binary[max(0, ty0 - 1) : min(h, ty0 + th + 1), max(0, tx0 - 1) : min(w, tx0 + tw + 1)]
            eh, ew = roi.shape
            fill_r = float(np.sum((roi > 0) & (eroded[:eh, :ew] > 0))) / float(max(1, np.sum(eroded[:eh, :ew] > 0)))
        else:
            fill_r = 0.0 if is_hole else 0.7

        apex_dir = _triangle_apex_dir(verts)
        candidates.append(
            VecTriangle(
                id=0,
                vertices=verts,
                cx=float(np.mean(xs)),
                cy=float(np.mean(ys)),
                area=t_area,
                apex_dir=apex_dir,
                bbox=(tx0, ty0, tw, th),
                is_filled=(fill_r > 0.60),
            )
        )

    return _dedup_triangles(candidates)


def _extract_filled_triangles(
    binary: np.ndarray, stroke_w: float, is_dense_sheet: bool
) -> List[VecTriangle]:
    """
    Isolate solid/filled triangles (diodes, Zeners, LEDs) via multi-scale
    morphological opening on the FULL binary image (so inline wires never slice
    diode bodies in half!), then validate using ``cv2.minEnclosingTriangle``
    and rectangular-fill exclusion.
    """
    h, w = binary.shape
    # Multi-scale opening kernels strictly larger than normal wire stroke width
    k_min = max(3, int(math.ceil(stroke_w * 1.15)) | 1)
    k_sizes = [k for k in (3, 5, 7) if k >= k_min]
    if is_dense_sheet:
        k_sizes = [k for k in k_sizes if k <= 5] or [3]
    min_tri_area = max(35.0, (stroke_w * stroke_w) * 9.0)

    candidates: List[VecTriangle] = []
    for k in k_sizes:
        if k >= 7 and stroke_w < 1.6:
            continue
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kern)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 18.0 or area > 2000.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if max(bw, bh) < 6 or min(bw, bh) < 5:
                continue
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if aspect > 2.2:
                continue

            # True solid triangle is convex (solidity >= 0.78 for k=3, >= 0.84 for k>=5)
            rect_fill = area / float(max(1, bw * bh))
            if rect_fill > 0.70:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            min_sol = 0.70 if k == 3 else 0.84
            if hull_area <= 0 or (area / hull_area) < min_sol:
                continue

            perim = cv2.arcLength(cnt, True)
            if perim < 15.0:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ > 0.75:
                continue  # Circular blob / junction dot

            tri_enc_area, tri_raw = cv2.minEnclosingTriangle(cnt.astype(np.float32))
            if tri_raw is None or tri_enc_area <= 0:
                continue
            tri_ratio = area / float(tri_enc_area)
            min_tr = 0.62 if k == 3 else 0.67
            if tri_ratio < min_tr:
                continue

            tri_pts = tri_raw.reshape(3, 2).astype(np.float64)
            cx = float(np.mean(tri_pts[:, 0]))
            cy = float(np.mean(tri_pts[:, 1]))
            expand = min(2.2, k * 0.35)
            verts: List[Tuple[float, float]] = []
            for vx, vy in tri_pts:
                dx, dy = vx - cx, vy - cy
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    verts.append((vx + dx / d * expand, vy + dy / d * expand))
                else:
                    verts.append((vx, vy))

            tri_poly = np.array(verts, dtype=np.float32)
            t_area = float(cv2.contourArea(tri_poly))
            if t_area < min_tri_area or t_area > 2200.0:
                continue

            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            tx0, ty0 = max(0, int(math.floor(min(xs)))), max(0, int(math.floor(min(ys))))
            tx1, ty1 = min(w - 1, int(math.ceil(max(xs)))), min(h - 1, int(math.ceil(max(ys))))
            tw, th = max(1, tx1 - tx0), max(1, ty1 - ty0)
            if max(tw, th) < 8 or min(tw, th) < 6:
                continue

            has_hv_base = False
            for i in range(3):
                p1, p2 = verts[i], verts[(i + 1) % 3]
                el = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if el > 1e-3 and max(abs(p2[0] - p1[0]), abs(p2[1] - p1[1])) / el >= 0.88:
                    has_hv_base = True
                    break
            if not has_hv_base:
                continue

            mask_local = np.zeros((th + 1, tw + 1), dtype=np.uint8)
            shifted = np.round(tri_poly - np.array([tx0, ty0], dtype=np.float32)).astype(np.int32)
            cv2.fillConvexPoly(mask_local, shifted, 255)
            roi = binary[ty0 : ty0 + th + 1, tx0 : tx0 + tw + 1]
            rh_r, rw_r = roi.shape
            m_sub = mask_local[:rh_r, :rw_r] > 0
            m_cnt = int(np.sum(m_sub))
            if m_cnt < 15:
                continue
            fill_ratio = float(np.sum((roi > 0) & m_sub)) / float(m_cnt)
            min_fill = 0.62 if k == 3 else 0.68
            if fill_ratio < min_fill:
                continue

            apex_dir = _triangle_apex_dir(verts)
            candidates.append(
                VecTriangle(
                    id=0,
                    vertices=verts,
                    cx=float(np.mean(xs)),
                    cy=float(np.mean(ys)),
                    area=t_area,
                    apex_dir=apex_dir,
                    bbox=(tx0, ty0, tw, th),
                    is_filled=True,
                )
            )

    # Pass B: Separate solid diode/Zener triangles fused directly to a thick cathode bar
    # (common in bold hi-res vintage scans where a 5-9px cathode bar survives k=5 opening
    # and stays glued to the triangle apex, forming an arrow/T-composite blob).
    k_sep = max(5, int(math.ceil(stroke_w * 1.35)) | 1)
    if (not is_dense_sheet) and k_sep <= 7:
        kern_sep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sep, k_sep))
        opened_sep = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kern_sep)
        sep_cnts, _ = cv2.findContours(opened_sep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sep_cnts:
            area = cv2.contourArea(cnt)
            if area < 200.0 or area > 2200.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if max(bw, bh) < 16 or max(bw, bh) > 64 or min(bw, bh) < 14 or min(bw, bh) > 56:
                continue
            if max(bw, bh) / float(max(1, min(bw, bh))) > 2.1:
                continue
            if area / float(max(1, bw * bh)) < 0.34:
                continue

            # Build tight local contour mask & raw binary ROI
            x0r, y0r = max(0, bx), max(0, by)
            x1r, y1r = min(w, bx + bw), min(h, by + bh)
            rw, rh = x1r - x0r, y1r - y0r
            if rw < 14 or rh < 14:
                continue
            cnt_mask = np.zeros((rh, rw), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt - np.array([[[x0r, y0r]]], dtype=cnt.dtype)], -1, 255, -1)
            raw_roi = binary[y0r:y1r, x0r:x1r] > 0
            # Combine contour mask with a tiny 1px dilation intersected with raw binary to restore crisp edges
            body_roi = raw_roi & (cv2.dilate(cnt_mask, np.ones((3, 3), dtype=np.uint8)) > 0)

            best_tri_cand: Optional[Tuple[float, VecTriangle]] = None
            for axis in ("V", "H"):
                # Project along main axis: length L, perpendicular cross-section width W_max
                mat = body_roi if axis == "V" else body_roi.T
                L, W = mat.shape
                if L < 16 or W < 14:
                    continue
                ink_cnts = np.sum(mat, axis=1).astype(np.float64)
                spans = np.zeros(L, dtype=np.float64)
                c_lo = np.zeros(L, dtype=np.float64)
                c_hi = np.zeros(L, dtype=np.float64)
                for ri in range(L):
                    nz = np.nonzero(mat[ri])[0]
                    if nz.size > 0:
                        c_lo[ri] = float(nz[0])
                        c_hi[ri] = float(nz[-1])
                        spans[ri] = float(nz[-1] - nz[0] + 1)

                max_span = float(np.max(spans))
                if max_span < 14.0:
                    continue

                for apex_at_start in (True, False):
                    sp = spans if apex_at_start else spans[::-1]
                    ic = ink_cnts if apex_at_start else ink_cnts[::-1]
                    lo_a = c_lo if apex_at_start else c_lo[::-1]
                    hi_a = c_hi if apex_at_start else c_hi[::-1]

                    # Try separating a flat cathode bar of thickness 4..13px at index 0..cut
                    max_cut = min(13, L // 2)
                    for cut in range(4, max_cut + 1):
                        body_len = L - cut
                        if body_len < 10:
                            continue
                        bar_sp = sp[:cut]
                        bar_max = float(np.max(bar_sp))
                        if bar_max < max(15.0, 0.72 * max_span):
                            continue
                        # Bar must be reasonably uniform solid ink (not a single pixel spike)
                        if float(np.mean(bar_sp)) < 0.65 * bar_max:
                            continue

                        # Sharp drop into apex neck right after cathode bar
                        neck_sp = float(np.min(sp[cut : min(L, cut + 3)]))
                        if neck_sp <= 0.0 or neck_sp > 0.70 * bar_max:
                            continue

                        # Body section [cut..L] must be SOLID (no hatched polcap slits!)
                        b_sp = sp[cut:]
                        b_ic = ic[cut:]
                        valid_b = b_sp > 0
                        if int(np.sum(valid_b)) < body_len - 1:
                            continue
                        solidity_rows = b_ic[valid_b] / np.maximum(1.0, b_sp[valid_b])
                        med_row_solid = float(np.median(solidity_rows))
                        min_row_solid = float(np.percentile(solidity_rows, 20))
                        if med_row_solid < 0.86 or min_row_solid < 0.78:
                            continue  # Rejects Pioneer hatched polcaps (row solidity ~0.55-0.72)!

                        # Monotonic linear taper from narrow apex neck to wide flat base
                        t1 = max(2, body_len // 3)
                        t2 = max(t1 + 2, (2 * body_len) // 3)
                        w_near = float(np.mean(b_sp[:t1]))
                        w_mid = float(np.mean(b_sp[t1:t2]))
                        w_far = float(np.mean(b_sp[t2:]))
                        if w_far < max(15.0, 0.72 * max_span):
                            continue
                        if w_far < w_near + max(4.5, 0.25 * w_far):
                            continue
                        if not (w_near + 0.10 * (w_far - w_near) <= w_mid <= w_far + 2.5):
                            continue
                        # Reject polcap-like U-shaped profile where middle narrows below near
                        if float(np.min(b_sp[t1:t2])) < w_near - 2.5:
                            continue
                        # Verify base is near the far end (not tapering back down like a diamond/circle)
                        w_end = float(np.mean(b_sp[max(0, body_len - 3) :]))
                        if w_end < 0.70 * w_far:
                            continue

                        # Compute triangle vertices cleanly in image coordinates
                        base_rows = range(max(0, body_len - 4), body_len)
                        base_lo = float(np.median([lo_a[cut + r] for r in base_rows]))
                        base_hi = float(np.median([hi_a[cut + r] for r in base_rows]))
                        base_len = base_hi - base_lo
                        if base_len < 12.0:
                            continue
                        apex_perp = 0.5 * (base_lo + base_hi)
                        # Check symmetry of apex neck relative to base center
                        neck_mid = 0.5 * (lo_a[cut] + hi_a[cut])
                        if abs(neck_mid - apex_perp) > max(5.0, 0.25 * base_len):
                            continue

                        # Map (main_coord, perp_coord) back to image (x, y)
                        if apex_at_start:
                            m_apex = float(max(0, cut - 1))
                            m_base = float(L - 1)
                        else:
                            m_apex = float(min(L - 1, L - cut))
                            m_base = 0.0

                        if axis == "V":
                            verts_sep = [
                                (x0r + apex_perp, y0r + m_apex),
                                (x0r + base_lo, y0r + m_base),
                                (x0r + base_hi, y0r + m_base),
                            ]
                            adir = "U" if apex_at_start else "D"
                        else:
                            verts_sep = [
                                (x0r + m_apex, y0r + apex_perp),
                                (x0r + m_base, y0r + base_lo),
                                (x0r + m_base, y0r + base_hi),
                            ]
                            adir = "L" if apex_at_start else "R"

                        tri_poly = np.array(verts_sep, dtype=np.float32)
                        t_area = float(cv2.contourArea(tri_poly))
                        if t_area < _sarea("vec_opamp_tri_min_area") or t_area > _sarea("vec_opamp_tri_max_area"):
                            continue

                        xs_s = [v[0] for v in verts_sep]
                        ys_s = [v[1] for v in verts_sep]
                        tx0 = max(0, int(math.floor(min(xs_s))))
                        ty0 = max(0, int(math.floor(min(ys_s))))
                        tx1 = min(w - 1, int(math.ceil(max(xs_s))))
                        ty1 = min(h - 1, int(math.ceil(max(ys_s))))
                        tw_s, th_s = max(1, tx1 - tx0), max(1, ty1 - ty0)

                        # Verify solid ink inside the triangle polygon on full binary
                        mask_loc = np.zeros((th_s + 1, tw_s + 1), dtype=np.uint8)
                        sh = np.round(tri_poly - np.array([tx0, ty0], dtype=np.float32)).astype(np.int32)
                        cv2.fillConvexPoly(mask_loc, sh, 255)
                        roi_b = binary[ty0 : ty0 + th_s + 1, tx0 : tx0 + tw_s + 1]
                        rh_b, rw_b = roi_b.shape
                        msub = mask_loc[:rh_b, :rw_b] > 0
                        mcnt = int(np.sum(msub))
                        if mcnt < 40:
                            continue
                        t_fill = float(np.sum((roi_b > 0) & msub)) / float(mcnt)
                        if t_fill < 0.78:
                            continue

                        score = med_row_solid + 0.5 * ((w_far - w_near) / max(1.0, w_far)) + 0.3 * t_fill
                        vt = VecTriangle(
                            id=0,
                            vertices=verts_sep,
                            cx=float(np.mean(xs_s)),
                            cy=float(np.mean(ys_s)),
                            area=round(t_area, 1),
                            apex_dir=adir,
                            bbox=(tx0, ty0, tw_s, th_s),
                            is_filled=True,
                        )
                        if best_tri_cand is None or score > best_tri_cand[0]:
                            best_tri_cand = (score, vt)

            if best_tri_cand is not None:
                candidates.append(best_tri_cand[1])

    return _dedup_triangles(candidates)


def _dedup_triangles(tris: List[VecTriangle]) -> List[VecTriangle]:
    if not tris:
        return []
    tris_sorted = sorted(tris, key=lambda t: (0 if not t.is_filled else 1, -t.area))
    kept: List[VecTriangle] = []
    for t in tris_sorted:
        td = math.hypot(t.bbox[2], t.bbox[3])
        dup = False
        for k in kept:
            kd = math.hypot(k.bbox[2], k.bbox[3])
            if math.hypot(t.cx - k.cx, t.cy - k.cy) <= max(10.0, 0.45 * min(td, kd)):
                dup = True
                break
        if not dup:
            kept.append(t)
    return kept


# ---------------------------------------------------------------------------
# Orthogonal Wire Extraction + Collinear Merging + Junction Detection
# ---------------------------------------------------------------------------

def _extract_raw_hv_runs(
    binary: np.ndarray,
    min_len: int,
    gap_bridge: int,
    stroke_w: float,
    plate_max_len: int,
) -> List[Tuple[int, int, int, int, str, float]]:
    """
    Return raw orthogonal segments (x1, y1, x2, y2, 'H'|'V', avg_thickness) via directional opening.
    Uses conservative 1-2px morphological closing so capacitor plate gaps (4-8px) are never
    blindly bridged before gap-aware collinear merging.
    """
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kern)
    v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kern)

    if gap_bridge > 0:
        # Only bridge tiny 1-2px scan dropouts morphologically; wider wire breaks
        # are merged safely in gap-aware `_merge_collinear_hv` (which checks for cap plates!)
        gb = max(1, min(2, int(gap_bridge)))
        h_mask = cv2.morphologyEx(
            h_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gb, 1))
        )
        v_mask = cv2.morphologyEx(
            v_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, gb))
        )

    short_max_t = max(7, int(round(stroke_w * 2.5)))
    # Allow slightly wider bounding height/width on long bold power/ground buses with attached dots,
    # while bounding mean thickness `avg_t` so solid rectangular blocks remain rejected.
    long_max_t = max(12, int(round(stroke_w * 4.5)))
    long_max_avg_t = max(9.5, stroke_w * 3.3)
    raw: List[Tuple[int, int, int, int, str, float]] = []

    n_h, _, stats_h, centroids_h = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for i in range(1, n_h):
        x = int(stats_h[i, cv2.CC_STAT_LEFT])
        y = int(stats_h[i, cv2.CC_STAT_TOP])
        bw = int(stats_h[i, cv2.CC_STAT_WIDTH])
        bh = int(stats_h[i, cv2.CC_STAT_HEIGHT])
        area = int(stats_h[i, cv2.CC_STAT_AREA])
        max_t = short_max_t if bw < plate_max_len else long_max_t
        if bw < min_len or bh > max_t:
            continue
        avg_t = area / float(max(1, bw))
        if bw >= plate_max_len and avg_t > long_max_avg_t:
            continue
        yc = int(round(float(centroids_h[i][1])))
        raw.append((x, yc, x + bw, yc, "H", avg_t))

    n_v, _, stats_v, centroids_v = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
    for i in range(1, n_v):
        x = int(stats_v[i, cv2.CC_STAT_LEFT])
        y = int(stats_v[i, cv2.CC_STAT_TOP])
        bw = int(stats_v[i, cv2.CC_STAT_WIDTH])
        bh = int(stats_v[i, cv2.CC_STAT_HEIGHT])
        area = int(stats_v[i, cv2.CC_STAT_AREA])
        max_t = short_max_t if bh < plate_max_len else long_max_t
        if bh < min_len or bw > max_t:
            continue
        avg_t = area / float(max(1, bh))
        if bh >= plate_max_len and avg_t > long_max_avg_t:
            continue
        xc = int(round(float(centroids_v[i][0])))
        raw.append((xc, y, xc, y + bh, "V", avg_t))

    return raw


def _detect_dash_dot_borders(
    raw_segs: List[Tuple[int, int, int, int, str, float]],
    binary: np.ndarray,
    stroke_w: float,
) -> Tuple[
    List[Tuple[int, int, int, int, str, float]],
    List[VecSegment],
    List[Tuple[int, int, int, int]],
]:
    """
    Detect periodic dash-dot (`— · — · —`) PCB assembly / shield boundary lines
    (standard in Pioneer / JIS service manuals) and separate them from electrical wires.

    Returns:
      - kept_raw_segs: raw_segs with dash-dot border runs removed
      - border_segments: merged full-span VecSegment(role="border") for each detected border track
      - erase_dashes: individual (x1, y1, x2, y2) dash & dot ink intervals to mask out of sym_only
    """
    h, w = binary.shape
    if not raw_segs:
        return raw_segs, [], []

    track_tol = max(4, int(round(stroke_w * 1.8)))
    band_half = max(2, int(round(stroke_w * 0.85)))
    float_off = max(5, int(round(stroke_w * 1.8)) + 2)

    drop_indices: set[int] = set()
    border_segments: List[VecSegment] = []
    erase_dashes: List[Tuple[int, int, int, int]] = []

    for orient in ("H", "V"):
        indexed = [(i, s) for i, s in enumerate(raw_segs) if s[4] == orient]
        if not indexed:
            continue
        if orient == "H":
            indexed.sort(key=lambda it: it[1][1])
        else:
            indexed.sort(key=lambda it: it[1][0])

        # Cluster collinear segments along the same track
        clusters: List[List[Tuple[int, Tuple[int, int, int, int, str, float]]]] = []
        for it in indexed:
            coord = it[1][1] if orient == "H" else it[1][0]
            if not clusters:
                clusters.append([it])
            else:
                prev_coord = clusters[-1][0][1][1] if orient == "H" else clusters[-1][0][1][0]
                if abs(coord - prev_coord) <= track_tol:
                    clusters[-1].append(it)
                else:
                    clusters.append([it])

        axis_len = w if orient == "H" else h
        perp_len = h if orient == "H" else w

        for cl in clusters:
            if len(cl) < 2:
                # Even a single long dash near edge could have a second dash slightly shorter than min_len;
                # require at least 110px span or >=2 runs to inspect
                s0 = cl[0][1]
                span0 = abs(s0[2] - s0[0]) if orient == "H" else abs(s0[3] - s0[1])
                if span0 < 50:
                    continue

            coord = int(round(float(np.median([s[1] if orient == "H" else s[0] for _, s in cl]))))
            p_lo = max(0, coord - band_half)
            p_hi = min(perp_len, coord + band_half + 1)
            if orient == "H":
                line_ink = np.any(binary[p_lo:p_hi, :] > 0, axis=0)
            else:
                line_ink = np.any(binary[:, p_lo:p_hi] > 0, axis=1)

            # Build run-length encoding: (is_ink, start, end_excl, length)
            runs: List[Tuple[bool, int, int, int]] = []
            cur = bool(line_ink[0])
            st_i = 0
            for pos in range(1, axis_len):
                val = bool(line_ink[pos])
                if val != cur:
                    runs.append((cur, st_i, pos, pos - st_i))
                    cur = val
                    st_i = pos
            runs.append((cur, st_i, axis_len, axis_len - st_i))

            def _is_floating_dot(d0: int, d1: int) -> bool:
                """Verify short dot is strictly floating (no perpendicular wire crossing it)."""
                a0 = max(0, d0 - 1)
                a1 = min(axis_len, d1 + 1)
                if a1 <= a0:
                    return False
                for side_sign in (-1, 1):
                    p_chk = coord + side_sign * float_off
                    if 0 <= p_chk < perp_len:
                        p_a = max(0, p_chk - 1)
                        p_b = min(perp_len, p_chk + 2)
                        if orient == "H":
                            frac = float(np.mean(binary[p_a:p_b, a0:a1] > 0))
                        else:
                            frac = float(np.mean(binary[a0:a1, p_a:p_b] > 0))
                        if frac > 0.18:
                            return False
                return True

            # Find all dash-gap-dot-gap-dash motifs:
            #   runs[k-2]=LongDash, runs[k-1]=Gap, runs[k]=ShortFloatingDot, runs[k+1]=Gap, runs[k+2]=LongDash
            motifs: List[Tuple[int, int, int, int, int]] = []  # (dash1_idx, dot_idx, dash2_idx, span_lo, span_hi)
            for k in range(2, len(runs) - 2):
                is_ink, d0, d1, d_len = runs[k]
                if not is_ink or not (3 <= d_len <= 20):
                    continue
                g1_ink, _, _, g1_len = runs[k - 1]
                g2_ink, _, _, g2_len = runs[k + 1]
                if g1_ink or g2_ink:
                    continue
                if not (3 <= g1_len <= 28 and 3 <= g2_len <= 28):
                    continue
                r1_ink, r1_0, r1_1, r1_len = runs[k - 2]
                r2_ink, r2_0, r2_1, r2_len = runs[k + 2]
                if not r1_ink or not r2_ink:
                    continue
                if r1_len < 22 or r2_len < 22:
                    continue
                if d_len > 0.48 * min(r1_len, r2_len):
                    continue
                if not _is_floating_dot(d0, d1):
                    continue
                motifs.append((k - 2, k, k + 2, r1_0, r2_1))

            if not motifs:
                continue

            # Group motifs into contiguous dash-dot border chains (allowing terminal circles <= 220px gap)
            chains: List[List[Tuple[int, int, int, int, int]]] = [[motifs[0]]]
            for mf in motifs[1:]:
                if mf[3] <= chains[-1][-1][4] + 220:
                    chains[-1].append(mf)
                else:
                    chains.append([mf])

            for ch in chains:
                n_dots = len(ch)
                c_lo = ch[0][3]
                c_hi = ch[-1][4]
                near_edge = (c_lo <= 45) or (c_hi >= axis_len - 45)
                # Confirm chain: >= 2 floating dash-dot-dash cycles, OR 1 cycle near tile border with long dashes
                if n_dots < 2:
                    if not near_edge:
                        continue
                    r1_len = runs[ch[0][0]][3]
                    r2_len = runs[ch[0][2]][3]
                    if min(r1_len, r2_len) < 35:
                        continue

                # Expand chain ends by 1 adjacent dash/dot if separated only by a small dash-dot gap or terminal pin
                run_idx_lo = ch[0][0]
                run_idx_hi = ch[-1][2]
                while run_idx_lo >= 2:
                    g_ink, _, _, g_len = runs[run_idx_lo - 1]
                    p_ink, p0, p1, p_len = runs[run_idx_lo - 2]
                    if (not g_ink) and g_len <= 28 and p_ink and (3 <= p_len <= 115):
                        if p_len <= 20 and not _is_floating_dot(p0, p1):
                            break
                        run_idx_lo -= 2
                    else:
                        break
                while run_idx_hi + 2 < len(runs):
                    g_ink, _, _, g_len = runs[run_idx_hi + 1]
                    n_ink, n0, n1, n_len = runs[run_idx_hi + 2]
                    if (not g_ink) and g_len <= 28 and n_ink and (3 <= n_len <= 115):
                        if n_len <= 20 and not _is_floating_dot(n0, n1):
                            break
                        run_idx_hi += 2
                    else:
                        break

                span_lo = runs[run_idx_lo][1]
                span_hi = runs[run_idx_hi][2]

                # Drop every raw_hv segment on this track that falls inside the dash-dot span
                for idx_r, s_r in cl:
                    s_a = min(s_r[0], s_r[2]) if orient == "H" else min(s_r[1], s_r[3])
                    s_b = max(s_r[0], s_r[2]) if orient == "H" else max(s_r[1], s_r[3])
                    ov = min(s_b, span_hi + 12) - max(s_a, span_lo - 12)
                    if ov >= 0.50 * max(1, s_b - s_a):
                        drop_indices.add(idx_r)

                # Emit full-span border VecSegment for downstream consumers (@wire-topo, @elem-cls)
                if orient == "H":
                    border_segments.append(
                        VecSegment(
                            id=0,
                            x1=float(span_lo),
                            y1=float(coord),
                            x2=float(span_hi),
                            y2=float(coord),
                            length=round(float(span_hi - span_lo), 2),
                            angle_deg=0.0,
                            width=round(stroke_w, 2),
                            orient="H",
                            role="border",
                        )
                    )
                else:
                    border_segments.append(
                        VecSegment(
                            id=0,
                            x1=float(coord),
                            y1=float(span_lo),
                            x2=float(coord),
                            y2=float(span_hi),
                            length=round(float(span_hi - span_lo), 2),
                            angle_deg=90.0,
                            width=round(stroke_w, 2),
                            orient="V",
                            role="border",
                        )
                    )

                # Record individual dash/dot ink spans to mask out of sym_only (preserving crossing wires!)
                for ri in range(run_idx_lo, run_idx_hi + 1):
                    r_ink, r0, r1, r_len = runs[ri]
                    if not r_ink or r_len < 3:
                        continue
                    # Only erase dash/dot runs that are thin (not a wide terminal ring or crossing block)
                    if orient == "H":
                        erase_dashes.append((r0, coord, r1, coord))
                    else:
                        erase_dashes.append((coord, r0, coord, r1))

    kept = [s for i, s in enumerate(raw_segs) if i not in drop_indices]
    return kept, border_segments, erase_dashes


def _detect_page_border_flags(
    raw_segs: List[Tuple[int, int, int, int, str, float]], w: int, h: int
) -> Tuple[bool, int]:
    """
    Return (has_four_sided_page_frame, border_margin).
    Requires all 4 edges (top, bottom, left, right) so a real top power rail
    or bottom ground rail on tightly-cropped schematics is never stripped.
    """
    margin = max(16, int(round(min(w, h) * 0.025)))
    top_cov = sum(abs(x2 - x1) for x1, y1, x2, y2, o, _ in raw_segs if o == "H" and y1 <= margin)
    bot_cov = sum(abs(x2 - x1) for x1, y1, x2, y2, o, _ in raw_segs if o == "H" and y1 >= h - margin)
    left_cov = sum(abs(y2 - y1) for x1, y1, x2, y2, o, _ in raw_segs if o == "V" and x1 <= margin)
    right_cov = sum(abs(y2 - y1) for x1, y1, x2, y2, o, _ in raw_segs if o == "V" and x1 >= w - margin)
    has_frame = (
        top_cov > w * 0.80
        and bot_cov > w * 0.80
        and left_cov > h * 0.80
        and right_cov > h * 0.80
    )
    return has_frame, margin


def _is_border_run(
    seg: Tuple[int, int, int, int, str, float], has_frame: bool, margin: int, w: int, h: int
) -> bool:
    if not has_frame:
        return False
    x1, y1, x2, y2, o, _ = seg
    if o == "H" and (y1 <= margin or y1 >= h - margin) and abs(x2 - x1) > w * 0.70:
        return True
    if o == "V" and (x1 <= margin or x1 >= w - margin) and abs(y2 - y1) > h * 0.70:
        return True
    return False


def _is_triangle_base_edge(
    seg: Tuple[int, int, int, int, str, float], triangles: List[VecTriangle], tol: float = 4.5
) -> bool:
    """Return True if an H/V segment lies strictly along a detected triangle's base edge."""
    if not triangles:
        return False
    x1, y1, x2, y2, o, _ = seg
    for tri in triangles:
        verts = tri.vertices
        for i in range(3):
            p1, p2 = verts[i], verts[(i + 1) % 3]
            if o == "V":
                if abs(p1[0] - p2[0]) <= tol:
                    ex = 0.5 * (p1[0] + p2[0])
                    ey0, ey1 = min(p1[1], p2[1]), max(p1[1], p2[1])
                    if abs(x1 - ex) <= tol and y1 >= ey0 - tol and y2 <= ey1 + tol:
                        return True
            else:
                if abs(p1[1] - p2[1]) <= tol:
                    ey = 0.5 * (p1[1] + p2[1])
                    ex0, ex1 = min(p1[0], p2[0]), max(p1[0], p2[0])
                    if abs(y1 - ey) <= tol and x1 >= ex0 - tol and x2 <= ex1 + tol:
                        return True
    return False


def _has_floating_ends(
    binary: np.ndarray, seg: Tuple[int, int, int, int, str, float]
) -> bool:
    """
    Return True if neither endpoint of an H/V bar has a perpendicular wire
    or collinear continuation attached (characteristic of inductor/transformer iron core bars).
    """
    h, w = binary.shape
    x1, y1, x2, y2, o, _ = seg
    if o == "H":
        for ex in (x1, x2):
            x_lo, x_hi = max(0, ex - 2), min(w, ex + 3)
            above = (y1 >= 10) and np.any(binary[y1 - 10 : y1 - 5, x_lo:x_hi] > 0)
            below = (y1 + 10 < h) and np.any(binary[y1 + 6 : y1 + 11, x_lo:x_hi] > 0)
            if above or below:
                return False
        if x1 >= 9 and np.any(binary[max(0, y1 - 1) : min(h, y1 + 2), x1 - 9 : x1 - 3] > 0):
            return False
        if x2 + 9 < w and np.any(binary[max(0, y1 - 1) : min(h, y1 + 2), x2 + 4 : x2 + 10] > 0):
            return False
        return True
    else:
        for ey in (y1, y2):
            y_lo, y_hi = max(0, ey - 2), min(h, ey + 3)
            left = (x1 >= 10) and np.any(binary[y_lo:y_hi, x1 - 10 : x1 - 5] > 0)
            right = (x1 + 10 < w) and np.any(binary[y_lo:y_hi, x1 + 6 : x1 + 11] > 0)
            if left or right:
                return False
        if y1 >= 9 and np.any(binary[y1 - 9 : y1 - 3, max(0, x1 - 1) : min(w, x1 + 2)] > 0):
            return False
        if y2 + 9 < h and np.any(binary[y2 + 4 : y2 + 10, max(0, x1 - 1) : min(w, x1 + 2)] > 0):
            return False
        return True


def _is_floating_core_or_tuning_arrow(
    binary: np.ndarray, seg: Tuple[int, int, int, int, str, float], stroke_w: float
) -> bool:
    """
    Detect a single floating transformer/inductor tuning-arrow shaft or single core bar
    (e.g. Pioneer RF/IF tuning arrows T1..T5):
      - Does NOT touch image edges (not an external wire entering a cropped tile)
      - Zero perpendicular wires branching off its interior
      - At least one end is completely floating in blank space; the other end is either
        completely floating or terminates in a small arrowhead (<= 16px span) with blank
        space beyond its tip (never an electrical wire connected to a circuit node or component).
    """
    h, w = binary.shape
    x1, y1, x2, y2, o, _ = seg
    seg_len = abs(x2 - x1) if o == "H" else abs(y2 - y1)
    if seg_len < 28 or seg_len > 260:
        return False
    edge_pad = 6
    if o == "H":
        if x1 <= edge_pad or x2 >= w - edge_pad or y1 <= 14 or y1 >= h - 14:
            return False
    else:
        if y1 <= edge_pad or y2 >= h - edge_pad or x1 <= 14 or x1 >= w - 14:
            return False

    # Check interior: must have near-zero perpendicular wires extending out on both sides
    side_lo = max(6, int(round(stroke_w * 2.2)) + 2)
    side_hi = side_lo + 7
    inset = min(14, seg_len // 4)
    if o == "H":
        a, b = x1 + inset, x2 - inset
        if b > a + 8:
            top_f = float(np.mean(binary[max(0, y1 - side_hi) : max(1, y1 - side_lo), a:b] > 0))
            bot_f = float(np.mean(binary[min(h - 1, y1 + side_lo) : min(h, y1 + side_hi), a:b] > 0))
            if top_f > 0.06 or bot_f > 0.06:
                return False
    else:
        a, b = y1 + inset, y2 - inset
        if b > a + 8:
            left_f = float(np.mean(binary[a:b, max(0, x1 - side_hi) : max(1, x1 - side_lo)] > 0))
            right_f = float(np.mean(binary[a:b, min(w - 1, x1 + side_lo) : min(w, x1 + side_hi)] > 0))
            if left_f > 0.06 or right_f > 0.06:
                return False

    def _end_state(is_start: bool) -> str:
        """Classify endpoint as 'free' (blank beyond), 'arrow' (small arrow tip + blank beyond), or 'connected'."""
        if o == "H":
            ex = x1 if is_start else x2
            sgn = -1 if is_start else 1
            # Check immediate blank space beyond end (3..12px) and perp (6..13px)
            ax0, ax1 = (ex - 12, ex - 3) if sgn < 0 else (ex + 4, ex + 13)
            ax0, ax1 = max(0, ax0), min(w, ax1)
            beyond_near = (ax1 > ax0) and np.any(binary[max(0, y1 - 2) : min(h, y1 + 3), ax0:ax1] > 0)
            p_x0, p_x1 = max(0, ex - 4), min(w, ex + 5)
            perp_above = (y1 >= 13) and np.any(binary[y1 - 13 : y1 - 6, p_x0:p_x1] > 0)
            perp_below = (y1 + 13 < h) and np.any(binary[y1 + 7 : y1 + 14, p_x0:p_x1] > 0)
            if (not beyond_near) and (not perp_above) and (not perp_below):
                return "free"
            # Arrowhead check: blank strictly beyond +14..+22px axially AND blank at ±14..±20px perp
            far0, far1 = (ex - 22, ex - 14) if sgn < 0 else (ex + 15, ex + 23)
            far0, far1 = max(0, far0), min(w, far1)
            beyond_far = (far1 > far0) and np.any(binary[max(0, y1 - 4) : min(h, y1 + 5), far0:far1] > 0)
            p_far_a = (y1 >= 18) and np.any(binary[y1 - 18 : y1 - 12, max(0, ex - 10) : min(w, ex + 11)] > 0)
            p_far_b = (y1 + 18 < h) and np.any(binary[y1 + 13 : y1 + 19, max(0, ex - 10) : min(w, ex + 11)] > 0)
            if (not beyond_far) and (not p_far_a) and (not p_far_b):
                return "arrow"
            return "connected"
        else:
            ey = y1 if is_start else y2
            sgn = -1 if is_start else 1
            ay0, ay1 = (ey - 12, ey - 3) if sgn < 0 else (ey + 4, ey + 13)
            ay0, ay1 = max(0, ay0), min(h, ay1)
            beyond_near = (ay1 > ay0) and np.any(binary[ay0:ay1, max(0, x1 - 2) : min(w, x1 + 3)] > 0)
            p_y0, p_y1 = max(0, ey - 4), min(h, ey + 5)
            perp_left = (x1 >= 13) and np.any(binary[p_y0:p_y1, x1 - 13 : x1 - 6] > 0)
            perp_right = (x1 + 13 < w) and np.any(binary[p_y0:p_y1, x1 + 7 : x1 + 14] > 0)
            if (not beyond_near) and (not perp_left) and (not perp_right):
                return "free"
            far0, far1 = (ey - 22, ey - 14) if sgn < 0 else (ey + 15, ey + 23)
            far0, far1 = max(0, far0), min(h, far1)
            beyond_far = (far1 > far0) and np.any(binary[far0:far1, max(0, x1 - 4) : min(w, x1 + 5)] > 0)
            p_far_l = (x1 >= 18) and np.any(binary[max(0, ey - 10) : min(h, ey + 11), x1 - 18 : x1 - 12] > 0)
            p_far_r = (x1 + 18 < w) and np.any(binary[max(0, ey - 10) : min(h, ey + 11), x1 + 13 : x1 + 19] > 0)
            if (not beyond_far) and (not p_far_l) and (not p_far_r):
                return "arrow"
            return "connected"

    s_start = _end_state(True)
    s_end = _end_state(False)
    if s_start == "free" and s_end in ("free", "arrow"):
        return True
    if s_end == "free" and s_start in ("free", "arrow"):
        return True
    return False


def _is_coil_tangent_edge(
    binary: np.ndarray, seg: Tuple[int, int, int, int, str, float], stroke_w: float
) -> bool:
    """
    Detect a straight H/V segment that is actually the outer tangent envelope of a
    stacked cursive-loop inductor/transformer coil (e.g. Pioneer T1/T2/T4/T5/L3/L4):
      - Length 24..185px, not touching image border
      - One perpendicular side is nearly empty (< 6% ink at offset 6..11px)
      - The opposite side has >= 3 periodic ink/white coil humps at offset 6..11px
        whose ink terminates cleanly before offset 28..34px (NOT long wires branching off a bus!)
      - Does not continue collinearly as a straight wire at either end.
    """
    h, w = binary.shape
    x1, y1, x2, y2, o, _ = seg
    seg_len = abs(x2 - x1) if o == "H" else abs(y2 - y1)
    if seg_len < 24 or seg_len > 185:
        return False

    near_lo = max(5, int(round(stroke_w * 1.9)))
    near_hi = near_lo + 5
    far_lo = max(26, int(round(stroke_w * 8.5)))
    far_hi = far_lo + 6

    if o == "H":
        if x1 <= 6 or x2 >= w - 6:
            return False
        # Must not continue collinearly past both ends
        c_l = x1 >= 10 and np.any(binary[max(0, y1 - 1) : min(h, y1 + 2), x1 - 10 : x1 - 4] > 0)
        c_r = x2 + 10 < w and np.any(binary[max(0, y1 - 1) : min(h, y1 + 2), x2 + 5 : x2 + 11] > 0)
        if c_l or c_r:
            return False
        a, b = x1 + 2, x2 - 2
        if b <= a + 16:
            return False
        side_neg = np.any(binary[max(0, y1 - near_hi) : max(1, y1 - near_lo), a:b] > 0, axis=0) if y1 >= near_hi else np.zeros(b - a, dtype=bool)
        side_pos = np.any(binary[min(h - 1, y1 + near_lo) : min(h, y1 + near_hi), a:b] > 0, axis=0) if y1 + near_hi < h else np.zeros(b - a, dtype=bool)
        far_neg = float(np.mean(binary[max(0, y1 - far_hi) : max(1, y1 - far_lo), a:b] > 0)) if y1 >= far_hi else 0.0
        far_pos = float(np.mean(binary[min(h - 1, y1 + far_lo) : min(h, y1 + far_hi), a:b] > 0)) if y1 + far_hi < h else 0.0
    else:
        if y1 <= 6 or y2 >= h - 6:
            return False
        c_u = y1 >= 10 and np.any(binary[y1 - 10 : y1 - 4, max(0, x1 - 1) : min(w, x1 + 2)] > 0)
        c_d = y2 + 10 < h and np.any(binary[y2 + 5 : y2 + 11, max(0, x1 - 1) : min(w, x1 + 2)] > 0)
        if c_u or c_d:
            return False
        a, b = y1 + 2, y2 - 2
        if b <= a + 16:
            return False
        side_neg = np.any(binary[a:b, max(0, x1 - near_hi) : max(1, x1 - near_lo)] > 0, axis=1) if x1 >= near_hi else np.zeros(b - a, dtype=bool)
        side_pos = np.any(binary[a:b, min(w - 1, x1 + near_lo) : min(w, x1 + near_hi)] > 0, axis=1) if x1 + near_hi < w else np.zeros(b - a, dtype=bool)
        far_neg = float(np.mean(binary[a:b, max(0, x1 - far_hi) : max(1, x1 - far_lo)] > 0)) if x1 >= far_hi else 0.0
        far_pos = float(np.mean(binary[a:b, min(w - 1, x1 + far_lo) : min(w, x1 + far_hi)] > 0)) if x1 + far_hi < w else 0.0

    def _count_pulses(arr_b: np.ndarray) -> Tuple[int, float]:
        if arr_b.size < 12:
            return 0, 0.0
        n_p = int(np.sum((~arr_b[:-1]) & arr_b[1:])) + (1 if arr_b[0] else 0)
        return n_p, float(np.mean(arr_b))

    pn, fn = _count_pulses(side_neg)
    pp, fp = _count_pulses(side_pos)

    # One side empty, other side has >= 3 periodic coil humps bounded before far_lo
    if fp <= 0.06 and pn >= 3 and 0.25 <= fn <= 0.85 and far_neg <= 0.14:
        return True
    if fn <= 0.06 and pp >= 3 and 0.25 <= fp <= 0.85 and far_pos <= 0.14:
        return True
    return False


def _filter_parallel_symbol_bars(
    segs: List[Tuple[int, int, int, int, str, float]],
    binary: np.ndarray,
    plate_max_len: int,
    plate_max_gap: int,
    triangles: List[VecTriangle],
    stroke_w: float,
    is_dense_sheet: bool,
) -> List[Tuple[int, int, int, int, str]]:
    """
    Protect parallel short bars (capacitor plates, IEC resistor walls,
    floating inductor/transformer core bars, 3-bar ground stacks), thick
    single symbol bars (uncircled BJT base bars), single floating tuning arrows,
    coil tangent envelopes, and triangle base edges from being misclassified as
    orthogonal wires.
    Runs parallel-pair matching BEFORE single-bar thickness rejection so twin
    capacitor plates of slightly different rasterized thickness are always
    protected together.
    """
    h_img, w_img = binary.shape
    indexed = list(enumerate(segs))
    drop = [False] * len(segs)

    for i, s in indexed:
        if _is_triangle_base_edge(s, triangles):
            drop[i] = True
        elif _is_floating_core_or_tuning_arrow(binary, s, stroke_w):
            drop[i] = True
        elif _is_coil_tangent_edge(binary, s, stroke_w):
            drop[i] = True

    core_max_len = 95 if is_dense_sheet else 135
    core_max_gap = 12 if is_dense_sheet else 16

    for orient in ("H", "V"):
        group = [(i, s) for i, s in indexed if s[4] == orient and not drop[i]]
        if orient == "H":
            group.sort(key=lambda it: it[1][1])
        else:
            group.sort(key=lambda it: it[1][0])

        n = len(group)
        for a_pos in range(n):
            idx_a, sa = group[a_pos]
            ax1, ay1, ax2, ay2, _, _ = sa
            len_a = abs(ax2 - ax1) if orient == "H" else abs(ay2 - ay1)
            if len_a >= core_max_len:
                continue
            coord_a = ay1 if orient == "H" else ax1
            for b_pos in range(a_pos + 1, n):
                idx_b, sb = group[b_pos]
                bx1, by1, bx2, by2, _, _ = sb
                coord_b = by1 if orient == "H" else bx1
                perp = coord_b - coord_a
                if perp > plate_max_gap:
                    break
                if perp < 3:
                    continue
                len_b = abs(bx2 - bx1) if orient == "H" else abs(by2 - by1)
                if len_b >= core_max_len:
                    continue
                if abs(len_a - len_b) > 16 or (min(len_a, len_b) / float(max(len_a, len_b))) < 0.68:
                    continue
                if orient == "H":
                    ov = min(ax2, bx2) - max(ax1, bx1)
                else:
                    ov = min(ay2, by2) - max(ay1, by1)
                if ov < min(len_a, len_b) * 0.60:
                    continue

                # Case 1: Short parallel capacitor plates / IEC resistor walls
                if len_a < plate_max_len and len_b < plate_max_len:
                    drop[idx_a] = True
                    drop[idx_b] = True
                # Case 2: Longer parallel floating magnetic core bars
                elif (
                    perp <= core_max_gap
                    and ov >= min(len_a, len_b) * 0.78
                    and _has_floating_ends(binary, sa)
                    and _has_floating_ends(binary, sb)
                ):
                    drop[idx_a] = True
                    drop[idx_b] = True

    # Reject remaining short thick single bars (uncircled BJT base bars, bold single plates)
    thick_bar_thresh = max(2.2, stroke_w * 1.65)
    for i, (x1, y1, x2, y2, o, avg_t) in indexed:
        if drop[i]:
            continue
        seg_len = abs(x2 - x1) if o == "H" else abs(y2 - y1)
        if seg_len < 42 and avg_t > thick_bar_thresh:
            drop[i] = True

    # Protect top bar of a 3-bar ground stack
    for i, (x1, y1, x2, y2, o, _) in indexed:
        if drop[i] or o != "H":
            continue
        seg_len = x2 - x1
        if seg_len > 38:
            continue
        left_end_v = (
            y1 >= 6
            and x1 >= 2
            and np.any(binary[y1 - 6 : y1 - 2, max(0, x1 - 2) : min(w_img, x1 + 3)] > 0)
        )
        right_end_v = (
            y1 >= 6
            and x2 + 3 <= w_img
            and np.any(binary[y1 - 6 : y1 - 2, max(0, x2 - 2) : min(w_img, x2 + 3)] > 0)
        )
        if left_end_v or right_end_v:
            continue
        cx = 0.5 * (x1 + x2)
        inner_l = cx - seg_len * 0.28
        inner_r = cx + seg_len * 0.28
        if y1 + 11 < h_img and y1 >= 6:
            top_lead = np.any(binary[y1 - 6 : y1 - 1, max(0, int(cx) - 3) : min(w_img, int(cx) + 4)] > 0)
            if top_lead:
                for dy in range(3, 11):
                    row = y1 + dy
                    if _sample_line_ink_fraction(binary, inner_l, row, inner_r, row, pad=0, n_samples=7) >= 0.75:
                        if binary[row, max(0, x1)] == 0 and binary[row, min(w_img - 1, x2)] == 0:
                            drop[i] = True
                            break

    return [(s[0], s[1], s[2], s[3], s[4]) for i, s in indexed if not drop[i]]


def _perp_contiguous_extents(
    binary: np.ndarray, orient: str, track: int, pos: int, max_ext: int = 26
) -> Tuple[int, int]:
    """
    Measure contiguous ink distance (neg_ext, pos_ext) perpendicular to an H/V wire
    at coordinate `pos` along `track` (starting from the track centerline, allowing 1px jitter).
    """
    h, w = binary.shape
    if orient == "H":
        if pos < 0 or pos >= w or track < 0 or track >= h:
            return (0, 0)
        # Verify ink near track
        if not np.any(binary[max(0, track - 1) : min(h, track + 2), pos] > 0):
            return (0, 0)
        neg = 0
        for d in range(1, max_ext + 1):
            yy = track - d
            if yy < 0 or binary[yy, pos] == 0:
                break
            neg = d
        pos_e = 0
        for d in range(1, max_ext + 1):
            yy = track + d
            if yy >= h or binary[yy, pos] == 0:
                break
            pos_e = d
        return (neg, pos_e)
    else:
        if pos < 0 or pos >= h or track < 0 or track >= w:
            return (0, 0)
        if not np.any(binary[pos, max(0, track - 1) : min(w, track + 2)] > 0):
            return (0, 0)
        neg = 0
        for d in range(1, max_ext + 1):
            xx = track - d
            if xx < 0 or binary[pos, xx] == 0:
                break
            neg = d
        pos_e = 0
        for d in range(1, max_ext + 1):
            xx = track + d
            if xx >= w or binary[pos, xx] == 0:
                break
            pos_e = d
        return (neg, pos_e)


def _can_bridge_collinear_gap(
    binary: np.ndarray,
    orient: str,
    track: int,
    end_a: int,
    start_b: int,
    stroke_w: float,
) -> bool:
    """
    Verify it is electrically safe to bridge a collinear wire gap (end_a .. start_b):
      - Tiny 1-2px gaps always bridge (scan dropout)
      - Wider gaps (>= 3px) MUST NOT bridge a capacitor/polcap dielectric gap (empty
        gap flanked by wide perpendicular bars) or an inline solid symbol body.
    """
    gap = start_b - end_a
    if gap <= 1:
        return True
    h, w = binary.shape
    if gap == 2:
        # 2px gap can still be a crisp 1px-CAD capacitor dielectric gap (e.g. ESP GIFs)
        mid = (end_a + start_b) // 2
        gap_ink = 1.0 if (
            (orient == "H" and 0 <= track < h and 0 <= mid < w and binary[track, mid] > 0)
            or (orient == "V" and 0 <= mid < h and 0 <= track < w and binary[mid, track] > 0)
        ) else 0.0
    elif orient == "H":
        gap_ink = _sample_line_ink_fraction(
            binary, float(end_a + 1), float(track), float(start_b - 1), float(track), pad=1, n_samples=max(3, gap)
        )
    else:
        gap_ink = _sample_line_ink_fraction(
            binary, float(track), float(end_a + 1), float(track), float(start_b - 1), pad=1, n_samples=max(3, gap)
        )

    plate_thresh = max(10, int(round(stroke_w * 3.0)))
    if gap_ink < 0.45:
        # Empty dielectric gap: reject merge if EITHER side of gap has a wide perpendicular bar (cap plate!)
        for probe in (end_a - 2, end_a - 1, end_a, start_b, start_b + 1, start_b + 2):
            en, ep = _perp_contiguous_extents(binary, orient, track, probe, max_ext=24)
            if (en + ep) >= plate_thresh and min(en, ep) >= max(3, int(round(stroke_w))):
                return False
        # Also reject merging across completely empty gaps >= 5px unless very faint scan break
        if gap >= 5 and gap_ink < 0.15:
            return False
        return True

    # Gap has ink: reject merge if it's a finite wide symbol body (diode/polcap/resistor)
    mid = (end_a + start_b) // 2
    en, ep = _perp_contiguous_extents(binary, orient, track, mid, max_ext=24)
    if (en + ep) >= max(14, int(round(stroke_w * 4.2))) and en < 23 and ep < 23:
        return False
    return True


def _merge_collinear_hv(
    segs: List[Tuple[int, int, int, int, str]],
    track_tol: int,
    gap_tol: int,
    *,
    binary: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
) -> List[Tuple[int, int, int, int, str]]:
    """
    Cluster collinear H/V runs within track_tol and merge intervals within gap_tol.
    When ``binary`` is supplied, refuses to bridge gaps across capacitor plates or inline symbols.
    """
    out: List[Tuple[int, int, int, int, str]] = []
    for orient in ("H", "V"):
        group = [s for s in segs if s[4] == orient]
        if not group:
            continue
        if orient == "H":
            group.sort(key=lambda s: s[1])
        else:
            group.sort(key=lambda s: s[0])

        clusters: List[List[Tuple[int, int, int, int, str]]] = []
        for s in group:
            coord = s[1] if orient == "H" else s[0]
            if not clusters:
                clusters.append([s])
            else:
                prev_coord = clusters[-1][0][1] if orient == "H" else clusters[-1][0][0]
                if abs(coord - prev_coord) <= track_tol:
                    clusters[-1].append(s)
                else:
                    clusters.append([s])

        for cl in clusters:
            if orient == "H":
                track = int(round(float(np.median([s[1] for s in cl]))))
                intervals = sorted((min(s[0], s[2]), max(s[0], s[2])) for s in cl)
                merged: List[List[int]] = []
                for a, b in intervals:
                    if merged and a <= merged[-1][1] + gap_tol:
                        if binary is None or a <= merged[-1][1] or _can_bridge_collinear_gap(
                            binary, "H", track, merged[-1][1], a, stroke_w
                        ):
                            merged[-1][1] = max(merged[-1][1], b)
                        else:
                            merged.append([a, b])
                    else:
                        merged.append([a, b])
                for a, b in merged:
                    if b - a >= 4:
                        out.append((a, track, b, track, "H"))
            else:
                track = int(round(float(np.median([s[0] for s in cl]))))
                intervals = sorted((min(s[1], s[3]), max(s[1], s[3])) for s in cl)
                merged = []
                for a, b in intervals:
                    if merged and a <= merged[-1][1] + gap_tol:
                        if binary is None or a <= merged[-1][1] or _can_bridge_collinear_gap(
                            binary, "V", track, merged[-1][1], a, stroke_w
                        ):
                            merged[-1][1] = max(merged[-1][1], b)
                        else:
                            merged.append([a, b])
                    else:
                        merged.append([a, b])
                for a, b in merged:
                    if b - a >= 4:
                        out.append((track, a, track, b, "V"))
    return out


def _split_wires_at_inline_symbols(
    merged_hv: List[Tuple[int, int, int, int, str]],
    binary: np.ndarray,
    triangles: List[VecTriangle],
    stroke_w: float,
    min_wire_len: int,
) -> List[Tuple[int, int, int, int, str]]:
    """
    Split any continuous orthogonal wire segment that accidentally punched straight through
    an inline component body so that:
      1. Solid diodes / Zeners (triangle + cathode bar), Pioneer hatched electrolytic
         capacitors (`polcap`), parallel-plate capacitors (`cap`), and bridged resistor
         zigzags remain 100% intact in `sym_only` (never sliced in half by `wire_mask`), and
      2. The component's two terminals are NOT shorted together by one continuous wire!
    Surviving lead stubs >= 6px produced by splitting a confirmed wire are preserved so
    tightly spaced components keep both axial wire ports.
    """
    h, w = binary.shape
    min_stub_len = max(6, int(round(stroke_w * 2.0)))
    bar_min_side = max(4 if stroke_w <= 1.6 else 6, int(round(stroke_w * 1.9)))
    bar_min_tot = max(12 if stroke_w <= 1.6 else 16, int(round(stroke_w * 5.0)))
    bar_min_thick = 1 if stroke_w <= 1.6 else 2
    narrow_wire_tot = max(11, int(round(stroke_w * 3.4)))
    zz_off = max(5, int(round(stroke_w * 1.65)))
    zz_guard = max(18, int(round(stroke_w * 5.6)))

    out: List[Tuple[int, int, int, int, str]] = []

    for x1, y1, x2, y2, orient in merged_hv:
        if orient == "H":
            track = y1
            t0, t1 = min(x1, x2), max(x1, x2)
            axis_lim = w
            perp_lim = h
        else:
            track = x1
            t0, t1 = min(y1, y2), max(y1, y2)
            axis_lim = h
            perp_lim = w

        seg_len = t1 - t0
        if seg_len < max(12, min_wire_len - 4):
            continue

        cuts: List[Tuple[int, int]] = []

        # --- Cut 1: Detected Triangles (solid diodes/Zeners + hollow op-amps/diodes) ---
        for tri in triangles:
            bx, by, bw_t, bh_t = tri.bbox
            if orient == "H":
                if not (by - 2 <= track <= by + bh_t + 2):
                    continue
                if t1 <= bx + 2 or t0 >= bx + bw_t - 2:
                    continue
                c_lo, c_hi = bx, bx + bw_t
                if tri.is_filled and tri.apex_dir in ("L", "R"):
                    # Extend past apex to cover fused perpendicular cathode bar (if present)
                    scan_d = max(13, int(round(stroke_w * 4.2)))
                    if tri.apex_dir == "L":
                        for p in range(bx - 1, max(0, bx - scan_d) - 1, -1):
                            en, ep = _perp_contiguous_extents(binary, "H", track, p, max_ext=26)
                            if (en + ep) >= max(12, int(0.55 * bh_t)) and en < 25 and ep < 25:
                                c_lo = p
                            elif p < bx - 3:
                                break
                    else:
                        for p in range(bx + bw_t + 1, min(w - 1, bx + bw_t + scan_d) + 1):
                            en, ep = _perp_contiguous_extents(binary, "H", track, p, max_ext=26)
                            if (en + ep) >= max(12, int(0.55 * bh_t)) and en < 25 and ep < 25:
                                c_hi = p
                            elif p > bx + bw_t + 3:
                                break
                cuts.append((c_lo - 1, c_hi + 1))
            else:
                if not (bx - 2 <= track <= bx + bw_t + 2):
                    continue
                if t1 <= by + 2 or t0 >= by + bh_t - 2:
                    continue
                c_lo, c_hi = by, by + bh_t
                if tri.is_filled and tri.apex_dir in ("U", "D"):
                    scan_d = max(13, int(round(stroke_w * 4.2)))
                    if tri.apex_dir == "U":
                        for p in range(by - 1, max(0, by - scan_d) - 1, -1):
                            en, ep = _perp_contiguous_extents(binary, "V", track, p, max_ext=26)
                            if (en + ep) >= max(12, int(0.55 * bw_t)) and en < 25 and ep < 25:
                                c_lo = p
                            elif p < by - 3:
                                break
                    else:
                        for p in range(by + bh_t + 1, min(h - 1, by + bh_t + scan_d) + 1):
                            en, ep = _perp_contiguous_extents(binary, "V", track, p, max_ext=26)
                            if (en + ep) >= max(12, int(0.55 * bw_t)) and en < 25 and ep < 25:
                                c_hi = p
                            elif p > by + bh_t + 3:
                                break
                cuts.append((c_lo - 1, c_hi + 1))

        # --- Cut 2: Inline Double-Bar Capacitors & Pioneer Hatched Electrolytics (`polcap`) ---
        # Scan contiguous perpendicular ink extent along the segment to detect paired finite
        # symmetric perpendicular plates (which terminate cleanly on BOTH sides, unlike crossing wires!).
        ext_n = np.zeros(seg_len + 1, dtype=np.int16)
        ext_p = np.zeros(seg_len + 1, dtype=np.int16)
        is_bar = np.zeros(seg_len + 1, dtype=np.bool_)
        for idx_t in range(seg_len + 1):
            en, ep = _perp_contiguous_extents(binary, orient, track, t0 + idx_t, max_ext=26)
            ext_n[idx_t] = en
            ext_p[idx_t] = ep
            if (
                en >= bar_min_side
                and ep >= bar_min_side
                and en <= 23
                and ep <= 23
                and (en + ep) >= bar_min_tot
                and min(en, ep) >= 0.42 * max(en, ep)
            ):
                is_bar[idx_t] = True

        # Extract bar runs along the wire
        bar_runs: List[Tuple[int, int, float]] = []  # (start_idx, end_idx_incl, max_width)
        ri = 0
        n_pts = seg_len + 1
        while ri < n_pts:
            if is_bar[ri]:
                rj = ri
                while rj + 1 < n_pts and is_bar[rj + 1]:
                    rj += 1
                thick = rj - ri + 1
                if bar_min_thick <= thick <= 13:
                    max_w = float(np.max(ext_n[ri : rj + 1] + ext_p[ri : rj + 1]))
                    bar_runs.append((ri, rj, max_w))
                ri = rj + 1
            else:
                ri += 1

        used_bars: set[int] = set()
        for bi in range(len(bar_runs)):
            if bi in used_bars:
                continue
            a0, a1, wa = bar_runs[bi]
            for bj in range(bi + 1, len(bar_runs)):
                if bj in used_bars:
                    continue
                b0, b1, wb = bar_runs[bj]
                inner_gap = b0 - a1 - 1
                outer_span = b1 - a0 + 1
                if inner_gap > 22 or outer_span > 38:
                    break
                if inner_gap < 2 or outer_span < (6 if stroke_w <= 1.6 else 10):
                    continue
                if min(wa, wb) / max(1.0, max(wa, wb)) < 0.65:
                    continue
                # Middle between the two plates must be narrower OR slotted/empty compared to the solid plates
                mid_lo, mid_hi = a1 + 1, b0
                mid_widths = ext_n[mid_lo:mid_hi] + ext_p[mid_lo:mid_hi]
                if mid_widths.size > 0 and float(np.median(mid_widths)) > 0.88 * min(wa, wb):
                    continue
                # Verify clean narrow wire entry/exit immediately outside both bars (not inside a big solid block)
                out_a_lo = max(0, a0 - 6)
                out_a_hi = max(1, a0 - 1)
                out_b_lo = min(n_pts - 1, b1 + 2)
                out_b_hi = min(n_pts, b1 + 7)
                narrow_a = (a0 <= 2) or (
                    float(np.min(ext_n[out_a_lo:out_a_hi] + ext_p[out_a_lo:out_a_hi])) <= narrow_wire_tot
                )
                narrow_b = (b1 >= n_pts - 3) or (
                    float(np.min(ext_n[out_b_lo:out_b_hi] + ext_p[out_b_lo:out_b_hi])) <= narrow_wire_tot
                )
                if narrow_a and narrow_b:
                    cuts.append((t0 + a0 - 1, t0 + b1 + 1))
                    used_bars.add(bi)
                    used_bars.add(bj)
                    break

        # --- Cut 3: Inline Bridged Resistor Zigzag (e.g. R5/R1/R6/R19/R65) ---
        # Scan two parallel offset lines at +zz_off and -zz_off for >= 3 alternating
        # short peaks on BOTH sides within a 22..76px window, with empty outer guards!
        if seg_len >= 24 and track >= zz_off + 2 and track + zz_off + 2 < perp_lim:
            if orient == "H":
                line_neg = binary[track - zz_off, t0 : t1 + 1] > 0
                line_pos = binary[track + zz_off, t0 : t1 + 1] > 0
                g_neg = binary[max(0, track - zz_guard) : max(1, track - zz_guard + 3), t0 : t1 + 1] > 0 if track >= zz_guard else None
                g_pos = binary[min(h - 3, track + zz_guard - 2) : min(h, track + zz_guard + 1), t0 : t1 + 1] > 0 if track + zz_guard < h else None
            else:
                line_neg = binary[t0 : t1 + 1, track - zz_off] > 0
                line_pos = binary[t0 : t1 + 1, track + zz_off] > 0
                g_neg = binary[t0 : t1 + 1, max(0, track - zz_guard) : max(1, track - zz_guard + 3)] > 0 if track >= zz_guard else None
                g_pos = binary[t0 : t1 + 1, min(w - 3, track + zz_guard - 2) : min(w, track + zz_guard + 1)] > 0 if track + zz_guard < w else None

            def _short_pulses(arr_b: np.ndarray) -> List[Tuple[int, int]]:
                pulses: List[Tuple[int, int]] = []
                k = 0
                ln = arr_b.size
                while k < ln:
                    if arr_b[k]:
                        k2 = k
                        while k2 + 1 < ln and arr_b[k2 + 1]:
                            k2 += 1
                        if 2 <= (k2 - k + 1) <= 13:
                            pulses.append((k, k2))
                        k = k2 + 1
                    else:
                        k += 1
                return pulses

            p_neg = _short_pulses(line_neg)
            p_pos = _short_pulses(line_pos)
            # Group close pulses on negative side (gap <= 18px) into candidate resistor spans
            if len(p_neg) >= 3 and len(p_pos) >= 3:
                groups: List[List[Tuple[int, int]]] = [[p_neg[0]]]
                for p in p_neg[1:]:
                    if p[0] - groups[-1][-1][1] <= 18:
                        groups[-1].append(p)
                    else:
                        groups.append([p])
                for grp in groups:
                    if len(grp) < 3:
                        continue
                    za, zb = grp[0][0], grp[-1][1]
                    pos_in = [p for p in p_pos if p[1] >= za - 8 and p[0] <= zb + 8]
                    if len(pos_in) < 3:
                        continue
                    z0 = min(za, pos_in[0][0])
                    z1 = max(zb, pos_in[-1][1])
                    z_span = z1 - z0 + 1
                    if not (20 <= z_span <= 78):
                        continue
                    # Outer guards must be largely empty (rejects a bus crossing >=3 real wires!)
                    if g_neg is not None:
                        gn_sub = g_neg[:, z0 : z1 + 1] if orient == "H" else g_neg[z0 : z1 + 1, :]
                        if float(np.mean(gn_sub)) > 0.16:
                            continue
                    if g_pos is not None:
                        gp_sub = g_pos[:, z0 : z1 + 1] if orient == "H" else g_pos[z0 : z1 + 1, :]
                        if float(np.mean(gp_sub)) > 0.16:
                            continue
                    cuts.append((t0 + z0 - 2, t0 + z1 + 2))

        if not cuts:
            out.append((x1, y1, x2, y2, orient))
            continue

        # Merge overlapping cut intervals and subtract from [t0, t1]
        cuts.sort()
        merged_cuts: List[List[int]] = []
        for ca, cb in cuts:
            ca = max(t0, ca)
            cb = min(t1, cb)
            if cb <= ca:
                continue
            if merged_cuts and ca <= merged_cuts[-1][1] + 2:
                merged_cuts[-1][1] = max(merged_cuts[-1][1], cb)
            else:
                merged_cuts.append([ca, cb])

        cursor = t0
        for ca, cb in merged_cuts:
            if ca - cursor >= min_stub_len:
                if orient == "H":
                    out.append((cursor, track, ca, track, "H"))
                else:
                    out.append((track, cursor, track, ca, "V"))
            cursor = max(cursor, cb)
        if t1 - cursor >= min_stub_len:
            if orient == "H":
                out.append((cursor, track, t1, track, "H"))
            else:
                out.append((track, cursor, track, t1, "V"))

    return out


def _probe_crossing_arms(
    binary: np.ndarray, dist: np.ndarray, ix: int, iy: int, stroke_w: float
) -> Tuple[int, float, float, int, int, float]:
    """
    Analyze the local ink geometry around wire intersection (ix, iy):
      - Refines center (cx, cy) to the local peak of `dist` within ±3px
      - Checks which of the 4 cardinal arms (L, R, U, D) actually carry continuous wire ink
      - Measures local horizontal half-width `hw_h` and local vertical half-width `hw_v`
        OUTSIDE the intersection so thick power/ground buses never mimic junction dots!

    Returns: (n_arms, hw_h, hw_v, cx, cy, d_cen)
    """
    h, w = binary.shape
    y0w, y1w = max(0, iy - 3), min(h, iy + 4)
    x0w, x1w = max(0, ix - 3), min(w, ix + 4)
    sub_d = dist[y0w:y1w, x0w:x1w]
    if sub_d.size > 0 and float(np.max(sub_d)) > 0:
        flat_i = int(np.argmax(sub_d))
        dy_p, dx_p = divmod(flat_i, sub_d.shape[1])
        cx, cy = x0w + dx_p, y0w + dy_p
        d_cen = float(sub_d[dy_p, dx_p])
    else:
        cx, cy = ix, iy
        d_cen = float(dist[iy, ix]) if (0 <= iy < h and 0 <= ix < w) else 0.0

    r_lo = max(7, int(round(max(stroke_w * 2.4, d_cen + 2.0))))
    r_hi = r_lo + max(6, int(round(stroke_w * 2.2)))

    def _arm_stats(dx: int, dy: int) -> Tuple[bool, float]:
        vals: List[float] = []
        hits = 0
        total = 0
        for step in range(r_lo, r_hi + 1):
            px, py = cx + dx * step, cy + dy * step
            if px < 1 or px >= w - 1 or py < 1 or py >= h - 1:
                continue
            total += 1
            if dy == 0:
                v = float(np.max(dist[py - 1 : py + 2, px]))
            else:
                v = float(np.max(dist[py, px - 1 : px + 2]))
            if v > 0.0:
                hits += 1
                vals.append(v)
        if total < 3:
            return False, 0.0
        present = (hits / float(total)) >= 0.55
        med_hw = float(np.median(vals)) if vals else 0.0
        return present, med_hw

    has_l, hw_l = _arm_stats(-1, 0)
    has_r, hw_r = _arm_stats(1, 0)
    has_u, hw_u = _arm_stats(0, -1)
    has_d, hw_d = _arm_stats(0, 1)

    n_arms = int(has_l) + int(has_r) + int(has_u) + int(has_d)
    h_vals = [v for ok, v in ((has_l, hw_l), (has_r, hw_r)) if ok and v > 0]
    v_vals = [v for ok, v in ((has_u, hw_u), (has_d, hw_d)) if ok and v > 0]
    default_hw = max(0.8, 0.5 * stroke_w)
    hw_h = float(np.median(h_vals)) if h_vals else default_hw
    hw_v = float(np.median(v_vals)) if v_vals else default_hw
    hw_h = max(0.8, min(7.0, hw_h))
    hw_v = max(0.8, min(7.0, hw_v))
    return (n_arms, hw_h, hw_v, cx, cy, d_cen)


def _has_junction_dot(
    binary: np.ndarray,
    dist: np.ndarray,
    ix: int,
    iy: int,
    stroke_w: float,
    *,
    hw_h: Optional[float] = None,
    hw_v: Optional[float] = None,
    d_cen: Optional[float] = None,
) -> bool:
    """
    Local-wire-width-aware check distinguishing a filled electrical junction dot from
    a bare orthogonal wire crossing (even when a thick 7-9px ground bus crosses a 3px wire!).
    Probes the 4 outer armpit corners strictly outside `(±(hw_v+1), ±(hw_h+1))` AND requires
    the center distance transform peak `d_cen` to bulge genuinely wider than both crossing wires.
    """
    h, w = binary.shape
    if hw_h is None or hw_v is None or d_cen is None:
        _, hw_h, hw_v, cx, cy, d_cen = _probe_crossing_arms(binary, dist, ix, iy, stroke_w)
    else:
        cx, cy = ix, iy

    max_hw = max(hw_h, hw_v)
    min_hw = min(hw_h, hw_v)

    # A true filled dot must bulge genuinely wider than the thicker crossing wire
    # (bare crossing of two thin 2px wires has d_cen ~= 2.2-2.8 vs hw=2.0; bare thick bus
    # crossing has d_cen ~= hw_bus! A real dot adds >= max(0.85, 0.35*min_hw) extra radius.)
    min_bulge = max(0.85, 0.35 * min_hw)
    if d_cen < max_hw + min_bulge:
        return False

    dx = max(2, int(math.ceil(hw_v + 1.0)))
    dy = max(2, int(math.ceil(hw_h + 1.0)))
    if cx - dx - 1 < 0 or cx + dx + 1 >= w or cy - dy - 1 < 0 or cy + dy + 1 >= h:
        return False

    # Probe the 4 outer armpit corners strictly outside both H and V wire bands
    # (use 0.40 threshold to stay immune to 1-2px scan pinholes inside bold dots)
    diag_hits = 0
    for sx in (-dx, dx):
        for sy in (-dy, dy):
            patch = binary[cy + sy - 1 : cy + sy + 2, cx + sx - 1 : cx + sx + 2]
            if float(np.mean(patch > 0)) >= 0.40:
                diag_hits += 1

    if diag_hits >= 3:
        return True

    # Secondary check for dots on thick buses or slightly off-center T-dots
    r_disk = max(3, int(round(max_hw + 1.5)))
    if cx - r_disk >= 0 and cx + r_disk < w and cy - r_disk >= 0 and cy + r_disk < h:
        yy, xx = np.ogrid[-r_disk : r_disk + 1, -r_disk : r_disk + 1]
        disk = (xx * xx + yy * yy) <= (r_disk * r_disk)
        patch = binary[cy - r_disk : cy + r_disk + 1, cx - r_disk : cx + r_disk + 1]
        disk_fill = float(np.mean(patch[disk] > 0))
        if diag_hits >= 2 and disk_fill >= 0.68 and d_cen >= max_hw + max(1.3, 0.55 * min_hw):
            return True

    return False


def _detect_junctions(
    wire_segments: List[VecSegment],
    binary: np.ndarray,
    dist: np.ndarray,
    stroke_w: float,
) -> List[VecJunction]:
    """
    Find electrical junctions between orthogonal wires:
      - T-junctions (degree=3, kind="dot" if filled dot else "tee")
      - 4-way crossings (degree=4, has_dot=True, kind="dot") ONLY when a filled junction dot exists
    Never emits a junction on a bare dotless 4-way '+' crossing (verified on both
    wire geometry AND raw binary ink arms so a split wire at a crossing never creates a false tee!).
    """
    h, w = binary.shape
    h_segs = [s for s in wire_segments if s.orient == "H"]
    v_segs = [s for s in wire_segments if s.orient == "V"]
    if not h_segs or not v_segs:
        return []

    v_segs.sort(key=lambda s: s.x1)
    v_xs = [s.x1 for s in v_segs]

    snap_tol = max(6.0, stroke_w * 2.5)
    interior_tol = max(6.0, stroke_w * 2.8)
    raw_juncs: List[VecJunction] = []

    for hs in h_segs:
        hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
        hy = hs.y1
        lo = bisect.bisect_left(v_xs, hx0 - snap_tol)
        hi = bisect.bisect_right(v_xs, hx1 + snap_tol)
        for vi in range(lo, hi):
            vs = v_segs[vi]
            vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
            if not (vy0 - snap_tol <= hy <= vy1 + snap_tol):
                continue

            ix, iy = int(round(vs.x1)), int(round(hy))
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                continue

            y0p, y1p = max(0, iy - 3), min(h, iy + 4)
            x0p, x1p = max(0, ix - 3), min(w, ix + 4)
            if not np.any(binary[y0p:y1p, x0p:x1p] > 0):
                continue

            h_int = (hx0 + interior_tol < ix < hx1 - interior_tol)
            v_int = (vy0 + interior_tol < iy < vy1 - interior_tol)
            if not h_int and not v_int:
                continue

            n_arms, hw_h, hw_v, cx, cy, d_cen = _probe_crossing_arms(binary, dist, ix, iy, stroke_w)
            has_dot = _has_junction_dot(
                binary, dist, cx, cy, stroke_w, hw_h=hw_h, hw_v=hw_v, d_cen=d_cen
            )

            # Treat as 4-way crossing if BOTH segments cross OR actual ink has all 4 arms
            # (prevents a split wire ending at a dotless '+' crossing from emitting a false tee!)
            is_four_way = (h_int and v_int) or (n_arms == 4)
            if is_four_way:
                if has_dot:
                    raw_juncs.append(
                        VecJunction(x=float(cx), y=float(cy), degree=4, has_dot=True, kind="dot")
                    )
            else:
                # Genuine T-junction (verify not a bare L-corner with slight overshoot)
                if n_arms >= 3 or has_dot:
                    raw_juncs.append(
                        VecJunction(
                            x=float(cx),
                            y=float(cy),
                            degree=3,
                            has_dot=has_dot,
                            kind="dot" if has_dot else "tee",
                        )
                    )

    raw_juncs.sort(key=lambda j: (-j.degree, 0 if j.has_dot else 1))
    dedup_r = max(8.0, stroke_w * 3.5)
    kept: List[VecJunction] = []
    for j in raw_juncs:
        if all(math.hypot(j.x - k.x, j.y - k.y) > dedup_r for k in kept):
            kept.append(j)
    return kept


# ---------------------------------------------------------------------------
# Rectangle Detection (IEC Resistors, Hollow Cap Plates, DIP ICs, Dashed Boxes)
# ---------------------------------------------------------------------------

def _count_rect_corner_extensions(
    binary: np.ndarray, rx: int, ry: int, rw: int, rh: int, stroke_w: float, *, is_dense_sheet: bool = False
) -> int:
    """
    Count how many of the 8 rectangle edge-ends continue collinearly straight
    outside the corner by >= 12px.
    Real component boxes (IEC resistors, hollow cap plates, DIP ICs) terminate
    cleanly at their corners, whereas circuit wire mesh loops are formed by
    crossing rails/wires that continue straight past corners.
    """
    h, w = binary.shape
    pad = 1 if is_dense_sheet else max(2, int(round(stroke_w * 1.2)))
    ext = 12.0
    gap = max(3.0, stroke_w)
    x0, y0, x1, y1 = float(rx), float(ry), float(rx + rw), float(ry + rh)

    probes = [
        # Top wall extending left & right
        (x0 - gap - ext, y0, x0 - gap, y0),
        (x1 + gap, y0, x1 + gap + ext, y0),
        # Bottom wall extending left & right
        (x0 - gap - ext, y1, x0 - gap, y1),
        (x1 + gap, y1, x1 + gap + ext, y1),
        # Left wall extending up & down
        (x0, y0 - gap - ext, x0, y0 - gap),
        (x0, y1 + gap, x0, y1 + gap + ext),
        # Right wall extending up & down
        (x1, y0 - gap - ext, x1, y0 - gap),
        (x1, y1 + gap, x1, y1 + gap + ext),
    ]
    count = 0
    for px1, py1, px2, py2 in probes:
        if px1 < 0 or px2 >= w or py1 < 0 or py2 >= h or px2 < 0 or px1 >= w or py2 < 0 or py1 >= h:
            continue
        if _sample_line_ink_fraction(binary, px1, py1, px2, py2, pad=pad, n_samples=7) >= 0.80:
            count += 1
    return count


def _count_rect_pins(
    rx: int,
    ry: int,
    rw: int,
    rh: int,
    wire_segments: List[VecSegment],
    stroke_w: float,
) -> int:
    """Count distinct external wire leads terminating perpendicularly on the rect perimeter."""
    x0, y0, x1, y1 = float(rx), float(ry), float(rx + rw), float(ry + rh)
    margin = max(7.0, stroke_w * 3.0)
    ext_min = 4.5
    pins: List[Tuple[str, float, float]] = []

    for ws in wire_segments:
        if ws.orient == "H":
            if not (y0 - 3.0 <= ws.y1 <= y1 + 3.0):
                continue
            wx0, wx1 = min(ws.x1, ws.x2), max(ws.x1, ws.x2)
            if wx0 < x0 - ext_min and (x0 - margin <= wx1 <= x0 + margin + 4.0):
                pins.append(("L", x0, ws.y1))
            if wx1 > x1 + ext_min and (x1 - margin - 4.0 <= wx0 <= x1 + margin):
                pins.append(("R", x1, ws.y1))
        elif ws.orient == "V":
            if not (x0 - 3.0 <= ws.x1 <= x1 + 3.0):
                continue
            wy0, wy1 = min(ws.y1, ws.y2), max(ws.y1, ws.y2)
            if wy0 < y0 - ext_min and (y0 - margin <= wy1 <= y0 + margin + 4.0):
                pins.append(("T", ws.x1, y0))
            if wy1 > y1 + ext_min and (y1 - margin - 4.0 <= wy0 <= y1 + margin):
                pins.append(("B", ws.x1, y1))

    dedup_d = max(5.5, stroke_w * 2.2)
    uniq: List[Tuple[str, float, float]] = []
    for p in pins:
        if all(not (u[0] == p[0] and math.hypot(u[1] - p[1], u[2] - p[2]) < dedup_d) for u in uniq):
            uniq.append(p)
    return len(uniq)


def _recover_short_rect_pin_stubs(
    rects: List[VecRect],
    wire_segments: List[VecSegment],
    binary: np.ndarray,
    dist: np.ndarray,
    stroke_w: float,
    min_wire_len: int,
) -> List[VecSegment]:
    """
    Recover short straight perpendicular pin-stub wires (length 7..min_wire_len+4)
    attached to confirmed solid component rectangles (IEC resistors, DIP ICs) that
    were shorter than ``min_wire_length`` during global morphological wire extraction.
    """
    h, w = binary.shape
    pad_t = max(1, int(round(stroke_w * 0.75)))
    min_stub = 7
    max_stub = max(min_wire_len + 6, 30)
    added: List[VecSegment] = []

    def _covered_by_wire(orient: str, cx: float, cy: float, a: float, b: float) -> bool:
        tol = max(4.5, stroke_w * 2.0)
        for ws in wire_segments + added:
            if ws.orient != orient:
                continue
            if orient == "H":
                if abs(ws.y1 - cy) <= tol:
                    ov = min(b, max(ws.x1, ws.x2)) - max(a, min(ws.x1, ws.x2))
                    if ov >= 0.5 * (b - a):
                        return True
            else:
                if abs(ws.x1 - cx) <= tol:
                    ov = min(b, max(ws.y1, ws.y2)) - max(a, min(ws.y1, ws.y2))
                    if ov >= 0.5 * (b - a):
                        return True
        return False

    for r in rects:
        if r.is_dashed or max(r.w, r.h) > 260 or min(r.w, r.h) < 7:
            continue
        x0, y0, x1, y1 = r.x, r.y, r.x + r.w, r.y + r.h
        # Scan Left & Right edges for horizontal stubs (require physical contact at d=1 AND d=2!)
        is_small_iec = (min(r.w, r.h) <= 18 and r.aspect >= 1.6)
        scan_lr = (not is_small_iec) or (r.w >= r.h)
        scan_tb = (not is_small_iec) or (r.h >= r.w)
        if scan_lr:
            for side, bx, step in (("L", x0, -1), ("R", x1, 1)):
                if r.h < 6:
                    continue
                ys_hit: List[int] = []
                for y in range(max(1, y0 + 2), min(h - 1, y1 - 1)):
                    px1 = bx + step * 1
                    px2 = bx + step * 2
                    if 0 <= px1 < w and 0 <= px2 < w and binary[y, px1] > 0 and binary[y, px2] > 0:
                        ys_hit.append(y)
                clusters: List[List[int]] = []
                for y in ys_hit:
                    if clusters and y <= clusters[-1][-1] + 2:
                        clusters[-1].append(y)
                    else:
                        clusters.append([y])
                for cl in clusters:
                    if len(cl) > max(5, int(round(stroke_w * 2.5))):
                        continue
                    yc = int(round(sum(cl) / float(len(cl))))
                    run = 0
                    for d in range(1, max_stub + 1):
                        px = bx + step * d
                        if px < 0 or px >= w:
                            break
                        if np.any(binary[max(0, yc - pad_t) : min(h, yc + pad_t + 1), px] > 0):
                            col_h = int(np.sum(binary[max(0, yc - 5) : min(h, yc + 6), px] > 0))
                            if d >= 5 and col_h >= max(7, int(round(stroke_w * 3.2))):
                                run = d
                                break
                            run = d
                        else:
                            break
                    if run >= min_stub:
                        xa, xb = (bx - run, bx) if step < 0 else (bx, bx + run)
                        if not _covered_by_wire("H", 0.5 * (xa + xb), float(yc), float(xa), float(xb)):
                            sw = _sample_line_width(dist, xa, yc, xb, yc, stroke_w)
                            added.append(
                                VecSegment(
                                    id=0,
                                    x1=float(xa),
                                    y1=float(yc),
                                    x2=float(xb),
                                    y2=float(yc),
                                    length=float(xb - xa),
                                    angle_deg=0.0,
                                    width=round(sw, 2),
                                    orient="H",
                                    role="wire",
                                )
                            )

        # Scan Top & Bottom edges for vertical stubs
        if scan_tb:
            for side, by, step in (("T", y0, -1), ("B", y1, 1)):
                if r.w < 6:
                    continue
                xs_hit: List[int] = []
                for x in range(max(1, x0 + 2), min(w - 1, x1 - 1)):
                    py1 = by + step * 1
                    py2 = by + step * 2
                    if 0 <= py1 < h and 0 <= py2 < h and binary[py1, x] > 0 and binary[py2, x] > 0:
                        xs_hit.append(x)
                clusters = []
                for x in xs_hit:
                    if clusters and x <= clusters[-1][-1] + 2:
                        clusters[-1].append(x)
                    else:
                        clusters.append([x])
                for cl in clusters:
                    if len(cl) > max(5, int(round(stroke_w * 2.5))):
                        continue
                    xc = int(round(sum(cl) / float(len(cl))))
                    run = 0
                    for d in range(1, max_stub + 1):
                        py = by + step * d
                        if py < 0 or py >= h:
                            break
                        if np.any(binary[py, max(0, xc - pad_t) : min(w, xc + pad_t + 1)] > 0):
                            row_w = int(np.sum(binary[py, max(0, xc - 5) : min(w, xc + 6)] > 0))
                            if d >= 5 and row_w >= max(7, int(round(stroke_w * 3.2))):
                                run = d
                                break
                            run = d
                        else:
                            break
                    if run >= min_stub:
                        ya, yb = (by - run, by) if step < 0 else (by, by + run)
                        if not _covered_by_wire("V", float(xc), 0.5 * (ya + yb), float(ya), float(yb)):
                            sw = _sample_line_width(dist, xc, ya, xc, yb, stroke_w)
                            added.append(
                                VecSegment(
                                    id=0,
                                    x1=float(xc),
                                    y1=float(ya),
                                    x2=float(xc),
                                    y2=float(yb),
                                    length=float(yb - ya),
                                    angle_deg=90.0,
                                    width=round(sw, 2),
                                    orient="V",
                                    role="wire",
                                )
                            )

    return wire_segments + added


def _has_interior_wires(
    rx: int, ry: int, rw: int, rh: int, wire_segments: List[VecSegment]
) -> bool:
    """Return True if long orthogonal wires run strictly inside the rect interior (circuit mesh)."""
    pad = max(6, min(14, int(min(rw, rh) * 0.12)))
    ix0, iy0 = rx + pad, ry + pad
    ix1, iy1 = rx + rw - pad, ry + rh - pad
    if ix1 <= ix0 or iy1 <= iy0:
        return False

    interior_wire_len = 0.0
    for ws in wire_segments:
        if ws.orient == "H":
            if iy0 <= ws.y1 <= iy1:
                a = max(min(ws.x1, ws.x2), ix0)
                b = min(max(ws.x1, ws.x2), ix1)
                if b - a >= 18.0:
                    interior_wire_len += (b - a)
        elif ws.orient == "V":
            if ix0 <= ws.x1 <= ix1:
                a = max(min(ws.y1, ws.y2), iy0)
                b = min(max(ws.y1, ws.y2), iy1)
                if b - a >= 18.0:
                    interior_wire_len += (b - a)
        if interior_wire_len >= max(36.0, 0.45 * max(rw, rh)):
            return True
    return False


def _extract_rects(
    binary: np.ndarray,
    raw_hv_runs: List[Tuple[int, int, int, int, str]],
    wire_segments: List[VecSegment],
    stroke_w: float,
    is_dense_sheet: bool,
) -> List[VecRect]:
    """
    Extract axis-aligned rectangular contours:
      1. Solid inner/outer 4-vertex contours (IEC resistors, hollow cap plates, DIP ICs)
      2. H/V segment-graph closed rectangles (recovers DIP ICs even when internal text
         or pin labels touch the inner box walls)
      3. Dashed rectangles (RF shield cans, PCB assembly module frames with continuity < 0.72)
    Rejects circuit wire-mesh loops via collinear corner-extension & interior-wire checks.
    """
    h, w = binary.shape
    img_area = float(h * w)
    pad = max(2, int(round(stroke_w)))
    raw_boxes: List[Tuple[int, int, int, int, bool]] = []

    # 1. Contour-based rectangles on full binary
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours and hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 24.0 or area > img_area * 0.45:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if max(bw, bh) < 9 or min(bw, bh) < 4:
                continue
            if max(bw, bh) / max(1.0, float(min(bw, bh))) > 12.0:
                continue
            rect_fill = area / float(max(1, bw * bh))
            if rect_fill < 0.78:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim < 20.0:
                continue
            approx = cv2.approxPolyDP(cnt, 0.032 * perim, True)
            if len(approx) not in (4, 5, 6):
                continue
            if len(approx) > 4 and rect_fill < 0.86:
                continue

            is_hole = (hier[idx][3] >= 0)
            if is_hole:
                ex = max(1, int(round(stroke_w * 0.7)))
                rx = max(0, bx - ex)
                ry = max(0, by - ex)
                rw = min(w - rx - 1, bw + 2 * ex)
                rh = min(h - ry - 1, bh + 2 * ex)
            else:
                rx, ry, rw, rh = bx, by, bw, bh
            if rw >= 8 and rh >= 4:
                raw_boxes.append((rx, ry, rw, rh, False))

    # 2. Segment-graph closed rectangles (recovers DIP ICs like HA1137/HA1156W-P/HA1138!)
    hv_merged = _merge_collinear_hv(raw_hv_runs, track_tol=3, gap_tol=4)
    h_runs = [(min(x1, x2), y1, max(x1, x2)) for x1, y1, x2, y2, o in hv_merged if o == "H" and abs(x2 - x1) >= 24]
    v_runs = [(x1, min(y1, y2), max(y1, y2)) for x1, y1, x2, y2, o in hv_merged if o == "V" and abs(y2 - y1) >= 18]
    h_runs.sort(key=lambda r: r[1])
    v_runs.sort(key=lambda r: r[0])
    v_xs = [r[0] for r in v_runs]

    max_ic_w = int(w * 0.34)
    max_ic_h = int(h * 0.34)
    corner_tol = max(6, int(round(stroke_w * 2.5)))
    n_h = len(h_runs)
    for i in range(n_h):
        hx0a, ya, hx1a = h_runs[i]
        for j in range(i + 1, n_h):
            hx0b, yb, hx1b = h_runs[j]
            dy = yb - ya
            if dy < 16:
                continue
            if dy > max_ic_h:
                break
            ov0 = max(hx0a, hx0b)
            ov1 = min(hx1a, hx1b)
            if ov1 - ov0 < 22:
                continue
            lo = bisect.bisect_left(v_xs, ov0 - corner_tol)
            hi = bisect.bisect_right(v_xs, ov1 + corner_tol)
            span_xs: List[int] = []
            for vi in range(lo, hi):
                vx, vy0, vy1 = v_runs[vi]
                if vy0 <= ya + corner_tol and vy1 >= yb - corner_tol:
                    span_xs.append(vx)
            if len(span_xs) < 2:
                continue
            for a_k in range(len(span_xs)):
                xa = span_xs[a_k]
                for b_k in range(a_k + 1, len(span_xs)):
                    xb = span_xs[b_k]
                    dx = xb - xa
                    if dx < 22:
                        continue
                    if dx > max_ic_w:
                        break
                    if dx * dy > img_area * 0.32:
                        continue
                    raw_boxes.append((xa, ya, dx, dy, False))

    # 3. Dashed rectangles (RF shield cans / PCB module boundary frames)
    # Isolate strictly thin short H/V dashes (reject tall text characters & thick blobs),
    # close collinear dash gaps, and pair H/V runs with corner tolerance so dashed boxes
    # with corner gaps are cleanly recovered.
    max_dash_len = 58
    max_dash_t = max(4, int(round(stroke_w * 2.2)))
    d_gap = 22
    h_short = cv2.bitwise_and(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (4, 1))),
        cv2.bitwise_not(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max_dash_len, 1)))
        ),
    )
    h_short = cv2.bitwise_and(
        h_short,
        cv2.bitwise_not(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max_dash_t + 3)))
        ),
    )
    v_short = cv2.bitwise_and(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 4))),
        cv2.bitwise_not(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max_dash_len)))
        ),
    )
    v_short = cv2.bitwise_and(
        v_short,
        cv2.bitwise_not(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max_dash_t + 3, 1)))
        ),
    )
    dh = cv2.morphologyEx(h_short, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (d_gap, 1)))
    dv = cv2.morphologyEx(v_short, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, d_gap)))
    dh = cv2.morphologyEx(dh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (34, 1)))
    dv = cv2.morphologyEx(dv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 34)))

    dh_runs: List[Tuple[int, int, int]] = []
    n_dh, _, st_dh, cen_dh = cv2.connectedComponentsWithStats(dh, connectivity=8)
    for ci in range(1, n_dh):
        cw = int(st_dh[ci, cv2.CC_STAT_WIDTH])
        ch = int(st_dh[ci, cv2.CC_STAT_HEIGHT])
        if cw >= 34 and ch <= max(5, max_dash_t + 1):
            cx0 = int(st_dh[ci, cv2.CC_STAT_LEFT])
            cy = int(round(float(cen_dh[ci][1])))
            dh_runs.append((cx0, cy, cx0 + cw))
    dv_runs: List[Tuple[int, int, int]] = []
    n_dv, _, st_dv, cen_dv = cv2.connectedComponentsWithStats(dv, connectivity=8)
    for ci in range(1, n_dv):
        cw = int(st_dv[ci, cv2.CC_STAT_WIDTH])
        ch = int(st_dv[ci, cv2.CC_STAT_HEIGHT])
        if ch >= 30 and cw <= max(5, max_dash_t + 1):
            cx = int(round(float(cen_dv[ci][0])))
            cy0 = int(st_dv[ci, cv2.CC_STAT_TOP])
            dv_runs.append((cx, cy0, cy0 + ch))

    dh_runs.sort(key=lambda r: r[1])
    dv_runs.sort(key=lambda r: r[0])
    dv_xs = [r[0] for r in dv_runs]
    d_ctol = 16
    for i in range(len(dh_runs)):
        hx0a, ya, hx1a = dh_runs[i]
        for j in range(i + 1, len(dh_runs)):
            hx0b, yb, hx1b = dh_runs[j]
            dy = yb - ya
            if dy < 28:
                continue
            ov0 = max(hx0a, hx0b)
            ov1 = min(hx1a, hx1b)
            if ov1 - ov0 < 24:
                continue
            lo = bisect.bisect_left(dv_xs, ov0 - d_ctol)
            hi = bisect.bisect_right(dv_xs, ov1 + d_ctol)
            span_xs = [
                dv_runs[vi][0]
                for vi in range(lo, hi)
                if dv_runs[vi][1] <= ya + d_ctol and dv_runs[vi][2] >= yb - d_ctol
            ]
            if len(span_xs) < 2:
                continue
            for a_k in range(len(span_xs)):
                xa = span_xs[a_k]
                for b_k in range(a_k + 1, len(span_xs)):
                    xb = span_xs[b_k]
                    dx = xb - xa
                    if dx >= 28 and dx * dy <= img_area * 0.65:
                        raw_boxes.append((xa, ya, dx, dy, True))

    # Validate & filter all candidate rectangles
    validated: List[Tuple[float, VecRect]] = []
    for rx, ry, rw, rh, from_dashed in raw_boxes:
        rx = max(0, rx)
        ry = max(0, ry)
        rw = min(w - rx - 1, rw)
        rh = min(h - ry - 1, rh)
        if rw < 8 or rh < 4:
            continue

        c_top, c_bot, c_left, c_right = _rect_edge_continuities(binary, rx, ry, rw, rh, pad=pad)
        min_edge = min(c_top, c_bot, c_left, c_right)
        perim_cont = (rw * (c_top + c_bot) + rh * (c_left + c_right)) / float(max(1, 2 * (rw + rh)))

        if from_dashed:
            max_edge = max(c_top, c_bot, c_left, c_right)
            if min_edge < 0.25 or perim_cont < 0.28 or perim_cont >= 0.72 or (max_edge - min_edge) > 0.30:
                continue
            if is_dense_sheet and (rw < 45 or rh < 45):
                continue
            # Verify periodic thin dashes (>= 3 dash runs on H/V dash masks) on all 4 sides
            # AND that >= 72% of each edge's ink genuinely belongs to thin dashes (not crossing wires/text)
            x0e, y0e = rx, ry
            x1e, y1e = rx + rw, ry + rh
            d_edges = [
                (c_top, np.any(h_short[max(0, y0e - pad) : min(h, y0e + pad + 1), x0e : x1e + 1] > 0, axis=0)),
                (c_bot, np.any(h_short[max(0, y1e - pad) : min(h, y1e + pad + 1), x0e : x1e + 1] > 0, axis=0)),
                (c_left, np.any(v_short[y0e : y1e + 1, max(0, x0e - pad) : min(w, x0e + pad + 1)] > 0, axis=1)),
                (c_right, np.any(v_short[y0e : y1e + 1, max(0, x1e - pad) : min(w, x1e + pad + 1)] > 0, axis=1)),
            ]
            bad_dash = False
            for c_orig, e in d_edges:
                if e.size < 16:
                    bad_dash = True
                    break
                d_cov = float(np.mean(e))
                n_runs = int(np.sum((~e[:-1]) & e[1:])) + (1 if e[0] else 0)
                if d_cov < 0.22 or n_runs < 3 or (d_cov / max(0.01, c_orig)) < 0.72:
                    bad_dash = True
                    break
            if bad_dash:
                continue
            is_dashed = True
        else:
            # A solid rectangle must be continuous on ALL 4 edges (never accept a circuit
            # wire mesh whose left/right edges are interrupted by zig-zag resistors or op-amps!)
            if min_edge >= 0.70 and perim_cont >= 0.72:
                is_dashed = False
            elif min_edge >= 0.22 and max(c_top, c_bot, c_left, c_right) < 0.78 and perim_cont < 0.72:
                is_dashed = True
            else:
                continue

        in_pad = max(1, min(int(round(stroke_w)) + 1, min(rw, rh) // 3))
        ix0, iy0 = rx + in_pad, ry + in_pad
        ix1, iy1 = rx + rw - in_pad, ry + rh - in_pad
        if ix1 > ix0 and iy1 > iy0:
            fill_ratio = float(np.mean(binary[iy0:iy1, ix0:ix1] > 0))
        else:
            fill_ratio = 0.0

        if fill_ratio > 0.62:
            continue

        pin_count = _count_rect_pins(rx, ry, rw, rh, wire_segments, stroke_w)
        box_area = float(rw * rh)
        if not is_dashed:
            if box_area > img_area * 0.35:
                continue
            # Reject circuit wire-mesh loops (wires continuing straight past box corners;
            # allow up to 2 vertical corner-adjacent pins on multi-pin DIP ICs!)
            if max(rw, rh) >= 34:
                corner_exts = _count_rect_corner_extensions(
                    binary, rx, ry, rw, rh, stroke_w, is_dense_sheet=is_dense_sheet
                )
                max_exts = 3 if pin_count >= 5 else 2
                if corner_exts >= max_exts:
                    continue
            if min(rw, rh) >= 24 and _has_interior_wires(rx, ry, rw, rh, wire_segments):
                continue

        aspect = float(max(rw, rh)) / max(1.0, float(min(rw, rh)))

        rect = VecRect(
            id=0,
            x=int(rx),
            y=int(ry),
            w=int(rw),
            h=int(rh),
            aspect=round(aspect, 3),
            fill_ratio=round(fill_ratio, 3),
            pin_count=int(pin_count),
            is_dashed=bool(is_dashed),
        )
        score = perim_cont + (0.05 * min(pin_count, 16)) - (0.2 if is_dashed else 0.0)
        validated.append((score, rect))

    # Deduplicate overlapping rects (IoU > 0.60)
    validated.sort(key=lambda it: (-it[0], -(it[1].w * it[1].h)))
    kept: List[VecRect] = []
    for _, r in validated:
        dup = False
        rx1, ry1 = r.x + r.w, r.y + r.h
        ra = float(r.w * r.h)
        for k in kept:
            kx1, ky1 = k.x + k.w, k.y + k.h
            iw = max(0, min(rx1, kx1) - max(r.x, k.x))
            ih = max(0, min(ry1, ky1) - max(r.y, k.y))
            inter = float(iw * ih)
            if inter <= 0:
                continue
            union = ra + float(k.w * k.h) - inter
            if inter / max(1.0, union) > 0.60:
                dup = True
                break
        if not dup:
            kept.append(r)

    return kept


def _trim_confirmed_rect_walls_from_wires(
    wire_segments: List[VecSegment],
    rects: List[VecRect],
    binary: np.ndarray,
    stroke_w: float,
    is_dense_sheet: bool,
) -> List[VecSegment]:
    """
    Remove wire segments that lie strictly along the perimeter of confirmed small/medium
    solid component rectangles (IEC resistors, DIP ICs) that have clean corners.
    External pin wires remain untouched.
    """
    comp_rects = [
        r for r in rects
        if (not r.is_dashed)
        and r.pin_count >= 2
        and max(r.w, r.h) <= 260
        and _count_rect_corner_extensions(
            binary, r.x, r.y, r.w, r.h, stroke_w, is_dense_sheet=is_dense_sheet
        ) <= (2 if r.pin_count >= 5 else 1)
    ]
    if not comp_rects:
        return wire_segments

    tol = max(4.5, stroke_w * 2.0)
    kept: List[VecSegment] = []
    for ws in wire_segments:
        is_wall = False
        for r in comp_rects:
            x0, y0, x1, y1 = float(r.x), float(r.y), float(r.x + r.w), float(r.y + r.h)
            if ws.orient == "H":
                wx0, wx1 = min(ws.x1, ws.x2), max(ws.x1, ws.x2)
                if (abs(ws.y1 - y0) <= tol or abs(ws.y1 - y1) <= tol) and wx0 >= x0 - tol and wx1 <= x1 + tol:
                    is_wall = True
                    break
            elif ws.orient == "V":
                wy0, wy1 = min(ws.y1, ws.y2), max(ws.y1, ws.y2)
                if (abs(ws.x1 - x0) <= tol or abs(ws.x1 - x1) <= tol) and wy0 >= y0 - tol and wy1 <= y1 + tol:
                    is_wall = True
                    break
        if not is_wall:
            kept.append(ws)
    return kept


# ---------------------------------------------------------------------------
# Circle Detection (HOUGH_GRADIENT_ALT + Radial-Gradient Verification + Dots)
# ---------------------------------------------------------------------------

def _extract_circles(
    binary: np.ndarray,
    sym_only: np.ndarray,
    dist: np.ndarray,
    junctions: List[VecJunction],
    stroke_w: float,
    is_dense_sheet: bool,
) -> List[Tuple[VecCircle, float]]:
    """
    Detect circular schematic primitives (BJT/JFET envelopes, voltage/current sources,
    terminal rings, and filled junction/phasing dots).
    Strictly validates hollow circle candidates with radial Sobel gradient alignment,
    tight circumferential band coverage, and angular sector continuity to eliminate
    phantom Hough circles on wires and text.
    Returns list of (VecCircle, ring_coverage).
    """
    h, w = binary.shape
    max_r = 40 if is_dense_sheet else min(75, max(28, int(round(min(h, w) * 0.18))))
    min_r = 7
    band = min(2.4, max(1.3, stroke_w * 0.58))

    # Precompute smooth gradient field on binary for fast radial-normal validation
    blur_bin = cv2.GaussianBlur(binary, (5, 5), 1.2)
    gx = cv2.Sobel(blur_bin, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_bin, cv2.CV_32F, 0, 1, ksize=3)

    # Candidates: (cx, cy, r, fill_ratio, is_filled_dot, ring_cov)
    cands: List[Tuple[float, float, float, float, bool, float]] = []

    # 1. OpenCV HOUGH_GRADIENT_ALT (high-precision Scharr circle detector)
    min_dist = 12 if is_dense_sheet else max(14, int(round(min(h, w) * 0.025)))
    try:
        hc_alt = cv2.HoughCircles(
            blur_bin,
            cv2.HOUGH_GRADIENT_ALT,
            dp=1.5,
            minDist=min_dist,
            param1=150,
            param2=0.70,
            minRadius=min_r,
            maxRadius=max_r,
        )
    except cv2.error:
        hc_alt = None

    if hc_alt is not None:
        for cx, cy, r in np.asarray(hc_alt, dtype=np.float64).reshape(-1, 3):
            if r < min_r or r > max_r:
                continue
            cov, max_gap, rad_align = _circle_ring_metrics(binary, gx, gy, cx, cy, r, band)
            if cov < 0.78 or max_gap > 55.0 or rad_align < 0.68:
                continue
            fill = _circle_interior_fill(binary, cx, cy, r, stroke_w)
            is_dot = (fill > 0.65 and r <= 9.0)
            if fill > 0.65 and not is_dot:
                continue
            cands.append((cx, cy, r, fill, is_dot, cov))

    # 2. Secondary HOUGH_GRADIENT for slightly hand-drawn / quantized BJT circles,
    #    gated by strict radial gradient alignment + coverage + angular continuity!
    try:
        hc_std = cv2.HoughCircles(
            blur_bin,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(16, min_dist),
            param1=130,
            param2=32 if is_dense_sheet else 28,
            minRadius=max(10, min_r),
            maxRadius=max_r,
        )
    except cv2.error:
        hc_std = None

    if hc_std is not None:
        arr = np.asarray(hc_std, dtype=np.float64).reshape(-1, 3)[:200]
        for cx, cy, r in arr:
            if r < 10.0 or r > max_r:
                continue
            cov, max_gap, rad_align = _circle_ring_metrics(binary, gx, gy, cx, cy, r, band)
            if cov < 0.84 or max_gap > 45.0 or rad_align < 0.74:
                continue
            fill = _circle_interior_fill(binary, cx, cy, r, stroke_w)
            if fill > 0.55:
                continue
            cands.append((cx, cy, r, fill, False, cov))

    # 3. Contour circularity (> 0.72) on binary (terminal rings, phasing dots, isolated circles)
    #    and on gently healed sym_only (BJT outer envelopes once wires are subtracted)
    sym_healed = cv2.morphologyEx(
        sym_only, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    for src_img, mode in ((binary, cv2.RETR_LIST), (sym_healed, cv2.RETR_EXTERNAL)):
        cnts, _ = cv2.findContours(src_img, mode, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 12.0 or area > math.pi * max_r * max_r * 1.15:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim < 13.0:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ <= 0.72:
                continue
            (cx, cy), enc_r = cv2.minEnclosingCircle(cnt)
            eq_r = math.sqrt(area / math.pi)
            if enc_r > eq_r * 1.35 or eq_r < 2.0 or eq_r > max_r:
                continue
            r = 0.5 * (enc_r + eq_r)
            fill = _circle_interior_fill(binary, cx, cy, r, stroke_w)
            is_dot = (fill > 0.65 and r <= 9.0)
            if fill > 0.65 and not is_dot:
                continue
            if is_dot:
                cov = 1.0
            else:
                if r < 3.5:
                    continue
                cov, max_gap, rad_align = _circle_ring_metrics(binary, gx, gy, cx, cy, r, band)
                if cov < 0.76 or max_gap > 55.0 or (r >= 9.0 and rad_align < 0.66):
                    continue
            cands.append((float(cx), float(cy), float(r), float(fill), bool(is_dot), float(cov)))

    # 4. Filled junction dots directly from verified wire junctions
    for j in junctions:
        if not j.has_dot:
            continue
        ix, iy = int(round(j.x)), int(round(j.y))
        y0, y1 = max(0, iy - 2), min(h, iy + 3)
        x0, x1 = max(0, ix - 2), min(w, ix + 3)
        r_est = float(np.max(dist[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else max(2.5, stroke_w)
        r_dot = max(2.5, min(8.5, r_est))
        fill = _circle_interior_fill(binary, j.x, j.y, r_dot, stroke_w)
        if fill > 0.65:
            cands.append((j.x, j.y, r_dot, fill, True, 1.0))

    # Deduplicate (prefer hollow circles with strongest coverage & larger radius)
    cands.sort(key=lambda c: (0 if not c[4] else 1, -c[5], -c[2]))
    kept: List[Tuple[VecCircle, float]] = []
    for cx, cy, r, fill, is_dot, cov in cands:
        dup = False
        for kc, _ in kept:
            if kc.is_filled_dot != is_dot:
                if math.hypot(cx - kc.cx, cy - kc.cy) < max(5.0, min(r, kc.radius) * 0.9) and abs(r - kc.radius) < 3.5:
                    dup = True
                    break
                continue
            d_lim = max(6.0, 0.48 * max(r, kc.radius))
            if math.hypot(cx - kc.cx, cy - kc.cy) <= d_lim:
                if is_dot or (0.60 <= r / max(kc.radius, 1e-3) <= 1.65):
                    dup = True
                    break
        if not dup:
            vc = VecCircle(
                id=0,
                cx=round(cx, 2),
                cy=round(cy, 2),
                radius=round(r, 2),
                fill_ratio=round(fill, 3),
                is_filled_dot=is_dot,
            )
            kept.append((vc, cov))

    return kept


# ---------------------------------------------------------------------------
# Fast 1D-Buffer Skeleton Branch Tracing -> Polylines & Curved Arcs
# ---------------------------------------------------------------------------

def _trace_skeleton_branches(
    skel: np.ndarray,
) -> List[Tuple[List[Tuple[float, float]], bool]]:
    """
    Trace a 1px skeleton into maximal branches split at degree >= 3 junction pixels.
    Uses a flat 1D bytearray with 4-connected-first stepping (~15-35ms on 1850x1163).
    """
    h, w = skel.shape
    if h < 3 or w < 3:
        return []

    bin01 = (skel > 0).astype(np.uint8)
    if not np.any(bin01):
        return []

    deg = cv2.filter2D(bin01, cv2.CV_8U, _DEG_KERNEL, borderType=cv2.BORDER_CONSTANT)
    deg[bin01 == 0] = 0

    bin01[0, :] = 0
    bin01[-1, :] = 0
    bin01[:, 0] = 0
    bin01[:, -1] = 0
    deg[0, :] = 0
    deg[-1, :] = 0
    deg[:, 0] = 0
    deg[:, -1] = 0

    state_arr = np.zeros((h, w), dtype=np.uint8)
    state_arr[(bin01 > 0) & (deg <= 2)] = 1
    state_arr[(bin01 > 0) & (deg >= 3)] = 3
    buf = bytearray(state_arr.ravel().tobytes())

    offs = (-w, -1, 1, w, -w - 1, -w + 1, w - 1, w + 1)
    chains: List[Tuple[List[Tuple[float, float]], bool]] = []

    def _walk_from(start_idx: int, prev_branch: int = -1) -> Optional[Tuple[List[Tuple[float, float]], bool]]:
        pts: List[Tuple[float, float]] = []
        if prev_branch >= 0:
            pts.append((float(prev_branch % w), float(prev_branch // w)))
        cur = start_idx
        buf[cur] = 2
        pts.append((float(cur % w), float(cur // w)))

        while True:
            nxt = -1
            hit_branch = -1
            for d in offs:
                nb = cur + d
                v = buf[nb]
                if v == 1:
                    nxt = nb
                    break
                elif v == 3 and nb != prev_branch and hit_branch < 0:
                    hit_branch = nb
            if nxt >= 0:
                buf[nxt] = 2
                cur = nxt
                pts.append((float(cur % w), float(cur // w)))
            else:
                if hit_branch >= 0:
                    pts.append((float(hit_branch % w), float(hit_branch // w)))
                break

        if len(pts) < 4:
            return None
        closed = (
            prev_branch < 0
            and len(pts) >= 8
            and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) <= 2.2
        )
        return (pts, closed)

    ey, ex = np.nonzero((bin01 > 0) & (deg == 1))
    for y, x in zip(ey.tolist(), ex.tolist()):
        idx = y * w + x
        if buf[idx] == 1:
            res = _walk_from(idx)
            if res is not None:
                chains.append(res)

    by, bx = np.nonzero(state_arr == 3)
    for y, x in zip(by.tolist(), bx.tolist()):
        b_idx = y * w + x
        for d in offs:
            nb = b_idx + d
            if buf[nb] == 1:
                res = _walk_from(nb, prev_branch=b_idx)
                if res is not None:
                    chains.append(res)

    ry, rx = np.nonzero((bin01 > 0) & (deg == 2))
    for y, x in zip(ry.tolist(), rx.tolist()):
        idx = y * w + x
        if buf[idx] == 1:
            res = _walk_from(idx)
            if res is not None:
                chains.append(res)

    return chains


def _kasa_circle_fit(pts: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Algebraic Kasa circle fit centered around sample mean for numerical stability.
    Returns (cx, cy, r, rms_err, max_err) or None if degenerate.
    """
    n = len(pts)
    if n < 5:
        return None
    mx = float(np.mean(pts[:, 0]))
    my = float(np.mean(pts[:, 1]))
    u = pts[:, 0] - mx
    v = pts[:, 1] - my

    suu = float(np.dot(u, u))
    svv = float(np.dot(v, v))
    suv = float(np.dot(u, v))
    suuu = float(np.dot(u, u * u))
    svvv = float(np.dot(v, v * v))
    suvv = float(np.dot(u, v * v))
    svuu = float(np.dot(v, u * u))

    det = suu * svv - suv * suv
    if abs(det) < 1e-8:
        return None
    rhs1 = 0.5 * (suuu + suvv)
    rhs2 = 0.5 * (svvv + svuu)
    uc = (rhs1 * svv - rhs2 * suv) / det
    vc = (suu * rhs2 - suv * rhs1) / det

    r2 = uc * uc + vc * vc + (suu + svv) / float(n)
    if r2 <= 0.0:
        return None
    r = math.sqrt(r2)
    cx = mx + uc
    cy = my + vc

    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    errs = np.abs(dists - r)
    rms = float(math.sqrt(np.mean(errs * errs)))
    max_e = float(np.max(errs))
    return (cx, cy, r, rms, max_e)


def _split_chain_at_cusps_and_inflections(pts: np.ndarray) -> List[np.ndarray]:
    """
    Segment a dense skeleton chain at sharp cusps/corners (like the sharp V
    between adjacent inductor coil loops) and sustained curvature sign reversals.
    Smooths interior pixel coordinates before computing turning angles so 1px
    rasterization staircases never falsely split smooth semicircular coil loops.
    """
    n = len(pts)
    if n < 10:
        return [pts]

    # Mild 3-tap coordinate smoothing purely for angle estimation (keeps raw pts untouched)
    sm = pts.copy()
    sm[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]

    k = 3 if n >= 12 else 2
    v_prev = sm[k : n - k] - sm[0 : n - 2 * k]
    v_next = sm[2 * k : n] - sm[k : n - k]
    cross = v_prev[:, 0] * v_next[:, 1] - v_prev[:, 1] * v_next[:, 0]
    dot = v_prev[:, 0] * v_next[:, 0] + v_prev[:, 1] * v_next[:, 1]
    angles = np.degrees(np.arctan2(cross, dot))
    abs_ang = np.abs(angles)

    split_indices: List[int] = []
    m = len(angles)

    # 1. Sharp cusps / corners (|turn| >= 58 deg on smoothed tangents)
    cusp_splits: List[int] = []
    i = 0
    while i < m:
        if abs_ang[i] >= 58.0:
            j = i
            best_j = i
            while j < m and abs_ang[j] >= 44.0:
                if abs_ang[j] > abs_ang[best_j]:
                    best_j = j
                j += 1
            cusp_splits.append(best_j + k)
            i = j + 1
        else:
            i += 1
    split_indices.extend(cusp_splits)

    # 2. Sustained curvature sign reversals (skip within +-6 px of an existing sharp cusp
    #    so coil-loop cusps never generate tiny spurious inverted-bulge valley sub-chains!)
    if m >= 7:
        smooth_a = np.convolve(angles, np.array([0.25, 0.5, 0.25]), mode="same")
        cur_sign = 0
        run_len = 0
        for idx in range(m):
            val = float(smooth_a[idx])
            if abs(val) < 7.0:
                continue
            s = 1 if val > 0 else -1
            if cur_sign == 0:
                cur_sign = s
                run_len = 1
            elif s == cur_sign:
                run_len += 1
            else:
                ahead = smooth_a[idx : min(m, idx + 4)]
                if run_len >= 3 and np.sum((ahead * s) > 7.0) >= 2:
                    sp_cand = idx + k
                    if all(abs(sp_cand - cs) > 6 for cs in cusp_splits):
                        split_indices.append(sp_cand)
                    cur_sign = s
                    run_len = 1

    if not split_indices:
        return [pts]

    split_indices = sorted(set(split_indices))
    clean_splits: List[int] = []
    for sp in split_indices:
        if sp <= 2 or sp >= n - 3:
            continue
        if not clean_splits or sp - clean_splits[-1] >= 5:
            clean_splits.append(sp)

    if not clean_splits:
        return [pts]

    subs: List[np.ndarray] = []
    prev = 0
    for sp in clean_splits:
        sub = pts[prev : sp + 1]
        if len(sub) >= 5:
            subs.append(sub)
        prev = sp
    tail = pts[prev:]
    if len(tail) >= 5:
        subs.append(tail)
    return subs if subs else [pts]


def _fit_arc_from_subchain(
    sub: np.ndarray,
    hollow_circles: List[Tuple[VecCircle, float]],
    is_dense_sheet: bool,
) -> Optional[VecArc]:
    """
    Validate and construct a ``VecArc`` from a candidate curved skeleton sub-chain.
    Enforces: radius in [3, 30], span in [70, 260] deg, Kasa RMS residual < 22% of r,
    monotonic angular progression, smooth non-L-corner bending, and exclusion of
    arcs that belong to already-detected full closed circles.
    """
    n = len(sub)
    if n < 6:
        return None

    diffs = np.diff(sub, axis=0)
    step_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    arc_len = float(np.sum(step_lens))
    min_arc_len = 7.5 if is_dense_sheet else 9.0
    if arc_len < min_arc_len:
        return None

    chord_len = float(math.hypot(sub[-1, 0] - sub[0, 0], sub[-1, 1] - sub[0, 1]))
    if arc_len / max(chord_len, 1e-5) < 1.055:
        return None

    fit = _kasa_circle_fit(sub)
    if fit is None:
        return None
    cx, cy, r, rms, max_e = fit
    if r < 3.0 or r > 30.0:
        return None
    if rms >= 0.22 * r or max_e >= 0.36 * r:
        return None

    raw_angs = np.arctan2(sub[:, 1] - cy, sub[:, 0] - cx)
    unwrapped = np.unwrap(raw_angs)
    d_ang = np.diff(unwrapped)
    total_rad = float(unwrapped[-1] - unwrapped[0])
    span_deg = abs(math.degrees(total_rad))
    if span_deg < 70.0 or span_deg > 260.0:
        return None

    # Tighter guard against shallow rounded corners of zig-zags / letters
    if span_deg < 105.0 and rms >= 0.15 * r:
        return None
    if (not is_dense_sheet) and r < 4.2 and span_deg < 120.0:
        return None

    sign = 1.0 if total_rad > 0 else -1.0
    pos_step = float(np.sum(d_ang[d_ang * sign > 0] * sign))
    neg_step = float(np.sum(np.abs(d_ang[d_ang * sign < 0])))
    if pos_step < 4.0 * neg_step:
        return None

    expected_len = r * abs(total_rad)
    if not (0.65 * expected_len <= arc_len <= 1.48 * expected_len):
        return None

    mid_i = n // 2
    if n >= 8:
        def _seg_line_devs(seg_pts: np.ndarray) -> np.ndarray:
            p0, p1 = seg_pts[0], seg_pts[-1]
            vx, vy = p1[0] - p0[0], p1[1] - p0[1]
            ln = math.hypot(vx, vy)
            if ln < 1e-4:
                return np.hypot(seg_pts[:, 0] - p0[0], seg_pts[:, 1] - p0[1])
            return np.abs((seg_pts[:, 0] - p0[0]) * vy - (seg_pts[:, 1] - p0[1]) * vx) / ln

        d_chord = _seg_line_devs(sub)
        peak_i = int(np.argmax(d_chord))
        h_max = float(d_chord[peak_i])
        sag_ratio = h_max / max(1.0, chord_len)

        # Reject shallow flat wobbles (e.g. slightly crooked resistor/text strokes)
        if span_deg < 110.0 and sag_ratio < 0.16:
            return None

        # Compare 2-segment sharp V-corner fit vs circular arc fit:
        # resistor zigzag teeth consist of 2 straight diagonal legs meeting at a sharp
        # peak (tiny V-polyline residual << circular fit residual), whereas semicircular
        # coil loops curve continuously across both halves!
        if 1 <= peak_i <= n - 2:
            d1 = _seg_line_devs(sub[: peak_i + 1])
            d2 = _seg_line_devs(sub[peak_i:])
            all_v = np.concatenate([d1, d2])
            rms_v = float(math.sqrt(np.mean(all_v * all_v)))
            max_v = float(np.max(all_v))
            if span_deg < 145.0 and rms_v < 0.78 * rms and max_v <= 1.20:
                return None

        if n >= 10:
            d_half1 = float(np.max(_seg_line_devs(sub[: mid_i + 1])))
            d_half2 = float(np.max(_seg_line_devs(sub[mid_i:])))
            if max(d_half1, d_half2) < 0.03 * r and span_deg < 130.0:
                return None

    # Exclude arcs that are broken pieces of an already-detected full closed circle
    for vc, cov in hollow_circles:
        if vc.is_filled_dot or cov < 0.76:
            continue
        if (
            math.hypot(cx - vc.cx, cy - vc.cy) <= max(4.5, 0.38 * vc.radius)
            and 0.65 <= (r / max(vc.radius, 1e-3)) <= 1.45
        ):
            return None

    # Compute bulge direction from fitted circle center to arc angular midpoint
    # (geometrically invariant to asymmetric leg lengths / tilted chords!)
    mid_rad = 0.5 * float(unwrapped[0] + unwrapped[-1])
    bdx = math.cos(mid_rad)
    bdy = math.sin(mid_rad)
    if abs(bdy) >= abs(bdx):
        bulge_dir = "U" if bdy < 0 else "D"
    else:
        bulge_dir = "L" if bdx < 0 else "R"

    start_deg = math.degrees(float(raw_angs[0])) % 360.0
    end_deg = math.degrees(float(raw_angs[-1])) % 360.0
    x0 = int(math.floor(float(np.min(sub[:, 0]))))
    y0 = int(math.floor(float(np.min(sub[:, 1]))))
    x1 = int(math.ceil(float(np.max(sub[:, 0]))))
    y1 = int(math.ceil(float(np.max(sub[:, 1]))))
    step = max(1, n // 16)
    out_pts = [(round(float(p[0]), 2), round(float(p[1]), 2)) for p in sub[::step]]
    last_pt = (round(float(sub[-1, 0]), 2), round(float(sub[-1, 1]), 2))
    if out_pts[-1] != last_pt:
        out_pts.append(last_pt)

    return VecArc(
        id=0,
        cx=round(cx, 2),
        cy=round(cy, 2),
        radius=round(r, 2),
        start_deg=round(start_deg, 1),
        end_deg=round(end_deg, 1),
        span_deg=round(span_deg, 1),
        bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
        points=out_pts,
        bulge_dir=bulge_dir,
    )


def _is_zigzag_polygonal_chain(
    arr: np.ndarray, dp_pts: np.ndarray, stroke_w: float
) -> bool:
    """
    Detect a crisp alternating-turn resistor zigzag skeleton chain BEFORE arc fitting
    so sharp zigzag teeth never spawn bogus `VecArc`s, never mark the polyline
    `is_curved=True`, and always emit unbroken centerline diagonal `skel_segs`.
    """
    if len(dp_pts) < 5:
        return False
    v = np.diff(dp_pts.astype(np.float64), axis=0)
    lens = np.hypot(v[:, 0], v[:, 1])

    # Count longest contiguous run of strictly alternating sharp turns (|turn| >= 60 deg)
    best_alt = 0
    cur_alt = 0
    prev_sign = 0
    for i in range(len(v) - 1):
        if not (3.5 <= lens[i] <= 40.0 and 3.5 <= lens[i + 1] <= 40.0):
            cur_alt = 0
            prev_sign = 0
            continue
        cr = float(v[i, 0] * v[i + 1, 1] - v[i, 1] * v[i + 1, 0])
        dt = float(v[i, 0] * v[i + 1, 0] + v[i, 1] * v[i + 1, 1])
        ang = math.degrees(math.atan2(cr, dt))
        if abs(ang) >= 60.0:
            s = 1 if ang > 0 else -1
            if prev_sign == 0:
                cur_alt = 1
            elif s == -prev_sign:
                cur_alt += 1
            else:
                cur_alt = 1
            prev_sign = s
            if cur_alt > best_alt:
                best_alt = cur_alt
        else:
            cur_alt = 0
            prev_sign = 0

    if best_alt < 3:
        return False

    # Confirm the raw skeleton points hug the straight polygonal zigzag segments tightly
    # (low RMS point-to-polyline error, distinguishing sharp V-zigzags from smooth coils)
    pts_dp = dp_pts.astype(np.float64)
    n_seg = len(pts_dp) - 1
    p0s = pts_dp[:-1]
    dvs = pts_dp[1:] - p0s
    l2s = np.maximum(1e-6, dvs[:, 0] ** 2 + dvs[:, 1] ** 2)
    # Vectorized min squared distance from each raw point in arr to any segment of dp_pts
    # arr: (M, 2), p0s: (S, 2) -> broadcast (M, S)
    dx = arr[:, None, 0] - p0s[None, :, 0]
    dy = arr[:, None, 1] - p0s[None, :, 1]
    t = np.clip((dx * dvs[None, :, 0] + dy * dvs[None, :, 1]) / l2s[None, :], 0.0, 1.0)
    ex = dx - t * dvs[None, :, 0]
    ey = dy - t * dvs[None, :, 1]
    min_d2 = np.min(ex * ex + ey * ey, axis=1)
    rms_poly = float(math.sqrt(np.mean(min_d2)))
    return rms_poly <= max(1.15, stroke_w * 0.48)


def _extract_polylines_arcs_and_skel_segs(
    sym_skel: np.ndarray,
    dist: np.ndarray,
    hollow_circles: List[Tuple[VecCircle, float]],
    stroke_w: float,
    min_sym_len: float,
    is_dense_sheet: bool,
) -> Tuple[List[VecPolyline], List[VecArc], List[Tuple[float, float, float, float, float]]]:
    """
    Trace skeleton branches -> simplified ``VecPolyline``s, fitted ``VecArc``s,
    and centerline Douglas-Peucker straight segment candidates (x1, y1, x2, y2, width).
    """
    raw_chains = _trace_skeleton_branches(sym_skel)
    polylines: List[VecPolyline] = []
    arcs: List[VecArc] = []
    skel_segs: List[Tuple[float, float, float, float, float]] = []

    dp_eps_straight = max(1.35, stroke_w * 0.68)
    dp_eps_curved = max(0.95, stroke_w * 0.45)

    for raw_pts, closed in raw_chains:
        arr = np.asarray(raw_pts, dtype=np.float64)
        diffs = np.diff(arr, axis=0)
        arc_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if arc_len < 4.0:
            continue

        pts_f32 = arr.astype(np.float32).reshape(-1, 1, 2)
        dp_test = cv2.approxPolyDP(pts_f32, dp_eps_straight, closed).reshape(-1, 2)

        # Protect sharp polygonal resistor zigzags from spawning false VecArcs
        is_zigzag = (not closed) and _is_zigzag_polygonal_chain(arr, dp_test, stroke_w)

        found_arcs_here: List[VecArc] = []
        non_arc_subs: List[np.ndarray] = []

        if is_zigzag:
            # Emit crisp centerline diagonal segments directly from dp_test
            for si in range(len(dp_test) - 1):
                x1s, y1s = float(dp_test[si, 0]), float(dp_test[si, 1])
                x2s, y2s = float(dp_test[si + 1, 0]), float(dp_test[si + 1, 1])
                slen = math.hypot(x2s - x1s, y2s - y1s)
                if slen >= min_sym_len:
                    sw = _sample_line_width(dist, x1s, y1s, x2s, y2s, stroke_w)
                    skel_segs.append((x1s, y1s, x2s, y2s, sw))
        else:
            sub_chains = _split_chain_at_cusps_and_inflections(arr)
            for sub in sub_chains:
                arc = _fit_arc_from_subchain(sub, hollow_circles, is_dense_sheet)
                if arc is not None:
                    found_arcs_here.append(arc)
                else:
                    non_arc_subs.append(sub)

            if not found_arcs_here and len(sub_chains) > 1 and not closed and len(arr) <= 90:
                whole_arc = _fit_arc_from_subchain(arr, hollow_circles, is_dense_sheet)
                if whole_arc is not None:
                    found_arcs_here.append(whole_arc)
                    non_arc_subs = []

            arcs.extend(found_arcs_here)

        is_curved = (not is_zigzag) and bool(found_arcs_here)

        if (not is_zigzag) and (not is_curved) and len(dp_test) >= 4 and arc_len >= 12.0:
            v = np.diff(dp_test, axis=0)
            v_lens = np.hypot(v[:, 0], v[:, 1])
            same_run = 0
            prev_sign = 0
            for ti in range(len(v) - 1):
                if v_lens[ti] < 1.5 or v_lens[ti + 1] < 1.5:
                    continue
                cr = float(v[ti, 0] * v[ti + 1, 1] - v[ti, 1] * v[ti + 1, 0])
                dt = float(v[ti, 0] * v[ti + 1, 0] + v[ti, 1] * v[ti + 1, 1])
                ang = math.degrees(math.atan2(cr, dt))
                if 10.0 <= abs(ang) <= 68.0:
                    s = 1 if ang > 0 else -1
                    same_run = (same_run + 1) if s == prev_sign else 1
                    prev_sign = s
                    if same_run >= 3:
                        is_curved = True
                        break
                else:
                    same_run = 0
                    prev_sign = 0

        dp_out = (
            cv2.approxPolyDP(pts_f32, dp_eps_curved, closed).reshape(-1, 2)
            if is_curved
            else dp_test
        )
        pl_pts = [(round(float(p[0]), 2), round(float(p[1]), 2)) for p in dp_out]
        if len(pl_pts) >= 2:
            x0 = int(math.floor(float(np.min(arr[:, 0]))))
            y0 = int(math.floor(float(np.min(arr[:, 1]))))
            x1 = int(math.ceil(float(np.max(arr[:, 0]))))
            y1 = int(math.ceil(float(np.max(arr[:, 1]))))
            polylines.append(
                VecPolyline(
                    id=0,
                    points=pl_pts,
                    closed=closed,
                    length=round(arc_len, 2),
                    bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
                    is_curved=is_curved,
                )
            )

        for sub in non_arc_subs:
            if len(sub) < 4:
                continue
            sub_f32 = sub.astype(np.float32).reshape(-1, 1, 2)
            sub_dp = cv2.approxPolyDP(sub_f32, dp_eps_straight, False).reshape(-1, 2)
            for si in range(len(sub_dp) - 1):
                x1s, y1s = float(sub_dp[si, 0]), float(sub_dp[si, 1])
                x2s, y2s = float(sub_dp[si + 1, 0]), float(sub_dp[si + 1, 1])
                slen = math.hypot(x2s - x1s, y2s - y1s)
                if slen >= min_sym_len:
                    sw = _sample_line_width(dist, x1s, y1s, x2s, y2s, stroke_w)
                    skel_segs.append((x1s, y1s, x2s, y2s, sw))

    arcs = _dedup_arcs(arcs)
    return polylines, arcs, skel_segs


def _dedup_arcs(arcs: List[VecArc]) -> List[VecArc]:
    if not arcs:
        return []
    arcs.sort(key=lambda a: -a.span_deg)
    kept: List[VecArc] = []
    for a in arcs:
        dup = False
        for k in kept:
            if (
                math.hypot(a.cx - k.cx, a.cy - k.cy) <= max(4.0, 0.45 * min(a.radius, k.radius))
                and 0.65 <= (a.radius / max(k.radius, 1e-3)) <= 1.55
            ):
                dup = True
                break
        if not dup:
            kept.append(a)
    return kept


# ---------------------------------------------------------------------------
# Symbol Straight Segments: OpenCV LSD + Ink-Verified Centerline Merging + Fusion
# ---------------------------------------------------------------------------

def _seg_geometry(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float, float, float, float]:
    """Return (length, angle_deg, ux, uy, mx, my) with unit direction in [0, 180)."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (0.0, 0.0, 1.0, 0.0, x1, y1)
    if dy < 0 or (abs(dy) < 1e-6 and dx < 0):
        dx, dy = -dx, -dy
    ux, uy = dx / length, dy / length
    ang = math.degrees(math.atan2(uy, ux)) % 180.0
    return (length, ang, ux, uy, 0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _extract_symbol_segments(
    binary: np.ndarray,
    sym_only: np.ndarray,
    dist: np.ndarray,
    wire_segments: List[VecSegment],
    skel_segs: List[Tuple[float, float, float, float, float]],
    stroke_w: float,
    min_sym_len: float,
) -> List[VecSegment]:
    """
    Extract straight non-wire symbol segments using OpenCV LSD on ``sym_only``
    with ink-verified double-edge centerline merging (collapsing both edges of a
    single stroke into ONE centerline while preserving separate parallel capacitor
    plates and core bars!), fused with skeleton DP segments.
    """
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    sym_blur = cv2.GaussianBlur(sym_only, (3, 3), 0.7)
    raw_lines = lsd.detect(sym_blur)[0]

    lsd_items: List[Tuple[float, float, float, float, float, float, float, float, float, float]] = []
    if raw_lines is not None:
        for seg in np.asarray(raw_lines, dtype=np.float64).reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            length, ang, ux, uy, mx, my = _seg_geometry(x1, y1, x2, y2)
            if length < min_sym_len:
                continue
            lsd_items.append((x1, y1, x2, y2, length, ang, ux, uy, mx, my))

    merge_tol = max(3.5, stroke_w * 1.6)
    thick_merge_tol = max(8.5, stroke_w * 3.6)
    cell = 24

    lsd_items.sort(key=lambda it: -it[4])
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, it in enumerate(lsd_items):
        x0, x1 = int(min(it[0], it[2])) // cell, int(max(it[0], it[2])) // cell
        y0, y1 = int(min(it[1], it[3])) // cell, int(max(it[1], it[3])) // cell
        for gy in range(y0 - 1, y1 + 2):
            for gx in range(x0 - 1, x1 + 2):
                grid[(gx, gy)].append(idx)

    used = [False] * len(lsd_items)
    merged_lsd: List[Tuple[float, float, float, float, float, float, float, float, float, float, float]] = []

    for i, a in enumerate(lsd_items):
        if used[i]:
            continue
        used[i] = True
        ax1, ay1, ax2, ay2, alen, aang, aux, auy, amx, amy = a

        x0, x1 = int(min(ax1, ax2)) // cell, int(max(ax1, ax2)) // cell
        y0, y1 = int(min(ay1, ay2)) // cell, int(max(ay1, ay2)) // cell
        cand_ids = set()
        for gy in range(y0 - 1, y1 + 2):
            for gx in range(x0 - 1, x1 + 2):
                for cid in grid.get((gx, gy), ()):
                    if cid > i and not used[cid]:
                        cand_ids.add(cid)

        cluster = [a]
        max_perp_seen = 0.0
        for j in cand_ids:
            b = lsd_items[j]
            bx1, by1, bx2, by2, blen, bang, bux, buy, bmx, bmy = b
            if _angle_diff_deg(aang, bang) > 12.0:
                continue

            dxm, dym = bmx - amx, bmy - amy
            perp = abs(-auy * dxm + aux * dym)
            if perp > thick_merge_tol:
                continue

            ta1 = (ax1 - amx) * aux + (ay1 - amy) * auy
            ta2 = (ax2 - amx) * aux + (ay2 - amy) * auy
            tb1 = (bx1 - amx) * aux + (by1 - amy) * auy
            tb2 = (bx2 - amx) * aux + (by2 - amy) * auy
            alo, ahi = min(ta1, ta2), max(ta1, ta2)
            blo, bhi = min(tb1, tb2), max(tb1, tb2)
            ov = min(ahi, bhi) - max(alo, blo)
            min_l = min(alen, blen)

            is_parallel_double = (ov >= 0.45 * min_l)
            is_collinear_ext = (perp <= 2.0 and ov >= -3.5)
            if not (is_parallel_double or is_collinear_ext):
                continue

            if perp > 1.8:
                ov_lo = max(alo, blo)
                ov_hi = min(ahi, bhi)
                # Sample ink across 3 stations along overlap (immune to 1px pinholes inside thick plates!)
                gap_samples: List[float] = []
                n_s = max(5, int(round(perp)) + 2)
                for frac in (0.25, 0.50, 0.75):
                    t_ov = ov_lo + frac * (ov_hi - ov_lo)
                    pa_x, pa_y = amx + t_ov * aux, amy + t_ov * auy
                    tb_off = (pa_x - bmx) * bux + (pa_y - bmy) * buy
                    pb_x, pb_y = bmx + tb_off * bux, bmy + tb_off * buy
                    gap_samples.append(
                        _sample_line_ink_fraction(binary, pa_x, pa_y, pb_x, pb_y, pad=0, n_samples=n_s)
                    )
                gap_ink = float(np.median(gap_samples))
                req_ink = 0.55 if perp <= merge_tol else 0.72
                if gap_ink < req_ink:
                    continue
            elif is_collinear_ext and ov < 0:
                t_g1 = ahi if ahi <= blo else bhi
                t_g2 = blo if ahi <= blo else alo
                g1x, g1y = amx + t_g1 * aux, amy + t_g1 * auy
                g2x, g2y = amx + t_g2 * aux, amy + t_g2 * auy
                if _sample_line_ink_fraction(binary, g1x, g1y, g2x, g2y, pad=1, n_samples=5) < 0.55:
                    continue

            used[j] = True
            cluster.append(b)
            max_perp_seen = max(max_perp_seen, perp)

        if len(cluster) == 1:
            mx_c, my_c = amx, amy
            ux_c, uy_c = aux, auy
            nx1, ny1, nx2, ny2 = ax1, ay1, ax2, ay2
            nlen = alen
            nang = aang
        else:
            tot_w = sum(c[4] for c in cluster)
            mx_c = sum(c[8] * c[4] for c in cluster) / tot_w
            my_c = sum(c[9] * c[4] for c in cluster) / tot_w
            sux = 0.0
            suy = 0.0
            for c in cluster:
                sign = 1.0 if (c[6] * aux + c[7] * auy) >= 0 else -1.0
                sux += sign * c[6] * c[4]
                suy += sign * c[7] * c[4]
            un = max(1e-6, math.hypot(sux, suy))
            ux_c, uy_c = sux / un, suy / un
            ts: List[float] = []
            for c in cluster:
                ts.append((c[0] - mx_c) * ux_c + (c[1] - my_c) * uy_c)
                ts.append((c[2] - mx_c) * ux_c + (c[3] - my_c) * uy_c)
            tmin, tmax = min(ts), max(ts)
            nx1, ny1 = mx_c + tmin * ux_c, my_c + tmin * uy_c
            nx2, ny2 = mx_c + tmax * ux_c, my_c + tmax * uy_c
            nlen, nang, ux_c, uy_c, mx_c, my_c = _seg_geometry(nx1, ny1, nx2, ny2)

        if nlen < min_sym_len:
            continue

        ink_sup = _sample_line_ink_fraction(binary, nx1, ny1, nx2, ny2, pad=max(1, int(round(stroke_w * 0.7))))
        if ink_sup < 0.55:
            continue

        est_w = max(_sample_line_width(dist, nx1, ny1, nx2, ny2, stroke_w), max_perp_seen)
        merged_lsd.append((nx1, ny1, nx2, ny2, nlen, nang, ux_c, uy_c, mx_c, my_c, min(10.0, est_w)))

    lsd_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, it in enumerate(merged_lsd):
        x0, x1 = int(min(it[0], it[2])) // cell, int(max(it[0], it[2])) // cell
        y0, y1 = int(min(it[1], it[3])) // cell, int(max(it[1], it[3])) // cell
        for gy in range(y0 - 1, y1 + 2):
            for gx in range(x0 - 1, x1 + 2):
                lsd_grid[(gx, gy)].append(idx)

    fused = list(merged_lsd)
    for sx1, sy1, sx2, sy2, sw in skel_segs:
        slen, sang, sux, suy, smx, smy = _seg_geometry(sx1, sy1, sx2, sy2)
        if slen < min_sym_len:
            continue
        x0, x1 = int(min(sx1, sx2)) // cell, int(max(sx1, sx2)) // cell
        y0, y1 = int(min(sy1, sy2)) // cell, int(max(sy1, sy2)) // cell
        dup = False
        seen_ids = set()
        for gy in range(y0 - 1, y1 + 2):
            for gx in range(x0 - 1, x1 + 2):
                for cid in lsd_grid.get((gx, gy), ()):
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    m = merged_lsd[cid]
                    if _angle_diff_deg(sang, m[5]) > 14.0:
                        continue
                    dxm, dym = smx - m[8], smy - m[9]
                    perp = abs(-m[7] * dxm + m[6] * dym)
                    if perp > merge_tol:
                        continue
                    ta1 = (m[0] - m[8]) * m[6] + (m[1] - m[9]) * m[7]
                    ta2 = (m[2] - m[8]) * m[6] + (m[3] - m[9]) * m[7]
                    ts1 = (sx1 - m[8]) * m[6] + (sy1 - m[9]) * m[7]
                    ts2 = (sx2 - m[8]) * m[6] + (sy2 - m[9]) * m[7]
                    ov = min(max(ta1, ta2), max(ts1, ts2)) - max(min(ta1, ta2), min(ts1, ts2))
                    if ov >= 0.55 * min(slen, m[4]):
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            fused.append((sx1, sy1, sx2, sy2, slen, sang, sux, suy, smx, smy, sw))

    wire_tol = max(4.0, stroke_w * 1.7)
    h_wires = [ws for ws in wire_segments if ws.orient == "H"]
    v_wires = [ws for ws in wire_segments if ws.orient == "V"]
    h_wires.sort(key=lambda s: s.y1)
    v_wires.sort(key=lambda s: s.x1)
    h_ys = [s.y1 for s in h_wires]
    v_xs = [s.x1 for s in v_wires]

    out_segs: List[VecSegment] = []
    for x1, y1, x2, y2, slen, sang, _, _, mx, my, sw in fused:
        orient = _orient_from_angle(sang, tol=12.0)
        on_wire = False
        if orient == "H" and h_wires:
            lo = bisect.bisect_left(h_ys, my - wire_tol)
            hi = bisect.bisect_right(h_ys, my + wire_tol)
            sx0, sx1 = min(x1, x2), max(x1, x2)
            for wi in range(lo, hi):
                ws = h_wires[wi]
                ov = min(sx1, max(ws.x1, ws.x2)) - max(sx0, min(ws.x1, ws.x2))
                if ov >= 0.70 * slen:
                    on_wire = True
                    break
        elif orient == "V" and v_wires:
            lo = bisect.bisect_left(v_xs, mx - wire_tol)
            hi = bisect.bisect_right(v_xs, mx + wire_tol)
            sy0, sy1 = min(y1, y2), max(y1, y2)
            for wi in range(lo, hi):
                ws = v_wires[wi]
                ov = min(sy1, max(ws.y1, ws.y2)) - max(sy0, min(ws.y1, ws.y2))
                if ov >= 0.70 * slen:
                    on_wire = True
                    break
        if on_wire:
            continue

        out_segs.append(
            VecSegment(
                id=0,
                x1=round(x1, 2),
                y1=round(y1, 2),
                x2=round(x2, 2),
                y2=round(y2, 2),
                length=round(slen, 2),
                angle_deg=round(sang, 2),
                width=round(sw, 2),
                orient=orient,
                role="symbol",
            )
        )

    return out_segs


# ---------------------------------------------------------------------------
# Main Stage 1 Public Entry Point
# ---------------------------------------------------------------------------

def vectorize_schematic(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    min_wire_length: int = 24,
    gap_bridge: int = 6,
    is_dense_sheet: bool = False,
) -> Tuple[VectorGraph, np.ndarray]:
    """
    Convert a preprocessed schematic image (grayscale + white-on-black binary)
    into a complete ``VectorGraph`` plus the accepted orthogonal ``wire_mask``.
    """
    if binary is None or binary.size == 0:
        h = 0 if gray is None else gray.shape[0]
        w = 0 if gray is None else gray.shape[1]
        return VectorGraph(width=w, height=h, is_dense_sheet=is_dense_sheet), np.zeros((h, w), dtype=np.uint8)

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape
    wire_mask = np.zeros((h, w), dtype=np.uint8)

    if not np.any(bin_u8):
        return VectorGraph(width=w, height=h, is_dense_sheet=is_dense_sheet), wire_mask

    # 0. Strip 2D halftone stipple shading dot bands cleanly without breaking thin 1px strokes
    bin_u8 = _strip_halftone_stipple(bin_u8)

    # 1. Distance transform + full skeleton -> robust avg_stroke_width
    dist = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)
    skel_full = skeletonize_binary(bin_u8)
    skel_dists = dist[skel_full > 0]
    if skel_dists.size > 0:
        # Use median on skeleton pixels mapped cleanly to actual stroke pixel width
        med_d = float(np.median(skel_dists))
        p40_d = float(np.percentile(skel_dists, 40))
        avg_stroke_w = max(1.0, min(5.0, 2.0 * (0.5 * med_d + 0.5 * p40_d) - 0.8))
    else:
        avg_stroke_w = 1.8

    # 2. Pre-detect hollow & filled triangles on full binary so op-amp vertical edges
    #    are protected from wire extraction and inline wires never slice filled diodes
    hollow_triangles = _extract_hollow_triangles(bin_u8, avg_stroke_w)
    filled_triangles = _extract_filled_triangles(bin_u8, avg_stroke_w, is_dense_sheet)
    triangles = _dedup_triangles(hollow_triangles + filled_triangles)

    # 3. Extract orthogonal wire runs with 4-sided page-border + dash-dot PCB border filtering,
    #    scale-aware capacitor-plate / IEC-resistor / core-bar / coil-tangent / tuning-arrow
    #    protection, gap-aware collinear merging, and inline symbol wire splitting!
    min_len = max(14, int(min_wire_length))
    if is_dense_sheet:
        min_len = max(16, min(min_len, 20))
    plate_max_len = 36 if is_dense_sheet else max(54, min(90, int(round(min(h, w) * 0.16))))
    plate_max_gap = 18 if is_dense_sheet else max(22, min(32, int(round(min(h, w) * 0.07))))

    raw_hv = _extract_raw_hv_runs(bin_u8, min_len, gap_bridge, avg_stroke_w, plate_max_len)
    has_page_frame, border_margin = _detect_page_border_flags(raw_hv, w, h)

    border_runs = [s for s in raw_hv if _is_border_run(s, has_page_frame, border_margin, w, h)]
    non_border_hv = [s for s in raw_hv if not _is_border_run(s, has_page_frame, border_margin, w, h)]

    # Strip periodic dash-dot PCB borders (`- . - . -`), dotted lines (`· · · · ·`), and
    # short/medium/bold dashed shield/module frames (`- - - - -`) into border_segments
    # so `wire_segments` and `wire_mask` NEVER treat non-wire outlines as electrical wires!
    non_border_hv, border_segments, dash_dot_erase = _detect_dash_dot_borders(
        non_border_hv, bin_u8, avg_stroke_w
    )
    dd_res = detect_dotted_dashed_outlines(bin_u8, stroke_w=avg_stroke_w)

    def _on_dotted_dashed_track(orient_s: str, coord_s: float, lo_s: float, hi_s: float) -> bool:
        if not dd_res.tracks:
            return False
        tol_t = max(5.5, avg_stroke_w * 2.0)
        slen_s = max(1.0, hi_s - lo_s)
        for bo, bc, ba, bb in dd_res.tracks:
            if bo != orient_s or abs(coord_s - bc) > tol_t:
                continue
            ov = min(hi_s, bb + 10.0) - max(lo_s, ba - 10.0)
            if ov >= 0.50 * slen_s:
                return True
        return False

    if dd_res.tracks:
        non_border_hv = [
            s
            for s in non_border_hv
            if not _on_dotted_dashed_track(
                s[4],
                float(s[1] if s[4] == "H" else s[0]),
                float(min(s[0], s[2]) if s[4] == "H" else min(s[1], s[3])),
                float(max(s[0], s[2]) if s[4] == "H" else max(s[1], s[3])),
            )
        ]

    # Merge newly detected dotted/dashed border_segments cleanly without duplicating existing ones
    for dbs in dd_res.border_segments:
        d_c = 0.5 * (dbs.y1 + dbs.y2) if dbs.orient == "H" else 0.5 * (dbs.x1 + dbs.x2)
        d_lo = min(dbs.x1, dbs.x2) if dbs.orient == "H" else min(dbs.y1, dbs.y2)
        d_hi = max(dbs.x1, dbs.x2) if dbs.orient == "H" else max(dbs.y1, dbs.y2)
        dup = False
        for ebs in border_segments:
            if ebs.orient != dbs.orient:
                continue
            e_c = 0.5 * (ebs.y1 + ebs.y2) if ebs.orient == "H" else 0.5 * (ebs.x1 + ebs.x2)
            e_lo = min(ebs.x1, ebs.x2) if ebs.orient == "H" else min(ebs.y1, ebs.y2)
            e_hi = max(ebs.x1, ebs.x2) if ebs.orient == "H" else max(ebs.y1, ebs.y2)
            if abs(d_c - e_c) <= max(6.0, avg_stroke_w * 2.0):
                ov = min(d_hi, e_hi) - max(d_lo, e_lo)
                if ov >= 0.55 * max(1.0, min(d_hi - d_lo, e_hi - e_lo)):
                    dup = True
                    break
        if not dup:
            border_segments.append(dbs)

    for x1, y1, x2, y2, orient, _ in border_runs:
        slen = float(abs(x2 - x1) if orient == "H" else abs(y2 - y1))
        border_segments.append(
            VecSegment(
                id=0,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                length=round(slen, 2),
                angle_deg=0.0 if orient == "H" else 90.0,
                width=round(avg_stroke_w, 2),
                orient=orient,
                role="border",
            )
        )

    filtered_hv = _filter_parallel_symbol_bars(
        non_border_hv, bin_u8, plate_max_len, plate_max_gap, triangles, avg_stroke_w, is_dense_sheet
    )

    track_tol = 3 if is_dense_sheet else max(3, min(5, int(round(avg_stroke_w * 1.8))))
    gap_tol = max(4, min(10, int(gap_bridge)))
    merged_hv = _merge_collinear_hv(
        filtered_hv, track_tol=track_tol, gap_tol=gap_tol, binary=bin_u8, stroke_w=avg_stroke_w
    )

    # Filter pre-split wire length, then split any wire that punched through inline
    # diodes, capacitors, Pioneer hatched polcaps, or bridged resistor zigzags
    min_pre_split = max(12, min_len - 4)
    valid_merged_hv = [
        s for s in merged_hv
        if (abs(s[2] - s[0]) if s[4] == "H" else abs(s[3] - s[1])) >= min_pre_split
    ]
    split_hv = _split_wires_at_inline_symbols(
        valid_merged_hv, bin_u8, triangles, avg_stroke_w, min_len
    )

    min_post_split = max(6, int(round(avg_stroke_w * 2.0)))
    wire_segments: List[VecSegment] = []
    for x1, y1, x2, y2, orient in split_hv:
        slen = float(abs(x2 - x1) if orient == "H" else abs(y2 - y1))
        if slen < min_post_split:
            continue
        ang = 0.0 if orient == "H" else 90.0
        sw = _sample_line_width(dist, x1, y1, x2, y2, avg_stroke_w)
        wire_segments.append(
            VecSegment(
                id=0,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                length=round(slen, 2),
                angle_deg=ang,
                width=round(sw, 2),
                orient=orient,
                role="wire",
            )
        )

    # 4. Extract rectangles (IEC resistors, hollow cap plates, DIP ICs, dashed frames),
    #    trim confirmed box walls from wire_segments, and recover short perpendicular pin stubs
    non_border_hv5 = [(s[0], s[1], s[2], s[3], s[4]) for s in non_border_hv]
    rects = _extract_rects(bin_u8, non_border_hv5, wire_segments, avg_stroke_w, is_dense_sheet)
    wire_segments = _trim_confirmed_rect_walls_from_wires(
        wire_segments, rects, bin_u8, avg_stroke_w, is_dense_sheet
    )
    wire_segments = _recover_short_rect_pin_stubs(
        rects, wire_segments, bin_u8, dist, avg_stroke_w, min_len
    )
    if dd_res.tracks:
        wire_segments = [
            ws
            for ws in wire_segments
            if not _on_dotted_dashed_track(
                ws.orient,
                0.5 * (ws.y1 + ws.y2) if ws.orient == "H" else 0.5 * (ws.x1 + ws.x2),
                min(ws.x1, ws.x2) if ws.orient == "H" else min(ws.y1, ws.y2),
                max(ws.x1, ws.x2) if ws.orient == "H" else max(ws.y1, ws.y2),
            )
        ]
    for r in rects:
        r.pin_count = _count_rect_pins(r.x, r.y, r.w, r.h, wire_segments, avg_stroke_w)

    # 5. Build wire_mask (accepted electrical wires ONLY) and non-wire symbol ink.
    #    Use crisp axis-aligned rectangular strips inset by >= 1px on each end (avoiding cv2.line's
    #    rounded caps which extend 2+ px past endpoints and nibble into adjacent capacitor/diode plates!).
    wire_draw_t = max(3, min(6, int(round(avg_stroke_w * 1.55)) + 1))
    half_t = max(1, min(3, int(round(avg_stroke_w * 0.80))))
    end_inset = max(1, min(3, int(round(avg_stroke_w * 0.70))))
    for ws in wire_segments:
        p1x, p1y = int(round(ws.x1)), int(round(ws.y1))
        p2x, p2y = int(round(ws.x2)), int(round(ws.y2))
        if ws.orient == "H" and abs(p2x - p1x) >= 6:
            xa = max(0, min(p1x, p2x) + end_inset)
            xb = min(w - 1, max(p1x, p2x) - end_inset)
            if xb >= xa:
                ya = max(0, p1y - half_t)
                yb = min(h, p1y + half_t + 1)
                wire_mask[ya:yb, xa : xb + 1] = 255
        elif ws.orient == "V" and abs(p2y - p1y) >= 6:
            ya = max(0, min(p1y, p2y) + end_inset)
            yb = min(h - 1, max(p1y, p2y) - end_inset)
            if yb >= ya:
                xa = max(0, p1x - half_t)
                xb = min(w, p1x + half_t + 1)
                wire_mask[ya : yb + 1, xa:xb] = 255
        else:
            cv2.line(wire_mask, (p1x, p1y), (p2x, p2y), 255, thickness=wire_draw_t)

    # Strictly ensure dotted/dashed outline pixels are never included in wire_mask
    if dd_res.tracks:
        wire_mask[dd_res.mask > 0] = 0

    border_mask = wire_mask.copy()
    for x1, y1, x2, y2, _, _ in border_runs:
        cv2.line(border_mask, (x1, y1), (x2, y2), 255, thickness=max(7, wire_draw_t + 2))
    for x1, y1, x2, y2 in dash_dot_erase:
        cv2.line(border_mask, (x1, y1), (x2, y2), 255, thickness=max(5, wire_draw_t + 1))
    if dd_res.tracks:
        border_mask = cv2.bitwise_or(border_mask, dd_res.mask)

    sym_only = cv2.bitwise_and(bin_u8, cv2.bitwise_not(border_mask))

    # 6. Detect electrical junctions (T-junctions + dot-verified 4-way crossings)
    junctions = _detect_junctions(wire_segments, bin_u8, dist, avg_stroke_w)

    # 7. Detect circles (BJT/JFET envelopes, sources, terminal rings, filled junction dots)
    circle_pairs = _extract_circles(bin_u8, sym_only, dist, junctions, avg_stroke_w, is_dense_sheet)
    circles = [cp[0] for cp in circle_pairs]

    # 8. Pinhole-clean & skeletonize non-wire symbol ink -> polylines, circular arcs, DP segments
    min_sym_len = 4.0 if is_dense_sheet else 4.5
    sym_clean = _fill_stroke_pinholes(sym_only, max_hole_area=8)
    sym_skel = skeletonize_binary(sym_clean)
    polylines, arcs, skel_segs = _extract_polylines_arcs_and_skel_segs(
        sym_skel, dist, circle_pairs, avg_stroke_w, min_sym_len, is_dense_sheet
    )

    # 9. Extract straight symbol segments (OpenCV LSD + ink-verified centerline merging + skeleton DP fusion)
    symbol_segments = _extract_symbol_segments(
        bin_u8, sym_only, dist, wire_segments, skel_segs, avg_stroke_w, min_sym_len
    )

    # 10. Assign clean sequential IDs across all VectorGraph collections
    seg_id = 0
    for ws in wire_segments:
        ws.id = seg_id
        seg_id += 1
    for ss in symbol_segments:
        ss.id = seg_id
        seg_id += 1
    for idx, bs in enumerate(border_segments):
        bs.id = idx
    for idx, pl in enumerate(polylines):
        pl.id = idx
    for idx, a in enumerate(arcs):
        a.id = idx
    for idx, c in enumerate(circles):
        c.id = idx
    for idx, r in enumerate(rects):
        r.id = idx
    for idx, t in enumerate(triangles):
        t.id = idx

    vg = VectorGraph(
        width=w,
        height=h,
        segments=wire_segments + symbol_segments,
        wire_segments=wire_segments,
        symbol_segments=symbol_segments,
        polylines=polylines,
        arcs=arcs,
        circles=circles,
        rects=rects,
        triangles=triangles,
        junctions=junctions,
        border_segments=border_segments,
        avg_stroke_width=round(avg_stroke_w, 2),
        is_dense_sheet=bool(is_dense_sheet),
    )
    return vg, wire_mask


# ---------------------------------------------------------------------------
# Diagnostic Vector Preview Renderer
# ---------------------------------------------------------------------------

def _draw_dashed_rect(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 6,
    gap_len: int = 4,
) -> None:
    edges = [
        ((x, y), (x + w, y)),
        ((x + w, y), (x + w, y + h)),
        ((x + w, y + h), (x, y + h)),
        ((x, y + h), (x, y)),
    ]
    step = max(2, dash_len + gap_len)
    for (x1, y1), (x2, y2) in edges:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1.0:
            continue
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash_len)
            p1 = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
            p2 = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
            cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
            pos += step


def render_vector_preview(vg: VectorGraph) -> np.ndarray:
    """
    Render a crisp dark-slate BGR OpenCV preview of a ``VectorGraph``:
      - Wires:           cyan   (#38bdf8)
      - Symbol segments: amber  (#fbbf24)
      - Arcs / coils:    magenta (#f472b6)
      - Circles:         emerald (#34d399)
      - Triangles:       lime   (#a3e635)
      - Rectangles:      violet (#a78bfa, dashed when is_dashed=True)
      - Junctions:       bright green (#22c55e)
    """
    w = max(1, int(vg.width))
    h = max(1, int(vg.height))
    canvas = np.full((h, w, 3), (26, 19, 13), dtype=np.uint8)  # #0d131a dark slate

    c_wire = (248, 189, 56)       # #38bdf8 cyan
    c_sym = (36, 191, 251)        # #fbbf24 amber
    c_arc = (182, 114, 244)       # #f472b6 magenta
    c_circle = (153, 211, 52)     # #34d399 emerald
    c_tri = (53, 230, 163)        # #a3e635 lime
    c_rect = (250, 139, 167)      # #a78bfa violet
    c_junc = (94, 197, 34)        # #22c55e bright green

    # 1. Wires (cyan)
    for s in vg.wire_segments:
        t = max(1, min(3, int(round(s.width * 0.75))))
        cv2.line(
            canvas,
            (int(round(s.x1)), int(round(s.y1))),
            (int(round(s.x2)), int(round(s.y2))),
            c_wire,
            t,
            cv2.LINE_AA,
        )

    # 2. Symbol straight segments (amber)
    for s in vg.symbol_segments:
        t = max(1, min(3, int(round(s.width * 0.75))))
        cv2.line(
            canvas,
            (int(round(s.x1)), int(round(s.y1))),
            (int(round(s.x2)), int(round(s.y2))),
            c_sym,
            t,
            cv2.LINE_AA,
        )

    # 3. Rectangles (violet)
    for r in vg.rects:
        if r.is_dashed:
            _draw_dashed_rect(canvas, r.x, r.y, r.w, r.h, c_rect, thickness=1)
        else:
            cv2.rectangle(canvas, (r.x, r.y), (r.x + r.w, r.y + r.h), c_rect, 1, cv2.LINE_AA)

    # 4. Triangles (lime)
    for tr in vg.triangles:
        if len(tr.vertices) < 3:
            continue
        pts = np.array([[int(round(vx)), int(round(vy))] for vx, vy in tr.vertices], dtype=np.int32)
        if tr.is_filled:
            overlay = canvas.copy()
            cv2.fillConvexPoly(overlay, pts, c_tri, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, canvas)
        cv2.polylines(canvas, [pts], True, c_tri, 2, cv2.LINE_AA)

    # 5. Arcs / Coils (magenta)
    for a in vg.arcs:
        if len(a.points) >= 2:
            pts = np.array([[int(round(px)), int(round(py))] for px, py in a.points], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, c_arc, 2, cv2.LINE_AA)

    # 6. Circles (emerald)
    for c in vg.circles:
        center = (int(round(c.cx)), int(round(c.cy)))
        rad = max(2, int(round(c.radius)))
        if c.is_filled_dot:
            cv2.circle(canvas, center, max(2, rad), c_circle, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, center, rad, c_circle, 2, cv2.LINE_AA)

    # 7. Electrical Junctions (bright green)
    for j in vg.junctions:
        pt = (int(round(j.x)), int(round(j.y)))
        cv2.circle(canvas, pt, 4, (15, 25, 15), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 3, c_junc, -1, cv2.LINE_AA)

    return canvas
