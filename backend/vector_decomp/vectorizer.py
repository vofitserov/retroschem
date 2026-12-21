"""Lightweight raster-to-vector utilities & diagnostic preview renderer.

Recognition is NN-first (`layers.py` + `vision_model/fusion.py` + `graph_tracer.py`);
the legacy symbol-shape vectorizers (triangles, circles, rects, arcs, polylines, LSD)
were removed after measurement showed skipping them improves connection & pin-net F1
while cutting per-tile runtime. This module retains:
  - `_strip_halftone_stipple`: 2D halftone dot removal,
  - `vectorize_schematic`: lightweight orthogonal wire & dotted/dashed border extraction,
  - `render_vector_preview`: dark-slate BGR OpenCV preview of a `VectorGraph`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np

from ..common.geometry import stroke_width
from .schema import VecSegment, VectorGraph
from .wire_repair import detect_dotted_dashed_outlines


def _strip_halftone_stipple(binary: np.ndarray) -> np.ndarray:
    """
    Strip 2D halftone stipple shading dot arrays (common in vintage service manuals
    such as Pioneer schematics) without breaking thin 1px strokes, 1D dotted/dashed
    lines, or isolated component marks.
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


def _extract_raw_hv_runs(
    binary: np.ndarray,
    min_len: int,
    gap_bridge: int,
    stroke_w: float,
    plate_max_len: int,
) -> List[Tuple[int, int, int, int, str, float]]:
    """Return raw orthogonal segments (x1, y1, x2, y2, 'H'|'V', avg_thickness) via directional opening."""
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kern)
    v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kern)

    if gap_bridge > 0:
        gb = max(1, min(2, int(gap_bridge)))
        h_mask = cv2.morphologyEx(h_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gb, 1)))
        v_mask = cv2.morphologyEx(v_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, gb)))

    short_max_t = max(7, int(round(stroke_w * 2.5)))
    long_max_t = max(12, int(round(stroke_w * 4.5)))
    long_max_avg_t = max(9.5, stroke_w * 3.3)
    raw: List[Tuple[int, int, int, int, str, float]] = []

    n_h, _, stats_h, centroids_h = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
    for i in range(1, n_h):
        x, y = int(stats_h[i, cv2.CC_STAT_LEFT]), int(stats_h[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats_h[i, cv2.CC_STAT_WIDTH]), int(stats_h[i, cv2.CC_STAT_HEIGHT])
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
        x, y = int(stats_v[i, cv2.CC_STAT_LEFT]), int(stats_v[i, cv2.CC_STAT_TOP])
        bw, bh = int(stats_v[i, cv2.CC_STAT_WIDTH]), int(stats_v[i, cv2.CC_STAT_HEIGHT])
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


def _detect_page_border_flags(
    raw_segs: List[Tuple[int, int, int, int, str, float]], w: int, h: int
) -> Tuple[bool, int]:
    margin = max(16, int(round(min(w, h) * 0.025)))
    top_cov = sum(abs(x2 - x1) for x1, y1, x2, y2, o, _ in raw_segs if o == "H" and y1 <= margin)
    bot_cov = sum(abs(x2 - x1) for x1, y1, x2, y2, o, _ in raw_segs if o == "H" and y1 >= h - margin)
    left_cov = sum(abs(y2 - y1) for x1, y1, x2, y2, o, _ in raw_segs if o == "V" and x1 <= margin)
    right_cov = sum(abs(y2 - y1) for x1, y1, x2, y2, o, _ in raw_segs if o == "V" and x1 >= w - margin)
    has_frame = top_cov > w * 0.80 and bot_cov > w * 0.80 and left_cov > h * 0.80 and right_cov > h * 0.80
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


def vectorize_schematic(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    min_wire_length: int = 24,
    gap_bridge: int = 6,
    is_dense_sheet: bool = False,
) -> Tuple[VectorGraph, np.ndarray]:
    """Extract orthogonal wire segments, dotted/dashed border segments, and the clean wire mask."""
    if binary is None or binary.size == 0:
        h = 0 if gray is None else gray.shape[0]
        w = 0 if gray is None else gray.shape[1]
        return VectorGraph(width=w, height=h, is_dense_sheet=is_dense_sheet), np.zeros((h, w), dtype=np.uint8)

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape
    wire_mask = np.zeros((h, w), dtype=np.uint8)
    if not np.any(bin_u8):
        return VectorGraph(width=w, height=h, is_dense_sheet=is_dense_sheet), wire_mask

    bin_u8 = _strip_halftone_stipple(bin_u8)
    avg_stroke_w = max(1.0, min(5.0, float(stroke_width(bin_u8))))

    min_len = max(14, int(min_wire_length))
    if is_dense_sheet:
        min_len = max(16, min(min_len, 20))
    plate_max_len = 36 if is_dense_sheet else max(54, min(90, int(round(min(h, w) * 0.16))))

    raw_hv = _extract_raw_hv_runs(bin_u8, min_len, gap_bridge, avg_stroke_w, plate_max_len)
    has_page_frame, border_margin = _detect_page_border_flags(raw_hv, w, h)
    border_runs = [s for s in raw_hv if _is_border_run(s, has_page_frame, border_margin, w, h)]
    non_border_hv = [s for s in raw_hv if not _is_border_run(s, has_page_frame, border_margin, w, h)]

    dd_res = detect_dotted_dashed_outlines(bin_u8, stroke_w=avg_stroke_w)
    border_segments: List[VecSegment] = list(dd_res.border_segments)

    def _on_dotted_track(orient_s: str, coord_s: float, lo_s: float, hi_s: float) -> bool:
        if not dd_res.tracks:
            return False
        tol_t = max(5.5, avg_stroke_w * 2.0)
        slen_s = max(1.0, hi_s - lo_s)
        for bo, bc, ba, bb in dd_res.tracks:
            if bo != orient_s or abs(coord_s - bc) > tol_t:
                continue
            if min(hi_s, bb + 10.0) - max(lo_s, ba - 10.0) >= 0.50 * slen_s:
                return True
        return False

    if dd_res.tracks:
        non_border_hv = [
            s for s in non_border_hv
            if not _on_dotted_track(
                s[4],
                float(s[1] if s[4] == "H" else s[0]),
                float(min(s[0], s[2]) if s[4] == "H" else min(s[1], s[3])),
                float(max(s[0], s[2]) if s[4] == "H" else max(s[1], s[3])),
            )
        ]

    for x1, y1, x2, y2, orient, _ in border_runs:
        slen = float(abs(x2 - x1) if orient == "H" else abs(y2 - y1))
        border_segments.append(
            VecSegment(
                id=0, x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                length=round(slen, 2), angle_deg=0.0 if orient == "H" else 90.0,
                width=round(avg_stroke_w, 2), orient=orient, role="border",
            )
        )

    wire_segments: List[VecSegment] = []
    for idx, (x1, y1, x2, y2, orient, avg_t) in enumerate(non_border_hv):
        slen = float(abs(x2 - x1) if orient == "H" else abs(y2 - y1))
        wire_segments.append(
            VecSegment(
                id=idx, x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                length=round(slen, 2), angle_deg=0.0 if orient == "H" else 90.0,
                width=round(float(avg_t), 2), orient=orient, role="wire",
            )
        )
    for idx, bs in enumerate(border_segments):
        bs.id = idx

    half_t = max(1, min(3, int(round(avg_stroke_w * 0.80))))
    end_inset = max(1, min(3, int(round(avg_stroke_w * 0.70))))
    for ws in wire_segments:
        p1x, p1y, p2x, p2y = int(round(ws.x1)), int(round(ws.y1)), int(round(ws.x2)), int(round(ws.y2))
        if ws.orient == "H" and abs(p2x - p1x) >= 6:
            xa, xb = max(0, min(p1x, p2x) + end_inset), min(w - 1, max(p1x, p2x) - end_inset)
            if xb >= xa:
                wire_mask[max(0, p1y - half_t) : min(h, p1y + half_t + 1), xa : xb + 1] = 255
        elif ws.orient == "V" and abs(p2y - p1y) >= 6:
            ya, yb = max(0, min(p1y, p2y) + end_inset), min(h - 1, max(p1y, p2y) - end_inset)
            if yb >= ya:
                wire_mask[ya : yb + 1, max(0, p1x - half_t) : min(w, p1x + half_t + 1)] = 255
    if dd_res.tracks:
        wire_mask[dd_res.mask > 0] = 0

    vg = VectorGraph(
        width=w,
        height=h,
        segments=list(wire_segments),
        wire_segments=wire_segments,
        border_segments=border_segments,
        avg_stroke_width=round(avg_stroke_w, 2),
        is_dense_sheet=bool(is_dense_sheet),
    )
    return vg, wire_mask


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
    """Render a dark-slate BGR OpenCV preview of a `VectorGraph`."""
    w = max(1, int(vg.width))
    h = max(1, int(vg.height))
    canvas = np.full((h, w, 3), (26, 19, 13), dtype=np.uint8)

    c_wire = (248, 189, 56)
    c_sym = (36, 191, 251)
    c_arc = (182, 114, 244)
    c_circle = (153, 211, 52)
    c_tri = (53, 230, 163)
    c_rect = (250, 139, 167)
    c_junc = (94, 197, 34)

    for s in vg.wire_segments:
        t = max(1, min(3, int(round(s.width * 0.75))))
        cv2.line(canvas, (int(round(s.x1)), int(round(s.y1))), (int(round(s.x2)), int(round(s.y2))), c_wire, t, cv2.LINE_AA)
    for s in vg.symbol_segments:
        t = max(1, min(3, int(round(s.width * 0.75))))
        cv2.line(canvas, (int(round(s.x1)), int(round(s.y1))), (int(round(s.x2)), int(round(s.y2))), c_sym, t, cv2.LINE_AA)
    for r in vg.rects:
        if r.is_dashed:
            _draw_dashed_rect(canvas, r.x, r.y, r.w, r.h, c_rect, thickness=1)
        else:
            cv2.rectangle(canvas, (r.x, r.y), (r.x + r.w, r.y + r.h), c_rect, 1, cv2.LINE_AA)
    for tr in vg.triangles:
        if len(tr.vertices) < 3:
            continue
        pts = np.array([[int(round(vx)), int(round(vy))] for vx, vy in tr.vertices], dtype=np.int32)
        if tr.is_filled:
            overlay = canvas.copy()
            cv2.fillConvexPoly(overlay, pts, c_tri, cv2.LINE_AA)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, canvas)
        cv2.polylines(canvas, [pts], True, c_tri, 2, cv2.LINE_AA)
    for a in vg.arcs:
        if len(a.points) >= 2:
            pts = np.array([[int(round(px)), int(round(py))] for px, py in a.points], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, c_arc, 2, cv2.LINE_AA)
    for c in vg.circles:
        center = (int(round(c.cx)), int(round(c.cy)))
        rad = max(2, int(round(c.radius)))
        cv2.circle(canvas, center, rad, c_circle, -1 if c.is_filled_dot else 2, cv2.LINE_AA)
    for j in vg.junctions:
        pt = (int(round(j.x)), int(round(j.y)))
        cv2.circle(canvas, pt, 4, (15, 25, 15), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 3, c_junc, -1, cv2.LINE_AA)

    return canvas
