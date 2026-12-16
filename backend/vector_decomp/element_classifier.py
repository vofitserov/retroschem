"""
Stage 2: Pure vector-representation analog component classifier.

Recognizes analog schematic elements directly from VectorGraph primitives
(segments, wire_segments, symbol_segments, polylines, circles, rects,
triangles, arcs, junctions) without raster heuristics or OCR dependencies:
  - Resistors (US zig-zag chains/polylines, European IEC rectangles)
  - Capacitors & Polarized Electrolytic Capacitors (parallel bars, hollow+solid,
    curved-plate arc+bar, nearby '+' cross upgrade)
  - Transistors (circled & uncircled BJTs, JFETs, MOSFETs)
  - Operational Amplifiers (opamp, opamp2) & Multi-Pin Integrated Circuits (ic)
  - Diodes & Zener Diodes (diode, zener)
  - Voltage & Current Sources (voltage, current)
  - Grounds (stacked horizontal bars, downward triangles)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .schema import (
    DetectedElement,
    VecArc,
    VecCircle,
    VecPolyline,
    VecRect,
    VecSegment,
    VecTriangle,
    VectorGraph,
)

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


# ---------------------------------------------------------------------------
# Geometry Utilities
# ---------------------------------------------------------------------------


def _seg_len(s: VecSegment) -> float:
    d = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
    return d if d > 1e-6 else max(0.0, float(s.length))


def _seg_angle_deg(s: VecSegment) -> float:
    """Undirected segment angle in [0, 180)."""
    dx = s.x2 - s.x1
    dy = s.y2 - s.y1
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return float(s.angle_deg) % 180.0
    return math.degrees(math.atan2(dy, dx)) % 180.0


def _angle_diff(a1: float, a2: float) -> float:
    """Minimum undirected angle difference in [0, 90] degrees."""
    d = abs((a1 % 180.0) - (a2 % 180.0))
    return min(d, 180.0 - d)


def _seg_orient(s: VecSegment, tol_deg: float = 14.0) -> str:
    """Classify segment orientation as 'H', 'V', or 'D'."""
    ang = _seg_angle_deg(s)
    if _angle_diff(ang, 0.0) <= tol_deg:
        return "H"
    if _angle_diff(ang, 90.0) <= tol_deg:
        return "V"
    return "D"


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance from point (px, py) to line segment (x1, y1)-(x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def _point_to_line_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Perpendicular distance from point (px, py) to infinite line through (x1,y1)-(x2,y2)."""
    dx = x2 - x1
    dy = y2 - y1
    den = math.hypot(dx, dy)
    if den < 1e-9:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / den


def _tri_bbox(tri: VecTriangle) -> BBox:
    if tri.bbox[2] > 0 and tri.bbox[3] > 0:
        return tri.bbox
    if not tri.vertices:
        return (int(round(tri.cx)), int(round(tri.cy)), 1, 1)
    xs = [p[0] for p in tri.vertices]
    ys = [p[1] for p in tri.vertices]
    x0, x1 = int(math.floor(min(xs))), int(math.ceil(max(xs)))
    y0, y1 = int(math.floor(min(ys))), int(math.ceil(max(ys)))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _arc_bbox(arc: VecArc) -> BBox:
    if arc.bbox[2] > 0 and arc.bbox[3] > 0:
        return arc.bbox
    if arc.points:
        xs = [p[0] for p in arc.points]
        ys = [p[1] for p in arc.points]
        x0, x1 = int(math.floor(min(xs))), int(math.ceil(max(xs)))
        y0, y1 = int(math.floor(min(ys))), int(math.ceil(max(ys)))
        return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    x0 = int(round(arc.cx - arc.radius))
    y0 = int(round(arc.cy - arc.radius))
    d = max(1, int(round(2.0 * arc.radius)))
    return (x0, y0, d, d)


def _union_bboxes(bboxes: Sequence[BBox]) -> BBox:
    x0 = min(b[0] for b in bboxes)
    y0 = min(b[1] for b in bboxes)
    x1 = max(b[0] + b[2] for b in bboxes)
    y1 = max(b[1] + b[3] for b in bboxes)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _points_bbox(pts: Sequence[Tuple[float, float]]) -> BBox:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = int(math.floor(min(xs)))
    y0 = int(math.floor(min(ys)))
    x1 = int(math.ceil(max(xs)))
    y1 = int(math.ceil(max(ys)))
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _bbox_overlap_metrics(b1: BBox, b2: BBox) -> Tuple[float, float, float]:
    """Return (inter_area, iou, min_containment_ratio)."""
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    y1 = min(b1[1] + b1[3], b2[1] + b2[3])
    if x1 <= x0 or y1 <= y0:
        return (0.0, 0.0, 0.0)
    inter = float((x1 - x0) * (y1 - y0))
    a1 = float(max(1, b1[2] * b1[3]))
    a2 = float(max(1, b2[2] * b2[3]))
    union = a1 + a2 - inter
    iou = inter / max(1.0, union)
    contain = inter / max(1.0, min(a1, a2))
    return (inter, iou, contain)


def _point_in_bbox(px: float, py: float, bbox: BBox, pad: float = 0.0) -> bool:
    bx, by, bw, bh = bbox
    return (bx - pad) <= px <= (bx + bw + pad) and (by - pad) <= py <= (by + bh + pad)


def _is_excluded_point(px: float, py: float, exclude_bboxes: Sequence[BBox], pad: float = 2.0) -> bool:
    return any(_point_in_bbox(px, py, eb, pad=pad) for eb in exclude_bboxes)


def _is_excluded_bbox(bbox: BBox, exclude_bboxes: Sequence[BBox]) -> bool:
    cx = bbox[0] + 0.5 * bbox[2]
    cy = bbox[1] + 0.5 * bbox[3]
    for eb in exclude_bboxes:
        if _point_in_bbox(cx, cy, eb, pad=2.0):
            return True
        _, iou, contain = _bbox_overlap_metrics(bbox, eb)
        if iou >= 0.25 or contain >= 0.40:
            return True
    return False


def _tri_apex_and_base(tri: VecTriangle) -> Tuple[Tuple[float, float], Tuple[float, float], float, str]:
    """
    Return (apex_pt, base_mid_pt, base_len, apex_dir) for a triangle.
    Falls back to tri.apex_dir / bbox when vertices are absent.
    """
    if len(tri.vertices) >= 3:
        pts = tri.vertices[:3]
        best_i = 0
        best_dist = -1.0
        for i in range(3):
            p_a = pts[(i + 1) % 3]
            p_b = pts[(i + 2) % 3]
            mid = (0.5 * (p_a[0] + p_b[0]), 0.5 * (p_a[1] + p_b[1]))
            d = math.hypot(pts[i][0] - mid[0], pts[i][1] - mid[1])
            if d > best_dist:
                best_dist = d
                best_i = i
        apex = pts[best_i]
        b1 = pts[(best_i + 1) % 3]
        b2 = pts[(best_i + 2) % 3]
        base_mid = (0.5 * (b1[0] + b2[0]), 0.5 * (b1[1] + b2[1]))
        base_len = math.hypot(b2[0] - b1[0], b2[1] - b1[1])
        vx = apex[0] - base_mid[0]
        vy = apex[1] - base_mid[1]
        if abs(vx) >= abs(vy):
            adir = "R" if vx >= 0 else "L"
        else:
            adir = "D" if vy >= 0 else "U"
        return (apex, base_mid, base_len, tri.apex_dir or adir)

    bx, by, bw, bh = _tri_bbox(tri)
    adir = tri.apex_dir or "R"
    if adir == "R":
        return ((bx + bw, by + 0.5 * bh), (bx, by + 0.5 * bh), float(bh), adir)
    if adir == "L":
        return ((bx, by + 0.5 * bh), (bx + bw, by + 0.5 * bh), float(bh), adir)
    if adir == "D":
        return ((bx + 0.5 * bw, by + bh), (bx + 0.5 * bw, by), float(bw), adir)
    return ((bx + 0.5 * bw, by), (bx + 0.5 * bw, by + bh), float(bw), adir)


def _parallel_pair_metrics(s1: VecSegment, s2: VecSegment) -> Tuple[float, float, float, float]:
    """
    For two roughly parallel segments s1, s2, return:
      (angle_diff_deg, perp_gap, overlap_len, length_ratio)
    """
    a1 = _seg_angle_deg(s1)
    a2 = _seg_angle_deg(s2)
    adiff = _angle_diff(a1, a2)
    l1 = _seg_len(s1)
    l2 = _seg_len(s2)
    if l1 < 1e-6 or l2 < 1e-6:
        return (90.0, 1e9, 0.0, 0.0)
    lratio = min(l1, l2) / max(l1, l2)

    # Use longer segment's unit axis for projection
    ref = s1 if l1 >= l2 else s2
    other = s2 if l1 >= l2 else s1
    rl = _seg_len(ref)
    ux = (ref.x2 - ref.x1) / rl
    uy = (ref.y2 - ref.y1) / rl
    # Perpendicular unit normal
    nx, ny = -uy, ux

    # Project endpoints onto axis (origin at ref.x1, ref.y1)
    r0, r1 = 0.0, rl
    p1 = (other.x1 - ref.x1) * ux + (other.y1 - ref.y1) * uy
    p2 = (other.x2 - ref.x1) * ux + (other.y2 - ref.y1) * uy
    o0, o1 = min(p1, p2), max(p1, p2)
    overlap = max(0.0, min(r1, o1) - max(r0, o0))

    # Signed perpendicular distance of other's midpoint to ref line
    d_perp = abs((other.mx - ref.x1) * nx + (other.my - ref.y1) * ny)
    return (adiff, d_perp, overlap, lratio)


def _segments_intersect_near_mid(h_seg: VecSegment, v_seg: VecSegment) -> Optional[Tuple[float, float]]:
    """Check if a small H segment and V segment intersect to form a '+' cross."""
    hx0, hx1 = min(h_seg.x1, h_seg.x2), max(h_seg.x1, h_seg.x2)
    hy = h_seg.my
    vx = v_seg.mx
    vy0, vy1 = min(v_seg.y1, v_seg.y2), max(v_seg.y1, v_seg.y2)

    hlen = max(1.0, hx1 - hx0)
    vlen = max(1.0, vy1 - vy0)
    # Must cross within interior (allowing 1.5px tolerance)
    if not (hx0 - 1.5 <= vx <= hx1 + 1.5 and vy0 - 1.5 <= hy <= vy1 + 1.5):
        return None
    # Crossing point should be reasonably near both midpoints (not an L corner!)
    if abs(vx - h_seg.mx) > 0.42 * hlen + 1.0:
        return None
    if abs(hy - v_seg.my) > 0.42 * vlen + 1.0:
        return None
    return (vx, hy)


def _consume_segments_inside(
    bbox: BBox,
    sym_segs: Sequence[VecSegment],
    used_seg_ids: Set[int],
    pad: float = 2.0,
) -> None:
    """Mark symbol segments completely contained inside bbox as consumed."""
    for s in sym_segs:
        if s.id in used_seg_ids:
            continue
        if _point_in_bbox(s.x1, s.y1, bbox, pad=pad) and _point_in_bbox(s.x2, s.y2, bbox, pad=pad):
            used_seg_ids.add(s.id)


def _min_seg_endpoint_dist(s1: VecSegment, s2: VecSegment) -> float:
    """Minimum Euclidean distance between any endpoint of s1 and any endpoint of s2."""
    return min(
        math.hypot(s1.x1 - s2.x1, s1.y1 - s2.y1),
        math.hypot(s1.x1 - s2.x2, s1.y1 - s2.y2),
        math.hypot(s1.x2 - s2.x1, s1.y2 - s2.y1),
        math.hypot(s1.x2 - s2.x2, s1.y2 - s2.y2),
    )


def _is_near_border_segment(
    cx: float,
    cy: float,
    radius: float,
    border_segs: Sequence[VecSegment],
) -> bool:
    """True if a circle sits directly on a dashed/dash-dot PCB module border segment."""
    if not border_segs:
        return False
    thresh = radius + 5.0
    for bs in border_segs:
        if _point_to_seg_dist(cx, cy, bs.x1, bs.y1, bs.x2, bs.y2) <= thresh:
            return True
    return False


def _is_concentric_jack_circle(circ: VecCircle, all_circles: Sequence[VecCircle]) -> bool:
    """
    True if `circ` is part of a concentric double-ring terminal/coax/antenna jack
    (two hollow circles sharing almost the same center with distinct radii).
    """
    r = float(circ.radius)
    for other in all_circles:
        if other.id == circ.id or other.is_filled_dot:
            continue
        ro = float(other.radius)
        if ro < 5.0:
            continue
        rmax = max(r, ro)
        rmin = min(r, ro)
        if rmin / max(1.0, rmax) > 0.78 or rmin / max(1.0, rmax) < 0.30:
            continue
        if math.hypot(circ.cx - other.cx, circ.cy - other.cy) <= max(5.5, 0.36 * rmax):
            return True
    return False


# ---------------------------------------------------------------------------
# Public Helper: Wire Port Detection
# ---------------------------------------------------------------------------


def find_ports_for_bbox(
    bbox: Tuple[int, int, int, int],
    wire_segments: List[VecSegment],
    margin: int = 12,
) -> List[Dict[str, Any]]:
    """
    Find electrical wire leads entering or exiting a component bounding box (x, y, w, h).

    Handles:
      - Wires terminating just outside the bbox (within axial `margin` px)
      - Wires penetrating into the bbox (e.g. touching a circle perimeter or op-amp sloped edge)
      - Tight transverse tolerance perpendicular to the wire so wires passing beside the bbox
        do not attach false side ports
      - Rejecting collinear perimeter wall wires (prevents closed wire-loop rectangles from
        spawning false ports on their own rails)
      - Rejecting internal segments that do not extend outside the bbox

    Returns deduplicated port dicts:
      {"side": "L"|"R"|"T"|"B", "x": float, "y": float, "wire_id": int, "wire_idx": int}
    """
    bx, by, bw, bh = bbox
    x0, y0, x1, y1 = float(bx), float(by), float(bx + bw), float(by + bh)
    m = float(max(2, margin))
    trans_pad = min(4.0, max(2.0, 0.35 * m))
    min_out = 3.0  # Wire must extend at least this far outside the bbox on its entry side
    edge_pad = 2.5

    raw_ports: List[Dict[str, Any]] = []

    for idx, w in enumerate(wire_segments):
        orient = w.orient if w.orient in ("H", "V") else _seg_orient(w)
        sx0, sx1 = min(w.x1, w.x2), max(w.x1, w.x2)
        sy0, sy1 = min(w.y1, w.y2), max(w.y1, w.y2)

        if orient == "H":
            wy = 0.5 * (w.y1 + w.y2)
            # Transverse gate: horizontal wire must lie within [y0 - trans_pad, y1 + trans_pad]
            if not (y0 - trans_pad <= wy <= y1 + trans_pad):
                continue
            # Reject passing horizontal bus wire outside [y0 - edge_pad, y1 + edge_pad]
            if (wy < y0 - edge_pad or wy > y1 + edge_pad) and sx0 < x0 - min_out and sx1 > x1 + min_out:
                continue
            # Reject collinear wall wire running along top (y0) or bottom (y1) edge of a box
            h_overlap = max(0.0, min(sx1, x1) - max(sx0, x0))
            if bh >= 10 and min(abs(wy - y0), abs(wy - y1)) <= 2.5 and h_overlap >= max(8.0, 0.45 * bw):
                continue

            in_band = (y0 - edge_pad) <= wy <= (y1 + edge_pad)
            # Left border
            if sx0 < x0 - min_out:
                if (in_band and sx1 >= x0 - m) or (not in_band and x0 - m <= sx1 <= x0 + m):
                    raw_ports.append(
                        {
                            "side": "L",
                            "x": x0,
                            "y": max(y0, min(y1, wy)) if not in_band else wy,
                            "wire_id": w.id,
                            "wire_idx": idx,
                        }
                    )
            # Right border
            if sx1 > x1 + min_out:
                if (in_band and sx0 <= x1 + m) or (not in_band and x1 - m <= sx0 <= x1 + m):
                    raw_ports.append(
                        {
                            "side": "R",
                            "x": x1,
                            "y": max(y0, min(y1, wy)) if not in_band else wy,
                            "wire_id": w.id,
                            "wire_idx": idx,
                        }
                    )

        elif orient == "V":
            wx = 0.5 * (w.x1 + w.x2)
            # Transverse gate: vertical wire must lie within [x0 - trans_pad, x1 + trans_pad]
            if not (x0 - trans_pad <= wx <= x1 + trans_pad):
                continue
            # Reject passing vertical bus wire outside [x0 - edge_pad, x1 + edge_pad]
            if (wx < x0 - edge_pad or wx > x1 + edge_pad) and sy0 < y0 - min_out and sy1 > y1 + min_out:
                continue
            # Reject collinear wall wire running along left (x0) or right (x1) edge of a box
            v_overlap = max(0.0, min(sy1, y1) - max(sy0, y0))
            if bw >= 10 and min(abs(wx - x0), abs(wx - x1)) <= 2.5 and v_overlap >= max(8.0, 0.45 * bh):
                continue

            in_band = (x0 - edge_pad) <= wx <= (x1 + edge_pad)
            # Top border
            if sy0 < y0 - min_out:
                if (in_band and sy1 >= y0 - m) or (not in_band and y0 - m <= sy1 <= y0 + m):
                    raw_ports.append(
                        {
                            "side": "T",
                            "x": max(x0, min(x1, wx)) if not in_band else wx,
                            "y": y0,
                            "wire_id": w.id,
                            "wire_idx": idx,
                        }
                    )
            # Bottom border
            if sy1 > y1 + min_out:
                if (in_band and sy0 <= y1 + m) or (not in_band and y1 - m <= sy0 <= y1 + m):
                    raw_ports.append(
                        {
                            "side": "B",
                            "x": max(x0, min(x1, wx)) if not in_band else wx,
                            "y": y1,
                            "wire_id": w.id,
                            "wire_idx": idx,
                        }
                    )
        else:
            # Rare diagonal wire segment
            p_in1 = _point_in_bbox(w.x1, w.y1, bbox, pad=m)
            p_in2 = _point_in_bbox(w.x2, w.y2, bbox, pad=m)
            p_out1 = not _point_in_bbox(w.x1, w.y1, bbox, pad=min_out)
            p_out2 = not _point_in_bbox(w.x2, w.y2, bbox, pad=min_out)
            if (p_in1 and p_out2) or (p_in2 and p_out1):
                ix, iy = (w.x1, w.y1) if p_in1 else (w.x2, w.y2)
                ox, oy = (w.x2, w.y2) if p_in1 else (w.x1, w.y1)
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                dx = ox - cx
                dy = oy - cy
                if abs(dx) >= abs(dy):
                    side = "L" if dx < 0 else "R"
                    px = x0 if side == "L" else x1
                    py = max(y0, min(y1, iy))
                else:
                    side = "T" if dy < 0 else "B"
                    px = max(x0, min(x1, ix))
                    py = y0 if side == "T" else y1
                raw_ports.append({"side": side, "x": px, "y": py, "wire_id": w.id, "wire_idx": idx})

    # Deduplicate ports on the same side within 6px (preserves compact 8px-pitch DIP IC pins)
    uniq: List[Dict[str, Any]] = []
    for p in raw_ports:
        if all(
            not (u["side"] == p["side"] and math.hypot(u["x"] - p["x"], u["y"] - p["y"]) < 6.0)
            for u in uniq
        ):
            uniq.append(p)
    return uniq


def _count_extending_wire_sides(rect: VecRect, wire_segs: Sequence[VecSegment]) -> int:
    """
    Count how many of a rectangle's 4 perimeter sides are formed by continuous wire_segments
    that extend beyond the rectangle's corners (signature of an empty schematic wire loop,
    NOT a DIP IC package outline!).
    """
    x0, y0, x1, y1 = float(rect.x), float(rect.y), float(rect.x + rect.w), float(rect.y + rect.h)
    tol = 4.5
    sides_hit: Set[str] = set()
    for w in wire_segs:
        ori = w.orient if w.orient in ("H", "V") else _seg_orient(w)
        sx0, sx1 = min(w.x1, w.x2), max(w.x1, w.x2)
        sy0, sy1 = min(w.y1, w.y2), max(w.y1, w.y2)
        if ori == "H":
            wy = 0.5 * (w.y1 + w.y2)
            ov = max(0.0, min(sx1, x1) - max(sx0, x0))
            extends = (sx0 < x0 - 6.0) or (sx1 > x1 + 6.0)
            if ov >= 0.45 * rect.w and extends:
                if abs(wy - y0) <= tol:
                    sides_hit.add("T")
                elif abs(wy - y1) <= tol:
                    sides_hit.add("B")
        elif ori == "V":
            wx = 0.5 * (w.x1 + w.x2)
            ov = max(0.0, min(sy1, y1) - max(sy0, y0))
            extends = (sy0 < y0 - 6.0) or (sy1 > y1 + 6.0)
            if ov >= 0.45 * rect.h and extends:
                if abs(wx - x0) <= tol:
                    sides_hit.add("L")
                elif abs(wx - x1) <= tol:
                    sides_hit.add("R")
    return len(sides_hit)


# ---------------------------------------------------------------------------
# Stage 2A: Multi-Pin Integrated Circuits (ic) & Operational Amplifiers
# ---------------------------------------------------------------------------


def _detect_integrated_circuits(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_rect_ids: Set[int],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []
    img_area = float(max(1, vg.width * vg.height))

    # Process larger valid IC rects first so nested inner markings aren't chosen over outer body
    cand_rects = sorted(vg.rects, key=lambda r: r.w * r.h, reverse=True)
    for rect in cand_rects:
        if rect.id in used_rect_ids:
            continue
        if rect.is_dashed:
            continue
        if rect.w < 28 or rect.h < 20:
            continue
        area = float(rect.w * rect.h)
        if vg.width > 0 and vg.height > 0 and area > 0.40 * img_area:
            continue
        if rect.fill_ratio > 0.65:
            continue

        bbox = (rect.x, rect.y, rect.w, rect.h)
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue

        # Reject closed schematic wire-loops whose walls are continuous rails extending past corners!
        ext_wire_sides = _count_extending_wire_sides(rect, wire_segs)
        if ext_wire_sides >= 2:
            continue

        # Reject wire-loops that have wire-junction dots sitting on >= 2 of their corners/perimeter
        # (DIP IC pins terminate on the IC edge without wire-to-wire junction dots!)
        perim_juncs = 0
        for j in vg.junctions:
            on_tb = (rect.x - 5.0 <= j.x <= rect.x + rect.w + 5.0) and (
                abs(j.y - rect.y) <= 6.0 or abs(j.y - (rect.y + rect.h)) <= 6.0
            )
            on_lr = (rect.y - 5.0 <= j.y <= rect.y + rect.h + 5.0) and (
                abs(j.x - rect.x) <= 6.0 or abs(j.x - (rect.x + rect.w)) <= 6.0
            )
            if on_tb or on_lr:
                perim_juncs += 1
        if perim_juncs >= 2 and rect.pin_count < 4:
            continue

        # Reject wire-loops enclosing other large schematic primitives (circles, op-amps, long interior wires)
        encloses_other = any(
            not c.is_filled_dot and c.radius >= 15.0 and _point_in_bbox(c.cx, c.cy, bbox, pad=4.0)
            for c in vg.circles
        ) or any(
            t.area >= 250.0 and _point_in_bbox(t.cx, t.cy, bbox, pad=2.0)
            for t in vg.triangles
        )
        if encloses_other and rect.pin_count < 4:
            continue

        has_interior_wire = any(
            _seg_len(w) >= 28.0
            and _point_in_bbox(w.x1, w.y1, bbox, pad=-4.0)
            and _point_in_bbox(w.x2, w.y2, bbox, pad=-4.0)
            for w in wire_segs
        )
        if has_interior_wire and rect.pin_count < 4:
            continue

        ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
        # Keep strictly interior-entering ports (not skimming within 3px of rect corners)
        interior_ports = [
            p
            for p in ports
            if (p["side"] in ("L", "R") and (rect.y + 3.0) <= p["y"] <= (rect.y + rect.h - 3.0))
            or (p["side"] in ("T", "B") and (rect.x + 3.0) <= p["x"] <= (rect.x + rect.w - 3.0))
        ]
        distinct_wire_ids = {p["wire_id"] for p in interior_ports}
        effective_pins = max(int(rect.pin_count), len(interior_ports))
        if effective_pins < 4:
            continue

        # If vectorizer saw < 2 pins on perimeter, require >= 4 distinct interior-entering wires
        if rect.pin_count < 2 and len(distinct_wire_ids) < 4:
            continue

        # Reject a small empty box sitting on a 2-wire crossing
        if rect.pin_count < 4 and len(distinct_wire_ids) < 3:
            continue

        # Reject an IEC 2-pin resistor even if noisy adjacent wires appeared
        aspect = max(rect.w, rect.h) / max(1.0, float(min(rect.w, rect.h)))
        if rect.pin_count == 2 and len(interior_ports) < 4 and 1.6 <= aspect <= 5.5 and max(rect.w, rect.h) < 110:
            continue

        # Avoid duplicate nested IC rects
        if any(_bbox_overlap_metrics(bbox, el.bbox)[2] >= 0.70 for el in results):
            used_rect_ids.add(rect.id)
            continue

        cx = rect.x + 0.5 * rect.w
        cy = rect.y + 0.5 * rect.h
        conf = 0.94 if effective_pins >= 6 else 0.89
        el = DetectedElement(
            id="",
            comp_type="ic",
            bbox=bbox,
            cx=cx,
            cy=cy,
            rotation="R0",
            confidence=conf,
            ports=interior_ports if interior_ports else ports,
            vector_evidence={
                "rect_id": rect.id,
                "pin_count": effective_pins,
                "detected_port_count": len(interior_ports),
                "aspect": round(aspect, 2),
                "sides": sorted({p["side"] for p in (interior_ports if interior_ports else ports)}),
            },
        )
        results.append(el)
        used_rect_ids.add(rect.id)
        _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=3.0)

    return results


def _detect_opamps(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_tri_ids: Set[int],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    for tri in sorted(vg.triangles, key=lambda t: t.area, reverse=True):
        if tri.id in used_tri_ids:
            continue
        bbox = _tri_bbox(tri)
        bx, by, bw, bh = bbox
        if tri.area < 320.0 or max(bw, bh) < 26:
            continue
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue

        _, _, _, apex_dir = _tri_apex_and_base(tri)
        if apex_dir not in ("L", "R", "U", "D"):
            continue

        ports = find_ports_for_bbox(bbox, wire_segs, margin=14)
        base_side = {"R": "L", "L": "R", "U": "B", "D": "T"}[apex_dir]
        apex_side = {"R": "R", "L": "L", "U": "T", "D": "B"}[apex_dir]
        rail_sides = ("T", "B") if apex_dir in ("L", "R") else ("L", "R")
        base_ports = [p for p in ports if p["side"] == base_side]
        apex_ports = [p for p in ports if p["side"] == apex_side]
        rail_ports = [p for p in ports if p["side"] in rail_sides]

        # Primary requirement: >=2 wire ports on flat base edge and >=1 at apex
        strong_match = len(base_ports) >= 2 and len(apex_ports) >= 1

        # Fallback for noisy real scans where one input stub was put in symbol_segments
        relaxed_match = False
        if not strong_match and tri.area >= 480.0 and not tri.is_filled and len(base_ports) >= 1 and len(apex_ports) >= 1:
            extra_stubs = 0
            if apex_dir in ("L", "R"):
                edge_x = float(bx) if base_side == "L" else float(bx + bw)
                for s in sym_segs:
                    if s.id in used_seg_ids or _seg_orient(s) != "H":
                        continue
                    sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
                    if by <= s.my <= by + bh:
                        if base_side == "L" and sx0 < edge_x - 3 and abs(sx1 - edge_x) <= 8:
                            extra_stubs += 1
                        elif base_side == "R" and sx1 > edge_x + 3 and abs(sx0 - edge_x) <= 8:
                            extra_stubs += 1
            else:
                edge_y = float(by) if base_side == "T" else float(by + bh)
                for s in sym_segs:
                    if s.id in used_seg_ids or _seg_orient(s) != "V":
                        continue
                    sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                    if bx <= s.mx <= bx + bw:
                        if base_side == "T" and sy0 < edge_y - 3 and abs(sy1 - edge_y) <= 8:
                            extra_stubs += 1
                        elif base_side == "B" and sy1 > edge_y + 3 and abs(sy0 - edge_y) <= 8:
                            extra_stubs += 1
            if len(base_ports) + extra_stubs >= 2:
                relaxed_match = True

        if not (strong_match or relaxed_match):
            continue

        total_ports = len(ports)
        comp_type = "opamp2" if (total_ports >= 4 or len(rail_ports) >= 1) else "opamp"
        rot = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[apex_dir]
        conf = 0.95 if (strong_match and total_ports >= 4) else (0.93 if strong_match else 0.84)

        el = DetectedElement(
            id="",
            comp_type=comp_type,
            bbox=bbox,
            cx=bx + 0.5 * bw,
            cy=by + 0.5 * bh,
            rotation=rot,
            confidence=conf,
            ports=ports,
            annotations={
                "ic_shape": "triangle",
                "apex_dir": apex_dir,
            },
            vector_evidence={
                "triangle_id": tri.id,
                "triangular_ic": True,
                "ic_shape": "triangle",
                "area": round(tri.area, 1),
                "apex_dir": apex_dir,
                "base_port_count": len(base_ports),
                "apex_port_count": len(apex_ports),
                "rail_port_count": len(rail_ports),
                "inferred_rotation": rot,
            },
        )
        results.append(el)
        used_tri_ids.add(tri.id)
        _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=4.0)

    return results


# ---------------------------------------------------------------------------
# Stage 2B: Circled Transistors & Voltage / Current Sources
# ---------------------------------------------------------------------------


def _infer_bjt_polarity_from_arrow(
    bar: VecSegment,
    legs: Sequence[VecSegment],
    opp_dir: Tuple[float, float],
    interior_segs: Sequence[VecSegment],
    interior_tris: Sequence[VecTriangle],
    used_leg_ids: Set[int],
) -> Tuple[str, bool]:
    """
    Detect emitter arrowhead on a BJT leg to distinguish 'npn' (pointing away from base bar)
    vs 'pnp' (pointing toward base bar). Returns (comp_type, arrow_detected).
    """
    odx, ody = opp_dir

    # 1. Check small arrowhead triangles lying near either diagonal leg
    for tri in interior_tris:
        if tri.area > 95.0:
            continue
        near_leg = any(
            _point_to_seg_dist(tri.cx, tri.cy, lg.x1, lg.y1, lg.x2, lg.y2) <= 7.0
            for lg in legs
        )
        if not near_leg:
            continue
        apex, base_mid, _, _ = _tri_apex_and_base(tri)
        avx = apex[0] - base_mid[0]
        avy = apex[1] - base_mid[1]
        dot = avx * odx + avy * ody
        if abs(dot) > 1.0:
            return ("npn" if dot > 0 else "pnp", True)

    # 2. Check pair of tiny arrowhead barb segments meeting at a vertex on one leg
    barbs = [
        s
        for s in interior_segs
        if s.id not in used_leg_ids and s.id != bar.id and 2.5 <= _seg_len(s) <= 11.0
    ]
    for i in range(len(barbs)):
        for j in range(i + 1, len(barbs)):
            b1, b2 = barbs[i], barbs[j]
            # Find closest pair of endpoints between b1 and b2
            pairs = [
                ((b1.x1, b1.y1), (b1.x2, b1.y2), (b2.x1, b2.y1), (b2.x2, b2.y2)),
                ((b1.x1, b1.y1), (b1.x2, b1.y2), (b2.x2, b2.y2), (b2.x1, b2.y1)),
                ((b1.x2, b1.y2), (b1.x1, b1.y1), (b2.x1, b2.y1), (b2.x2, b2.y2)),
                ((b1.x2, b1.y2), (b1.x1, b1.y1), (b2.x2, b2.y2), (b2.x1, b2.y1)),
            ]
            best = min(pairs, key=lambda t: math.hypot(t[0][0] - t[2][0], t[0][1] - t[2][1]))
            tip1, tail1, tip2, tail2 = best
            if math.hypot(tip1[0] - tip2[0], tip1[1] - tip2[1]) > 4.5:
                continue
            tip = (0.5 * (tip1[0] + tip2[0]), 0.5 * (tip1[1] + tip2[1]))
            if not any(_point_to_seg_dist(tip[0], tip[1], lg.x1, lg.y1, lg.x2, lg.y2) <= 5.5 for lg in legs):
                continue
            tail_mid = (0.5 * (tail1[0] + tail2[0]), 0.5 * (tail1[1] + tail2[1]))
            avx = tip[0] - tail_mid[0]
            avy = tip[1] - tail_mid[1]
            dot = avx * odx + avy * ody
            if abs(dot) > 1.0:
                return ("npn" if dot > 0 else "pnp", True)

    return ("npn", False)


def _analyze_transistor_legs_for_bar(
    bar: VecSegment,
    cand_segs: Sequence[VecSegment],
    attach_tol: float,
    min_out_proj: float,
    required_opp_sign: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Given a straight H or V base/channel bar, inspect candidate segments for:
      - diagonal BJT collector/emitter legs (20°..70° from bar, opposite slopes, same side)
      - orthogonal JFET/MOSFET drain/source legs (72°..90° from bar, same side)
      - parallel insulated MOSFET gate bar
    Returns best analysis dict.
    """
    bar_orient = _seg_orient(bar)
    bar_ang = 90.0 if bar_orient == "V" else 0.0
    bar_len = _seg_len(bar)

    # Coordinate frame: u along bar axis, v perpendicular to bar axis
    if bar_orient == "V":
        bx = bar.mx
        bu0, bu1 = min(bar.y1, bar.y2), max(bar.y1, bar.y2)
        to_uv = lambda x, y: (y, x - bx)
    else:
        by = bar.my
        bu0, bu1 = min(bar.x1, bar.x2), max(bar.x1, bar.x2)
        to_uv = lambda x, y: (x, y - by)

    diag_by_side: Dict[int, List[Tuple[VecSegment, float, float, float]]] = {-1: [], 1: []}
    orth_by_side: Dict[int, List[Tuple[VecSegment, float, float]]] = {-1: [], 1: []}
    parallel_bars: List[VecSegment] = []

    min_diag_len = 4.0 if bar_len <= 30.0 else 6.0
    for s in cand_segs:
        if s.id == bar.id:
            continue
        sl = _seg_len(s)
        if sl < min_diag_len or sl > max(60.0, 2.6 * bar_len):
            continue
        ang = _seg_angle_deg(s)
        adiff = _angle_diff(ang, bar_ang)

        # Check parallel insulated gate bar (MOSFET)
        if adiff <= 14.0 and 0.45 * bar_len <= sl <= 1.6 * bar_len:
            _, d_perp, ov, _ = _parallel_pair_metrics(bar, s)
            if 1.8 <= d_perp <= max(9.0, 0.35 * bar_len) and ov >= 0.45 * min(bar_len, sl):
                parallel_bars.append(s)
                continue

        u1, v1 = to_uv(s.x1, s.y1)
        u2, v2 = to_uv(s.x2, s.y2)
        # Identify proximal (near bar) and distal (away from bar) endpoints
        if abs(v1) <= abs(v2):
            pu, pv, du, dv = u1, v1, u2, v2
        else:
            pu, pv, du, dv = u2, v2, u1, v1

        # Proximal endpoint must attach near the bar segment
        if abs(pv) > attach_tol:
            continue
        if pu < bu0 - max(5.0, 0.25 * bar_len) or pu > bu1 + max(5.0, 0.25 * bar_len):
            continue
        # Distal endpoint must extend away from the bar
        side_sign = 1 if dv > 0 else -1
        if required_opp_sign is not None and side_sign != required_opp_sign:
            continue
        if abs(dv) < min_out_proj:
            continue
        if (dv - pv) * side_sign < 2.5:
            continue

        # Diagonal BJT leg (angle 18°..72° relative to bar; spec 25°..65° with scan tolerance)
        if 18.0 <= adiff <= 72.0 and sl >= min_diag_len:
            slope_u = du - pu  # negative -> goes toward bu0, positive -> goes toward bu1
            diag_by_side[side_sign].append((s, slope_u, pu, du))
        # Orthogonal FET leg (angle > 72° relative to bar)
        elif adiff > 72.0 and sl >= 5.0:
            orth_by_side[side_sign].append((s, pu, abs(dv)))

    # Pick best side (+1 or -1) for BJT diagonal legs
    best_diag: List[VecSegment] = []
    best_diag_side = 0
    for sgn in (1, -1):
        items = diag_by_side[sgn]
        neg_legs = [it for it in items if it[1] < -2.5]
        pos_legs = [it for it in items if it[1] > 2.5]
        if neg_legs and pos_legs:
            # Choose best pair with comparable lengths and diverging distal ends
            best_pair: Optional[Tuple[VecSegment, VecSegment, float]] = None
            for n_seg, _, n_pu, n_du in neg_legs:
                for p_seg, _, p_pu, p_du in pos_legs:
                    if n_seg.id == p_seg.id:
                        continue
                    ln, lp = _seg_len(n_seg), _seg_len(p_seg)
                    lratio = min(ln, lp) / max(ln, lp)
                    if lratio < 0.35:
                        continue
                    # Distal ends must clearly separate along the bar axis
                    if abs(p_du - n_du) < max(8.0, 0.45 * bar_len):
                        continue
                    score = lratio + 0.02 * (ln + lp)
                    if best_pair is None or score > best_pair[2]:
                        best_pair = (n_seg, p_seg, score)
            if best_pair is not None:
                best_diag = [best_pair[0], best_pair[1]]
                best_diag_side = sgn
                break

    # Pick best side for FET orthogonal legs
    best_orth: List[VecSegment] = []
    best_orth_side = 0
    for sgn in (1, -1):
        items = sorted(orth_by_side[sgn], key=lambda it: it[1])
        if len(items) >= 2:
            # Find two orthogonal legs separated along the channel bar
            first = items[0]
            last = items[-1]
            if (last[1] - first[1]) >= max(4.0, 0.35 * bar_len):
                best_orth = [first[0], last[0]]
                best_orth_side = sgn
                break

    return {
        "bar_orient": bar_orient,
        "diag_legs": best_diag,
        "diag_side": best_diag_side,
        "orth_legs": best_orth,
        "orth_side": best_orth_side,
        "parallel_bars": parallel_bars,
    }


def _merge_interior_split_bars(
    interior_segs: Sequence[VecSegment],
    cx: float,
    cy: float,
    r: float,
) -> List[VecSegment]:
    """
    Merge collinear H/V base-bar halves inside a circled transistor that were split
    where the perpendicular base wire met the center of the bar.
    """
    merged: List[VecSegment] = []
    short_hv = [
        s
        for s in interior_segs
        if _seg_orient(s, tol_deg=12.0) in ("V", "H")
        and 4.0 <= _seg_len(s) <= 1.2 * r
        and math.hypot(s.mx - cx, s.my - cy) <= 0.72 * r
    ]
    used: Set[int] = set()
    next_id = -40000
    for ori in ("V", "H"):
        grp = [s for s in short_hv if _seg_orient(s, tol_deg=12.0) == ori]
        for i in range(len(grp)):
            a = grp[i]
            if a.id in used:
                continue
            for j in range(i + 1, len(grp)):
                b = grp[j]
                if b.id in used:
                    continue
                if ori == "V":
                    if abs(a.mx - b.mx) > 4.5:
                        continue
                    a0, a1 = min(a.y1, a.y2), max(a.y1, a.y2)
                    b0, b1 = min(b.y1, b.y2), max(b.y1, b.y2)
                    gap = max(b0 - a1, a0 - b1)
                    tot = max(a1, b1) - min(a0, b0)
                    if -2.0 <= gap <= max(14.0, 0.42 * r) and max(8.0, 0.38 * r) <= tot <= 1.85 * r:
                        px = 0.5 * (a.mx + b.mx)
                        p0, p1 = min(a0, b0), max(a1, b1)
                        if math.hypot(px - cx, 0.5 * (p0 + p1) - cy) <= 0.68 * r:
                            merged.append(
                                VecSegment(next_id, px, p0, px, p1, p1 - p0, 90.0, max(a.width, b.width), "V", "symbol")
                            )
                            next_id -= 1
                            used.add(a.id)
                            used.add(b.id)
                            break
                else:
                    if abs(a.my - b.my) > 4.5:
                        continue
                    a0, a1 = min(a.x1, a.x2), max(a.x1, a.x2)
                    b0, b1 = min(b.x1, b.x2), max(b.x1, b.x2)
                    gap = max(b0 - a1, a0 - b1)
                    tot = max(a1, b1) - min(a0, b0)
                    if -2.0 <= gap <= max(14.0, 0.42 * r) and max(8.0, 0.38 * r) <= tot <= 1.85 * r:
                        py = 0.5 * (a.my + b.my)
                        p0, p1 = min(a0, b0), max(a1, b1)
                        if math.hypot(0.5 * (p0 + p1) - cx, py - cy) <= 0.68 * r:
                            merged.append(
                                VecSegment(next_id, p0, py, p1, py, p1 - p0, 0.0, max(a.width, b.width), "H", "symbol")
                            )
                            next_id -= 1
                            used.add(a.id)
                            used.add(b.id)
                            break
    return merged


def _merge_interior_split_diags(
    leg_pool: Sequence[VecSegment],
    r: float,
) -> List[VecSegment]:
    """
    Stitch collinear diagonal leg halves inside a transistor circle (e.g. an emitter
    leg split into two pieces around its filled arrowhead).
    """
    diags = [s for s in leg_pool if _seg_orient(s, tol_deg=14.0) == "D" and 4.5 <= _seg_len(s) <= 1.1 * r]
    extras: List[VecSegment] = []
    used: Set[int] = set()
    next_id = -45000
    for i in range(len(diags)):
        a = diags[i]
        if a.id in used:
            continue
        ang_a = _seg_angle_deg(a)
        for j in range(i + 1, len(diags)):
            b = diags[j]
            if b.id in used:
                continue
            ang_b = _seg_angle_deg(b)
            if _angle_diff(ang_a, ang_b) > 16.0:
                continue
            ep_d = _min_seg_endpoint_dist(a, b)
            if ep_d > max(12.0, 0.35 * r):
                continue
            # Check collinearity via perpendicular distance of midpoints to combined line
            pts = [(a.x1, a.y1), (a.x2, a.y2), (b.x1, b.y1), (b.x2, b.y2)]
            best_pair = max(
                ((pts[p], pts[q]) for p in range(4) for q in range(p + 1, 4)),
                key=lambda pq: math.hypot(pq[1][0] - pq[0][0], pq[1][1] - pq[0][1]),
            )
            (x1, y1), (x2, y2) = best_pair
            tot_len = math.hypot(x2 - x1, y2 - y1)
            if tot_len <= max(_seg_len(a), _seg_len(b)) + 2.0 or tot_len > 1.75 * r:
                continue
            if (
                _point_to_line_dist(a.mx, a.my, x1, y1, x2, y2) <= 4.5
                and _point_to_line_dist(b.mx, b.my, x1, y1, x2, y2) <= 4.5
            ):
                ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                extras.append(
                    VecSegment(next_id, x1, y1, x2, y2, tot_len, ang, max(a.width, b.width), "D", "symbol")
                )
                next_id -= 1
                used.add(a.id)
                used.add(b.id)
                break
    return extras


def _has_zigzag_corridor_inside(segs: Sequence[VecSegment], cx: float = 0.0, cy: float = 0.0, r: float = 0.0) -> bool:
    """True if strictly interior segments form >=4 alternating-slope zigzag teeth in a tight corridor (phantom circle over a resistor)."""
    for axis in ("H", "V"):
        diags = []
        for s in segs:
            sl = _seg_len(s)
            if not (4.0 <= sl <= 36.0):
                continue
            # Exclude curved circle-rim chord approximations near the circumference
            if r > 0.0 and math.hypot(s.mx - cx, s.my - cy) > 0.72 * r:
                continue
            sgn = _zigzag_slope_sign(_seg_angle_deg(s), axis)
            if sgn != 0:
                diags.append((s, sgn))
        if len(diags) < 4:
            continue
        diags.sort(key=lambda it: it[0].mx if axis == "H" else it[0].my)
        chain = [diags[0]]
        for s, sgn in diags[1:]:
            pos = s.mx if axis == "H" else s.my
            prev_s, prev_sgn = chain[-1]
            prev_pos = prev_s.mx if axis == "H" else prev_s.my
            perp = s.my if axis == "H" else s.mx
            prev_perp = prev_s.my if axis == "H" else prev_s.mx
            if sgn != prev_sgn and 2.0 <= (pos - prev_pos) <= 20.0 and abs(perp - prev_perp) <= 14.0:
                chain.append((s, sgn))
        if len(chain) >= 4:
            perps = [it[0].my if axis == "H" else it[0].mx for it in chain]
            mains = [it[0].mx if axis == "H" else it[0].my for it in chain]
            span_main = max(mains) - min(mains)
            if span_main >= 14.0 and (max(perps) - min(perps)) <= max(10.0, 0.45 * span_main):
                return True
    return False


def _detect_circled_transistors_and_sources(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_circle_ids: Set[int],
    used_seg_ids: Set[int],
    used_tri_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []
    stroke = max(1.0, float(vg.avg_stroke_width))
    border_segs = list(getattr(vg, "border_segments", None) or [])

    # Pre-synthesize short diagonal segments from 2-vertex polylines for noisy BJT legs
    poly_diags: List[VecSegment] = []
    for poly in vg.polylines:
        if poly.closed or len(poly.points) != 2:
            continue
        (x1, y1), (x2, y2) = poly.points
        plen = math.hypot(x2 - x1, y2 - y1)
        if not (5.0 <= plen <= 55.0):
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        if _angle_diff(ang, 0.0) <= 14.0 or _angle_diff(ang, 90.0) <= 14.0:
            continue
        poly_diags.append(
            VecSegment(-48000 - poly.id, x1, y1, x2, y2, plen, ang, stroke, "D", "symbol")
        )

    for circ in sorted(vg.circles, key=lambda c: c.radius, reverse=True):
        if circ.id in used_circle_ids:
            continue
        if circ.is_filled_dot or circ.fill_ratio >= 0.65:
            continue
        if circ.radius < 9.0 or circ.radius > 95.0:
            continue

        r = float(circ.radius)
        bbox: BBox = (
            int(round(circ.cx - r)),
            int(round(circ.cy - r)),
            max(1, int(round(2.0 * r))),
            max(1, int(round(2.0 * r))),
        )
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue

        # Reject PCB border terminal pin circles and concentric coax/antenna/phono jacks!
        if _is_near_border_segment(circ.cx, circ.cy, r, border_segs):
            continue
        if _is_concentric_jack_circle(circ, vg.circles):
            continue

        port_margin = max(12, int(round(0.45 * r)))
        ports = find_ports_for_bbox(bbox, wire_segs, margin=port_margin)
        sides = {p["side"] for p in ports}

        # Gather interior symbol segments, short fully-interior wire bars, & small interior triangles
        interior_sym_segs = [
            s
            for s in sym_segs
            if s.id not in used_seg_ids
            and math.hypot(s.mx - circ.cx, s.my - circ.cy) <= 1.15 * r
            and _seg_len(s) <= 2.4 * r
        ]
        interior_wire_bars = [
            w
            for w in wire_segs
            if _seg_len(w) <= 1.80 * r
            and math.hypot(w.mx - circ.cx, w.my - circ.cy) <= 0.70 * r
            and math.hypot(w.x1 - circ.cx, w.y1 - circ.cy) <= 1.10 * r
            and math.hypot(w.x2 - circ.cx, w.y2 - circ.cy) <= 1.10 * r
        ]
        interior_segs = interior_sym_segs + interior_wire_bars
        interior_tris = [
            t
            for t in vg.triangles
            if t.id not in used_tri_ids
            and math.hypot(t.cx - circ.cx, t.cy - circ.cy) <= 1.10 * r
            and t.area <= 180.0
        ]
        interior_arcs = [
            a
            for a in vg.arcs
            if math.hypot(a.cx - circ.cx, a.cy - circ.cy) <= 0.85 * r
        ]

        core_segs = [
            s for s in interior_segs if math.hypot(s.mx - circ.cx, s.my - circ.cy) <= 0.85 * r
        ]

        # Find best candidate base/channel bar strictly inside the circle (including merged split halves!)
        best_bar: Optional[VecSegment] = None
        best_analysis: Optional[Dict[str, Any]] = None
        best_kind: Optional[str] = None  # "bjt" | "mosfet" | "jfet"

        merged_bars = _merge_interior_split_bars(interior_segs, circ.cx, circ.cy, r)
        cand_bars = merged_bars + [
            s
            for s in interior_segs
            if _seg_orient(s) in ("V", "H")
            and max(5.5, 0.35 * r) <= _seg_len(s) <= 1.85 * r
            and math.hypot(s.mx - circ.cx, s.my - circ.cy) <= 0.68 * r
        ]

        # Exclude flattened chords near the circle rim when checking interior legs; include merged/poly diags
        leg_pool = [
            s
            for s in interior_segs
            if math.hypot(s.mx - circ.cx, s.my - circ.cy) <= 0.82 * r
        ]
        for ps in poly_diags:
            if math.hypot(ps.mx - circ.cx, ps.my - circ.cy) <= 0.82 * r and _seg_len(ps) <= 1.8 * r:
                if not any(math.hypot(ps.mx - s.mx, ps.my - s.my) <= 4.0 for s in leg_pool):
                    leg_pool.append(ps)
        leg_pool = leg_pool + _merge_interior_split_diags(leg_pool, r)

        for bar in sorted(cand_bars, key=_seg_len, reverse=True):
            analysis = _analyze_transistor_legs_for_bar(
                bar,
                leg_pool,
                attach_tol=max(7.5, 0.40 * r),
                min_out_proj=max(4.5, 0.25 * r),
            )
            if len(analysis["diag_legs"]) >= 2:
                best_bar = bar
                best_analysis = analysis
                best_kind = "bjt"
                break
            if len(analysis["orth_legs"]) >= 2 and best_kind is None:
                # Only accept JFET/MOSFET if its orthogonal legs do NOT conflict with
                # interior diagonal BJT legs AND its gate side matches port topology!
                has_interior_diag = any(
                    18.0 <= _angle_diff(_seg_angle_deg(s), 0.0) <= 72.0
                    and 18.0 <= _angle_diff(_seg_angle_deg(s), 90.0) <= 72.0
                    and _seg_len(s) >= max(10.0, 0.28 * r)
                    for s in leg_pool
                )
                bar_ori_c = analysis["bar_orient"]
                orth_sgn = analysis["orth_side"]
                if bar_ori_c == "V":
                    exp_gate = "L" if orth_sgn > 0 else "R"
                else:
                    exp_gate = "T" if orth_sgn > 0 else "B"
                gate_ok = (exp_gate in sides) or (len(ports) < 3)
                if not has_interior_diag and gate_ok:
                    best_bar = bar
                    best_analysis = analysis
                    best_kind = "mosfet" if analysis["parallel_bars"] else "jfet"

        # Reject phantom circles enclosing a zigzag resistor (unless a clear BJT base bar + 2 legs matched!)
        if best_kind != "bjt" and _has_zigzag_corridor_inside(core_segs, circ.cx, circ.cy, r):
            continue

        # Case 1: Circled Transistor (BJT / JFET / MOSFET)
        # Scale-aware minimum radius for circled transistors (terminal pin rings have r/stroke ~ 3..5;
        # real circled transistors have r/stroke ~ 8..14!)
        min_bjt_r = 9.0 if vg.is_dense_sheet else max(11.0, 5.8 * stroke)
        min_fallback_r = 9.0 if vg.is_dense_sheet else max(16.0, 7.6 * stroke)

        ports_ext = ports
        if best_kind is not None and len(ports) < 3 and r >= 13.0:
            ports_ext = _find_ports_with_stubs(
                bbox,
                wire_segs,
                sym_segs,
                {s.id for s in interior_sym_segs} | {w.id for w in interior_wire_bars},
                margin=port_margin,
            )
        sides_ext = {p["side"] for p in ports_ext}

        # Reject 2-port purely opposite-axial phantom circles unless large & clearly structured
        two_opposite_only = len(ports_ext) == 2 and (
            sides_ext == {"L", "R"} or sides_ext == {"T", "B"}
        )
        structured_ok = (
            best_kind is not None
            and r >= min_bjt_r
            and (
                len(ports_ext) >= 3
                or (len(ports_ext) == 2 and not two_opposite_only)
                or (r >= max(20.0, 9.0 * stroke) and len(ports_ext) >= 1)
            )
        )

        # Fallback when internal legs were noisy: require full transistor-scale circle + genuine core bar/legs
        has_strong_core = bool(cand_bars) or (
            len(core_segs) >= 4
            and any(_seg_len(s) >= max(8.0, 0.42 * r) for s in core_segs)
        )
        # Ensure interior segments aren't just 2 parallel slashes (e.g. "1/50" text!)
        core_diags = [s for s in core_segs if _seg_orient(s, tol_deg=14.0) == "D" and _seg_len(s) >= 0.4 * r]
        only_parallel_slashes = (
            len(core_diags) >= 2
            and not cand_bars
            and all(_angle_diff(_seg_angle_deg(core_diags[0]), _seg_angle_deg(d)) <= 12.0 for d in core_diags[1:])
        )
        non_degenerate_sides = len(sides) >= 3 or (
            len(sides) == 2 and sides not in ({"L", "R"}, {"T", "B"})
        )
        max_fb_fill = 0.60 if vg.is_dense_sheet else 0.45
        core_ok = has_strong_core or (vg.is_dense_sheet and r <= 15.0)
        ports_fallback_ok = (
            r >= min_fallback_r
            and 3 <= len(ports) <= 5
            and non_degenerate_sides
            and 0.12 <= circ.fill_ratio <= max_fb_fill
            and core_ok
            and not only_parallel_slashes
        )

        is_transistor = structured_ok or ports_fallback_ok
        if is_transistor:
            ports = ports_ext if structured_ok else ports
            sides = {p["side"] for p in ports}
            arrow_detected = False
            if best_kind == "bjt" and best_bar is not None and best_analysis is not None:
                bar_orient = best_analysis["bar_orient"]
                diag_side = best_analysis["diag_side"]
                opp_vec = (float(diag_side), 0.0) if bar_orient == "V" else (0.0, float(diag_side))
                used_ids = {lg.id for lg in best_analysis["diag_legs"]}
                comp_type, arrow_detected = _infer_bjt_polarity_from_arrow(
                    best_bar,
                    best_analysis["diag_legs"],
                    opp_vec,
                    interior_segs,
                    interior_tris,
                    used_ids,
                )
                if bar_orient == "V":
                    base_side = "L" if diag_side > 0 else "R"
                    rot = "R0" if base_side == "L" else "M0"
                else:
                    base_side = "T" if diag_side > 0 else "B"
                    rot = "R90" if base_side == "T" else "R270"
                conf = 0.94 if len(ports) >= 3 else 0.88

            elif best_kind in ("jfet", "mosfet") and best_bar is not None and best_analysis is not None:
                comp_type = "nmos" if best_kind == "mosfet" else "njf"
                bar_orient = best_analysis["bar_orient"]
                orth_side = best_analysis["orth_side"]
                if bar_orient == "V":
                    base_side = "L" if orth_side > 0 else "R"
                    rot = "R0" if base_side == "L" else "M0"
                else:
                    base_side = "T" if orth_side > 0 else "B"
                    rot = "R90" if base_side == "T" else "R270"
                conf = 0.90 if len(ports) >= 3 else 0.84

            else:
                # >=3 wire ports touching a transistor-scale hollow circle with internal core structure
                comp_type = "npn"
                bar_orient = _seg_orient(cand_bars[0]) if cand_bars else "V"
                if "R" in sides and "L" not in sides:
                    base_side = "R"
                    rot = "M0"
                elif "L" in sides and "R" not in sides:
                    base_side = "L"
                    rot = "R0"
                elif "T" in sides and "B" not in sides:
                    base_side = "T"
                    rot = "R90"
                elif "B" in sides and "T" not in sides:
                    base_side = "B"
                    rot = "R270"
                else:
                    base_side = "L"
                    rot = "R0"
                conf = 0.82 if cand_bars else 0.78

            el = DetectedElement(
                id="",
                comp_type=comp_type,
                bbox=bbox,
                cx=circ.cx,
                cy=circ.cy,
                rotation=rot,
                confidence=conf,
                ports=ports,
                vector_evidence={
                    "circled": True,
                    "circle_id": circ.id,
                    "circle_radius": round(r, 2),
                    "transistor_family": best_kind or "bjt_ports",
                    "base_bar_orient": bar_orient,
                    "base_side": base_side,
                    "diagonal_leg_count": len(best_analysis["diag_legs"]) if best_analysis else 0,
                    "orthogonal_leg_count": len(best_analysis["orth_legs"]) if best_analysis else 0,
                    "has_double_gate_bar": bool(best_analysis["parallel_bars"]) if best_analysis else False,
                    "arrow_detected": arrow_detected,
                    "inferred_rotation": rot,
                    "port_count": len(ports),
                },
            )
            results.append(el)
            used_circle_ids.add(circ.id)
            for s in interior_sym_segs:
                used_seg_ids.add(s.id)
            for t in interior_tris:
                used_tri_ids.add(t.id)
            continue

        # Case 2: Voltage / Current Source (clean hollow source-scale circle with 2 opposite axial ports)
        if r >= 12.0 and 0.05 <= circ.fill_ratio <= 0.34:
            src_ports = ports
            src_sides = sides
            if len(src_ports) == 1:
                src_ports = _find_ports_with_stubs(
                    bbox, wire_segs, sym_segs, {s.id for s in interior_sym_segs}, margin=12
                )
                src_sides = {p["side"] for p in src_ports}
            is_vert = ("T" in src_sides and "B" in src_sides)
            is_horiz = ("L" in src_sides and "R" in src_sides)
            if len(src_ports) == 2 and (is_vert or is_horiz):
                ports = src_ports
                sides = src_sides
                # Distinguish current source (axial arrow shaft + arrowhead) vs voltage source
                axis_orient = "V" if is_vert else "H"
                has_axial_shaft = any(
                    _seg_orient(s) == axis_orient
                    and _seg_len(s) >= 0.65 * r
                    and math.hypot(s.mx - circ.cx, s.my - circ.cy) <= 0.45 * r
                    for s in interior_segs
                )
                has_arrow_head = False
                if has_axial_shaft:
                    if interior_tris:
                        has_arrow_head = True
                    else:
                        diag_barbs = [
                            s for s in interior_segs if _seg_orient(s) == "D" and 3.0 <= _seg_len(s) <= 0.7 * r
                        ]
                        if len(diag_barbs) >= 2:
                            has_arrow_head = True

                # Check for '+' cross inside -> definitely voltage source
                has_plus = False
                h_tiny = [s for s in interior_segs if _seg_orient(s) == "H" and 3.0 <= _seg_len(s) <= 0.8 * r]
                v_tiny = [s for s in interior_segs if _seg_orient(s) == "V" and 3.0 <= _seg_len(s) <= 0.8 * r]
                for hs in h_tiny:
                    for vs in v_tiny:
                        if _segments_intersect_near_mid(hs, vs) is not None:
                            has_plus = True
                            break
                    if has_plus:
                        break

                explicit_source_mark = has_plus or (has_axial_shaft and has_arrow_head)

                # Reject small empty PCB terminal pin rings and cluttered coil/text circles
                if not explicit_source_mark:
                    if r < max(15.0, 7.2 * stroke):
                        continue
                    # Reject if an unbroken wire runs straight across the circle center
                    wire_passes_center = any(
                        _seg_len(w) > 2.4 * r
                        and (
                            (
                                _seg_orient(w) == "H"
                                and min(w.x1, w.x2) < circ.cx - r
                                and max(w.x1, w.x2) > circ.cx + r
                                and abs(w.my - circ.cy) <= 0.45 * r
                            )
                            or (
                                _seg_orient(w) == "V"
                                and min(w.y1, w.y2) < circ.cy - r
                                and max(w.y1, w.y2) > circ.cy + r
                                and abs(w.mx - circ.cx) <= 0.45 * r
                            )
                        )
                        for w in wire_segs
                    )
                    if wire_passes_center:
                        continue
                    # A clean AC/DC voltage source has either sine arcs or sparse +/- strokes, not dense clutter
                    if len(core_segs) > 4:
                        continue
                    if not interior_arcs and circ.fill_ratio > 0.22:
                        continue

                comp_type = "current" if (has_axial_shaft and has_arrow_head and not has_plus) else "voltage"
                rot = "R270" if is_horiz else "R0"
                conf = 0.90 if explicit_source_mark else 0.84

                el = DetectedElement(
                    id="",
                    comp_type=comp_type,
                    bbox=bbox,
                    cx=circ.cx,
                    cy=circ.cy,
                    rotation=rot,
                    confidence=conf,
                    ports=ports,
                    vector_evidence={
                        "circle_id": circ.id,
                        "circle_radius": round(r, 2),
                        "axis": axis_orient,
                        "has_plus_mark": has_plus,
                        "has_current_arrow": bool(has_axial_shaft and has_arrow_head),
                    },
                )
                results.append(el)
                used_circle_ids.add(circ.id)
                for s in interior_sym_segs:
                    used_seg_ids.add(s.id)
                _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=4.0)
                for w_in in wire_segs:
                    if (
                        _seg_len(w_in) <= 2.2 * r
                        and _point_in_bbox(w_in.x1, w_in.y1, bbox, pad=3.0)
                        and _point_in_bbox(w_in.x2, w_in.y2, bbox, pad=3.0)
                    ):
                        used_seg_ids.add(w_in.id)
                for t in interior_tris:
                    used_tri_ids.add(t.id)

    return results


# ---------------------------------------------------------------------------
# Stage 2C: Diodes & Zeners (diode, zener)
# ---------------------------------------------------------------------------


def _detect_zener_wings_on_bar(
    bar: VecSegment,
    bar_src_ids: Set[int],
    sym_segs: Sequence[VecSegment],
    used_seg_ids: Set[int],
    base_mid: Tuple[float, float],
    base_len: float,
    tri_span: float,
) -> List[VecSegment]:
    """
    Find bent Zener cathode wings attached near both endpoints of `bar`.
    Requires genuine wings projecting to OPPOSITE sides of the cathode bar line
    so thick straight cathode bar end-caps never trigger false Zeners.
    """
    bar_ang = _seg_angle_deg(bar)
    bar_len = _seg_len(bar)
    if bar_len < 6.0:
        return []
    end_a = (bar.x1, bar.y1)
    end_b = (bar.x2, bar.y2)
    bvx = (end_b[0] - end_a[0]) / bar_len
    bvy = (end_b[1] - end_a[1]) / bar_len
    # Unit normal to cathode bar
    bnx, bny = -bvy, bvx
    end_tol = max(5.0, 0.34 * bar_len)
    min_wing_len = max(3.5, 0.18 * bar_len)
    min_perp_proj = max(2.2, 0.12 * bar_len)

    wings_a: List[Tuple[VecSegment, float]] = []
    wings_b: List[Tuple[VecSegment, float]] = []
    for s in sym_segs:
        if s.id in used_seg_ids or s.id in bar_src_ids:
            continue
        sl = _seg_len(s)
        if not (min_wing_len <= sl <= max(18.0, 0.90 * bar_len)):
            continue
        adiff = _angle_diff(_seg_angle_deg(s), bar_ang)
        if adiff < 22.0:
            continue
        # Reject the diode triangle's own sloped edges reaching back to base_mid
        if (
            min(
                math.hypot(s.x1 - base_mid[0], s.y1 - base_mid[1]),
                math.hypot(s.x2 - base_mid[0], s.y2 - base_mid[1]),
            )
            <= max(4.5, 0.52 * base_len)
            and sl > 0.72 * tri_span
        ):
            continue
        d_a1 = math.hypot(s.x1 - end_a[0], s.y1 - end_a[1])
        d_a2 = math.hypot(s.x2 - end_a[0], s.y2 - end_a[1])
        da = min(d_a1, d_a2)
        d_b1 = math.hypot(s.x1 - end_b[0], s.y1 - end_b[1])
        d_b2 = math.hypot(s.x2 - end_b[0], s.y2 - end_b[1])
        db = min(d_b1, d_b2)
        if da <= end_tol and da < db:
            far_pt = (s.x2, s.y2) if d_a1 <= d_a2 else (s.x1, s.y1)
            perp_sign = (far_pt[0] - end_a[0]) * bnx + (far_pt[1] - end_a[1]) * bny
            if abs(perp_sign) >= min_perp_proj:
                wings_a.append((s, perp_sign))
        elif db <= end_tol and db < da:
            far_pt = (s.x2, s.y2) if d_b1 <= d_b2 else (s.x1, s.y1)
            perp_sign = (far_pt[0] - end_b[0]) * bnx + (far_pt[1] - end_b[1]) * bny
            if abs(perp_sign) >= min_perp_proj:
                wings_b.append((s, perp_sign))

    # Match one wing on each end projecting to OPPOSITE sides of the cathode bar!
    for wa, pa in wings_a:
        for wb, pb in wings_b:
            if pa * pb < 0.0:
                return [wa, wb]
    return []


def _detect_diodes_and_zeners(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_tri_ids: Set[int],
    used_seg_ids: Set[int],
    used_poly_ids: Set[int],
    res_bboxes: Sequence[BBox] = (),
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    # Build merged split orthogonal bars so cathode bars cut by the axial wire are found intact
    merged_bars = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=12.0)

    # --- Path 1: Vectorized VecTriangle diodes & Zeners ---
    for tri in sorted(vg.triangles, key=lambda t: t.area, reverse=True):
        if tri.id in used_tri_ids:
            continue
        if tri.area < 35.0 or tri.area >= 430.0:
            continue

        tbbox = _tri_bbox(tri)
        if _is_excluded_bbox(tbbox, exclude_bboxes):
            continue
        if any(_bbox_overlap_metrics(tbbox, rb)[2] >= 0.35 for rb in res_bboxes):
            continue

        apex, base_mid, base_len, apex_dir = _tri_apex_and_base(tri)
        tri_axis = "H" if apex_dir in ("L", "R") else "V"
        bar_needed_orient = "V" if tri_axis == "H" else "H"
        tri_span = max(float(tbbox[2]), float(tbbox[3]), 8.0)

        # Search for perpendicular cathode bar near triangle apex (merged split bars + raw sym_segs)
        best_bar: Optional[VecSegment] = None
        best_bar_src: List[int] = []
        best_bar_dist = 1e9
        bar_candidates: List[Tuple[VecSegment, List[int]]] = list(merged_bars)
        seen_bar_ids = {s.id for s, _ in bar_candidates}
        for s in sym_segs:
            if s.id not in used_seg_ids and s.id not in seen_bar_ids:
                bar_candidates.append((s, [s.id]))

        for s, src_ids in bar_candidates:
            if any(sid in used_seg_ids for sid in src_ids):
                continue
            if _seg_orient(s, tol_deg=16.0) != bar_needed_orient:
                continue
            sl = _seg_len(s)
            min_bar = max(5.5, 0.45 * base_len)
            max_bar = max(28.0, 2.5 * base_len)
            if not (min_bar <= sl <= max_bar):
                continue

            # Reject the triangle's own flat base edge!
            d_base = math.hypot(s.mx - base_mid[0], s.my - base_mid[1])
            d_apex_seg = _point_to_seg_dist(apex[0], apex[1], s.x1, s.y1, s.x2, s.y2)
            if d_base < d_apex_seg and d_base <= 4.5:
                continue

            # Bar must lie on the apex side of the triangle centroid
            if apex_dir == "R" and s.mx < tri.cx:
                continue
            if apex_dir == "L" and s.mx > tri.cx:
                continue
            if apex_dir == "D" and s.my < tri.cy:
                continue
            if apex_dir == "U" and s.my > tri.cy:
                continue

            # Center alignment along perpendicular axis
            if tri_axis == "H" and abs(s.my - apex[1]) > max(8.0, 0.65 * base_len):
                continue
            if tri_axis == "V" and abs(s.mx - apex[0]) > max(8.0, 0.65 * base_len):
                continue

            if d_apex_seg <= max(10.0, 0.55 * tri_span) and d_apex_seg < best_bar_dist:
                best_bar_dist = d_apex_seg
                best_bar = s
                best_bar_src = list(src_ids)

        # Reject barless potentiometer wiper arrowheads pointing directly into a zig-zag resistor!
        if best_bar is None:
            if any(_point_in_bbox(apex[0], apex[1], rb, pad=16.0) for rb in res_bboxes):
                continue
            near_res_diags = sum(
                1
                for s in sym_segs
                if s.id not in used_seg_ids
                and _seg_orient(s, tol_deg=14.0) == "D"
                and not _point_in_bbox(s.mx, s.my, tbbox, pad=1.0)
                and _point_to_seg_dist(apex[0], apex[1], s.x1, s.y1, s.x2, s.y2) <= 12.0
            )
            if near_res_diags >= 2:
                continue

        # Check axial wire ports on combined bbox
        combined_bbox = _union_bboxes([tbbox, best_bar.bbox]) if best_bar is not None else tbbox
        ext_wires = [w for w in wire_segs if w.id not in set(best_bar_src)]
        ports = find_ports_for_bbox(combined_bbox, ext_wires, margin=12)
        sides = {p["side"] for p in ports}
        has_axial_ports = ("L" in sides and "R" in sides) if tri_axis == "H" else ("T" in sides and "B" in sides)

        # Require both axial ports (cleanly distinguishes downward diode from 1-port downward triangle ground!)
        if not has_axial_ports or len(ports) > 3:
            continue
        if best_bar is None and (len(ports) != 2 or tri.area < 90.0):
            continue

        # Check for Zener bent wings at the ends of the cathode bar
        is_zener = False
        wing_segs: List[VecSegment] = []
        zener_poly_id: Optional[int] = None

        if best_bar is not None:
            wing_segs = _detect_zener_wings_on_bar(
                best_bar,
                set(best_bar_src),
                sym_segs,
                used_seg_ids,
                base_mid,
                base_len,
                tri_span,
            )
            if wing_segs:
                is_zener = True
                combined_bbox = _union_bboxes([combined_bbox, wing_segs[0].bbox, wing_segs[1].bbox])

        # Also check Z-shaped polyline passing through apex (in case bar + wings are one polyline)
        if not is_zener:
            for poly in vg.polylines:
                if poly.id in used_poly_ids or poly.closed or len(poly.points) < 4:
                    continue
                if _bbox_overlap_metrics(poly.bbox, combined_bbox)[0] <= 0 and not _point_in_bbox(
                    apex[0], apex[1], poly.bbox, pad=8.0
                ):
                    continue
                pts = poly.points
                for k in range(len(pts) - 3):
                    p0, p1, p2, p3 = pts[k], pts[k + 1], pts[k + 2], pts[k + 3]
                    mid_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    w1_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    w2_len = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
                    if not (max(5.5, 0.45 * base_len) <= mid_len <= max(26.0, 2.4 * base_len)):
                        continue
                    if not (2.5 <= w1_len <= 0.9 * mid_len and 2.5 <= w2_len <= 0.9 * mid_len):
                        continue
                    mid_ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
                    needed_ang = 90.0 if bar_needed_orient == "V" else 0.0
                    if _angle_diff(mid_ang, needed_ang) > 16.0:
                        continue
                    if _point_to_seg_dist(apex[0], apex[1], p1[0], p1[1], p2[0], p2[1]) > max(10.0, 0.55 * tri_span):
                        continue
                    c1 = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
                    c2 = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
                    if c1 * c2 < 0:
                        is_zener = True
                        zener_poly_id = poly.id
                        combined_bbox = _union_bboxes([combined_bbox, poly.bbox])
                        break
                if is_zener:
                    break

        comp_type = "zener" if is_zener else "diode"
        if comp_type == "diode":
            rot_map = {"D": "R0", "L": "R90", "U": "R180", "R": "R270"}
        else:
            rot_map = {"U": "R0", "R": "R90", "D": "R180", "L": "R270"}
        rot = rot_map.get(apex_dir, "R0")
        conf = 0.93 if is_zener else (0.90 if best_bar is not None else 0.79)

        el = DetectedElement(
            id="",
            comp_type=comp_type,
            bbox=combined_bbox,
            cx=combined_bbox[0] + 0.5 * combined_bbox[2],
            cy=combined_bbox[1] + 0.5 * combined_bbox[3],
            rotation=rot,
            confidence=conf,
            ports=ports,
            vector_evidence={
                "triangle_id": tri.id,
                "area": round(tri.area, 1),
                "apex_dir": apex_dir,
                "has_cathode_bar": best_bar is not None,
                "cathode_bar_id": best_bar.id if best_bar is not None else None,
                "zener_wings": len(wing_segs) if wing_segs else (2 if zener_poly_id is not None else 0),
            },
        )
        results.append(el)
        used_tri_ids.add(tri.id)
        used_seg_ids.update(best_bar_src)
        for ws in wing_segs:
            used_seg_ids.add(ws.id)
        if zener_poly_id is not None:
            used_poly_ids.add(zener_poly_id)
        _consume_segments_inside(combined_bbox, sym_segs, used_seg_ids, pad=3.0)

    # --- Path 2: Segment-based solid-triangle Diode & Zener detector ---
    # Recovers solid filled diodes/Zeners when the thick cathode bar fuses to the triangle apex
    # (preventing a clean 3-vertex VecTriangle contour, while LSD preserves the 2 sloped sides + cathode bar).
    fresh_bars = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=11.0)
    avail_diags = [
        s
        for s in sym_segs
        if s.id not in used_seg_ids
        and _seg_orient(s, tol_deg=14.0) == "D"
        and 7.5 <= _seg_len(s) <= 30.0
    ]
    used_wedge_ids: Set[int] = set()

    for axis in ("V", "H"):
        bar_ori = "H" if axis == "V" else "V"
        axis_bars = [
            (b, src)
            for b, src in fresh_bars
            if not any(sid in used_seg_ids for sid in src)
            and _seg_orient(b, tol_deg=11.0) == bar_ori
            and 11.0 <= _seg_len(b) <= 44.0
        ]
        # Candidate sloped triangle edges for this diode axis
        if axis == "V":
            pos_sides = [s for s in avail_diags if 30.0 <= _seg_angle_deg(s) <= 74.0]
            neg_sides = [s for s in avail_diags if 106.0 <= _seg_angle_deg(s) <= 150.0]
        else:
            pos_sides = [s for s in avail_diags if 16.0 <= _seg_angle_deg(s) <= 60.0]
            neg_sides = [s for s in avail_diags if 120.0 <= _seg_angle_deg(s) <= 164.0]

        for d1 in pos_sides:
            if d1.id in used_seg_ids or d1.id in used_wedge_ids:
                continue
            l1 = _seg_len(d1)
            a1 = _seg_angle_deg(d1)
            for d2 in neg_sides:
                if d2.id in used_seg_ids or d2.id in used_wedge_ids or d2.id == d1.id:
                    continue
                l2 = _seg_len(d2)
                if min(l1, l2) / max(l1, l2) < 0.50:
                    continue
                a2 = _seg_angle_deg(d2)
                # Sloped edges of an isosceles triangle are mirror-symmetric across the axis (a1 + a2 ~ 180°)
                if abs((a1 + a2) - 180.0) > 28.0:
                    continue
                if math.hypot(d1.mx - d2.mx, d1.my - d2.my) > 36.0:
                    continue

                # Determine narrow (apex) end vs wide (base) end along diode axis
                if axis == "V":
                    p1_lo, p1_hi = ((d1.x1, d1.y1), (d1.x2, d1.y2)) if d1.y1 <= d1.y2 else ((d1.x2, d1.y2), (d1.x1, d1.y1))
                    p2_lo, p2_hi = ((d2.x1, d2.y1), (d2.x2, d2.y2)) if d2.y1 <= d2.y2 else ((d2.x2, d2.y2), (d2.x1, d2.y1))
                    if abs(p1_lo[1] - p2_lo[1]) > 9.0 or abs(p1_hi[1] - p2_hi[1]) > 9.0:
                        continue
                    w_top = abs(p1_lo[0] - p2_lo[0])
                    w_bot = abs(p1_hi[0] - p2_hi[0])
                    if w_bot < w_top:
                        apex_dir = "D"
                        narrow_w, wide_w = w_bot, w_top
                        apex_pt = (0.5 * (p1_hi[0] + p2_hi[0]), 0.5 * (p1_hi[1] + p2_hi[1]))
                        base_mid = (0.5 * (p1_lo[0] + p2_lo[0]), 0.5 * (p1_lo[1] + p2_lo[1]))
                    else:
                        apex_dir = "U"
                        narrow_w, wide_w = w_top, w_bot
                        apex_pt = (0.5 * (p1_lo[0] + p2_lo[0]), 0.5 * (p1_lo[1] + p2_lo[1]))
                        base_mid = (0.5 * (p1_hi[0] + p2_hi[0]), 0.5 * (p1_hi[1] + p2_hi[1]))
                else:
                    p1_lo, p1_hi = ((d1.x1, d1.y1), (d1.x2, d1.y2)) if d1.x1 <= d1.x2 else ((d1.x2, d1.y2), (d1.x1, d1.y1))
                    p2_lo, p2_hi = ((d2.x1, d2.y1), (d2.x2, d2.y2)) if d2.x1 <= d2.x2 else ((d2.x2, d2.y2), (d2.x1, d2.y1))
                    if abs(p1_lo[0] - p2_lo[0]) > 9.0 or abs(p1_hi[0] - p2_hi[0]) > 9.0:
                        continue
                    w_left = abs(p1_lo[1] - p2_lo[1])
                    w_right = abs(p1_hi[1] - p2_hi[1])
                    if w_right < w_left:
                        apex_dir = "R"
                        narrow_w, wide_w = w_right, w_left
                        apex_pt = (0.5 * (p1_hi[0] + p2_hi[0]), 0.5 * (p1_hi[1] + p2_hi[1]))
                        base_mid = (0.5 * (p1_lo[0] + p2_lo[0]), 0.5 * (p1_lo[1] + p2_lo[1]))
                    else:
                        apex_dir = "L"
                        narrow_w, wide_w = w_left, w_right
                        apex_pt = (0.5 * (p1_lo[0] + p2_lo[0]), 0.5 * (p1_lo[1] + p2_lo[1]))
                        base_mid = (0.5 * (p1_hi[0] + p2_hi[0]), 0.5 * (p1_hi[1] + p2_hi[1]))

                # Must clearly converge toward apex and widen toward base
                if narrow_w > 15.0 or not (10.0 <= wide_w <= 38.0) or wide_w < max(narrow_w + 5.0, 1.35 * max(1.0, narrow_w)):
                    continue

                w_bbox = _union_bboxes([d1.bbox, d2.bbox])
                if _is_excluded_bbox(w_bbox, exclude_bboxes):
                    continue
                if any(_bbox_overlap_metrics(w_bbox, rb)[2] >= 0.30 for rb in res_bboxes):
                    continue
                if any(_bbox_overlap_metrics(w_bbox, r.bbox)[1] >= 0.25 for r in results):
                    continue

                # Must have a perpendicular cathode bar right at the converging apex end!
                best_cbar: Optional[VecSegment] = None
                best_cbar_src: List[int] = []
                best_cd = 1e9
                for b, src in axis_bars:
                    if any(sid in used_seg_ids for sid in src):
                        continue
                    bl = _seg_len(b)
                    if not (max(10.0, 0.55 * wide_w) <= bl <= max(32.0, 1.9 * wide_w)):
                        continue
                    # Bar must sit on the apex side (not at base_mid)
                    d_ap = _point_to_seg_dist(apex_pt[0], apex_pt[1], b.x1, b.y1, b.x2, b.y2)
                    d_bm = _point_to_seg_dist(base_mid[0], base_mid[1], b.x1, b.y1, b.x2, b.y2)
                    if d_ap > 11.5 or d_ap >= d_bm:
                        continue
                    # Center alignment with apex
                    if axis == "V" and abs(b.mx - apex_pt[0]) > max(9.0, 0.50 * wide_w):
                        continue
                    if axis == "H" and abs(b.my - apex_pt[1]) > max(9.0, 0.50 * wide_w):
                        continue
                    if d_ap < best_cd:
                        best_cd = d_ap
                        best_cbar = b
                        best_cbar_src = list(src)

                if best_cbar is None:
                    continue

                # Check optional flat base bar at wide end for full bbox
                base_bar_src: List[int] = []
                full_boxes = [w_bbox, best_cbar.bbox]
                for b, src in axis_bars:
                    if any(sid in used_seg_ids for sid in src) or b.id == best_cbar.id:
                        continue
                    d_bm = _point_to_seg_dist(base_mid[0], base_mid[1], b.x1, b.y1, b.x2, b.y2)
                    if d_bm <= 6.0 and 0.55 * wide_w <= _seg_len(b) <= 1.8 * wide_w:
                        full_boxes.append(b.bbox)
                        base_bar_src.extend(src)
                        break

                combined_bbox = _union_bboxes(full_boxes)
                src_all = {d1.id, d2.id} | set(best_cbar_src) | set(base_bar_src)
                ext_wires = [w for w in wire_segs if w.id not in src_all]
                ports = find_ports_for_bbox(combined_bbox, ext_wires, margin=13)
                if not _has_two_axial_ports(ports, axis):
                    ports = _find_ports_with_stubs(combined_bbox, ext_wires, sym_segs, src_all, margin=14)
                if not _has_two_axial_ports(ports, axis) or len(ports) > 4:
                    continue

                # Check Zener wings on the cathode bar
                tri_span = max(float(combined_bbox[2]), float(combined_bbox[3]), 12.0)
                wing_segs = _detect_zener_wings_on_bar(
                    best_cbar,
                    src_all,
                    sym_segs,
                    used_seg_ids,
                    base_mid,
                    wide_w,
                    tri_span,
                )
                is_zener = bool(wing_segs)
                if wing_segs:
                    combined_bbox = _union_bboxes([combined_bbox, wing_segs[0].bbox, wing_segs[1].bbox])

                comp_type = "zener" if is_zener else "diode"
                if comp_type == "diode":
                    rot_map = {"D": "R0", "L": "R90", "U": "R180", "R": "R270"}
                else:
                    rot_map = {"U": "R0", "R": "R90", "D": "R180", "L": "R270"}
                rot = rot_map.get(apex_dir, "R0")
                conf = 0.92 if is_zener else 0.89

                el = DetectedElement(
                    id="",
                    comp_type=comp_type,
                    bbox=combined_bbox,
                    cx=combined_bbox[0] + 0.5 * combined_bbox[2],
                    cy=combined_bbox[1] + 0.5 * combined_bbox[3],
                    rotation=rot,
                    confidence=conf,
                    ports=ports,
                    vector_evidence={
                        "style": "segment_wedge",
                        "wedge_seg_ids": [d1.id, d2.id],
                        "apex_dir": apex_dir,
                        "has_cathode_bar": True,
                        "cathode_bar_id": best_cbar.id,
                        "zener_wings": len(wing_segs),
                    },
                )
                results.append(el)
                used_wedge_ids.add(d1.id)
                used_wedge_ids.add(d2.id)
                used_seg_ids.update(src_all)
                for ws in wing_segs:
                    used_seg_ids.add(ws.id)
                _consume_segments_inside(combined_bbox, sym_segs, used_seg_ids, pad=3.0)
                break

    return results


# ---------------------------------------------------------------------------
# Stage 2D: Uncircled Transistors (BJT / JFET / MOSFET)
# ---------------------------------------------------------------------------


def _find_perpendicular_base_lead(
    bar: VecSegment,
    wire_segs: Sequence[VecSegment],
    sym_segs: Sequence[VecSegment],
    used_seg_ids: Set[int],
) -> Optional[Tuple[str, VecSegment]]:
    """
    Check for a perpendicular base/gate lead touching near the center of `bar`
    from one side only (not crossing straight through both sides).
    Returns (base_side: 'L'|'R'|'T'|'B', lead_seg) or None.
    """
    bar_orient = _seg_orient(bar)
    bar_len = _seg_len(bar)
    lead_needed_orient = "H" if bar_orient == "V" else "V"
    center_tol = max(6.0, 0.42 * bar_len)
    touch_tol = max(8.0, 0.30 * bar_len)

    # Search wire_segments first, then unconsumed symbol_segments of length >= 7
    bx = bar.mx
    by = bar.my
    max_touch = max(touch_tol, 9.0)

    for is_sym, pool in ((False, wire_segs), (True, sym_segs)):
        for w in pool:
            if is_sym and (w.id in used_seg_ids or w.id == bar.id):
                continue
            if bar_orient == "V":
                wy = w.my
                if abs(wy - by) > center_tol:
                    continue
                sx0, sx1 = (w.x1, w.x2) if w.x1 <= w.x2 else (w.x2, w.x1)
                if sx0 > bx + max_touch or sx1 < bx - max_touch:
                    continue
                if is_sym and _seg_len(w) < 7.0:
                    continue
                if _seg_orient(w) != lead_needed_orient:
                    continue
                # Reject a continuous wire crossing far past BOTH sides of the bar
                if sx0 < bx - 10.0 and sx1 > bx + 10.0:
                    continue
                if sx0 < bx - 5.0 and abs(sx1 - bx) <= max_touch:
                    return ("L", w)
                if sx1 > bx + 5.0 and abs(sx0 - bx) <= max_touch:
                    return ("R", w)
            else:
                wx = w.mx
                if abs(wx - bx) > center_tol:
                    continue
                sy0, sy1 = (w.y1, w.y2) if w.y1 <= w.y2 else (w.y2, w.y1)
                if sy0 > by + max_touch or sy1 < by - max_touch:
                    continue
                if is_sym and _seg_len(w) < 7.0:
                    continue
                if _seg_orient(w) != lead_needed_orient:
                    continue
                if sy0 < by - 10.0 and sy1 > by + 10.0:
                    continue
                if sy0 < by - 5.0 and abs(sy1 - by) <= max_touch:
                    return ("T", w)
                if sy1 > by + 5.0 and abs(sy0 - by) <= max_touch:
                    return ("B", w)

    return None


def _is_isolated_finite_bar(w: VecSegment, wire_segs: Sequence[VecSegment]) -> bool:
    """
    True if a short H/V wire_segment (14..46px) does not continue collinearly into
    another wire at either endpoint (characteristic of an uncircled BJT base bar
    that slightly exceeded min_wire_length, e.g. 24px in ESP schematics).
    """
    ori = _seg_orient(w, tol_deg=10.0)
    if ori not in ("V", "H"):
        return False
    wl = _seg_len(w)
    if not (14.0 <= wl <= 46.0):
        return False
    for other in wire_segs:
        if other.id == w.id or _seg_orient(other, tol_deg=10.0) != ori:
            continue
        if ori == "V":
            if abs(other.mx - w.mx) > 4.0:
                continue
            wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
            oy0, oy1 = min(other.y1, other.y2), max(other.y1, other.y2)
            if min(abs(oy1 - wy0), abs(oy0 - wy1)) <= 6.0:
                return False
        else:
            if abs(other.my - w.my) > 4.0:
                continue
            wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
            ox0, ox1 = min(other.x1, other.x2), max(other.x1, other.x2)
            if min(abs(ox1 - wx0), abs(ox0 - wx1)) <= 6.0:
                return False
    return True


def _find_ports_with_stubs(
    bbox: BBox,
    wire_segs: Sequence[VecSegment],
    sym_segs: Sequence[VecSegment],
    exclude_ids: Set[int],
    margin: int = 12,
) -> List[Dict[str, Any]]:
    """
    Find external wire ports plus short orthogonal connecting symbol stubs (>= 6px)
    that bridge closely-spaced series components when the stub was shorter than min_wire_length.
    """
    ext_wires = [w for w in wire_segs if w.id not in exclude_ids]
    ports = find_ports_for_bbox(bbox, ext_wires, margin=margin)
    if len(ports) >= 2:
        return ports
    stub_cands = [
        s
        for s in sym_segs
        if s.id not in exclude_ids
        and _seg_orient(s, tol_deg=12.0) in ("H", "V")
        and _seg_len(s) >= 6.0
    ]
    if not stub_cands:
        return ports
    stub_ports = find_ports_for_bbox(bbox, stub_cands, margin=max(8, margin - 2))
    combined = list(ports)
    for sp in stub_ports:
        if all(
            not (u["side"] == sp["side"] and math.hypot(u["x"] - sp["x"], u["y"] - sp["y"]) < 6.0)
            for u in combined
        ):
            combined.append(sp)
    return combined


def _detect_uncircled_transistors(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
    used_tri_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    # Candidate base bars from:
    #  1. Unconsumed symbol_segments (12..50px)
    #  2. Collinear split base-bar halves (e.g. 7px+8px split by perpendicular base wire -> 22px!)
    #  3. Isolated finite wire_segments (14..46px, e.g. 24px ESP BJT bars)
    merged_bars: List[Tuple[VecSegment, List[int]]] = []
    short_hv_syms = [
        s
        for s in sym_segs
        if s.id not in used_seg_ids
        and _seg_orient(s, tol_deg=12.0) in ("V", "H")
        and 4.5 <= _seg_len(s) <= 28.0
    ]
    used_half_ids: Set[int] = set()
    next_bar_vid = -30000
    for ori in ("V", "H"):
        grp = [s for s in short_hv_syms if _seg_orient(s, tol_deg=12.0) == ori]
        perp_ori = "H" if ori == "V" else "V"
        perp_wires = [w for w in wire_segs if (w.orient if w.orient in ("H", "V") else _seg_orient(w)) == perp_ori]
        for i in range(len(grp)):
            a = grp[i]
            if a.id in used_half_ids:
                continue
            for j in range(i + 1, len(grp)):
                b = grp[j]
                if b.id in used_half_ids:
                    continue
                if ori == "V":
                    if abs(b.mx - a.mx) > 3.5:
                        continue
                    a0, a1 = min(a.y1, a.y2), max(a.y1, a.y2)
                    b0, b1 = min(b.y1, b.y2), max(b.y1, b.y2)
                    gap = max(b0 - a1, a0 - b1)
                    total_len = max(a1, b1) - min(a0, b0)
                    pos = 0.5 * (a.mx + b.mx)
                    glo, ghi = min(a1, b1), max(a0, b0)
                else:
                    if abs(b.my - a.my) > 3.5:
                        continue
                    a0, a1 = min(a.x1, a.x2), max(a.x1, a.x2)
                    b0, b1 = min(b.x1, b.x2), max(b.x1, b.x2)
                    gap = max(b0 - a1, a0 - b1)
                    total_len = max(a1, b1) - min(a0, b0)
                    pos = 0.5 * (a.my + b.my)
                    glo, ghi = min(a1, b1), max(a0, b0)
                if not (1.0 <= gap <= 14.0) or not (14.0 <= total_len <= 48.0):
                    continue
                # Confirm a perpendicular wire terminates near the gap (base lead!)
                hit = False
                for w in perp_wires:
                    if ori == "V":
                        wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
                        if (glo - 4.0) <= w.my <= (ghi + 4.0) and (
                            abs(wx1 - pos) <= 10.0 or abs(wx0 - pos) <= 10.0
                        ):
                            hit = True
                            break
                    else:
                        wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                        if (glo - 4.0) <= w.mx <= (ghi + 4.0) and (
                            abs(wy1 - pos) <= 10.0 or abs(wy0 - pos) <= 10.0
                        ):
                            hit = True
                            break
                if hit:
                    used_half_ids.add(a.id)
                    used_half_ids.add(b.id)
                    if ori == "V":
                        p0, p1 = min(a.y1, a.y2, b.y1, b.y2), max(a.y1, a.y2, b.y1, b.y2)
                        vbar = VecSegment(next_bar_vid, pos, p0, pos, p1, p1 - p0, 90.0, a.width, "V", "symbol")
                    else:
                        p0, p1 = min(a.x1, a.x2, b.x1, b.x2), max(a.x1, a.x2, b.x1, b.x2)
                        vbar = VecSegment(next_bar_vid, p0, pos, p1, pos, p1 - p0, 0.0, a.width, "H", "symbol")
                    next_bar_vid -= 1
                    merged_bars.append((vbar, [a.id, b.id]))
                    break

    sym_bars = [
        (s, [s.id])
        for s in sym_segs
        if s.id not in used_seg_ids
        and s.id not in used_half_ids
        and _seg_orient(s, tol_deg=12.0) in ("V", "H")
        and 12.0 <= _seg_len(s) <= 50.0
    ]
    wire_bars = [
        (w, [w.id])
        for w in wire_segs
        if w.id not in used_seg_ids and _is_isolated_finite_bar(w, wire_segs)
    ]
    cand_bar_entries = merged_bars + sym_bars + wire_bars
    wire_bar_ids = {w.id for w, _ in wire_bars}

    # Pre-synthesize diagonal segments from tiny 2-vertex diagonal polylines (catches short BJT legs)
    poly_diag_segs: List[VecSegment] = []
    for poly in vg.polylines:
        if poly.closed or len(poly.points) != 2:
            continue
        (x1, y1), (x2, y2) = poly.points
        plen = math.hypot(x2 - x1, y2 - y1)
        if not (4.0 <= plen <= 35.0):
            continue
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
        if _angle_diff(ang, 0.0) <= 14.0 or _angle_diff(ang, 90.0) <= 14.0:
            continue
        poly_diag_segs.append(
            VecSegment(
                id=-10000 - poly.id,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                length=plen,
                angle_deg=ang,
                orient="D",
                role="symbol",
            )
        )

    for bar, bar_src_ids in sorted(cand_bar_entries, key=lambda it: _seg_len(it[0]), reverse=True):
        if any(sid in used_seg_ids for sid in bar_src_ids):
            continue
        if _is_excluded_point(bar.mx, bar.my, exclude_bboxes):
            continue

        ext_wires = [w for w in wire_segs if w.id not in bar_src_ids]
        lead_info = _find_perpendicular_base_lead(bar, ext_wires, sym_segs, used_seg_ids | set(bar_src_ids))
        if lead_info is None:
            continue
        base_side, lead_seg = lead_info

        bar_orient = _seg_orient(bar)
        bar_len = _seg_len(bar)
        # Opposite side sign in bar's perpendicular frame
        if bar_orient == "V":
            opp_sign = 1 if base_side == "L" else -1
        else:
            opp_sign = 1 if base_side == "T" else -1

        nearby_segs = [
            s
            for s in sym_segs
            if s.id not in used_seg_ids
            and s.id not in bar_src_ids
            and math.hypot(s.mx - bar.mx, s.my - bar.my) <= max(45.0, 2.2 * bar_len)
        ]
        # Add synthetic diagonal polyline legs that aren't duplicates of existing sym_segs
        for ps in poly_diag_segs:
            if math.hypot(ps.mx - bar.mx, ps.my - bar.my) > max(38.0, 1.8 * bar_len):
                continue
            if not any(math.hypot(ps.mx - s.mx, ps.my - s.my) <= 3.5 for s in nearby_segs):
                nearby_segs.append(ps)

        analysis = _analyze_transistor_legs_for_bar(
            bar,
            nearby_segs,
            attach_tol=max(7.5, 0.34 * bar_len),
            min_out_proj=4.5,
            required_opp_sign=opp_sign,
        )

        # Case A: Uncircled BJT (2 symmetric angled diagonal legs on opposite side of base bar)
        if len(analysis["diag_legs"]) >= 2:
            legs = analysis["diag_legs"]
            bbox = _union_bboxes([bar.bbox, legs[0].bbox, legs[1].bbox])
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue

            # Require genuine outward leg projection (reject skinny wire/text/cap artifacts)
            perp_span = float(bbox[2] if bar_orient == "V" else bbox[3])
            if perp_span < max(9.0, 0.44 * bar_len):
                continue
            # Require mirror-symmetric opposite-slope diagonal legs across bar perpendicular
            la1 = _seg_angle_deg(legs[0])
            la2 = _seg_angle_deg(legs[1])
            if abs((la1 + la2) - 180.0) > 34.0:
                continue

            exclude_self = set(bar_src_ids) | {legs[0].id, legs[1].id}
            ports = find_ports_for_bbox(bbox, ext_wires, margin=13)
            ports_ext = _find_ports_with_stubs(bbox, ext_wires, sym_segs, exclude_self, margin=13)
            use_ports = ports if len(ports) >= 2 else ports_ext
            use_sides = {p["side"] for p in use_ports}

            # Enforce genuine 3-terminal BJT port topology (reject 1-side, 2-opposite-axial, & >4 bus clutter!)
            if len(use_ports) < 2 or len(use_ports) > 4 or len(use_sides) < 2:
                continue
            if base_side not in use_sides:
                continue
            perp_sides = ("T", "B") if bar_orient == "V" else ("L", "R")
            perp_hit = [ps for ps in perp_sides if ps in use_sides]
            if not perp_hit:
                continue
            # For wire-origin base bars (more prone to wire-junction false positives), require full 3-terminal T/B or L/R
            if bar.id in wire_bar_ids and not vg.is_dense_sheet:
                if len(perp_hit) < 2 or len(use_ports) != 3 or perp_span < max(10.0, 0.48 * bar_len):
                    continue

            opp_vec = (float(opp_sign), 0.0) if bar_orient == "V" else (0.0, float(opp_sign))
            nearby_tris = [
                t
                for t in vg.triangles
                if t.id not in used_tri_ids
                and _point_in_bbox(t.cx, t.cy, bbox, pad=6.0)
                and t.area <= 95.0
            ]
            comp_type, arrow_detected = _infer_bjt_polarity_from_arrow(
                bar,
                legs,
                opp_vec,
                nearby_segs,
                nearby_tris,
                {legs[0].id, legs[1].id},
            )
            if bar_orient == "V":
                rot = "R0" if base_side == "L" else "M0"
            else:
                rot = "R90" if base_side == "T" else "R270"
            conf = 0.91 if len(ports) >= 3 else (0.87 if len(use_ports) >= 2 else 0.82)

            el = DetectedElement(
                id="",
                comp_type=comp_type,
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=conf,
                ports=use_ports,
                vector_evidence={
                    "circled": False,
                    "transistor_family": "bjt",
                    "base_bar_id": bar_src_ids[0],
                    "base_bar_from_wire": bar.id in wire_bar_ids,
                    "base_bar_orient": bar_orient,
                    "base_bar_length": round(bar_len, 1),
                    "base_side": base_side,
                    "diagonal_leg_ids": [legs[0].id, legs[1].id],
                    "arrow_detected": arrow_detected,
                    "inferred_rotation": rot,
                    "port_count": len(use_ports),
                },
            )
            results.append(el)
            used_seg_ids.update(bar_src_ids)
            if legs[0].id >= 0:
                used_seg_ids.add(legs[0].id)
            if legs[1].id >= 0:
                used_seg_ids.add(legs[1].id)
            for t in nearby_tris:
                used_tri_ids.add(t.id)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
            continue

        # Case B: Uncircled JFET / MOSFET (2 orthogonal legs on opposite side + >=3 wire ports)
        if len(analysis["orth_legs"]) >= 2:
            legs = analysis["orth_legs"]
            parts = [bar.bbox, legs[0].bbox, legs[1].bbox] + [pb.bbox for pb in analysis["parallel_bars"]]
            bbox = _union_bboxes(parts)
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue

            perp_span = float(bbox[2] if bar_orient == "V" else bbox[3])
            if perp_span < max(10.0, 0.45 * bar_len):
                continue

            # Reject if this is actually an IEC resistor rectangle
            if any(_bbox_overlap_metrics(bbox, (r.x, r.y, r.w, r.h))[1] >= 0.65 for r in vg.rects):
                continue

            ports = find_ports_for_bbox(bbox, ext_wires, margin=13)
            if len(ports) < 3 or len(ports) > 4:
                continue
            p_sides = {p["side"] for p in ports}
            perp_sides = ("T", "B") if bar_orient == "V" else ("L", "R")
            if base_side not in p_sides or not all(ps in p_sides for ps in perp_sides):
                continue

            is_mosfet = bool(analysis["parallel_bars"])
            comp_type = "nmos" if is_mosfet else "njf"
            if bar_orient == "V":
                rot = "R0" if base_side == "L" else "M0"
            else:
                rot = "R90" if base_side == "T" else "R270"

            el = DetectedElement(
                id="",
                comp_type=comp_type,
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=0.87 if is_mosfet else 0.84,
                ports=ports,
                vector_evidence={
                    "circled": False,
                    "transistor_family": "mosfet" if is_mosfet else "jfet",
                    "base_bar_id": bar_src_ids[0],
                    "base_bar_orient": bar_orient,
                    "base_side": base_side,
                    "orthogonal_leg_ids": [legs[0].id, legs[1].id],
                    "has_double_gate_bar": is_mosfet,
                    "inferred_rotation": rot,
                    "port_count": len(ports),
                },
            )
            results.append(el)
            used_seg_ids.update(bar_src_ids)
            used_seg_ids.add(legs[0].id)
            used_seg_ids.add(legs[1].id)
            for pb in analysis["parallel_bars"]:
                used_seg_ids.add(pb.id)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)

    return results


# ---------------------------------------------------------------------------
# Stage 2E: Capacitors (cap) & Electrolytic Capacitors (polcap)
# ---------------------------------------------------------------------------


def _find_nearby_plus_cross(
    bbox: BBox,
    sym_segs: Sequence[VecSegment],
    used_seg_ids: Set[int],
    search_pad: float = 20.0,
) -> Optional[Tuple[VecSegment, VecSegment, Tuple[float, float]]]:
    """Find a small '+' cross (2 intersecting H/V segments 4..12px) near a capacitor bbox."""
    h_cands: List[VecSegment] = []
    v_cands: List[VecSegment] = []
    for s in sym_segs:
        if s.id in used_seg_ids:
            continue
        sl = _seg_len(s)
        if not (3.5 <= sl <= 14.0):
            continue
        if not _point_in_bbox(s.mx, s.my, bbox, pad=search_pad):
            continue
        ori = _seg_orient(s, tol_deg=15.0)
        if ori == "H":
            h_cands.append(s)
        elif ori == "V":
            v_cands.append(s)

    for hs in h_cands:
        hl = _seg_len(hs)
        for vs in v_cands:
            vl = _seg_len(vs)
            if min(hl, vl) / max(hl, vl) < 0.50:
                continue
            pt = _segments_intersect_near_mid(hs, vs)
            if pt is not None:
                return (hs, vs, pt)
    return None


def _has_two_axial_ports(ports: Sequence[Dict[str, Any]], lead_axis: str) -> bool:
    sides = {p["side"] for p in ports}
    if lead_axis == "H":
        return "L" in sides and "R" in sides
    return "T" in sides and "B" in sides


def _detect_polarized_special_capacitors(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
    used_rect_ids: Set[int],
    used_arc_ids: Set[int],
) -> List[DetectedElement]:
    """
    Detect:
      1. Curved-plate electrolytic capacitors (straight VecSegment + parallel VecArc)
      2. European hollow+solid electrolytic capacitors (thin hollow VecRect + parallel VecSegment/VecRect)
    """
    results: List[DetectedElement] = []

    stroke = max(1.0, float(vg.avg_stroke_width))

    # Pre-split H/V symbol segments once so per-arc lookup doesn't rescan all segments
    hv_syms: Dict[str, List[Tuple[VecSegment, float]]] = {"H": [], "V": []}
    for s in sym_segs:
        if s.id in used_seg_ids:
            continue
        sl = _seg_len(s)
        if not (7.0 <= sl <= 60.0):
            continue
        ori = _seg_orient(s, tol_deg=9.5)
        if ori in ("H", "V"):
            hv_syms[ori].append((s, sl))

    # --- 1. Curved-plate electrolytic (straight bar + parallel VecArc) ---
    min_arc_len = max(8.0, 3.2 * stroke)
    min_arc_gap = max(3.5, 1.5 * stroke)
    for arc in vg.arcs:
        if arc.id in used_arc_ids:
            continue
        abbox = _arc_bbox(arc)
        ax, ay, aw, ah = abbox
        if _is_excluded_bbox(abbox, exclude_bboxes):
            continue

        # Determine expected plate orientation from arc bulge_dir & shape
        if arc.bulge_dir in ("L", "R"):
            plate_orient = "V"
            lead_axis = "H"
            arc_len = float(ah)
            arc_thick = float(aw)
        elif arc.bulge_dir in ("U", "D"):
            plate_orient = "H"
            lead_axis = "V"
            arc_len = float(aw)
            arc_thick = float(ah)
        else:
            plate_orient = "V" if ah >= aw else "H"
            lead_axis = "H" if plate_orient == "V" else "V"
            arc_len = float(max(aw, ah))
            arc_thick = float(min(aw, ah))

        if not (min_arc_len <= arc_len <= 60.0):
            continue
        if arc_thick > max(18.0, 0.80 * arc_len):
            continue

        acx = ax + 0.5 * aw
        acy = ay + 0.5 * ah

        # Reject arcs belonging to a stacked multi-loop inductor/transformer coil!
        coil_neighbors = sum(
            1
            for a2 in vg.arcs
            if a2.id != arc.id
            and math.hypot(a2.cx - arc.cx, a2.cy - arc.cy) <= max(26.0, 2.2 * arc_len)
            and abs(a2.radius - arc.radius) <= max(4.5, 0.45 * arc.radius)
        )
        if coil_neighbors >= 2:
            continue

        best_seg: Optional[VecSegment] = None
        best_gap = 1e9
        for s, sl in hv_syms[plate_orient]:
            if s.id in used_seg_ids:
                continue
            if abs(s.mx - acx) > 70.0 or abs(s.my - acy) > 70.0:
                continue
            if min(sl, arc_len) / max(sl, arc_len) < 0.58:
                continue

            if plate_orient == "V":
                # Gap between straight vertical bar and curved arc along X
                gap = max(ax - s.mx, s.mx - (ax + aw))
                if gap < 0:
                    gap = min(abs(s.mx - ax), abs(s.mx - (ax + aw)))
                sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                ov = max(0.0, min(sy1, float(ay + ah)) - max(sy0, float(ay)))
            else:
                gap = max(ay - s.my, s.my - (ay + ah))
                if gap < 0:
                    gap = min(abs(s.my - ay), abs(s.my - (ay + ah)))
                sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
                ov = max(0.0, min(sx1, float(ax + aw)) - max(sx0, float(ax)))

            if not (min_arc_gap <= gap <= 24.0):
                continue
            if ov < 0.60 * min(sl, arc_len):
                continue

            if gap < best_gap:
                best_gap = gap
                best_seg = s

        if best_seg is None:
            continue

        bbox = _union_bboxes([abbox, best_seg.bbox])
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue
        ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
        if not _has_two_axial_ports(ports, lead_axis) or len(ports) > 3:
            continue

        plus_hit = _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids | {best_seg.id})
        rot = "R270" if lead_axis == "H" else "R0"
        el = DetectedElement(
            id="",
            comp_type="polcap",
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation=rot,
            confidence=0.94 if plus_hit else 0.91,
            ports=ports,
            vector_evidence={
                "style": "curved_plate",
                "plate_seg_id": best_seg.id,
                "arc_id": arc.id,
                "gap": round(best_gap, 1),
                "has_plus_mark": plus_hit is not None,
                "axis": lead_axis,
            },
        )
        results.append(el)
        used_seg_ids.add(best_seg.id)
        used_arc_ids.add(arc.id)
        if plus_hit is not None:
            used_seg_ids.add(plus_hit[0].id)
            used_seg_ids.add(plus_hit[1].id)

    # --- 2. European hollow+solid plate electrolytic (thin VecRect + parallel VecSegment or solid VecRect) ---
    for rect in vg.rects:
        if rect.id in used_rect_ids or rect.is_dashed:
            continue
        rbbox = (rect.x, rect.y, rect.w, rect.h)
        if _is_excluded_bbox(rbbox, exclude_bboxes):
            continue

        plate_len = float(max(rect.w, rect.h))
        plate_thick = float(min(rect.w, rect.h))
        if not (10.0 <= plate_len <= 60.0 and 2.0 <= plate_thick <= 14.0):
            continue
        if (plate_len / max(1.0, plate_thick)) < 1.8:
            continue

        plate_orient = "V" if rect.h >= rect.w else "H"
        lead_axis = "H" if plate_orient == "V" else "V"

        # Option A: companion parallel solid VecSegment bar
        best_bar: Optional[VecSegment] = None
        best_gap = 1e9
        for s in sym_segs:
            if s.id in used_seg_ids:
                continue
            if _seg_orient(s, tol_deg=12.0) != plate_orient:
                continue
            sl = _seg_len(s)
            if min(sl, plate_len) / max(sl, plate_len) < 0.60:
                continue

            if plate_orient == "V":
                # Must lie outside rect horizontally by 2..26px (not one of rect's own edges!)
                if rect.x - 1.5 <= s.mx <= rect.x + rect.w + 1.5:
                    continue
                gap = max(rect.x - s.mx, s.mx - (rect.x + rect.w))
                sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                ov = max(0.0, min(sy1, float(rect.y + rect.h)) - max(sy0, float(rect.y)))
            else:
                if rect.y - 1.5 <= s.my <= rect.y + rect.h + 1.5:
                    continue
                gap = max(rect.y - s.my, s.my - (rect.y + rect.h))
                sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
                ov = max(0.0, min(sx1, float(rect.x + rect.w)) - max(sx0, float(rect.x)))

            if not (2.0 <= gap <= 26.0):
                continue
            if ov < 0.60 * min(sl, plate_len):
                continue
            if gap < best_gap:
                best_gap = gap
                best_bar = s

        if best_bar is not None:
            bbox = _union_bboxes([rbbox, best_bar.bbox])
            if not _is_excluded_bbox(bbox, exclude_bboxes):
                ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
                if _has_two_axial_ports(ports, lead_axis):
                    plus_hit = _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids | {best_bar.id})
                    rot = "R270" if lead_axis == "H" else "R0"
                    el = DetectedElement(
                        id="",
                        comp_type="polcap",
                        bbox=bbox,
                        cx=bbox[0] + 0.5 * bbox[2],
                        cy=bbox[1] + 0.5 * bbox[3],
                        rotation=rot,
                        confidence=0.94 if plus_hit else 0.91,
                        ports=ports,
                        vector_evidence={
                            "style": "euro_hollow_solid",
                            "hollow_rect_id": rect.id,
                            "solid_seg_id": best_bar.id,
                            "gap": round(best_gap, 1),
                            "has_plus_mark": plus_hit is not None,
                            "axis": lead_axis,
                        },
                    )
                    results.append(el)
                    used_rect_ids.add(rect.id)
                    used_seg_ids.add(best_bar.id)
                    _consume_segments_inside(rbbox, sym_segs, used_seg_ids, pad=2.0)
                    if plus_hit is not None:
                        used_seg_ids.add(plus_hit[0].id)
                        used_seg_ids.add(plus_hit[1].id)
                    continue

        # Option B: companion parallel thin VecRect (one hollow, one filled/solid)
        best_other_rect: Optional[VecRect] = None
        best_rgap = 1e9
        for r2 in vg.rects:
            if r2.id == rect.id or r2.id in used_rect_ids or r2.is_dashed:
                continue
            p2_len = float(max(r2.w, r2.h))
            p2_thick = float(min(r2.w, r2.h))
            p2_ori = "V" if r2.h >= r2.w else "H"
            if p2_ori != plate_orient or p2_thick > 14.0:
                continue
            if min(p2_len, plate_len) / max(p2_len, plate_len) < 0.60:
                continue
            # One should be hollow and one noticeably more filled
            if abs(rect.fill_ratio - r2.fill_ratio) < 0.20:
                continue
            if plate_orient == "V":
                gap = max(rect.x - (r2.x + r2.w), r2.x - (rect.x + rect.w))
                ov = max(0.0, min(float(rect.y + rect.h), float(r2.y + r2.h)) - max(float(rect.y), float(r2.y)))
            else:
                gap = max(rect.y - (r2.y + r2.h), r2.y - (rect.y + rect.h))
                ov = max(0.0, min(float(rect.x + rect.w), float(r2.x + r2.w)) - max(float(rect.x), float(r2.x)))
            if 2.0 <= gap <= 26.0 and ov >= 0.60 * min(plate_len, p2_len) and gap < best_rgap:
                best_rgap = gap
                best_other_rect = r2

        if best_other_rect is not None:
            r2bbox = (best_other_rect.x, best_other_rect.y, best_other_rect.w, best_other_rect.h)
            bbox = _union_bboxes([rbbox, r2bbox])
            if not _is_excluded_bbox(bbox, exclude_bboxes):
                ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
                if _has_two_axial_ports(ports, lead_axis):
                    plus_hit = _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids)
                    rot = "R270" if lead_axis == "H" else "R0"
                    el = DetectedElement(
                        id="",
                        comp_type="polcap",
                        bbox=bbox,
                        cx=bbox[0] + 0.5 * bbox[2],
                        cy=bbox[1] + 0.5 * bbox[3],
                        rotation=rot,
                        confidence=0.92,
                        ports=ports,
                        vector_evidence={
                            "style": "euro_hollow_solid_rects",
                            "rect_ids": [rect.id, best_other_rect.id],
                            "gap": round(best_rgap, 1),
                            "has_plus_mark": plus_hit is not None,
                            "axis": lead_axis,
                        },
                    )
                    results.append(el)
                    used_rect_ids.add(rect.id)
                    used_rect_ids.add(best_other_rect.id)
                    _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
                    if plus_hit is not None:
                        used_seg_ids.add(plus_hit[0].id)
                        used_seg_ids.add(plus_hit[1].id)

    return results


def _merge_split_cap_plates(
    sym_segs: Sequence[VecSegment],
    wire_segs: Sequence[VecSegment],
    used_seg_ids: Set[int],
    avg_stroke_width: float,
    tol_deg: float = 9.5,
) -> List[Tuple[VecSegment, List[int]]]:
    """
    Merge pairs of collinear H/V capacitor plate (or cathode bar) halves that were split
    where the perpendicular lead wire entered the center of the bar. Also consolidates
    thick-bar LSD double-edges (e.g. top+bottom edge of an 8px thick plate) across the
    wire gap into a single clean plate centerline.

    Returns list of (plate_segment, source_seg_ids).
    """
    raw = [
        s
        for s in sym_segs
        if s.id not in used_seg_ids
        and _seg_orient(s, tol_deg=tol_deg) in ("H", "V")
        and 5.5 <= _seg_len(s) <= 58.0
    ]
    max_gap = max(16.0, 3.6 * avg_stroke_width)
    merged_ids: Set[int] = set()
    plates: List[Tuple[VecSegment, List[int]]] = []
    next_vid = -20000

    for ori in ("V", "H"):
        group = [s for s in raw if _seg_orient(s, tol_deg=tol_deg) == ori]
        perp_ori = "H" if ori == "V" else "V"
        perp_wires = [w for w in wire_segs if (w.orient if w.orient in ("H", "V") else _seg_orient(w)) == perp_ori]

        # Process thicker bars first so a centerline-merged thick half (w=7..9px) pulls in
        # both outer LSD edges (at +-4.5px) of the opposite half across the lead wire gap!
        if ori == "V":
            group.sort(key=lambda s: (-s.width, s.mx, min(s.y1, s.y2)))
        else:
            group.sort(key=lambda s: (-s.width, s.my, min(s.x1, s.x2)))

        n = len(group)
        for i in range(n):
            a = group[i]
            if a.id in merged_ids:
                continue
            la = _seg_len(a)
            best_j = -1
            best_score = -1e9
            best_extra_ids: List[int] = []

            for j in range(i + 1, n):
                b = group[j]
                if b.id in merged_ids:
                    continue
                lb = _seg_len(b)
                # Adaptive perpendicular alignment tolerance: wider when one half is a thick merged plate
                max_w = max(a.width, b.width)
                align_tol = max(4.0, min(6.8, 0.55 * max_w + 1.5)) if max_w >= 5.2 else 4.0

                if ori == "V":
                    d_align = abs(b.mx - a.mx)
                    if d_align > align_tol:
                        continue
                    a0, a1 = min(a.y1, a.y2), max(a.y1, a.y2)
                    b0, b1 = min(b.y1, b.y2), max(b.y1, b.y2)
                    gap = max(b0 - a1, a0 - b1)
                    total_len = max(a1, b1) - min(a0, b0)
                    plate_pos = a.mx if a.width >= b.width + 2.0 else (b.mx if b.width >= a.width + 2.0 else 0.5 * (a.mx + b.mx))
                    gap_lo, gap_hi = min(a1, b1), max(a0, b0)
                else:
                    d_align = abs(b.my - a.my)
                    if d_align > align_tol:
                        continue
                    a0, a1 = min(a.x1, a.x2), max(a.x1, a.x2)
                    b0, b1 = min(b.x1, b.x2), max(b.x1, b.x2)
                    gap = max(b0 - a1, a0 - b1)
                    total_len = max(a1, b1) - min(a0, b0)
                    plate_pos = a.my if a.width >= b.width + 2.0 else (b.my if b.width >= a.width + 2.0 else 0.5 * (a.my + b.my))
                    gap_lo, gap_hi = min(a1, b1), max(a0, b0)

                if not (0.5 <= gap <= max_gap) or total_len > 66.0:
                    continue
                if min(la, lb) / max(la, lb) < 0.42:
                    continue

                # Confirm a perpendicular wire OR symbol lead stub approaches/crosses the gap
                wire_in_gap = False
                for w in perp_wires:
                    if ori == "V":
                        wy = w.my
                        wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
                        if (gap_lo - 4.5) <= wy <= (gap_hi + 4.5) and (
                            (wx0 - 15.0) <= plate_pos <= (wx1 + 15.0)
                        ):
                            wire_in_gap = True
                            break
                    else:
                        wx = w.mx
                        wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                        if (gap_lo - 4.5) <= wx <= (gap_hi + 4.5) and (
                            (wy0 - 15.0) <= plate_pos <= (wy1 + 15.0)
                        ):
                            wire_in_gap = True
                            break
                if not wire_in_gap:
                    for s_stub in sym_segs:
                        if s_stub.id in used_seg_ids or s_stub.id in (a.id, b.id):
                            continue
                        if _seg_orient(s_stub, tol_deg=14.0) != perp_ori or _seg_len(s_stub) < 7.0:
                            continue
                        if ori == "V":
                            sy = s_stub.my
                            sx0, sx1 = min(s_stub.x1, s_stub.x2), max(s_stub.x1, s_stub.x2)
                            if (gap_lo - 4.5) <= sy <= (gap_hi + 4.5) and (sx0 - 12.0) <= plate_pos <= (sx1 + 12.0):
                                wire_in_gap = True
                                break
                        else:
                            sx = s_stub.mx
                            sy0, sy1 = min(s_stub.y1, s_stub.y2), max(s_stub.y1, s_stub.y2)
                            if (gap_lo - 4.5) <= sx <= (gap_hi + 4.5) and (sy0 - 12.0) <= plate_pos <= (sy1 + 12.0):
                                wire_in_gap = True
                                break
                if not wire_in_gap:
                    continue

                sc = -gap - 1.5 * d_align + 0.15 * min(la, lb)
                if sc > best_score:
                    best_score = sc
                    best_j = j

            if best_j >= 0:
                b = group[best_j]
                src_ids = [a.id, b.id]
                merged_ids.add(a.id)
                merged_ids.add(b.id)
                max_w = max(a.width, b.width)
                if ori == "V":
                    px = a.mx if a.width >= b.width + 2.0 else (b.mx if b.width >= a.width + 2.0 else 0.5 * (a.mx + b.mx))
                    p0 = min(a.y1, a.y2, b.y1, b.y2)
                    p1 = max(a.y1, a.y2, b.y1, b.y2)
                    # Also absorb companion double-edge on the same thick half (opposite side of px)
                    if max_w >= 5.2:
                        half_w = max(4.5, 0.62 * max_w + 1.0)
                        for k in range(n):
                            c = group[k]
                            if c.id in merged_ids:
                                continue
                            c0, c1 = min(c.y1, c.y2), max(c.y1, c.y2)
                            if abs(c.mx - px) <= half_w and c0 >= p0 - 3.0 and c1 <= p1 + 3.0:
                                merged_ids.add(c.id)
                                src_ids.append(c.id)
                                p0 = min(p0, c0)
                                p1 = max(p1, c1)
                    vseg = VecSegment(next_vid, px, p0, px, p1, p1 - p0, 90.0, max_w, "V", "symbol")
                else:
                    py = a.my if a.width >= b.width + 2.0 else (b.my if b.width >= a.width + 2.0 else 0.5 * (a.my + b.my))
                    p0 = min(a.x1, a.x2, b.x1, b.x2)
                    p1 = max(a.x1, a.x2, b.x1, b.x2)
                    if max_w >= 5.2:
                        half_w = max(4.5, 0.62 * max_w + 1.0)
                        for k in range(n):
                            c = group[k]
                            if c.id in merged_ids:
                                continue
                            c0, c1 = min(c.x1, c.x2), max(c.x1, c.x2)
                            if abs(c.my - py) <= half_w and c0 >= p0 - 3.0 and c1 <= p1 + 3.0:
                                merged_ids.add(c.id)
                                src_ids.append(c.id)
                                p0 = min(p0, c0)
                                p1 = max(p1, c1)
                    vseg = VecSegment(next_vid, p0, py, p1, py, p1 - p0, 0.0, max_w, "H", "symbol")
                next_vid -= 1
                plates.append((vseg, src_ids))

    # Add unmerged segments of valid capacitor plate length
    for s in raw:
        if s.id not in merged_ids and _seg_len(s) >= 8.0:
            plates.append((s, [s.id]))

    # Also include isolated finite wire_segments (10..58px, no collinear wire continuation)
    # because wide capacitor plates (e.g. 50px tall) are sometimes extracted as wire_segments!
    for w in wire_segs:
        if w.id in used_seg_ids:
            continue
        wl = _seg_len(w)
        if not (10.0 <= wl <= 58.0):
            continue
        ori = _seg_orient(w, tol_deg=9.0)
        if ori not in ("H", "V"):
            continue
        collinear = False
        for other in wire_segs:
            if other.id == w.id or _seg_orient(other, tol_deg=10.0) != ori:
                continue
            if ori == "V":
                if abs(other.mx - w.mx) > 4.0:
                    continue
                wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                oy0, oy1 = min(other.y1, other.y2), max(other.y1, other.y2)
                if min(abs(oy1 - wy0), abs(oy0 - wy1)) <= 6.0:
                    collinear = True
                    break
            else:
                if abs(other.my - w.my) > 4.0:
                    continue
                wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
                ox0, ox1 = min(other.x1, other.x2), max(other.x1, other.x2)
                if min(abs(ox1 - wx0), abs(ox0 - wx1)) <= 6.0:
                    collinear = True
                    break
        if collinear:
            continue
        if any(
            _seg_orient(p, tol_deg=12.0) == ori
            and abs((p.mx - w.mx) if ori == "V" else (p.my - w.my)) <= 3.5
            and abs(_seg_len(p) - wl) <= 8.0
            for p, _ in plates
        ):
            continue
        plates.append((w, [w.id]))

    return plates


def _detect_hatched_polcaps(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    """
    Detect vintage Japanese/Pioneer-style hatched-box electrolytic capacitors (`polcap`):
    two parallel outer plates/bars (either intact or split across the axial lead wire)
    separated by 12..32px, with diagonal hatching stripes inside the plate/box and/or
    a thick solid opposing plate + nearby '+' polarity cross.
    """
    results: List[DetectedElement] = []
    plate_entries = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=10.0)
    used_plate_idx: Set[int] = set()

    cands: List[Tuple[float, int, int, VecSegment, VecSegment, List[int], List[int], str, float, BBox, List[Dict[str, Any]], int, Optional[Tuple[VecSegment, VecSegment, Tuple[float, float]]]]] = []

    for o1 in ("H", "V"):
        lead_axis = "V" if o1 == "H" else "H"
        perp_ori = "V" if o1 == "H" else "H"
        plate_ang = 0.0 if o1 == "H" else 90.0
        ori_list = [
            (idx, seg, src, _seg_len(seg), seg.my if o1 == "H" else seg.mx)
            for idx, (seg, src) in enumerate(plate_entries)
            if _seg_orient(seg, tol_deg=10.0) == o1 and 11.0 <= _seg_len(seg) <= 50.0
        ]
        ori_list.sort(key=lambda t: t[4])
        m = len(ori_list)

        for a_i in range(m):
            i, s1, src1, l1, c1 = ori_list[a_i]
            for a_j in range(a_i + 1, m):
                j, s2, src2, l2, c2 = ori_list[a_j]
                if c2 - c1 > 33.0:
                    break
                if c2 - c1 < 11.5:
                    continue
                if o1 == "H":
                    if abs(s1.mx - s2.mx) > max(12.0, 0.70 * max(l1, l2)):
                        continue
                else:
                    if abs(s1.my - s2.my) > max(12.0, 0.70 * max(l1, l2)):
                        continue

                adiff, d_perp, ov, lratio = _parallel_pair_metrics(s1, s2)
                if adiff > 11.0 or not (11.5 <= d_perp <= 32.0):
                    continue
                if lratio < 0.48 or ov < 0.50 * min(l1, l2):
                    continue
                if max(l1, l2) < 0.68 * d_perp:
                    continue

                bbox = _union_bboxes([s1.bbox, s2.bbox])
                if _is_excluded_bbox(bbox, exclude_bboxes):
                    continue
                # Guard against large IEC resistor rectangles or IC boxes
                if any(
                    not r.is_dashed
                    and max(r.w, r.h) >= 34
                    and _bbox_overlap_metrics(bbox, (r.x, r.y, r.w, r.h))[1] >= 0.60
                    for r in vg.rects
                ):
                    continue

                src_union = set(src1) | set(src2)
                ext_wires = [w for w in wire_segs if w.id not in src_union]
                ports = find_ports_for_bbox(bbox, ext_wires, margin=13)
                if not _has_two_axial_ports(ports, lead_axis):
                    ports = _find_ports_with_stubs(bbox, ext_wires, sym_segs, src_union, margin=16)
                if not _has_two_axial_ports(ports, lead_axis) or len(ports) > 4:
                    continue

                # Verify ports align with the plates
                if lead_axis == "H":
                    y_min = min(s1.y1, s1.y2, s2.y1, s2.y2) - 6.0
                    y_max = max(s1.y1, s1.y2, s2.y1, s2.y2) + 6.0
                    if not (
                        any(y_min <= p["y"] <= y_max for p in ports if p["side"] == "L")
                        and any(y_min <= p["y"] <= y_max for p in ports if p["side"] == "R")
                    ):
                        continue
                else:
                    x_min = min(s1.x1, s1.x2, s2.x1, s2.x2) - 6.0
                    x_max = max(s1.x1, s1.x2, s2.x1, s2.x2) + 6.0
                    if not (
                        any(x_min <= p["x"] <= x_max for p in ports if p["side"] == "T")
                        and any(x_min <= p["x"] <= x_max for p in ports if p["side"] == "B")
                    ):
                        continue

                # Inspect interior strokes between/inside the two plates:
                # Pioneer polcaps have contained diagonal hatch stripes (/// or \\\) inside the open gap,
                # unlike trimmer caps (VC/TC) whose single long diagonal arrow slashes far OUTSIDE bbox,
                # and unlike thick Talking Electronics parallel-plate caps with 5px plate-edge corner bevels!
                contained_hatch = 0
                slashing_arrow = False
                side_walls = 0
                p_lo = min(c1, c2)
                p_hi = max(c1, c2)
                edge_margin = max(2.5, 0.18 * d_perp)
                min_hatch_len = max(6.0, 0.35 * d_perp)
                for s3 in sym_segs:
                    if s3.id in used_seg_ids or s3.id in src_union:
                        continue
                    if not _point_in_bbox(s3.mx, s3.my, bbox, pad=3.0):
                        continue
                    l3 = _seg_len(s3)
                    a3 = _angle_diff(_seg_angle_deg(s3), plate_ang)
                    if 14.0 <= a3 <= 78.0 and 4.5 <= l3 <= 24.0:
                        in1 = _point_in_bbox(s3.x1, s3.y1, bbox, pad=5.0)
                        in2 = _point_in_bbox(s3.x2, s3.y2, bbox, pad=5.0)
                        if in1 and in2:
                            m_perp = s3.my if o1 == "H" else s3.mx
                            # Must sit inside the inter-plate gap (not a tiny bevel clinging to one solid plate!)
                            if l3 >= min_hatch_len and (p_lo + edge_margin) <= m_perp <= (p_hi - edge_margin):
                                contained_hatch += 1
                        else:
                            # Extends well outside bbox -> likely variable/trimmer capacitor arrow
                            out_dist = max(
                                max(0.0, bbox[0] - min(s3.x1, s3.x2), max(s3.x1, s3.x2) - (bbox[0] + bbox[2])),
                                max(0.0, bbox[1] - min(s3.y1, s3.y2), max(s3.y1, s3.y2) - (bbox[1] + bbox[3])),
                            )
                            if out_dist >= 7.0:
                                slashing_arrow = True
                    elif _seg_orient(s3, tol_deg=12.0) == perp_ori and max(6.0, 0.45 * d_perp) <= l3 <= d_perp + 4.0:
                        if _point_in_bbox(s3.x1, s3.y1, bbox, pad=4.0) and _point_in_bbox(s3.x2, s3.y2, bbox, pad=4.0):
                            side_walls += 1

                plus_hit = _find_nearby_plus_cross(
                    bbox,
                    sym_segs,
                    used_seg_ids | src_union,
                    search_pad=max(18.0, 0.9 * max(l1, l2)),
                )
                max_w = max(s1.width, s2.width)
                thick_bar_thresh = max(5.5, 2.2 * max(1.0, float(vg.avg_stroke_width)))

                # Reject variable/trimmer caps (slashing arrow + no '+' + <2 contained hatches)
                if slashing_arrow and plus_hit is None and contained_hatch < 2:
                    continue

                is_hatched_polcap = (
                    contained_hatch >= 2
                    or (contained_hatch >= 1 and (plus_hit is not None or (side_walls >= 1 and max_w >= thick_bar_thresh)))
                    or (plus_hit is not None and d_perp >= 14.0 and len(ports) <= 3)
                )
                if not is_hatched_polcap:
                    continue

                # Score strongly prefers genuine hatched interior + '+' cross + merged full plates
                merged_bonus = 0.5 * ((len(src1) > 1) + (len(src2) > 1))
                score = (
                    2.5 * min(3, contained_hatch)
                    + (1.8 if plus_hit is not None else 0.0)
                    + merged_bonus
                    + lratio * 1.5
                    + (ov / max(l1, l2))
                    - 0.02 * abs(d_perp - 23.0)
                )
                cands.append((score, i, j, s1, s2, src1, src2, lead_axis, d_perp, bbox, ports, contained_hatch, plus_hit))

    cands.sort(key=lambda t: t[0], reverse=True)
    for _, i, j, s1, s2, src1, src2, lead_axis, d_perp, bbox, ports, contained_hatch, plus_hit in cands:
        if i in used_plate_idx or j in used_plate_idx:
            continue
        if any(sid in used_seg_ids for sid in src1) or any(sid in used_seg_ids for sid in src2):
            continue
        if any(_bbox_overlap_metrics(bbox, r.bbox)[1] >= 0.25 for r in results):
            continue

        src_union = set(src1) | set(src2)
        rot = "R270" if lead_axis == "H" else "R0"
        conf = 0.94 if (contained_hatch >= 2 or plus_hit is not None) else 0.91
        el = DetectedElement(
            id="",
            comp_type="polcap",
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation=rot,
            confidence=conf,
            ports=ports,
            vector_evidence={
                "style": "pioneer_hatched_polcap",
                "plate_seg_ids": sorted(src_union),
                "gap": round(d_perp, 1),
                "plate_lengths": [round(_seg_len(s1), 1), round(_seg_len(s2), 1)],
                "hatch_count": contained_hatch,
                "has_plus_mark": plus_hit is not None,
                "axis": lead_axis,
            },
        )
        results.append(el)
        used_plate_idx.add(i)
        used_plate_idx.add(j)
        used_seg_ids.update(src_union)
        _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.5)
        if plus_hit is not None:
            used_seg_ids.add(plus_hit[0].id)
            used_seg_ids.add(plus_hit[1].id)

    return results


def _detect_parallel_plate_capacitors(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    """
    Detect:
      1. 4-bar symmetric thick-plate capacitors (when LSD detects both edges of each thick solid plate -> `cap`)
      2. 3-bar European hollow+solid electrolytic capacitors (true hollow rectangular plate + 1 solid plate -> `polcap`)
      3. Standard 2-bar parallel-plate & variable/trimmer capacitors (`cap`, upgraded to `polcap` if nearby '+')

    Handles split capacitor plates via collinear wire-gap merging and guards against
    single-stroke double-edges, closed IEC resistor end-walls, and dense text/bus noise.
    """
    results: List[DetectedElement] = []
    stroke = max(1.0, float(vg.avg_stroke_width))

    plate_entries = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=9.5)
    used_plate_idx: Set[int] = set()

    # --- 1. 4-bar symmetric thick-plate non-polarized capacitors (2 thick bars whose 4 edges survived LSD) ---
    for ori in ("H", "V"):
        lead_axis = "V" if ori == "H" else "H"
        ori_items = [
            (idx, seg, src_ids)
            for idx, (seg, src_ids) in enumerate(plate_entries)
            if idx not in used_plate_idx and _seg_orient(seg, tol_deg=9.5) == ori
        ]
        ori_items.sort(key=lambda it: it[1].my if ori == "H" else it[1].mx)
        m = len(ori_items)
        for i in range(m):
            i0, s0, src0 = ori_items[i]
            if i0 in used_plate_idx:
                continue
            l0 = _seg_len(s0)
            if not (14.0 <= l0 <= 62.0):
                continue
            group = [(i0, s0, src0)]
            c0 = s0.my if ori == "H" else s0.mx
            for j in range(i + 1, m):
                ij, sj, srcj = ori_items[j]
                if ij in used_plate_idx:
                    continue
                cj = sj.my if ori == "H" else sj.mx
                if cj - c0 > 34.0:
                    break
                adiff, d_perp, ov, lratio = _parallel_pair_metrics(s0, sj)
                if adiff > 9.0 or d_perp > 32.0:
                    continue
                if lratio < 0.60 or ov < 0.60 * min(l0, _seg_len(sj)):
                    continue
                group.append((ij, sj, srcj))
            if len(group) != 4:
                continue

            g0, g1, g2, g3 = group[0][1], group[1][1], group[2][1], group[3][1]
            _, d01, _, _ = _parallel_pair_metrics(g0, g1)
            _, d12, _, _ = _parallel_pair_metrics(g1, g2)
            _, d23, _, _ = _parallel_pair_metrics(g2, g3)
            # Outer pairs (d01, d23) are symmetric thick solid plates (~4..12px), middle (d12) is dielectric gap
            if not (3.5 <= d01 <= 12.5 and 3.5 <= d23 <= 12.5 and 4.0 <= d12 <= 22.0):
                continue
            if abs(d01 - d23) > 4.0:
                continue

            bbox = _union_bboxes([g0.bbox, g1.bbox, g2.bbox, g3.bbox])
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue
            all_src = set(group[0][2] + group[1][2] + group[2][2] + group[3][2])
            ext_wires = [w for w in wire_segs if w.id not in all_src]
            ports = _find_ports_with_stubs(bbox, ext_wires, sym_segs, all_src, margin=13)
            if not _has_two_axial_ports(ports, lead_axis) or len(ports) > 3:
                continue

            plus_hit = _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids | all_src)
            comp_type = "polcap" if plus_hit is not None else "cap"
            rot = "R270" if lead_axis == "H" else "R0"
            el = DetectedElement(
                id="",
                comp_type=comp_type,
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=0.92 if plus_hit else 0.91,
                ports=ports,
                vector_evidence={
                    "style": "thick_4edge_plates_plus" if plus_hit else "thick_4edge_plates",
                    "plate_seg_ids": sorted(all_src),
                    "gaps": [round(d01, 1), round(d12, 1), round(d23, 1)],
                    "has_plus_mark": plus_hit is not None,
                    "axis": lead_axis,
                },
            )
            results.append(el)
            for idx_g, _, _ in group:
                used_plate_idx.add(idx_g)
            used_seg_ids.update(all_src)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
            if plus_hit is not None:
                used_seg_ids.add(plus_hit[0].id)
                used_seg_ids.add(plus_hit[1].id)

    # --- 2. 3-bar European hollow+solid electrolytic (e.g. te_BuckRegulator C2/C3) ---
    for ori in ("H", "V"):
        lead_axis = "V" if ori == "H" else "H"
        perp_ori = "V" if ori == "H" else "H"
        ori_items = [
            (idx, seg, src_ids)
            for idx, (seg, src_ids) in enumerate(plate_entries)
            if idx not in used_plate_idx and _seg_orient(seg, tol_deg=9.5) == ori
        ]
        ori_items.sort(key=lambda it: it[1].my if ori == "H" else it[1].mx)
        m = len(ori_items)
        for i in range(m):
            i0, s0, src0 = ori_items[i]
            if i0 in used_plate_idx:
                continue
            l0 = _seg_len(s0)
            if not (12.0 <= l0 <= 62.0):
                continue
            group = [(i0, s0, src0)]
            c0 = s0.my if ori == "H" else s0.mx
            for j in range(i + 1, m):
                ij, sj, srcj = ori_items[j]
                if ij in used_plate_idx:
                    continue
                cj = sj.my if ori == "H" else sj.mx
                if cj - c0 > 34.0:
                    break
                adiff, d_perp, ov, lratio = _parallel_pair_metrics(s0, sj)
                if adiff > 9.5 or d_perp > 32.0:
                    continue
                if lratio < 0.60 or ov < 0.60 * min(l0, _seg_len(sj)):
                    continue
                group.append((ij, sj, srcj))
            if len(group) != 3:
                continue

            g0, g1, g2 = group[0][1], group[1][1], group[2][1]
            _, d01, _, _ = _parallel_pair_metrics(g0, g1)
            _, d12, _, _ = _parallel_pair_metrics(g1, g2)
            if not (2.5 <= d01 <= 18.0 and 2.5 <= d12 <= 18.0):
                continue
            lens = [_seg_len(g0), _seg_len(g1), _seg_len(g2)]
            if min(lens) / max(lens) < 0.65:
                continue

            bbox = _union_bboxes([g0.bbox, g1.bbox, g2.bbox])
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue
            all_src = set(group[0][2] + group[1][2] + group[2][2])
            ext_wires = [w for w in wire_segs if w.id not in all_src]
            ports = _find_ports_with_stubs(bbox, ext_wires, sym_segs, all_src, margin=13)
            if not _has_two_axial_ports(ports, lead_axis) or len(ports) > 3:
                continue

            plus_hit = _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids | all_src)

            # Check BOTH adjacent pairs ((g0,g1) and (g1,g2)) for perpendicular hollow-box end walls,
            # since European electrolytic hollow plates can be taller than the dielectric gap (e.g. te_BuckRegulator)!
            def _count_end_walls(p_a: VecSegment, p_b: VecSegment, d_span: float) -> int:
                hb = _union_bboxes([p_a.bbox, p_b.bbox])
                cnt = 0
                for s3 in sym_segs:
                    if s3.id in used_seg_ids or s3.id in all_src:
                        continue
                    if _seg_orient(s3, tol_deg=12.0) != perp_ori:
                        continue
                    if not _point_in_bbox(s3.mx, s3.my, hb, pad=4.0):
                        continue
                    if abs(_seg_len(s3) - d_span) <= max(3.5, 0.35 * d_span):
                        cnt += 1
                return cnt

            ew01 = _count_end_walls(g0, g1, d01)
            ew12 = _count_end_walls(g1, g2, d12)
            if ew01 > ew12 or (ew01 == ew12 and d01 <= d12):
                hollow_pair, lone_bar, d_hollow, d_gap, hollow_end_walls = (g0, g1), g2, d01, d12, ew01
            else:
                hollow_pair, lone_bar, d_hollow, d_gap, hollow_end_walls = (g1, g2), g0, d12, d01, ew12

            looks_like_thick_cap = (
                plus_hit is None
                and hollow_end_walls < 2
                and (
                    (lone_bar.width >= 6.5 and abs(d_hollow - lone_bar.width) <= 3.5)
                    or (max(d01, d12) / max(1.0, min(d01, d12)) >= 1.40)
                    or (hollow_end_walls == 0)
                )
            )
            comp_type = "cap" if looks_like_thick_cap else "polcap"
            rot = "R270" if lead_axis == "H" else "R0"
            el = DetectedElement(
                id="",
                comp_type=comp_type,
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=0.94 if plus_hit else 0.91,
                ports=ports,
                vector_evidence={
                    "style": "thick_3edge_cap" if looks_like_thick_cap else "euro_hollow_solid_3bar",
                    "plate_seg_ids": sorted(all_src),
                    "gaps": [round(d01, 1), round(d12, 1)],
                    "hollow_end_walls": hollow_end_walls,
                    "has_plus_mark": plus_hit is not None,
                    "axis": lead_axis,
                },
            )
            results.append(el)
            for idx_g, _, _ in group:
                used_plate_idx.add(idx_g)
            used_seg_ids.update(all_src)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
            if plus_hit is not None:
                used_seg_ids.add(plus_hit[0].id)
                used_seg_ids.add(plus_hit[1].id)

    # --- 3. Standard 2-bar parallel-plate & variable/trimmer capacitors (+ nearby '+' -> polcap upgrade) ---
    min_cap_gap = max(3.0, 1.55 * stroke)
    pair_candidates: List[Tuple[float, int, int, VecSegment, VecSegment, List[int], List[int], str, float, BBox, List[Dict[str, Any]]]] = []
    for o1 in ("V", "H"):
        ori_list = [
            (idx, seg, src, _seg_len(seg), seg.mx if o1 == "V" else seg.my)
            for idx, (seg, src) in enumerate(plate_entries)
            if idx not in used_plate_idx
            and _seg_orient(seg, tol_deg=9.5) == o1
            and 8.0 <= _seg_len(seg) <= 62.0
        ]
        ori_list.sort(key=lambda t: t[4])
        m_ori = len(ori_list)
        for a_i in range(m_ori):
            i, s1, src1, l1, c1 = ori_list[a_i]
            for a_j in range(a_i + 1, m_ori):
                j, s2, src2, l2, c2 = ori_list[a_j]
                if c2 - c1 > 28.0:
                    break
                if o1 == "V":
                    if abs(s1.my - s2.my) > max(l1, l2):
                        continue
                else:
                    if abs(s1.mx - s2.mx) > max(l1, l2):
                        continue

                adiff, d_perp, ov, lratio = _parallel_pair_metrics(s1, s2)
                if adiff > 9.0:
                    continue
                if lratio < 0.65:
                    continue
                if not (min_cap_gap <= d_perp <= 26.0):
                    continue
                if ov < 0.62 * min(l1, l2):
                    continue

                # Plates shouldn't be much shorter than the gap (guards against short ends of an IEC resistor!)
                if max(l1, l2) < 0.72 * d_perp:
                    continue

                # Narrow-gap stroke-edge guard: for tight gaps (< 2.4*stroke), require real full-length plates
                if d_perp < 2.4 * stroke and min(l1, l2) < max(13.0, 4.8 * stroke):
                    continue

                bbox = _union_bboxes([s1.bbox, s2.bbox])
                if _is_excluded_bbox(bbox, exclude_bboxes):
                    continue

                # Guard against opposite walls of a known non-dashed VecRect
                if any(
                    not r.is_dashed and _bbox_overlap_metrics(bbox, (r.x, r.y, r.w, r.h))[1] >= 0.65
                    for r in vg.rects
                ):
                    continue

                src_union = set(src1) | set(src2)

                # Guard against 2 perpendicular side-walls closing s1 and s2 into a rectangle
                perp_orient = "H" if o1 == "V" else "V"
                closing_walls = 0
                for s3 in sym_segs:
                    if s3.id in src_union:
                        continue
                    if not _point_in_bbox(s3.mx, s3.my, bbox, pad=3.0):
                        continue
                    if _seg_orient(s3, tol_deg=14.0) != perp_orient:
                        continue
                    if abs(_seg_len(s3) - d_perp) <= max(4.0, 0.35 * d_perp):
                        closing_walls += 1
                if closing_walls >= 2:
                    continue

                # Guard against a zig-zag resistor or active body filling the interior gap,
                # WHILE allowing variable/trimmer capacitors (VC*/TC*) with 1-2 slashing arrow pieces!
                interior_diags = [
                    s3
                    for s3 in sym_segs
                    if s3.id not in used_seg_ids
                    and s3.id not in src_union
                    and _point_in_bbox(s3.mx, s3.my, bbox, pad=1.0)
                    and _seg_orient(s3, tol_deg=14.0) == "D"
                ]
                if len(interior_diags) >= 3:
                    continue
                if len(interior_diags) == 2:
                    # Allow only if they are a slashing trimmer arrow (parallel/collinear extending past bbox)
                    a_d0 = _seg_angle_deg(interior_diags[0])
                    a_d1 = _seg_angle_deg(interior_diags[1])
                    is_trimmer_slash = _angle_diff(a_d0, a_d1) <= 18.0 or any(
                        not (_point_in_bbox(d.x1, d.y1, bbox, pad=3.0) and _point_in_bbox(d.x2, d.y2, bbox, pad=3.0))
                        for d in interior_diags
                    )
                    if not is_trimmer_slash:
                        continue

                lead_axis = "H" if o1 == "V" else "V"
                ext_wires = [w for w in wire_segs if w.id not in src_union]
                ports = find_ports_for_bbox(bbox, ext_wires, margin=12)
                if not _has_two_axial_ports(ports, lead_axis):
                    ports = _find_ports_with_stubs(bbox, ext_wires, sym_segs, src_union, margin=16)
                    if not _has_two_axial_ports(ports, lead_axis):
                        continue

                # A real 2-terminal capacitor has 2 axial leads (allow 1 nearby bus tap -> <= 3; reject 4..6 text/bus FPs!)
                if len(ports) > 3:
                    continue
                if d_perp < 2.4 * stroke and len(ports) != 2:
                    continue

                # Guard against single-stroke LSD double-edge (very thin gap with a wire continuing parallel!)
                if d_perp <= max(3.5, 1.50 * stroke):
                    sides = {p["side"] for p in ports}
                    parallel_sides = ("T", "B") if o1 == "V" else ("L", "R")
                    if any(ps in sides for ps in parallel_sides):
                        continue

                # Verify ports align with the plates (not way off to the side)
                if lead_axis == "H":
                    l_ports = [p for p in ports if p["side"] == "L"]
                    r_ports = [p for p in ports if p["side"] == "R"]
                    y_min = min(s1.y1, s1.y2, s2.y1, s2.y2) - 5.0
                    y_max = max(s1.y1, s1.y2, s2.y1, s2.y2) + 5.0
                    if not (any(y_min <= p["y"] <= y_max for p in l_ports) and any(y_min <= p["y"] <= y_max for p in r_ports)):
                        continue
                else:
                    t_ports = [p for p in ports if p["side"] == "T"]
                    b_ports = [p for p in ports if p["side"] == "B"]
                    x_min = min(s1.x1, s1.x2, s2.x1, s2.x2) - 5.0
                    x_max = max(s1.x1, s1.x2, s2.x1, s2.x2) + 5.0
                    if not (any(x_min <= p["x"] <= x_max for p in t_ports) and any(x_min <= p["x"] <= x_max for p in b_ports)):
                        continue

                merged_bonus = 0.5 * ((len(src1) > 1) + (len(src2) > 1))
                score = merged_bonus + lratio * 2.0 + (ov / max(l1, l2)) - 0.04 * d_perp
                pair_candidates.append((score, i, j, s1, s2, src1, src2, lead_axis, d_perp, bbox, ports))

    pair_candidates.sort(key=lambda t: t[0], reverse=True)

    for _, i, j, s1, s2, src1, src2, lead_axis, d_perp, bbox, ports in pair_candidates:
        if i in used_plate_idx or j in used_plate_idx:
            continue
        if any(sid in used_seg_ids for sid in src1) or any(sid in used_seg_ids for sid in src2):
            continue

        src_union = set(src1) | set(src2)
        plus_hit = _find_nearby_plus_cross(
            bbox,
            sym_segs,
            used_seg_ids | src_union,
            search_pad=max(18.0, 0.9 * max(_seg_len(s1), _seg_len(s2))),
        )
        comp_type = "polcap" if plus_hit is not None else "cap"
        rot = "R270" if lead_axis == "H" else "R0"
        conf = 0.94 if plus_hit is not None else 0.90

        el = DetectedElement(
            id="",
            comp_type=comp_type,
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation=rot,
            confidence=conf,
            ports=ports,
            vector_evidence={
                "style": "parallel_plates_plus" if plus_hit is not None else "parallel_plates",
                "plate_seg_ids": sorted(src_union),
                "gap": round(d_perp, 1),
                "plate_lengths": [round(_seg_len(s1), 1), round(_seg_len(s2), 1)],
                "has_plus_mark": plus_hit is not None,
                "plus_pos": [round(plus_hit[2][0], 1), round(plus_hit[2][1], 1)] if plus_hit else None,
                "axis": lead_axis,
            },
        )
        results.append(el)
        used_plate_idx.add(i)
        used_plate_idx.add(j)
        used_seg_ids.update(src_union)
        if plus_hit is not None:
            used_seg_ids.add(plus_hit[0].id)
            used_seg_ids.add(plus_hit[1].id)

    return results


# ---------------------------------------------------------------------------
# Stage 2F: Resistors (European IEC Rectangular & US Zig-Zag)
# ---------------------------------------------------------------------------


def _detect_iec_rect_resistors(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_rect_ids: Set[int],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    for rect in vg.rects:
        if rect.id in used_rect_ids or rect.is_dashed:
            continue
        if max(rect.w, rect.h) >= 110 or max(rect.w, rect.h) < 14 or min(rect.w, rect.h) < 5:
            continue
        aspect = max(rect.w, rect.h) / max(1.0, float(min(rect.w, rect.h)))
        if not (1.6 <= aspect <= 5.5):
            continue
        if rect.fill_ratio > 0.80:
            continue

        bbox = (rect.x, rect.y, rect.w, rect.h)
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue

        long_axis = "H" if rect.w >= rect.h else "V"
        ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
        if rect.pin_count >= 4 or len(ports) != 2:
            continue
        if not _has_two_axial_ports(ports, long_axis):
            continue

        rot = "R90" if long_axis == "H" else "R0"
        el = DetectedElement(
            id="",
            comp_type="res",
            bbox=bbox,
            cx=rect.x + 0.5 * rect.w,
            cy=rect.y + 0.5 * rect.h,
            rotation=rot,
            confidence=0.91,
            ports=ports,
            vector_evidence={
                "style": "iec_rect",
                "rect_id": rect.id,
                "aspect": round(aspect, 2),
                "axis": long_axis,
                "pin_count": len(ports),
            },
        )
        results.append(el)
        used_rect_ids.add(rect.id)
        _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=3.0)

    return results


def _deduplicate_diagonal_segments(segs: Sequence[VecSegment]) -> List[VecSegment]:
    """Deduplicate nearly identical overlapping diagonal segments via O(N) spatial grid bucketing."""
    kept: List[VecSegment] = []
    buckets: Dict[Tuple[int, int], List[Tuple[VecSegment, float]]] = {}
    cell = 8.0
    for s in sorted(segs, key=_seg_len, reverse=True):
        sa = _seg_angle_deg(s)
        bx = int(s.mx // cell)
        by = int(s.my // cell)
        dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k, ka in buckets.get((bx + dx, by + dy), ()):
                    if _angle_diff(sa, ka) > 12.0:
                        continue
                    d1 = max(math.hypot(s.x1 - k.x1, s.y1 - k.y1), math.hypot(s.x2 - k.x2, s.y2 - k.y2))
                    d2 = max(math.hypot(s.x1 - k.x2, s.y1 - k.y2), math.hypot(s.x2 - k.x1, s.y2 - k.y1))
                    if min(d1, d2) <= 4.5:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            kept.append(s)
            buckets.setdefault((bx, by), []).append((s, sa))
    return kept


def _zigzag_slope_sign(angle_deg: float, axis: str) -> int:
    """
    Return +1 if segment angle relative to `axis` is in [14°, 80°],
    -1 if in [100°, 166°], else 0.
    Captures both textbook 45°..65° zigzags and steep vintage Pioneer 70°..78° zigzags.
    """
    axis_deg = 0.0 if axis == "H" else 90.0
    rel = (angle_deg - axis_deg) % 180.0
    if 14.0 <= rel <= 80.0:
        return 1
    if 100.0 <= rel <= 166.0:
        return -1
    return 0


def _merge_split_zigzag_teeth(
    diags: Sequence[VecSegment],
    axis: str,
) -> List[Tuple[VecSegment, List[int]]]:
    """
    Stitch collinear same-slope diagonal tooth halves that were cut at the resistor
    centerline (e.g. by wire bridging or LSD thick-stroke splitting) into full teeth.
    """
    axis_items: List[Tuple[VecSegment, int]] = []
    for s in diags:
        sgn = _zigzag_slope_sign(_seg_angle_deg(s), axis)
        if sgn != 0:
            axis_items.append((s, sgn))

    # Sort along main axis
    axis_items.sort(key=lambda it: it[0].mx if axis == "H" else it[0].my)
    n = len(axis_items)
    merged_flags = [False] * n
    out: List[Tuple[VecSegment, List[int]]] = []
    next_id = -60000

    for i in range(n):
        if merged_flags[i]:
            continue
        si, sgni = axis_items[i]
        ai = _seg_angle_deg(si)
        li = _seg_len(si)
        mi_main = si.mx if axis == "H" else si.my
        mi_perp = si.my if axis == "H" else si.mx

        best_j = -1
        best_res = 1e9
        if li <= 22.0:
            for j in range(i + 1, n):
                if merged_flags[j]:
                    continue
                sj, sgnj = axis_items[j]
                if sgnj != sgni:
                    continue
                mj_main = sj.mx if axis == "H" else sj.my
                if mj_main - mi_main > 8.5:
                    break
                lj = _seg_len(sj)
                if lj > 22.0:
                    continue
                aj = _seg_angle_deg(sj)
                if _angle_diff(ai, aj) > 15.0:
                    continue
                mj_perp = sj.my if axis == "H" else sj.mx
                # Must lie on opposite/adjacent perpendicular halves (forming one taller/wider tooth)
                if abs(mj_perp - mi_perp) < 2.5 or abs(mj_perp - mi_perp) > 18.0:
                    continue
                ep_d = _min_seg_endpoint_dist(si, sj)
                if ep_d > 11.5:
                    continue
                pts = [(si.x1, si.y1), (si.x2, si.y2), (sj.x1, sj.y1), (sj.x2, sj.y2)]
                (x1, y1), (x2, y2) = max(
                    ((pts[p], pts[q]) for p in range(4) for q in range(p + 1, 4)),
                    key=lambda pq: math.hypot(pq[1][0] - pq[0][0], pq[1][1] - pq[0][1]),
                )
                tot_l = math.hypot(x2 - x1, y2 - y1)
                if tot_l <= max(li, lj) + 2.5 or tot_l > 36.0:
                    continue
                merged_ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
                # Guard against flattening two parallel thick-stroke double-edges into a shallower angle!
                if _angle_diff(merged_ang, ai) > 6.5 or _angle_diff(merged_ang, aj) > 6.5:
                    continue
                r1 = _point_to_line_dist(si.mx, si.my, x1, y1, x2, y2)
                r2 = _point_to_line_dist(sj.mx, sj.my, x1, y1, x2, y2)
                res = max(r1, r2)
                if res <= 3.0 and res < best_res:
                    best_res = res
                    best_j = j

        if best_j >= 0:
            sj, _ = axis_items[best_j]
            pts = [(si.x1, si.y1), (si.x2, si.y2), (sj.x1, sj.y1), (sj.x2, sj.y2)]
            (x1, y1), (x2, y2) = max(
                ((pts[p], pts[q]) for p in range(4) for q in range(p + 1, 4)),
                key=lambda pq: math.hypot(pq[1][0] - pq[0][0], pq[1][1] - pq[0][1]),
            )
            tot_l = math.hypot(x2 - x1, y2 - y1)
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
            vseg = VecSegment(next_id, x1, y1, x2, y2, tot_l, ang, max(si.width, sj.width), "D", "symbol")
            next_id -= 1
            merged_flags[i] = True
            merged_flags[best_j] = True
            out.append((vseg, [si.id, sj.id]))
        else:
            out.append((si, [si.id]))

    return out


def _ordered_endpoints(s: VecSegment, axis: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Order segment endpoints along `axis` (left->right for H, top->bottom for V)."""
    if axis == "H":
        if s.x1 <= s.x2:
            return ((s.x1, s.y1), (s.x2, s.y2))
        return ((s.x2, s.y2), (s.x1, s.y1))
    if s.y1 <= s.y2:
        return ((s.x1, s.y1), (s.x2, s.y2))
    return ((s.x2, s.y2), (s.x1, s.y1))


def _check_symmetric_about_leads(
    pts: Sequence[Tuple[float, float]],
    ports: Sequence[Dict[str, Any]],
    axis: str,
) -> bool:
    """
    Verify zig-zag vertices oscillate on BOTH sides of the wire-lead axis
    (rejects one-sided polygonal inductor scallops where all humps lie on one side!).
    """
    if axis == "H":
        axial = [p["y"] for p in ports if p["side"] in ("L", "R")]
        vals = [p[1] for p in pts]
    else:
        axial = [p["x"] for p in ports if p["side"] in ("T", "B")]
        vals = [p[0] for p in pts]
    if len(axial) < 2 or not vals:
        return True
    lead_mid = sum(axial) / len(axial)
    span = max(vals) - min(vals)
    if span < 3.0:
        return False
    above = max(vals) - lead_mid
    below = lead_mid - min(vals)
    return above >= 0.20 * span and below >= 0.20 * span


def _detect_zigzag_resistors(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
    used_poly_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    # --- Path 1: Contiguous chains of >= 4 alternating-angle diagonal symbol_segments ---
    raw_diags = [
        s
        for s in sym_segs
        if s.id not in used_seg_ids and 3.5 <= _seg_len(s) <= 38.0
    ]
    dedup_diags = _deduplicate_diagonal_segments(raw_diags)

    for axis in ("H", "V"):
        stitched = _merge_split_zigzag_teeth(dedup_diags, axis)
        axis_cands: List[Tuple[VecSegment, List[int], int, Tuple[float, float], Tuple[float, float]]] = []
        for s, src_ids in stitched:
            if any(sid in used_seg_ids for sid in src_ids):
                continue
            sgn = _zigzag_slope_sign(_seg_angle_deg(s), axis)
            if sgn == 0:
                continue
            p_start, p_end = _ordered_endpoints(s, axis)
            axis_cands.append((s, src_ids, sgn, p_start, p_end))

        if len(axis_cands) < 4:
            continue

        # Sort along main axis
        axis_cands.sort(key=lambda item: item[0].mx if axis == "H" else item[0].my)
        m = len(axis_cands)

        # Build directed DAG edges:
        #   - direct edge (skip=0): opposite slope connecting at trailing vertex
        #   - bridge edge (skip=1): same slope across 1 missing tooth (potentiometer wiper tap / OCR clip)
        adj: List[List[Tuple[int, int]]] = [[] for _ in range(m)]
        for i in range(m):
            si, _, sgni, _, ei = axis_cands[i]
            li = _seg_len(si)
            mi_main = si.mx if axis == "H" else si.my
            mi_perp = si.my if axis == "H" else si.mx
            for j in range(i + 1, m):
                sj, _, sgnj, sj_start, _ = axis_cands[j]
                mj_main = sj.mx if axis == "H" else sj.my
                mj_perp = sj.my if axis == "H" else sj.mx
                d_main = mj_main - mi_main
                if d_main < 1.0:
                    continue
                if d_main > 36.0:
                    break
                if abs(mj_perp - mi_perp) > 26.0:
                    continue
                lj = _seg_len(sj)
                lratio = min(li, lj) / max(li, lj)
                if sgni != sgnj:
                    if lratio < 0.30:
                        continue
                    ep_dist = math.hypot(ei[0] - sj_start[0], ei[1] - sj_start[1])
                    tol = min(12.0, max(6.0, 0.65 * min(li, lj)))
                    if ep_dist <= tol:
                        adj[i].append((j, 0))
                else:
                    # Allow a 1-tooth bridge only for tight collinear corridor of comparable full teeth
                    if (
                        8.0 <= d_main <= 26.0
                        and abs(mj_perp - mi_perp) <= 7.0
                        and lratio >= 0.55
                        and min(li, lj) >= 10.0
                    ):
                        adj[i].append((j, 1))

        # Longest alternating chain DP with at most 1 skip-bridge per chain
        used_idx: Set[int] = set()
        while True:
            # dp[i][b] = best tooth count starting at i using at most b skip-bridges (b in {0, 1})
            dp_len = [[1, 1] for _ in range(m)]
            dp_next: List[List[Tuple[int, int]]] = [[(-1, 0), (-1, 0)] for _ in range(m)]
            for i in range(m - 1, -1, -1):
                if i in used_idx or any(sid in used_seg_ids for sid in axis_cands[i][1]):
                    dp_len[i] = [0, 0]
                    continue
                for b in (0, 1):
                    best_l = 1
                    best_n = (-1, b)
                    for j, cost in adj[i]:
                        if cost > b:
                            continue
                        if j in used_idx or any(sid in used_seg_ids for sid in axis_cands[j][1]):
                            continue
                        nb = b - cost
                        cand_l = 1 + dp_len[j][nb]
                        if cand_l > best_l:
                            best_l = cand_l
                            best_n = (j, nb)
                    dp_len[i][b] = best_l
                    dp_next[i][b] = best_n

            # Prefer non-bridged chains on tie (tiny penalty for using a skip-bridge)
            best_start = 0
            best_b = 0
            best_val = -1.0
            for k in range(m):
                for b in (0, 1):
                    val = dp_len[k][b] - 0.15 * b
                    if val > best_val:
                        best_val = val
                        best_start = k
                        best_b = b
            if dp_len[best_start][best_b] < 4:
                break

            chain_indices: List[int] = []
            cur, cb = best_start, best_b
            used_bridge = False
            while cur != -1:
                chain_indices.append(cur)
                nxt, ncb = dp_next[cur][cb]
                if ncb < cb:
                    used_bridge = True
                cur, cb = nxt, ncb
            for idx in chain_indices:
                used_idx.add(idx)

            if len(chain_indices) > 18:
                continue

            chain_segs = [axis_cands[idx][0] for idx in chain_indices]
            chain_src_ids: Set[int] = set()
            for idx in chain_indices:
                chain_src_ids.update(axis_cands[idx][1])

            # Ensure median tooth angle is genuinely diagonal (not borderline H/V lines)
            axis_deg = 0.0 if axis == "H" else 90.0
            rels = sorted(min((_seg_angle_deg(s) - axis_deg) % 180.0, 180.0 - ((_seg_angle_deg(s) - axis_deg) % 180.0)) for s in chain_segs)
            med_rel = rels[len(rels) // 2]
            if not (16.0 <= med_rel <= 78.5):
                continue

            pts: List[Tuple[float, float]] = []
            for s in chain_segs:
                pts.append((s.x1, s.y1))
                pts.append((s.x2, s.y2))
            bbox = _points_bbox(pts)
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue

            span_main = float(bbox[2] if axis == "H" else bbox[3])
            span_perp = float(bbox[3] if axis == "H" else bbox[2])
            if not (12.0 <= span_main <= 135.0 and 4.0 <= span_perp <= 42.0):
                continue
            if span_main < 1.10 * span_perp:
                continue

            # Tight corridor check: perpendicular spread of midpoints should be small
            m_perps = [s.my if axis == "H" else s.mx for s in chain_segs]
            if (max(m_perps) - min(m_perps)) > max(12.0, 0.75 * span_perp):
                continue

            ports = find_ports_for_bbox(bbox, wire_segs, margin=15)
            if not _has_two_axial_ports(ports, axis):
                ports = _find_ports_with_stubs(bbox, wire_segs, sym_segs, chain_src_ids, margin=15)

            has_collinear_leads = False
            if _has_two_axial_ports(ports, axis):
                if axis == "H":
                    lp = [p["y"] for p in ports if p["side"] == "L"]
                    rp = [p["y"] for p in ports if p["side"] == "R"]
                    has_collinear_leads = any(abs(ly - ry) <= max(12.0, 0.85 * span_perp) for ly in lp for ry in rp)
                else:
                    tp = [p["x"] for p in ports if p["side"] == "T"]
                    bp = [p["x"] for p in ports if p["side"] == "B"]
                    has_collinear_leads = any(abs(tx - bx) <= max(12.0, 0.85 * span_perp) for tx in tp for bx in bp)

            if has_collinear_leads and not _check_symmetric_about_leads(pts, ports, axis):
                continue

            # Require 2 collinear leads for 4-segment or bridged chains; allow 1+ axial port for >=5 chains
            if used_bridge and not has_collinear_leads:
                continue
            if not has_collinear_leads:
                if len(chain_segs) < 5 or len(ports) < 1:
                    continue
                axial_sides = ("L", "R") if axis == "H" else ("T", "B")
                if not any(p["side"] in axial_sides for p in ports):
                    continue

            rot = "R90" if axis == "H" else "R0"
            conf = 0.94 if (has_collinear_leads and len(chain_segs) >= 5) else (0.90 if has_collinear_leads else 0.78)
            el = DetectedElement(
                id="",
                comp_type="res",
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=conf,
                ports=ports,
                vector_evidence={
                    "style": "us_zigzag_segments",
                    "axis": axis,
                    "tooth_count": len(chain_segs),
                    "segment_ids": sorted(chain_src_ids),
                    "has_collinear_leads": has_collinear_leads,
                    "used_bridge": used_bridge,
                },
            )
            results.append(el)
            used_seg_ids.update(chain_src_ids)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)

    # --- Path 2: Tight zig-zag VecPolyline (>= 5 vertices with alternating cross-product turns) ---
    # Note: do NOT skip `poly.is_curved=True` because zigzags deflect back and forth from their chord!
    # Strict alternating cross-product turns + symmetric lead oscillation cleanly separate zigzags from coils.
    for poly in vg.polylines:
        if poly.id in used_poly_ids or poly.closed:
            continue
        pts = poly.points
        if len(pts) < 5:
            continue
        if _is_excluded_bbox(poly.bbox, exclude_bboxes):
            continue

        n_edges = len(pts) - 1
        edge_lens = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(n_edges)]
        edge_angs = [
            math.degrees(math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])) % 180.0
            for i in range(n_edges)
        ]

        found_for_poly = False
        for axis in ("H", "V"):
            if found_for_poly:
                break
            signs = [_zigzag_slope_sign(a, axis) for a in edge_angs]
            i = 0
            while i < n_edges:
                if signs[i] == 0 or not (3.5 <= edge_lens[i] <= 38.0):
                    i += 1
                    continue
                j = i
                d0 = (pts[i + 1][0] - pts[i][0]) if axis == "H" else (pts[i + 1][1] - pts[i][1])
                prog_dir = 1.0 if d0 >= 0 else -1.0
                while j + 1 < n_edges:
                    if signs[j + 1] == 0 or signs[j + 1] == signs[j]:
                        break
                    if not (3.5 <= edge_lens[j + 1] <= 38.0):
                        break
                    dj = (pts[j + 2][0] - pts[j + 1][0]) if axis == "H" else (pts[j + 2][1] - pts[j + 1][1])
                    if dj * prog_dir < -2.0:
                        break
                    v1x = pts[j + 1][0] - pts[j][0]
                    v1y = pts[j + 1][1] - pts[j][1]
                    v2x = pts[j + 2][0] - pts[j + 1][0]
                    v2y = pts[j + 2][1] - pts[j + 1][1]
                    cross = v1x * v2y - v1y * v2x
                    dot = v1x * v2x + v1y * v2y
                    turn_deg = abs(math.degrees(math.atan2(abs(cross), dot)))
                    if not (35.0 <= turn_deg <= 165.0):
                        break
                    j += 1

                run_edges = j - i + 1
                if run_edges >= 4:
                    sub_pts = pts[i : j + 2]
                    crosses: List[float] = []
                    for k in range(1, len(sub_pts) - 1):
                        v1x = sub_pts[k][0] - sub_pts[k - 1][0]
                        v1y = sub_pts[k][1] - sub_pts[k - 1][1]
                        v2x = sub_pts[k + 1][0] - sub_pts[k][0]
                        v2y = sub_pts[k + 1][1] - sub_pts[k][1]
                        crosses.append(v1x * v2y - v1y * v2x)
                    alternates = len(crosses) >= 3 and all(
                        crosses[k] * crosses[k + 1] < 0 for k in range(len(crosses) - 1)
                    )
                    if alternates:
                        bbox = _points_bbox(sub_pts)
                        span_main = float(bbox[2] if axis == "H" else bbox[3])
                        span_perp = float(bbox[3] if axis == "H" else bbox[2])
                        if (
                            not _is_excluded_bbox(bbox, exclude_bboxes)
                            and 12.0 <= span_main <= 135.0
                            and 4.0 <= span_perp <= 42.0
                            and span_main >= 1.10 * span_perp
                            and not any(_bbox_overlap_metrics(bbox, r.bbox)[1] >= 0.30 for r in results)
                        ):
                            ports = find_ports_for_bbox(bbox, wire_segs, margin=15)
                            if not _has_two_axial_ports(ports, axis):
                                ports = _find_ports_with_stubs(bbox, wire_segs, sym_segs, set(), margin=15)
                            has_leads = _has_two_axial_ports(ports, axis)
                            if not has_leads and (run_edges < 5 or len(ports) < 1):
                                i = j + 1
                                continue
                            if (not has_leads) or _check_symmetric_about_leads(sub_pts, ports, axis):
                                rot = "R90" if axis == "H" else "R0"
                                conf = 0.92 if has_leads else 0.84
                                el = DetectedElement(
                                    id="",
                                    comp_type="res",
                                    bbox=bbox,
                                    cx=bbox[0] + 0.5 * bbox[2],
                                    cy=bbox[1] + 0.5 * bbox[3],
                                    rotation=rot,
                                    confidence=conf,
                                    ports=ports,
                                    vector_evidence={
                                        "style": "us_zigzag_polyline",
                                        "polyline_id": poly.id,
                                        "axis": axis,
                                        "vertex_count": len(sub_pts),
                                        "tooth_count": run_edges,
                                        "has_collinear_leads": has_leads,
                                    },
                                )
                                results.append(el)
                                used_poly_ids.add(poly.id)
                                _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
                                found_for_poly = True
                                break
                i = j + 1

    return results


# ---------------------------------------------------------------------------
# Stage 2G: Grounds (gnd) — Stacked Horizontal Bars & Downward Triangles
# ---------------------------------------------------------------------------


def _detect_grounds(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
    used_tri_ids: Set[int],
) -> List[DetectedElement]:
    results: List[DetectedElement] = []

    # --- 1. Stacked horizontal bars (2..4 parallel H bars of strictly decreasing width) ---
    h_bars = [
        s
        for s in sym_segs
        if s.id not in used_seg_ids
        and _seg_orient(s, tol_deg=12.0) == "H"
        and 2.5 <= _seg_len(s) <= 55.0
    ]
    # Sort top-to-bottom
    h_bars.sort(key=lambda s: s.my)

    for top_bar in h_bars:
        if top_bar.id in used_seg_ids:
            continue
        top_len = _seg_len(top_bar)
        if top_len < 10.0:
            continue
        if _is_excluded_point(top_bar.mx, top_bar.my, exclude_bboxes):
            continue

        # Greedily collect strictly decreasing horizontal bars stacked below top_bar
        stack: List[VecSegment] = [top_bar]
        gaps: List[float] = []
        cur = top_bar
        while len(stack) < 4:
            cur_len = _seg_len(cur)
            best_nxt: Optional[VecSegment] = None
            best_dy = 1e9
            for cand in h_bars:
                if cand.id in used_seg_ids or cand.id in {b.id for b in stack}:
                    continue
                dy = cand.my - cur.my
                if not (2.0 <= dy <= 12.5):
                    continue
                if abs(cand.mx - top_bar.mx) > max(5.0, 0.30 * top_len):
                    continue
                cand_len = _seg_len(cand)
                # Strictly decreasing width
                if cand_len > cur_len - 2.0:
                    continue
                # Consistent vertical spacing when >= 2 gaps
                if gaps and (dy > 2.8 * max(gaps) + 2.0 or dy < 0.35 * min(gaps) - 1.5):
                    continue
                if dy < best_dy:
                    best_dy = dy
                    best_nxt = cand
            if best_nxt is None:
                break
            stack.append(best_nxt)
            gaps.append(best_dy)
            cur = best_nxt

        if len(stack) < 2:
            continue
        if _seg_len(stack[0]) - _seg_len(stack[-1]) < 4.5:
            continue

        bbox = _union_bboxes([b.bbox for b in stack])
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue

        ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
        sides = {p["side"] for p in ports}
        # Ground must NOT have a bottom wire lead exiting below the bars
        if "B" in sides:
            continue
        # Reject if there are L/R horizontal leads making it a 2-port horizontal element
        if "L" in sides and "R" in sides:
            continue

        has_top_wire = any(
            p["side"] == "T" and abs(p["x"] - top_bar.mx) <= max(7.0, 0.40 * top_len)
            for p in ports
        )
        # Also allow a short vertical symbol stub directly above top_bar touching a wire
        has_top_stub = False
        if not has_top_wire:
            for s in sym_segs:
                if s.id in used_seg_ids or _seg_orient(s) != "V":
                    continue
                sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
                if abs(s.mx - top_bar.mx) <= max(6.0, 0.35 * top_len) and sy0 < top_bar.my - 2.5 and abs(sy1 - top_bar.my) <= 6.0:
                    has_top_stub = True
                    break

        # Require an actual top wire or top vertical stub (never classify unwired text strokes as GND!)
        if len(stack) == 2:
            if not has_top_wire or len(ports) != 1 or _seg_len(stack[1]) > 0.62 * _seg_len(stack[0]):
                continue
        else:
            if not (has_top_wire or has_top_stub):
                continue

        conf = 0.94 if (len(stack) >= 3 and has_top_wire) else (0.87 if has_top_wire else 0.82)
        el = DetectedElement(
            id="",
            comp_type="gnd",
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation="R0",
            confidence=conf,
            ports=ports,
            vector_evidence={
                "style": "bar_stack",
                "bar_count": len(stack),
                "bar_widths": [round(_seg_len(b), 1) for b in stack],
                "bar_seg_ids": [b.id for b in stack],
                "has_top_wire": has_top_wire,
            },
        )
        results.append(el)
        for b in stack:
            used_seg_ids.add(b.id)

    # --- 2. Chassis-rake ground (horizontal bar + top vertical wire + 2..4 parallel slanted /// tines below) ---
    rake_bars = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=10.0)
    for bar, b_src in rake_bars:
        if any(sid in used_seg_ids for sid in b_src):
            continue
        if _seg_orient(bar, tol_deg=10.0) != "H":
            continue
        blen = _seg_len(bar)
        if not (14.0 <= blen <= 40.0):
            continue
        if _is_excluded_point(bar.mx, bar.my, exclude_bboxes):
            continue
        bx0, bx1 = min(bar.x1, bar.x2), max(bar.x1, bar.x2)
        by = bar.my
        # Find 2..4 parallel diagonal tines hanging underneath bar
        tines: List[VecSegment] = []
        for s in sym_segs:
            if s.id in used_seg_ids or s.id in b_src:
                continue
            sl = _seg_len(s)
            if not (4.5 <= sl <= 18.0):
                continue
            ang = _seg_angle_deg(s)
            if not ((25.0 <= ang <= 75.0) or (105.0 <= ang <= 155.0)):
                continue
            sy_top = min(s.y1, s.y2)
            sy_bot = max(s.y1, s.y2)
            if (by - 3.5) <= sy_top <= (by + 6.0) and sy_bot > by + 4.0 and (bx0 - 5.0) <= s.mx <= (bx1 + 5.0):
                tines.append(s)
        if len(tines) < 2:
            continue
        # Confirm at least 2 tines share the same parallel slant angle
        best_parallel: List[VecSegment] = []
        for t0 in tines:
            a0 = _seg_angle_deg(t0)
            grp = [t for t in tines if _angle_diff(_seg_angle_deg(t), a0) <= 18.0]
            if len(grp) > len(best_parallel):
                best_parallel = grp
        if len(best_parallel) < 2 or len(best_parallel) > 5:
            continue

        bbox = _union_bboxes([bar.bbox] + [t.bbox for t in best_parallel])
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue
        ext_wires = [w for w in wire_segs if w.id not in set(b_src)]
        ports = find_ports_for_bbox(bbox, ext_wires, margin=12)
        sides = {p["side"] for p in ports}
        if "B" in sides or ("L" in sides and "R" in sides):
            continue
        has_top_wire = any(
            p["side"] == "T" and abs(p["x"] - bar.mx) <= max(7.0, 0.40 * blen)
            for p in ports
        )
        if not has_top_wire:
            continue

        el = DetectedElement(
            id="",
            comp_type="gnd",
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation="R0",
            confidence=0.90,
            ports=ports,
            vector_evidence={
                "style": "chassis_rake",
                "tine_count": len(best_parallel),
                "bar_width": round(blen, 1),
                "has_top_wire": True,
            },
        )
        results.append(el)
        used_seg_ids.update(b_src)
        for t in best_parallel:
            used_seg_ids.add(t.id)

    # --- 3. Downward-pointing triangle ground (apex_dir == 'D' with 1 top wire port) ---
    for tri in vg.triangles:
        if tri.id in used_tri_ids:
            continue
        bbox = _tri_bbox(tri)
        if _is_excluded_bbox(bbox, exclude_bboxes):
            continue
        if not (25.0 <= tri.area <= 600.0) or max(bbox[2], bbox[3]) > 48:
            continue

        _, _, _, apex_dir = _tri_apex_and_base(tri)
        if apex_dir != "D":
            continue

        ports = find_ports_for_bbox(bbox, wire_segs, margin=12)
        if len(ports) != 1 or ports[0]["side"] != "T":
            continue
        # Reject stray filled small arrowheads (like potentiometer wipers or signal pointers)
        if tri.is_filled and tri.area < 210.0 and bbox[3] > 0.72 * bbox[2]:
            continue

        el = DetectedElement(
            id="",
            comp_type="gnd",
            bbox=bbox,
            cx=bbox[0] + 0.5 * bbox[2],
            cy=bbox[1] + 0.5 * bbox[3],
            rotation="R0",
            confidence=0.90,
            ports=ports,
            vector_evidence={
                "style": "triangle",
                "triangle_id": tri.id,
                "area": round(tri.area, 1),
                "apex_dir": "D",
            },
        )
        results.append(el)
        used_tri_ids.add(tri.id)
        _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)

    return results


def _detect_battery_sources(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    """
    Detect vintage parallel-bar DC battery voltage sources:
      - Multi-cell battery: 2 equal-length long parallel bars spaced 29..50px apart
        (with short thick cells or dots between them, no nearby '+' electrolytic mark)
        and 2 opposite axial wire ports.
      - Single-cell battery: 1 long bar (22..60px) + 1 parallel shorter bar (0.35..0.68x length)
        spaced cleanly apart, centered on the same axis, with 2 opposite axial wire ports
        and no adjacent inductor coil arcs.
    """
    results: List[DetectedElement] = []
    stroke = max(1.0, float(vg.avg_stroke_width))
    plate_entries = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=9.0)
    used_idx: Set[int] = set()

    for ori in ("H", "V"):
        lead_axis = "V" if ori == "H" else "H"
        bars = [
            (idx, seg, src, _seg_len(seg), seg.my if ori == "H" else seg.mx)
            for idx, (seg, src) in enumerate(plate_entries)
            if _seg_orient(seg, tol_deg=9.0) == ori and 10.0 <= _seg_len(seg) <= 68.0
        ]
        bars.sort(key=lambda t: t[4])
        m = len(bars)

        for a_i in range(m):
            i, s1, src1, l1, c1 = bars[a_i]
            if i in used_idx or any(sid in used_seg_ids for sid in src1):
                continue
            for a_j in range(a_i + 1, m):
                j, s2, src2, l2, c2 = bars[a_j]
                if j in used_idx or any(sid in used_seg_ids for sid in src2):
                    continue
                gap = c2 - c1
                if gap > 52.0:
                    break
                if gap < max(3.5, 1.6 * stroke):
                    continue

                adiff, d_perp, ov, lratio = _parallel_pair_metrics(s1, s2)
                if adiff > 8.5:
                    continue
                center_off = abs(s1.mx - s2.mx) if ori == "H" else abs(s1.my - s2.my)
                if center_off > max(5.5, 0.20 * max(l1, l2)):
                    continue

                # Multicell gap >= 29px cleanly separates from 20..28px Pioneer hatched polcaps
                is_multicell = (29.0 <= d_perp <= 50.0 and lratio >= 0.72 and min(l1, l2) >= 24.0 and ov >= 0.65 * min(l1, l2))
                is_singlecell = (
                    max(4.0, 1.8 * stroke) <= d_perp <= 16.0
                    and 0.35 <= lratio <= 0.65
                    and max(l1, l2) >= 22.0
                    and min(l1, l2) >= 10.0
                    and ov >= 0.78 * min(l1, l2)
                )
                if not (is_multicell or is_singlecell):
                    continue

                bbox = _union_bboxes([s1.bbox, s2.bbox])
                if _is_excluded_bbox(bbox, exclude_bboxes):
                    continue

                # Reject if enclosing an existing rect or sitting inside a coil arc stack
                if any(not r.is_dashed and _bbox_overlap_metrics(bbox, (r.x, r.y, r.w, r.h))[1] >= 0.50 for r in vg.rects):
                    continue
                bcx, bcy = bbox[0] + 0.5 * bbox[2], bbox[1] + 0.5 * bbox[3]
                if is_singlecell and sum(1 for a in vg.arcs if math.hypot(a.cx - bcx, a.cy - bcy) <= 24.0) >= 2:
                    continue

                src_union = set(src1) | set(src2)
                ext_wires = [w for w in wire_segs if w.id not in src_union]
                ports = find_ports_for_bbox(bbox, ext_wires, margin=14)
                if not _has_two_axial_ports(ports, lead_axis):
                    continue
                if len(ports) != 2:
                    continue

                # Ensure no interior zig-zag diagonals or electrolytic hatch stripes
                diag_in = sum(
                    1
                    for s in sym_segs
                    if s.id not in used_seg_ids
                    and s.id not in src_union
                    and _point_in_bbox(s.mx, s.my, bbox, pad=2.0)
                    and _seg_orient(s, tol_deg=14.0) == "D"
                    and _seg_len(s) >= 5.5
                )
                if diag_in >= 1:
                    continue

                # Reject if a nearby '+' electrolytic mark is present and gap <= 32px
                if d_perp <= 32.0 and _find_nearby_plus_cross(bbox, sym_segs, used_seg_ids | src_union) is not None:
                    continue

                rot = "R270" if lead_axis == "H" else "R0"
                el = DetectedElement(
                    id="",
                    comp_type="voltage",
                    bbox=bbox,
                    cx=bcx,
                    cy=bcy,
                    rotation=rot,
                    confidence=0.86 if is_multicell else 0.83,
                    ports=ports,
                    vector_evidence={
                        "style": "battery_multicell" if is_multicell else "battery_singlecell",
                        "plate_seg_ids": sorted(src_union),
                        "plate_gap": round(d_perp, 1),
                        "axis": lead_axis,
                    },
                )
                results.append(el)
                used_idx.add(i)
                used_idx.add(j)
                used_seg_ids.update(src_union)
                _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)
                break

    return results


def _detect_curved_chevron_polcaps(
    vg: VectorGraph,
    wire_segs: List[VecSegment],
    sym_segs: List[VecSegment],
    exclude_bboxes: Sequence[BBox],
    used_seg_ids: Set[int],
) -> List[DetectedElement]:
    """
    Detect electrolytic capacitors whose curved plate was broken into two symmetric
    shallow diagonal chords (8°..32° from the flat plate axis) converging near the
    centerline and facing a parallel straight plate across a 5..20px gap.
    """
    results: List[DetectedElement] = []
    plate_entries = _merge_split_cap_plates(sym_segs, wire_segs, used_seg_ids, vg.avg_stroke_width, tol_deg=9.5)

    for ori in ("H", "V"):
        lead_axis = "V" if ori == "H" else "H"
        flat_plates = [
            (seg, src)
            for seg, src in plate_entries
            if not any(sid in used_seg_ids for sid in src)
            and _seg_orient(seg, tol_deg=9.5) == ori
            and 14.0 <= _seg_len(seg) <= 50.0
        ]
        for plate, p_src in flat_plates:
            if any(sid in used_seg_ids for sid in p_src):
                continue
            plen = _seg_len(plate)
            cands: List[Tuple[VecSegment, int, float]] = []
            for s in sym_segs:
                if s.id in used_seg_ids or s.id in p_src:
                    continue
                sl = _seg_len(s)
                if not (max(6.0, 0.30 * plen) <= sl <= 0.85 * plen):
                    continue
                ang = _seg_angle_deg(s)
                ref_a = 0.0 if ori == "H" else 90.0
                adiff = _angle_diff(ang, ref_a)
                if not (8.0 <= adiff <= 34.0):
                    continue
                if ori == "H":
                    d_perp = s.my - plate.my
                    d_along = abs(s.mx - plate.mx)
                    slope_sgn = 1 if ((s.y2 - s.y1) * (s.x2 - s.x1)) > 0 else -1
                else:
                    d_perp = s.mx - plate.mx
                    d_along = abs(s.my - plate.my)
                    slope_sgn = 1 if ((s.x2 - s.x1) * (s.y2 - s.y1)) > 0 else -1
                if 5.0 <= abs(d_perp) <= 22.0 and d_along <= 0.65 * plen:
                    cands.append((s, slope_sgn, d_perp))

            # Pair two opposite-slope chords on the SAME side of plate flanking its midpoint
            # whose inner endpoints actually converge near the lead axis (true curved plate!)
            found_pair: Optional[Tuple[VecSegment, VecSegment]] = None
            for a_i in range(len(cands)):
                sa, sgna, dpa = cands[a_i]
                for a_j in range(a_i + 1, len(cands)):
                    sb, sgnb, dpb = cands[a_j]
                    if sgna == sgnb or dpa * dpb <= 0:
                        continue
                    if abs(abs(dpa) - abs(dpb)) > 6.0:
                        continue
                    if ori == "H":
                        if (sa.mx - plate.mx) * (sb.mx - plate.mx) >= 0:
                            continue
                    else:
                        if (sa.my - plate.my) * (sb.my - plate.my) >= 0:
                            continue
                    # Chords of a single curved plate must meet/approach closely near center
                    if _min_seg_endpoint_dist(sa, sb) > 12.0:
                        continue
                    found_pair = (sa, sb)
                    break
                if found_pair is not None:
                    break

            if found_pair is None:
                continue
            sa, sb = found_pair
            bbox = _union_bboxes([plate.bbox, sa.bbox, sb.bbox])
            if _is_excluded_bbox(bbox, exclude_bboxes):
                continue

            src_union = set(p_src) | {sa.id, sb.id}
            ext_wires = [w for w in wire_segs if w.id not in src_union]
            ports = find_ports_for_bbox(bbox, ext_wires, margin=12)
            if not _has_two_axial_ports(ports, lead_axis) or len(ports) != 2:
                continue

            rot = "R270" if lead_axis == "H" else "R0"
            el = DetectedElement(
                id="",
                comp_type="polcap",
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation=rot,
                confidence=0.88,
                ports=ports,
                vector_evidence={
                    "style": "curved_chevron_polcap",
                    "plate_seg_ids": sorted(src_union),
                    "axis": lead_axis,
                },
            )
            results.append(el)
            used_seg_ids.update(src_union)
            _consume_segments_inside(bbox, sym_segs, used_seg_ids, pad=2.0)

    return results


# ---------------------------------------------------------------------------
# Deduplication & Public Entry Point
# ---------------------------------------------------------------------------


def _deduplicate_elements(
    elements: List[DetectedElement],
    exclude_bboxes: Sequence[BBox],
) -> List[DetectedElement]:
    """
    Filter against exclude_bboxes and enforce non-overlapping deduplicated detections.
    Higher-specificity structural types take priority when bboxes strongly overlap.
    """
    priority_map = {
        "ic": 10,
        "opamp2": 9,
        "opamp": 9,
        "npn": 8,
        "pnp": 8,
        "njf": 8,
        "pjf": 8,
        "nmos": 8,
        "pmos": 8,
        "voltage": 7,
        "current": 7,
        "zener": 7,
        "diode": 6,
        "polcap": 6,
        "cap": 5,
        "res": 5,
        "gnd": 5,
    }

    filtered = [el for el in elements if not _is_excluded_bbox(el.bbox, exclude_bboxes)]
    filtered.sort(
        key=lambda e: (priority_map.get(e.comp_type, 1), e.confidence, e.bbox[2] * e.bbox[3]),
        reverse=True,
    )

    accepted: List[DetectedElement] = []
    for cand in filtered:
        overlaps = False
        for kept in accepted:
            _, iou, contain = _bbox_overlap_metrics(cand.bbox, kept.bbox)
            if iou >= 0.30 or contain >= 0.60:
                overlaps = True
                break
        if not overlaps:
            accepted.append(cand)

    # Sort deterministically in reading order (top-to-bottom rows, left-to-right)
    accepted.sort(key=lambda e: (int(e.cy // 24), e.cx))
    for idx, el in enumerate(accepted):
        el.id = f"el_{idx}"
    return accepted


def classify_vector_elements(
    vg: VectorGraph,
    *,
    exclude_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
) -> List[DetectedElement]:
    """
    Classify analog circuit components purely from VectorGraph geometric primitives.

    Args:
        vg: VectorGraph produced by Stage 1 vectorizer.
        exclude_bboxes: Optional list of (x, y, w, h) regions already claimed by
            magnetic_detector.py (transformers, inductors, antennas).

    Returns:
        Deduplicated, non-overlapping list of DetectedElement instances.
    """
    excl: List[BBox] = list(exclude_bboxes) if exclude_bboxes else []

    wire_segs = list(vg.wire_segments) if vg.wire_segments else [s for s in vg.segments if s.role == "wire"]
    sym_segs = list(vg.symbol_segments) if vg.symbol_segments else [s for s in vg.segments if s.role == "symbol"]

    used_seg_ids: Set[int] = set()
    used_poly_ids: Set[int] = set()
    used_arc_ids: Set[int] = set()
    used_circle_ids: Set[int] = set()
    used_rect_ids: Set[int] = set()
    used_tri_ids: Set[int] = set()

    # Pre-mask symbol primitives strictly inside excluded regions (keep wire_segments intact)
    if excl:
        for s in sym_segs:
            if _is_excluded_point(s.mx, s.my, excl, pad=1.0):
                used_seg_ids.add(s.id)
        for p in vg.polylines:
            if _is_excluded_bbox(p.bbox, excl):
                used_poly_ids.add(p.id)
        for a in vg.arcs:
            if _is_excluded_bbox(_arc_bbox(a), excl):
                used_arc_ids.add(a.id)
        for c in vg.circles:
            if _is_excluded_point(c.cx, c.cy, excl, pad=1.0):
                used_circle_ids.add(c.id)
        for r in vg.rects:
            if _is_excluded_bbox((r.x, r.y, r.w, r.h), excl):
                used_rect_ids.add(r.id)
        for t in vg.triangles:
            if _is_excluded_bbox(_tri_bbox(t), excl):
                used_tri_ids.add(t.id)

    detected: List[DetectedElement] = []

    # 1. Multi-pin Integrated Circuits
    detected.extend(
        _detect_integrated_circuits(vg, wire_segs, sym_segs, excl, used_rect_ids, used_seg_ids)
    )

    # 2. Operational Amplifiers (large triangles)
    detected.extend(
        _detect_opamps(vg, wire_segs, sym_segs, excl, used_tri_ids, used_seg_ids)
    )

    # 3. Circled Transistors & Verified Voltage/Current Sources
    detected.extend(
        _detect_circled_transistors_and_sources(
            vg, wire_segs, sym_segs, excl, used_circle_ids, used_seg_ids, used_tri_ids
        )
    )

    # 4. US Zig-Zag Resistors (run BEFORE diodes, uncircled transistors & parallel-plate caps
    #    so potentiometer wiper arrows, BJT detectors & cap plates never steal resistor teeth!)
    zigzag_res = _detect_zigzag_resistors(
        vg, wire_segs, sym_segs, excl, used_seg_ids, used_poly_ids
    )
    detected.extend(zigzag_res)
    res_bboxes = [el.bbox for el in zigzag_res]

    # 5. Diodes & Zeners (VecTriangle + segment-based solid-triangle & Zener wings)
    detected.extend(
        _detect_diodes_and_zeners(
            vg, wire_segs, sym_segs, excl, used_tri_ids, used_seg_ids, used_poly_ids, res_bboxes=res_bboxes
        )
    )

    # 6. Uncircled Transistors (BJT / JFET / MOSFET)
    detected.extend(
        _detect_uncircled_transistors(
            vg, wire_segs, sym_segs, excl, used_seg_ids, used_tri_ids
        )
    )

    # 7. Special Electrolytic Capacitors (curved-plate, European hollow+solid, Pioneer hatched-box)
    #    Run BEFORE IEC resistors, standard parallel-plate caps & battery sources!
    detected.extend(
        _detect_polarized_special_capacitors(
            vg, wire_segs, sym_segs, excl, used_seg_ids, used_rect_ids, used_arc_ids
        )
    )
    detected.extend(
        _detect_hatched_polcaps(
            vg, wire_segs, sym_segs, excl, used_seg_ids
        )
    )

    # 8. European IEC Rectangular Resistors
    detected.extend(
        _detect_iec_rect_resistors(
            vg, wire_segs, sym_segs, excl, used_rect_ids, used_seg_ids
        )
    )

    # 9. Standard Parallel-Plate & Variable/Trimmer Capacitors (+ '+' upgrade) & Curved-Chevron Electrolytics
    detected.extend(
        _detect_parallel_plate_capacitors(
            vg, wire_segs, sym_segs, excl, used_seg_ids
        )
    )
    detected.extend(
        _detect_curved_chevron_polcaps(
            vg, wire_segs, sym_segs, excl, used_seg_ids
        )
    )

    # 10. Vintage Parallel-Bar DC Battery Sources (long/short bar cells)
    detected.extend(
        _detect_battery_sources(
            vg, wire_segs, sym_segs, excl, used_seg_ids
        )
    )

    # 11. Grounds (stacked horizontal bars, Pioneer chassis rakes & downward triangles)
    detected.extend(
        _detect_grounds(
            vg, wire_segs, sym_segs, excl, used_seg_ids, used_tri_ids
        )
    )

    return _deduplicate_elements(detected, excl)
